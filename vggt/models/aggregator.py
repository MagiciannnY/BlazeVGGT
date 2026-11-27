# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from typing import Optional, Tuple, Union, List, Dict, Any

from vggt.layers import PatchEmbed
from vggt.layers.block import Block
from vggt.layers.rope import RotaryPositionEmbedding2D, PositionGetter
from vggt.layers.vision_transformer import vit_small, vit_base, vit_large, vit_giant2

logger = logging.getLogger(__name__)

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]
_DPP_KERNEL_JITTER = 1e-8


class Aggregator(nn.Module):
    """
    The Aggregator applies alternating-attention over input frames,
    as described in VGGT: Visual Geometry Grounded Transformer.

    Remember to set model.train() to enable gradient checkpointing to reduce memory usage.

    Args:
        img_size (int): Image size in pixels.
        patch_size (int): Size of each patch for PatchEmbed.
        embed_dim (int): Dimension of the token embeddings.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        mlp_ratio (float): Ratio of MLP hidden dim to embedding dim.
        num_register_tokens (int): Number of register tokens.
        block_fn (nn.Module): The block type used for attention (Block by default).
        qkv_bias (bool): Whether to include bias in QKV projections.
        proj_bias (bool): Whether to include bias in the output projection.
        ffn_bias (bool): Whether to include bias in MLP layers.
        patch_embed (str): Type of patch embed. e.g., "conv" or "dinov2_vitl14_reg".
        aa_order (list[str]): The order of alternating attention, e.g. ["frame", "global"].
        aa_block_size (int): How many blocks to group under each attention type before switching. If not necessary, set to 1.
        qk_norm (bool): Whether to apply QK normalization.
        rope_freq (int): Base frequency for rotary embedding. -1 to disable.
        init_values (float): Init scale for layer scale.
    """

    def __init__(
        self,
        img_size=518,
        patch_size=14,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        num_register_tokens=4,
        block_fn=Block,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        patch_embed="dinov2_vitl14_reg",
        aa_order=["frame", "global"],
        aa_block_size=1,
        qk_norm=True,
        rope_freq=100,
        init_values=0.01,
        dpp_frame_pruning=False,
        dpp_prune_blocks="0-23",
        dpp_top_k=64,
        dpp_diversity_threshold=0.20,
        dpp_debug=False,
    ):
        super().__init__()

        self.__build_patch_embed__(patch_embed, img_size, patch_size, num_register_tokens, embed_dim=embed_dim)

        # Initialize rotary position embedding if frequency > 0
        self.rope = RotaryPositionEmbedding2D(frequency=rope_freq) if rope_freq > 0 else None
        self.position_getter = PositionGetter() if self.rope is not None else None

        self.frame_blocks = nn.ModuleList(
            [
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    init_values=init_values,
                    qk_norm=qk_norm,
                    rope=self.rope,
                )
                for _ in range(depth)
            ]
        )

        self.global_blocks = nn.ModuleList(
            [
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    init_values=init_values,
                    qk_norm=qk_norm,
                    rope=self.rope,
                )
                for _ in range(depth)
            ]
        )

        self.depth = depth
        self.aa_order = aa_order
        self.patch_size = patch_size
        self.aa_block_size = aa_block_size

        # Validate that depth is divisible by aa_block_size
        if self.depth % self.aa_block_size != 0:
            raise ValueError(f"depth ({depth}) must be divisible by aa_block_size ({aa_block_size})")

        self.aa_block_num = self.depth // self.aa_block_size

        self.dpp_frame_pruning = bool(dpp_frame_pruning)
        self.dpp_prune_blocks = self._normalize_dpp_prune_blocks(dpp_prune_blocks)
        self.dpp_top_k = dpp_top_k
        self.dpp_diversity_threshold = float(dpp_diversity_threshold)
        self.dpp_debug = bool(dpp_debug)
        self.dpp_debug_records: Dict[int, List[Dict[str, Any]]] = {}
        self.output_intermediate_indices = {4, 11, 17, 23}

        # Note: We have two camera tokens, one for the first frame and one for the rest
        # The same applies for register tokens
        self.camera_token = nn.Parameter(torch.randn(1, 2, 1, embed_dim))
        self.register_token = nn.Parameter(torch.randn(1, 2, num_register_tokens, embed_dim))

        # The patch tokens start after the camera and register tokens
        self.patch_start_idx = 1 + num_register_tokens

        # Initialize parameters with small values
        nn.init.normal_(self.camera_token, std=1e-6)
        nn.init.normal_(self.register_token, std=1e-6)

        # Register normalization constants as buffers
        for name, value in (("_resnet_mean", _RESNET_MEAN), ("_resnet_std", _RESNET_STD)):
            self.register_buffer(name, torch.FloatTensor(value).view(1, 1, 3, 1, 1), persistent=False)

        self.use_reentrant = False # hardcoded to False

    def reset_dpp_debug_records(self) -> None:
        self.dpp_debug_records = {}

    def get_dpp_debug_records(self) -> Dict[int, List[Dict[str, Any]]]:
        return self.dpp_debug_records

    def _normalize_dpp_prune_blocks(self, prune_blocks):
        if prune_blocks is None:
            return None
        if isinstance(prune_blocks, str):
            blocks = []
            for part in prune_blocks.split(","):
                part = part.strip()
                if not part:
                    continue
                if "-" in part:
                    start, end = part.split("-", 1)
                    blocks.extend(range(int(start), int(end) + 1))
                else:
                    blocks.append(int(part))
            return tuple(sorted(set(blocks)))
        return tuple(int(block) for block in prune_blocks)

    def __build_patch_embed__(
        self,
        patch_embed,
        img_size,
        patch_size,
        num_register_tokens,
        interpolate_antialias=True,
        interpolate_offset=0.0,
        block_chunks=0,
        init_values=1.0,
        embed_dim=1024,
    ):
        """
        Build the patch embed layer. If 'conv', we use a
        simple PatchEmbed conv layer. Otherwise, we use a vision transformer.
        """

        if "conv" in patch_embed:
            self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=3, embed_dim=embed_dim)
        else:
            vit_models = {
                "dinov2_vitl14_reg": vit_large,
                "dinov2_vitb14_reg": vit_base,
                "dinov2_vits14_reg": vit_small,
                "dinov2_vitg2_reg": vit_giant2,
            }

            self.patch_embed = vit_models[patch_embed](
                img_size=img_size,
                patch_size=patch_size,
                num_register_tokens=num_register_tokens,
                interpolate_antialias=interpolate_antialias,
                interpolate_offset=interpolate_offset,
                block_chunks=block_chunks,
                init_values=init_values,
            )

            # Disable gradient updates for mask token
            if hasattr(self.patch_embed, "mask_token"):
                self.patch_embed.mask_token.requires_grad_(False)

    def forward(self, images: torch.Tensor) -> Tuple[List[torch.Tensor], int]:
        """
        Args:
            images (torch.Tensor): Input images with shape [B, S, 3, H, W], in range [0, 1].
                B: batch size, S: sequence length, 3: RGB channels, H: height, W: width

        Returns:
            (list[torch.Tensor], int):
                The list of outputs from the attention blocks,
                and the patch_start_idx indicating where patch tokens begin.
        """
        B, S, C_in, H, W = images.shape

        if C_in != 3:
            raise ValueError(f"Expected 3 input channels, got {C_in}")

        # Normalize images and reshape for patch embed
        images = (images - self._resnet_mean) / self._resnet_std

        # Reshape to [B*S, C, H, W] for patch embedding
        images = images.view(B * S, C_in, H, W)
        patch_tokens = self.patch_embed(images)

        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]

        _, P, C = patch_tokens.shape

        # Expand camera and register tokens to match batch size and sequence length
        camera_token = slice_expand_and_flatten(self.camera_token, B, S)
        register_token = slice_expand_and_flatten(self.register_token, B, S)

        # Concatenate special tokens with patch tokens
        tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)

        pos = None
        if self.rope is not None:
            pos = self.position_getter(B * S, H // self.patch_size, W // self.patch_size, device=images.device)

        if self.patch_start_idx > 0:
            # do not use position embedding for special tokens (camera and register tokens)
            # so set pos to 0 for the special tokens
            pos = pos + 1
            pos_special = torch.zeros(B * S, self.patch_start_idx, 2).to(images.device).to(pos.dtype)
            pos = torch.cat([pos_special, pos], dim=1)

        # update P because we added special tokens
        _, P, C = tokens.shape

        frame_idx = 0
        global_idx = 0
        output_list = []

        for _ in range(self.aa_block_num):
            for attn_type in self.aa_order:
                if attn_type == "frame":
                    tokens, frame_idx, frame_intermediates = self._process_frame_attention(
                        tokens, B, S, P, C, frame_idx, pos=pos
                    )
                elif attn_type == "global":
                    tokens, global_idx, global_intermediates = self._process_global_attention(
                        tokens, B, S, P, C, global_idx, pos=pos
                    )
                else:
                    raise ValueError(f"Unknown attention type: {attn_type}")

            for i in range(len(frame_intermediates)):
                # concat frame and global intermediates, [B x S x P x 2C]
                block_idx = len(output_list)
                if self.output_intermediate_indices is None or block_idx in self.output_intermediate_indices:
                    concat_inter = torch.cat([frame_intermediates[i], global_intermediates[i]], dim=-1)
                    output_list.append(concat_inter)
                else:
                    output_list.append(None)

        del frame_intermediates
        del global_intermediates
        return output_list, self.patch_start_idx

    def _process_frame_attention(self, tokens, B, S, P, C, frame_idx, pos=None):
        """
        Process frame attention blocks. We keep tokens in shape (B*S, P, C).
        """
        # If needed, reshape tokens or positions:
        if tokens.shape != (B * S, P, C):
            tokens = tokens.view(B, S, P, C).view(B * S, P, C)

        if pos is not None and pos.shape != (B * S, P, 2):
            pos = pos.view(B, S, P, 2).view(B * S, P, 2)

        intermediates = []

        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            if self.training:
                tokens = checkpoint(self.frame_blocks[frame_idx], tokens, pos, use_reentrant=self.use_reentrant)
            else:
                tokens = self.frame_blocks[frame_idx](tokens, pos=pos)
            frame_idx += 1
            intermediates.append(tokens.view(B, S, P, C))

        return tokens, frame_idx, intermediates

    def _process_global_attention(self, tokens, B, S, P, C, global_idx, pos=None):
        """
        Process global attention blocks. We keep tokens in shape (B, S*P, C).
        """
        if tokens.shape != (B, S * P, C):
            tokens = tokens.view(B, S, P, C).view(B, S * P, C)

        if pos is not None and pos.shape != (B, S * P, 2):
            pos = pos.view(B, S, P, 2).view(B, S * P, 2)

        intermediates = []

        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            if self.training:
                tokens = checkpoint(self.global_blocks[global_idx], tokens, pos, use_reentrant=self.use_reentrant)
            elif self._should_use_dpp_frame_pruning(B, global_idx):
                tokens = self._global_attention_dpp_frame_pruned(tokens, B, S, P, C, global_idx, pos=pos)
            else:
                tokens = self.global_blocks[global_idx](tokens, pos=pos)
            global_idx += 1
            intermediates.append(tokens.view(B, S, P, C))

        return tokens, global_idx, intermediates

    def _should_use_dpp_frame_pruning(self, B: int, global_idx: int) -> bool:
        return (
            self.dpp_frame_pruning
            and not self.training
            and B == 1
            and self.dpp_top_k is not None
            and int(self.dpp_top_k) > 0
            and self.dpp_prune_blocks is not None
            and global_idx in self.dpp_prune_blocks
        )

    def _global_attention_dpp_frame_pruned(
        self,
        tokens: torch.Tensor,
        B: int,
        S: int,
        P: int,
        C: int,
        global_idx: int,
        pos=None,
    ) -> torch.Tensor:
        if B != 1:
            raise AssertionError("DPP frame pruning currently supports inference with B=1 only")

        tokens_2d = tokens.view(S, P, C)
        selected_indices, diagnostics = self._select_dpp_frames(tokens_2d, S)

        if self.dpp_debug:
            record = {
                "type": "global_dpp",
                "S": int(S),
                "P": int(P),
                "C": int(C),
                "metric": "centered_cosine",
                "actual_k": int(selected_indices.numel()),
                "diversity_threshold": float(self.dpp_diversity_threshold),
                "distance_median": diagnostics["distance_median"],
                "minimum_selected_residual": diagnostics["minimum_selected_residual"],
                "selected_indices": selected_indices.detach().cpu(),
            }
            self.dpp_debug_records.setdefault(int(global_idx), []).append(record)

        kv_tokens = tokens_2d[selected_indices].view(1, -1, C)

        if pos is None:
            kv_pos = None
        else:
            pos_2d = pos.view(S, P, -1)
            kv_pos = pos_2d[selected_indices].view(1, -1, pos_2d.shape[-1])

        return self.global_blocks[global_idx](tokens, pos=pos, kv_x=kv_tokens, kv_pos=kv_pos)

    @staticmethod
    def _centered_cosine_kernel(cam: torch.Tensor):
        centered = cam.double() - cam.double().mean(dim=0, keepdim=True)
        normalized = F.normalize(centered, p=2, dim=-1)
        distance = (1.0 - torch.mm(normalized, normalized.transpose(0, 1))).clamp_min(0.0)
        distance = (distance + distance.transpose(0, 1)) * 0.5
        distance.fill_diagonal_(0.0)

        upper = torch.triu_indices(distance.shape[0], distance.shape[1], offset=1, device=distance.device)
        positive = distance[upper[0], upper[1]]
        positive = positive[positive > 0]
        if positive.numel() == 0:
            raise RuntimeError("centered_cosine: all pairwise distances are zero")

        scale = torch.median(positive)
        if not torch.isfinite(scale) or scale <= 1e-12:
            raise RuntimeError(f"centered_cosine: invalid median distance {float(scale)}")

        kernel = torch.exp(-distance / scale)
        kernel = (kernel + kernel.transpose(0, 1)) * 0.5
        kernel.fill_diagonal_(1.0)
        kernel = kernel + torch.eye(kernel.shape[0], device=kernel.device, dtype=kernel.dtype) * _DPP_KERNEL_JITTER
        return kernel, float(scale.item())

    def _select_dpp_frames(self, tokens_2d: torch.Tensor, S: int):
        cam = tokens_2d[:, 0, :].float()
        kernel, distance_median = self._centered_cosine_kernel(cam)

        k_limit = min(int(self.dpp_top_k), S)
        threshold = float(self.dpp_diversity_threshold)

        d2 = kernel.diag().clone()
        ci_table = torch.zeros((k_limit, S), device=tokens_2d.device, dtype=kernel.dtype)
        selected = [0]
        selected_residuals = []

        dj = torch.sqrt(torch.clamp(d2[0], min=0.0) + 1e-8)
        ei = kernel[0, :] / dj
        ci_table[0, :] = ei
        d2 = d2 - ei.square()
        d2[0] = -1.0

        for step in range(1, k_limit):
            new_j = torch.argmax(d2)
            max_val = d2[new_j]
            if max_val < threshold:
                break

            selected.append(int(new_j.item()))
            if self.dpp_debug:
                selected_residuals.append(float(max_val.item()))
            dj = torch.sqrt(torch.clamp(max_val, min=0.0) + 1e-8)
            ci_column = ci_table[:step, new_j].unsqueeze(1)
            inner_prod = torch.mm(ci_column.t(), ci_table[:step, :]).squeeze(0)
            ei = (kernel[new_j] - inner_prod) / dj
            ci_table[step, :] = ei
            d2 = d2 - ei.square()
            d2[selected] = -1.0

        diagnostics = {
            "distance_median": distance_median,
            "minimum_selected_residual": (
                min(selected_residuals) if selected_residuals else None
            ),
        }
        return torch.tensor(selected, dtype=torch.long, device=tokens_2d.device), diagnostics


def slice_expand_and_flatten(token_tensor, B, S):
    """
    Processes specialized tokens with shape (1, 2, X, C) for multi-frame processing:
    1) Uses the first position (index=0) for the first frame only
    2) Uses the second position (index=1) for all remaining frames (S-1 frames)
    3) Expands both to match batch size B
    4) Concatenates to form (B, S, X, C) where each sequence has 1 first-position token
       followed by (S-1) second-position tokens
    5) Flattens to (B*S, X, C) for processing

    Returns:
        torch.Tensor: Processed tokens with shape (B*S, X, C)
    """

    # Slice out the "query" tokens => shape (1, 1, ...)
    query = token_tensor[:, 0:1, ...].expand(B, 1, *token_tensor.shape[2:])
    # Slice out the "other" tokens => shape (1, S-1, ...)
    others = token_tensor[:, 1:, ...].expand(B, S - 1, *token_tensor.shape[2:])
    # Concatenate => shape (B, S, ...)
    combined = torch.cat([query, others], dim=1)

    # Finally flatten => shape (B*S, ...)
    combined = combined.view(B * S, *combined.shape[2:])
    return combined
