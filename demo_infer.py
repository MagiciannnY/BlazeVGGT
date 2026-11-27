"""Run BlazeVGGT on images and save camera and depth predictions."""

import argparse
from pathlib import Path

import torch

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+", help="RGB image paths in sequence order")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local VGGT .pt checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Output PyTorch .pt path")
    parser.add_argument("--device", default="cuda", help="PyTorch device, e.g. cuda:0 or cpu")
    parser.add_argument("--dpp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dpp-top-k", type=int, default=64)
    parser.add_argument("--dpp-diversity-threshold", type=float, default=0.20)
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    images = load_and_preprocess_images(args.images).to(device=device, dtype=dtype)
    model = VGGT(
        enable_point=False,
        enable_track=False,
        dpp_frame_pruning=args.dpp,
        dpp_top_k=args.dpp_top_k,
        dpp_diversity_threshold=args.dpp_diversity_threshold,
    )
    state = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    state = state.get("model", state.get("state_dict", state))
    missing, _ = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"Checkpoint is missing required weights: {', '.join(missing)}")
    del state
    model = model.to(device).eval()

    with torch.inference_mode(), torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
        predictions = model(images)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "extrinsic": extrinsic[0].to(device="cpu", dtype=torch.float32),
            "intrinsic": intrinsic[0].to(device="cpu", dtype=torch.float32),
            "depth": predictions["depth"][0].to(device="cpu", dtype=torch.float32),
            "depth_conf": predictions["depth_conf"][0].to(device="cpu", dtype=torch.float32),
        },
        args.output,
    )
    print(f"Saved predictions for {len(args.images)} frames to {args.output}")


if __name__ == "__main__":
    main()
