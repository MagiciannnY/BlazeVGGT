import io
import json
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
from PIL import Image
from evo.core.metrics import PoseRelation, Unit
from evo.core.trajectory import PoseTrajectory3D
import evo.main_ape as main_ape
import evo.main_rpe as main_rpe
import evo.tools.plot as plot
from scipy.linalg import svd
from scipy.spatial.transform import Rotation

from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


METRIC_KEYS = [
    "ate",
    "are",
    "rpe_translation",
    "rpe_rotation",
    "chamfer_distance",
    "inference_time_ms",
]


def load_poses(path: Path):
    pose_files = sorted(path.glob("*.txt"), key=lambda x: int(x.stem))
    if not pose_files:
        print(f"Warning: no pose files found in {path}")
        return None, None, None

    c2ws = []
    available_frame_ids = []
    for pose_file in pose_files:
        try:
            nums = [float(x) for x in pose_file.read_text().strip().split()]
            pose = np.array(nums, dtype=np.float64).reshape(4, 4)
            if not (np.isinf(pose).any() or np.isnan(pose).any()):
                c2ws.append(pose)
                available_frame_ids.append(int(pose_file.stem))
        except Exception as exc:
            print(f"Error reading pose file {pose_file}: {exc}")

    if not c2ws:
        print(f"Warning: no valid pose files found in {path}")
        return None, None, None

    c2ws = np.stack(c2ws)
    available_frame_ids = np.array(available_frame_ids)
    first_gt_pose = c2ws[0].copy()
    c2ws = np.linalg.inv(c2ws[0]) @ c2ws
    return c2ws, first_gt_pose, available_frame_ids


def get_sorted_image_paths(images_dir: Path) -> List[Path]:
    image_paths = []
    for ext in ("*.jpg", "*.png", "*.jpeg"):
        image_paths.extend(images_dir.glob(ext))
    return sorted(image_paths, key=lambda x: int(x.stem))


def get_all_scenes(data_dir: Path, num_scenes: Optional[int] = None) -> List[str]:
    scenes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    if num_scenes is None or num_scenes >= len(scenes):
        return scenes
    sample_interval = max(1, len(scenes) // num_scenes)
    return scenes[::sample_interval][:num_scenes]


def load_scene_list(data_dir: Path, num_scenes: Optional[int], scannet_yaml: Optional[Path]) -> List[str]:
    if scannet_yaml is not None:
        scenes = [line.strip() for line in scannet_yaml.read_text().splitlines() if line.strip()]
        return scenes[:num_scenes] if num_scenes is not None else scenes
    return get_all_scenes(data_dir, num_scenes)


def build_frame_selection(
    image_paths: List[Path],
    available_pose_frame_ids: np.ndarray,
    input_frame: int,
) -> Tuple[List[int], List[Path], List[int]]:
    all_image_frame_ids = [int(path.stem) for path in image_paths]
    valid_frame_ids = sorted(list(set(all_image_frame_ids) & set(available_pose_frame_ids)))
    if input_frame is not None and len(valid_frame_ids) > input_frame:
        first_frame = valid_frame_ids[0]
        remaining_frames = valid_frame_ids[1:]
        step = max(1, len(remaining_frames) // max(input_frame - 1, 1))
        selected_frame_ids = [first_frame] + remaining_frames[::step][: input_frame - 1]
    else:
        selected_frame_ids = valid_frame_ids

    frame_id_to_path = {int(path.stem): path for path in image_paths}
    selected_image_paths = [frame_id_to_path[fid] for fid in selected_frame_ids if fid in frame_id_to_path]
    pose_frame_to_idx = {fid: idx for idx, fid in enumerate(available_pose_frame_ids)}
    selected_pose_indices = [pose_frame_to_idx[fid] for fid in selected_frame_ids if fid in pose_frame_to_idx]
    return selected_frame_ids, selected_image_paths, selected_pose_indices


def load_images_rgb(image_paths: List[Path]) -> List[np.ndarray]:
    images = []
    for image_path in image_paths:
        try:
            img = Image.open(image_path).convert("RGB")
            images.append(np.asarray(img))
        except Exception as exc:
            print(f"Warning: failed to load image {image_path}: {exc}")
    return images


def get_vgg_input_imgs(images: np.ndarray):
    vgg_input_images = []
    final_width = None
    final_height = None

    for image in images:
        img = Image.fromarray(image, mode="RGB")
        width, height = img.size
        new_width = 518
        new_height = round(height * (new_width / width) / 14) * 14
        img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)

        arr = np.asarray(img, dtype=np.float32) / 255.0
        chw = torch.from_numpy(arr).permute(2, 0, 1)
        if new_height > 518:
            start_y = (new_height - 518) // 2
            chw = chw[:, start_y : start_y + 518, :]
            final_height = 518
        else:
            final_height = new_height
        final_width = new_width
        vgg_input_images.append(chw)

    vgg_input_images = torch.stack(vgg_input_images)
    patch_width = final_width // 14
    patch_height = final_height // 14
    return vgg_input_images, patch_width, patch_height


def to_homogeneous(extrinsics):
    n = extrinsics.shape[0]
    homogeneous = np.eye(4, dtype=extrinsics.dtype)[None].repeat(n, axis=0)
    homogeneous[:, :3, :4] = extrinsics
    return homogeneous


def umeyama_alignment(src, dst, estimate_scale=True):
    assert src.shape == dst.shape
    src_mean = src.mean(axis=1, keepdims=True)
    dst_mean = dst.mean(axis=1, keepdims=True)
    src_centered = src - src_mean
    dst_centered = dst - dst_mean
    cov = dst_centered @ src_centered.T

    try:
        U, D, Vt = svd(cov)
        V = Vt.T
        S = np.eye(3)
        if np.linalg.det(U @ V.T) < 0:
            S[2, 2] = -1
        R = U @ S @ V.T
        if estimate_scale:
            src_var = np.sum(src_centered * src_centered)
            scale = 1.0 if src_var < 1e-10 else np.sum(D * np.diag(S)) / src_var
        else:
            scale = 1.0
        t = dst_mean.ravel() - scale * (R @ src_mean).ravel()
        return scale, R, t
    except Exception:
        return 1.0, np.eye(3), (dst_mean - src_mean).ravel()


def eval_trajectory(poses_est, poses_gt, frame_ids, align=False):
    traj_ref = PoseTrajectory3D(
        positions_xyz=poses_gt[:, :3, 3],
        orientations_quat_wxyz=Rotation.from_matrix(poses_gt[:, :3, :3]).as_quat(scalar_first=True),
        timestamps=frame_ids,
    )
    traj_est = PoseTrajectory3D(
        positions_xyz=poses_est[:, :3, 3],
        orientations_quat_wxyz=Rotation.from_matrix(poses_est[:, :3, :3]).as_quat(scalar_first=True),
        timestamps=frame_ids,
    )

    ate_result = main_ape.ape(
        deepcopy(traj_ref),
        deepcopy(traj_est),
        est_name="traj",
        pose_relation=PoseRelation.translation_part,
        align=align,
        correct_scale=align,
        align_origin=not align,
    )
    are_result = main_ape.ape(
        deepcopy(traj_ref),
        deepcopy(traj_est),
        est_name="traj",
        pose_relation=PoseRelation.rotation_angle_deg,
        align=align,
        correct_scale=align,
        align_origin=not align,
    )
    rpe_rot_result = main_rpe.rpe(
        deepcopy(traj_ref),
        deepcopy(traj_est),
        est_name="traj",
        pose_relation=PoseRelation.rotation_angle_deg,
        align=align,
        correct_scale=align,
        delta=1,
        delta_unit=Unit.frames,
        rel_delta_tol=0.01,
        all_pairs=True,
        align_origin=not align,
    )
    rpe_trans_result = main_rpe.rpe(
        deepcopy(traj_ref),
        deepcopy(traj_est),
        est_name="traj",
        pose_relation=PoseRelation.translation_part,
        align=align,
        correct_scale=align,
        delta=1,
        delta_unit=Unit.frames,
        rel_delta_tol=0.01,
        all_pairs=True,
        align_origin=not align,
    )

    plot_mode = plot.PlotMode.xz
    fig = plt.figure()
    ax = plot.prepare_axis(fig, plot_mode)
    ax.set_title(f"ATE: {ate_result.stats['rmse']:.3f}, ARE: {are_result.stats['rmse']:.3f}")
    plot.traj(ax, plot_mode, traj_ref, "--", "gray", "gt")
    if align:
        plot.traj_colormap(
            ax,
            ate_result.trajectories["traj"],
            ate_result.np_arrays["error_array"],
            plot_mode,
            min_map=ate_result.stats["min"],
            max_map=ate_result.stats["max"],
        )
    else:
        plot.traj_colormap(
            ax,
            traj_est,
            ate_result.np_arrays["error_array"],
            plot_mode,
            min_map=ate_result.stats["min"],
            max_map=ate_result.stats["max"],
        )
    ax.legend()
    buffer = io.BytesIO()
    plt.savefig(buffer, format="png", dpi=90)
    buffer.seek(0)
    pillow_image = Image.open(buffer)
    pillow_image.load()
    buffer.close()
    plt.close(fig)

    return {
        "ate": float(ate_result.stats["rmse"]),
        "are": float(are_result.stats["rmse"]),
        "rpe_rotation": float(rpe_rot_result.stats["rmse"]),
        "rpe_translation": float(rpe_trans_result.stats["rmse"]),
    }, pillow_image


def compute_chamfer_distance(points_pred, points_gt, max_dist=1.0):
    max_points = 100000
    if points_pred.shape[0] > max_points:
        rng = np.random.default_rng(33)
        points_pred = points_pred[rng.choice(points_pred.shape[0], max_points, replace=False)]
    if points_gt.shape[0] > max_points:
        rng = np.random.default_rng(33)
        points_gt = points_gt[rng.choice(points_gt.shape[0], max_points, replace=False)]

    pcd_pred = o3d.geometry.PointCloud()
    pcd_gt = o3d.geometry.PointCloud()
    pcd_pred.points = o3d.utility.Vector3dVector(points_pred)
    pcd_gt.points = o3d.utility.Vector3dVector(points_gt)
    pcd_pred = pcd_pred.voxel_down_sample(0.05)
    pcd_gt = pcd_gt.voxel_down_sample(0.05)

    distances1 = np.clip(np.asarray(pcd_pred.compute_point_cloud_distance(pcd_gt)), 0, max_dist)
    distances2 = np.clip(np.asarray(pcd_gt.compute_point_cloud_distance(pcd_pred)), 0, max_dist)
    return float(np.mean(distances1) + np.mean(distances2))


def load_gt_pointcloud(scene_id, gt_ply_dir):
    ply_path = gt_ply_dir / scene_id / f"{scene_id}_vh_clean_2.ply"
    pcd = o3d.io.read_point_cloud(str(ply_path))
    return np.asarray(pcd.points), np.asarray(pcd.colors) if pcd.has_colors() else None


def align_point_clouds_scale(source_pc, target_pc):
    source_min = np.min(source_pc, axis=0)
    source_max = np.max(source_pc, axis=0)
    target_min = np.min(target_pc, axis=0)
    target_max = np.max(target_pc, axis=0)
    source_center = (source_max + source_min) / 2
    target_center = (target_max + target_min) / 2
    source_diag = np.linalg.norm(source_max - source_min)
    target_diag = np.linalg.norm(target_max - target_min)
    scale_factor = 1.0 if source_diag < 1e-8 else target_diag / source_diag
    return (source_pc - source_center) * scale_factor + target_center, float(scale_factor)


@torch.no_grad()
def infer_vggt_and_reconstruct(
    model: torch.nn.Module,
    vgg_input: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    depth_conf_thresh: float,
):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.time()
    with torch.cuda.amp.autocast(enabled=device.type == "cuda", dtype=dtype):
        predictions = model(vgg_input.to(device=device, dtype=dtype))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_time_ms = (time.time() - start) * 1000.0

    extrinsic, intrinsic = pose_encoding_to_extri_intri(
        predictions["pose_enc"], (vgg_input.shape[2], vgg_input.shape[3])
    )
    depth_tensor = predictions["depth"]
    depth_conf = predictions["depth_conf"]
    depth_conf_np = depth_conf[0].detach().float().cpu().numpy()
    depth_np = depth_tensor[0].detach().float().cpu().numpy()
    depth_np[depth_conf_np < depth_conf_thresh] = np.nan

    extrinsic_np = extrinsic[0].detach().float().cpu().numpy()
    intrinsic_np = intrinsic[0].detach().float().cpu().numpy()
    world_points = unproject_depth_map_to_point_map(depth_np, extrinsic_np, intrinsic_np)

    all_points = []
    for frame_idx in range(world_points.shape[0]):
        points = world_points[frame_idx].reshape(-1, 3)
        valid_mask = ~np.isnan(points).any(axis=1) & ~np.isinf(points).any(axis=1)
        valid_points = points[valid_mask]
        if len(valid_points) > 0:
            all_points.append(valid_points)

    return extrinsic_np, intrinsic_np, all_points, list(to_homogeneous(extrinsic_np)), inference_time_ms


def evaluate_scene_and_save(
    scene: str,
    c2ws: np.ndarray,
    first_gt_pose: np.ndarray,
    frame_ids: List[int],
    all_cam_to_world_mat: List[np.ndarray],
    all_world_points: List[np.ndarray],
    output_scene_dir: Path,
    gt_ply_dir: Path,
    chamfer_max_dist: float,
    inference_time_ms: float,
    plot_flag: bool,
    dpp_records: Optional[Dict] = None,
) -> Optional[Dict[str, float]]:
    if not all_cam_to_world_mat or not all_world_points:
        return None

    output_scene_dir.mkdir(parents=True, exist_ok=True)
    w2cs = np.linalg.inv(c2ws)
    traj_est_poses = np.array(all_cam_to_world_mat)
    n = min(len(traj_est_poses), len(w2cs), len(frame_ids))
    stats, traj_plot = eval_trajectory(traj_est_poses[:n], w2cs[:n], frame_ids[:n], align=True)

    try:
        merged_point_cloud = np.vstack(all_world_points)
        gt_point_cloud, _ = load_gt_pointcloud(scene, gt_ply_dir)
        homogeneous_points = np.hstack([merged_point_cloud, np.ones((merged_point_cloud.shape[0], 1))])
        world_points_raw = np.dot(homogeneous_points, first_gt_pose.T)[:, :3]
        world_points_scaled, scale_factor = align_point_clouds_scale(world_points_raw, gt_point_cloud)
        stats["chamfer_distance"] = compute_chamfer_distance(
            world_points_scaled, gt_point_cloud, max_dist=chamfer_max_dist
        )
        stats["scale_factor"] = scale_factor
    except Exception as exc:
        print(f"Error computing Chamfer Distance for {scene}: {exc}")
        stats["chamfer_distance"] = float("nan")

    stats["inference_time_ms"] = float(inference_time_ms)
    stats["num_frames"] = int(n)
    stats["scene"] = scene

    tmp_path = output_scene_dir / "metrics.json.tmp"
    final_path = output_scene_dir / "metrics.json"
    tmp_path.write_text(json.dumps(stats, indent=4))
    tmp_path.replace(final_path)

    if dpp_records is not None:
        serializable = {
            str(k): [
                {
                    kk: (vv.tolist() if hasattr(vv, "tolist") else vv)
                    for kk, vv in record.items()
                }
                for record in records
            ]
            for k, records in dpp_records.items()
        }
        (output_scene_dir / "dpp_records.json").write_text(json.dumps(serializable, indent=4))

    if plot_flag:
        try:
            traj_plot.save(output_scene_dir / "plot.png")
        except Exception:
            pass
    return stats


def collect_scene_metrics(output_path: Path, input_frame: int, scenes: List[str]) -> Dict:
    result = {"scenes": {}, "average": {}}
    base = output_path / f"input_frame_{input_frame}"
    for scene in scenes:
        metrics_path = base / scene / "metrics.json"
        if not metrics_path.exists():
            continue
        try:
            metrics = json.loads(metrics_path.read_text())
        except Exception:
            continue
        result["scenes"][scene] = {
            key: float(metrics[key])
            for key in METRIC_KEYS
            if key in metrics and np.isfinite(float(metrics[key]))
        }

    for key in METRIC_KEYS:
        values = [metrics[key] for metrics in result["scenes"].values() if key in metrics]
        result["average"][key] = float(np.mean(values)) if values else float("nan")
    return result


def save_average_metrics(output_path: Path, input_frame: int, scenes: List[str]) -> Dict:
    base = output_path / f"input_frame_{input_frame}"
    base.mkdir(parents=True, exist_ok=True)
    metrics = collect_scene_metrics(output_path, input_frame, scenes)
    (base / "all_scenes_metrics.json").write_text(json.dumps(metrics, indent=4))
    (base / "average_metrics.json").write_text(json.dumps(metrics["average"], indent=4))
    return metrics
