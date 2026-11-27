import argparse
import json
import os
import queue
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.multiprocessing as mp

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT_DIR / "checkpoints" / "vggt_tracker_fixed" / "model_tracker_fixed_e20.pt"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from vggt.models.vggt import VGGT
from vggt.utils.scannet_eval_utils import (
    build_frame_selection,
    evaluate_scene_and_save,
    get_sorted_image_paths,
    get_vgg_input_imgs,
    infer_vggt_and_reconstruct,
    load_images_rgb,
    load_poses,
    load_scene_list,
    save_average_metrics,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate original VGGT + optional DPP frame pruning on ScanNet-50")
    parser.add_argument("--data_dir", type=Path, required=True, help="ScanNet-50 images root, scene/color + scene/pose")
    parser.add_argument("--gt_ply_dir", type=Path, required=True, help="ScanNet scans root containing scene_vh_clean_2.ply")
    parser.add_argument("--output_path", type=Path, default=Path("./eval_results_dpp"))
    parser.add_argument(
        "--ckpt_path",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help=f"VGGT checkpoint (default: {DEFAULT_CHECKPOINT})",
    )
    parser.add_argument("--input_frame", type=int, default=1000, help="Maximum input frames per scene")
    parser.add_argument("--num_scenes", type=int, default=None, help="Number of scenes to evaluate")
    parser.add_argument(
        "--scannet_yaml",
        type=Path,
        default=ROOT_DIR / "eval" / "scannet_50.yaml",
        help="Scene list, one scene id per line. Defaults to eval/scannet_50.yaml.",
    )
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--depth_conf_thresh", type=float, default=1.0)
    parser.add_argument("--chamfer_max_dist", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=33)

    parser.add_argument(
        "--dpp_frame_pruning",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable centered-cosine DPP KV frame pruning",
    )
    parser.add_argument("--dpp_prune_blocks", type=str, default="0-23", help="Global block ids/ranges")
    parser.add_argument("--dpp_top_k", type=int, default=64, help="Hard upper bound on selected KV frames")
    parser.add_argument("--dpp_diversity_threshold", type=float, default=0.20, help="Greedy DPP stopping threshold")
    parser.add_argument("--dpp_debug", action="store_true", help="Save per-scene DPP frame selections")

    parser.add_argument("--gpus", type=str, default="all", help="'all', comma-separated ids like 0,1, or 'cpu'")
    parser.add_argument("--workers_per_gpu", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="Rerun scenes even if metrics.json exists")
    return parser.parse_args()


def parse_gpus(gpus: str) -> List[Optional[int]]:
    value = str(gpus).strip().lower()
    if value == "cpu":
        return [None]
    if value == "all":
        if torch.cuda.is_available():
            return list(range(torch.cuda.device_count()))
        return [None]
    parsed = [int(part.strip()) for part in value.split(",") if part.strip()]
    return parsed or [None]


def preferred_dtype(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    return torch.float16


def load_model(args, device: torch.device) -> VGGT:
    model = VGGT(
        enable_point=False,
        enable_track=False,
        dpp_frame_pruning=args.dpp_frame_pruning,
        dpp_prune_blocks=args.dpp_prune_blocks,
        dpp_top_k=args.dpp_top_k,
        dpp_diversity_threshold=args.dpp_diversity_threshold,
        dpp_debug=args.dpp_debug,
    )
    if not args.ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.ckpt_path}. "
            "Pass --ckpt_path if model_tracker_fixed_e20.pt is stored elsewhere."
        )
    try:
        ckpt = torch.load(args.ckpt_path, map_location="cpu", mmap=True)
    except TypeError:
        ckpt = torch.load(args.ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model" in ckpt:
        ckpt = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    incompat = model.load_state_dict(ckpt, strict=False)
    if getattr(incompat, "missing_keys", None) or getattr(incompat, "unexpected_keys", None):
        print(
            "[load_model] "
            f"missing={len(incompat.missing_keys)}, unexpected={len(incompat.unexpected_keys)}"
        )
    return model.to(device).eval()


def scene_output_dir(args, scene: str) -> Path:
    return args.output_path / f"input_frame_{args.input_frame}" / scene


def is_scene_done(args, scene: str) -> bool:
    metrics_path = scene_output_dir(args, scene) / "metrics.json"
    if not metrics_path.exists():
        return False
    try:
        json.loads(metrics_path.read_text())
        return True
    except Exception:
        return False


def prepare_scene_dir(args, scene: str) -> Path:
    output_scene_dir = scene_output_dir(args, scene)
    if args.force and output_scene_dir.exists():
        shutil.rmtree(output_scene_dir)
    if output_scene_dir.exists() and not is_scene_done(args, scene):
        shutil.rmtree(output_scene_dir)
    output_scene_dir.mkdir(parents=True, exist_ok=True)
    running_path = output_scene_dir / "RUNNING.json"
    running_path.write_text(
        json.dumps(
            {
                "scene": scene,
                "pid": os.getpid(),
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        )
    )
    return output_scene_dir


def process_scene(args, model, device: torch.device, dtype: torch.dtype, scene: str):
    if not args.force and is_scene_done(args, scene):
        return "skipped"

    output_scene_dir = prepare_scene_dir(args, scene)
    scene_dir = args.data_dir / scene
    images_dir = scene_dir / "color"
    pose_dir = scene_dir / "pose"

    image_paths = get_sorted_image_paths(images_dir)
    poses_gt, first_gt_pose, available_pose_frame_ids = load_poses(pose_dir)
    if poses_gt is None:
        raise RuntimeError(f"{scene}: missing valid poses")

    selected_frame_ids, selected_image_paths, selected_pose_indices = build_frame_selection(
        image_paths, available_pose_frame_ids, args.input_frame
    )
    if len(selected_image_paths) < 3:
        raise RuntimeError(f"{scene}: insufficient valid images after frame selection")

    c2ws = poses_gt[selected_pose_indices]
    images = load_images_rgb(selected_image_paths)
    if len(images) < 3:
        raise RuntimeError(f"{scene}: insufficient readable images")

    vgg_input, patch_width, patch_height = get_vgg_input_imgs(np.stack(images))
    if hasattr(model, "update_patch_dimensions"):
        model.update_patch_dimensions(patch_width, patch_height)
    if getattr(model.aggregator, "dpp_debug", False):
        model.aggregator.reset_dpp_debug_records()

    _, _, all_world_points, all_cam_to_world_mat, inference_time_ms = infer_vggt_and_reconstruct(
        model,
        vgg_input,
        device,
        dtype,
        args.depth_conf_thresh,
    )
    dpp_records = model.aggregator.get_dpp_debug_records() if args.dpp_debug else None

    metrics = evaluate_scene_and_save(
        scene=scene,
        c2ws=c2ws,
        first_gt_pose=first_gt_pose,
        frame_ids=selected_frame_ids,
        all_cam_to_world_mat=all_cam_to_world_mat,
        all_world_points=all_world_points,
        output_scene_dir=output_scene_dir,
        gt_ply_dir=args.gt_ply_dir,
        chamfer_max_dist=args.chamfer_max_dist,
        inference_time_ms=inference_time_ms,
        plot_flag=args.plot,
        dpp_records=dpp_records,
    )
    if metrics is None:
        raise RuntimeError(f"{scene}: no metrics produced")

    running_path = output_scene_dir / "RUNNING.json"
    if running_path.exists():
        running_path.unlink()
    return metrics


def worker_main(rank: int, gpu_id: Optional[int], args, task_queue, result_queue):
    try:
        if gpu_id is None:
            device = torch.device("cpu")
        else:
            torch.cuda.set_device(gpu_id)
            device = torch.device(f"cuda:{gpu_id}")
        torch.manual_seed(args.seed + rank)
        np.random.seed(args.seed + rank)
        dtype = preferred_dtype(device)
        print(f"[worker {rank}] start device={device}, dtype={dtype}")
        model = load_model(args, device)

        while True:
            try:
                scene = task_queue.get_nowait()
            except queue.Empty:
                break
            start = time.time()
            print(f"[worker {rank}][{device}] processing {scene}")
            try:
                metrics = process_scene(args, model, device, dtype, scene)
                elapsed = time.time() - start
                print(f"[worker {rank}][{device}] done {scene} in {elapsed:.1f}s")
                result_queue.put(("ok", scene, metrics))
            except Exception as exc:
                elapsed = time.time() - start
                print(f"[worker {rank}][{device}] failed {scene} after {elapsed:.1f}s: {exc}")
                result_queue.put(("error", scene, repr(exc)))
                try:
                    error_path = scene_output_dir(args, scene) / "error.json"
                    error_path.parent.mkdir(parents=True, exist_ok=True)
                    error_path.write_text(json.dumps({"scene": scene, "error": repr(exc)}, indent=2))
                except Exception:
                    pass
            finally:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    except Exception as exc:
        result_queue.put(("worker_error", str(rank), repr(exc)))


def main():
    args = parse_args()
    args.output_path.mkdir(parents=True, exist_ok=True)
    scenes = load_scene_list(args.data_dir, args.num_scenes, args.scannet_yaml)
    if not args.force:
        queued_scenes = [scene for scene in scenes if not is_scene_done(args, scene)]
    else:
        queued_scenes = scenes

    print(f"Scenes total={len(scenes)}, queued={len(queued_scenes)}, input_frame={args.input_frame}")
    print(
        "DPP "
        f"enabled={args.dpp_frame_pruning}, metric=centered_cosine, "
        f"threshold={args.dpp_diversity_threshold}, blocks={args.dpp_prune_blocks}, "
        f"top_k={args.dpp_top_k}, dtype=fp16"
    )
    if not queued_scenes:
        metrics = save_average_metrics(args.output_path, args.input_frame, scenes)
        print(json.dumps(metrics["average"], indent=2))
        return

    gpus = parse_gpus(args.gpus)
    worker_devices = []
    for gpu in gpus:
        for _ in range(max(1, args.workers_per_gpu)):
            worker_devices.append(gpu)

    ctx = mp.get_context("spawn")
    task_queue = ctx.Queue()
    result_queue = ctx.Queue()
    for scene in queued_scenes:
        task_queue.put(scene)

    procs = []
    for rank, gpu_id in enumerate(worker_devices):
        proc = ctx.Process(target=worker_main, args=(rank, gpu_id, args, task_queue, result_queue))
        proc.start()
        procs.append(proc)

    finished = 0
    failures = []
    while finished < len(queued_scenes):
        try:
            status, scene, payload = result_queue.get(timeout=5)
        except queue.Empty:
            if not any(proc.is_alive() for proc in procs):
                remaining = len(queued_scenes) - finished
                failures.append(("scheduler", f"all workers exited with {remaining} scenes unresolved"))
                break
            continue

        if status == "ok":
            finished += 1
        elif status == "error":
            finished += 1
            failures.append((scene, payload))
        elif status == "worker_error":
            failures.append((scene, payload))
            print(f"Worker {scene} failed before consuming all tasks: {payload}")

    for proc in procs:
        proc.join()

    metrics = save_average_metrics(args.output_path, args.input_frame, scenes)
    print("\nAverage metrics:")
    print(json.dumps(metrics["average"], indent=2))
    if failures:
        print(f"\nFailed scenes: {len(failures)}")
        for scene, err in failures:
            print(f"- {scene}: {err}")


if __name__ == "__main__":
    main()
