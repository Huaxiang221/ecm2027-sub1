"""Offline frame-by-frame replay evaluation for Chamber Service policies (no 3D engine).

Decodes local LeRobot v3.0 episodes (.parquet + 3-view .mp4 videos), reconstructs
the gRPC-equivalent observation dictionary frame by frame, runs BaselineRulePolicy
(or any compatible policy), and reports accuracy and CPU inference latency.

Usage (from repository root):
    python scripts/offline_eval.py
    python scripts/offline_eval.py --num-episodes 3
"""

import argparse
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.policy_docker.example_policy import BaselineRulePolicy

HF_DATASET_REPO = "rocochallenge2025/ecm2027_sim_data"
HF_BATCH_PREFIX = "Roco_ChamberTask_LeRobot_v30/batch4/"
DEFAULT_LOCAL_EPISODE_ID = "ChamberServiceTask_1794202285464309"

VIDEO_KEYS = (
    ("first_person_camera_rgb", "observation.images.first_person_camera_rgb", (480, 640, 3)),
    ("left_hand_camera_rgb", "observation.images.left_hand_camera_rgb", (224, 224, 3)),
    ("right_hand_camera_rgb", "observation.images.right_hand_camera_rgb", (224, 224, 3)),
)


def _episode_files_exist(ep_dir: Path) -> bool:
    parquet_ok = (ep_dir / "data" / "chunk-000" / "file-000.parquet").is_file()
    videos_ok = all(
        (ep_dir / "videos" / hf_key / "chunk-000" / "file-000.mp4").is_file()
        for _, hf_key, _ in VIDEO_KEYS
    )
    return parquet_ok and videos_ok


def ensure_episodes(demo_dir: Path, num_episodes: int) -> list[tuple[str, Path]]:
    """Return list of (episode_name, episode_dir), downloading extra episodes if needed."""
    episodes: list[tuple[str, Path]] = []
    if _episode_files_exist(demo_dir):
        episodes.append((DEFAULT_LOCAL_EPISODE_ID, demo_dir))
    if len(episodes) >= num_episodes:
        return episodes[:num_episodes]

    eval_set_dir = demo_dir / "eval_set"
    eval_set_dir.mkdir(parents=True, exist_ok=True)

    # First reuse any already-cached episodes in demo_preview/eval_set/
    for sub in sorted(eval_set_dir.iterdir()):
        if sub.is_dir() and sub.name != DEFAULT_LOCAL_EPISODE_ID and _episode_files_exist(sub):
            episodes.append((sub.name, sub))
            if len(episodes) >= num_episodes:
                return episodes[:num_episodes]

    # Download remaining episodes from Hugging Face
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    all_files = [
        f for f in api.list_repo_files(HF_DATASET_REPO, repo_type="dataset")
        if f.startswith(HF_BATCH_PREFIX)
    ]
    ep_prefixes = sorted({"/".join(f.split("/")[:3]) for f in all_files})

    existing_names = {name for name, _ in episodes}
    for ep_prefix in ep_prefixes:
        ep_name = ep_prefix.split("/")[-1]
        if ep_name in existing_names:
            continue
        target_dir = eval_set_dir / ep_name
        if not _episode_files_exist(target_dir):
            print(f"[offline_eval] Downloading episode {ep_name} from Hugging Face...", flush=True)
            rel_targets = ["data/chunk-000/file-000.parquet"] + [
                f"videos/{hf_key}/chunk-000/file-000.mp4" for _, hf_key, _ in VIDEO_KEYS
            ]
            for rel in rel_targets:
                cached = hf_hub_download(
                    repo_id=HF_DATASET_REPO,
                    repo_type="dataset",
                    filename=f"{ep_prefix}/{rel}",
                )
                dst = target_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cached, dst)
        episodes.append((ep_name, target_dir))
        existing_names.add(ep_name)
        if len(episodes) >= num_episodes:
            break

    return episodes[:num_episodes]


def _read_next_rgb(cap: cv2.VideoCapture, expected_shape: tuple[int, int, int]) -> np.ndarray:
    ok, frame_bgr = cap.read()
    if not ok or frame_bgr is None:
        return np.zeros(expected_shape, dtype=np.uint8)
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if frame_rgb.shape != expected_shape:
        frame_rgb = cv2.resize(frame_rgb, (expected_shape[1], expected_shape[0]))
    return np.ascontiguousarray(frame_rgb, dtype=np.uint8)


def evaluate_episode(policy, ep_name: str, ep_dir: Path) -> dict:
    """Replay one episode frame by frame and return accuracy & latency metrics."""
    parquet_path = ep_dir / "data" / "chunk-000" / "file-000.parquet"
    df = pd.read_parquet(parquet_path)
    if "episode_index" in df.columns:
        df = df[df["episode_index"] == df["episode_index"].iloc[0]].reset_index(drop=True)

    num_steps = len(df)
    gt_actions = np.vstack(df["action"].to_numpy()).astype(np.float32)
    joint_pos_seq = np.vstack(df["observation.state"].to_numpy()).astype(np.float32)

    caps = {
        obs_key: cv2.VideoCapture(str(ep_dir / "videos" / hf_key / "chunk-000" / "file-000.mp4"))
        for obs_key, hf_key, _ in VIDEO_KEYS
    }

    policy.reset(0)
    prev_pred = np.zeros(19, dtype=np.float32)
    pred_actions = np.zeros((num_steps, 19), dtype=np.float32)
    latencies_ms = np.zeros(num_steps, dtype=np.float64)

    try:
        for t in range(num_steps):
            state_idx = max(0, t - 1)
            obs = {
                obs_key: _read_next_rgb(caps[obs_key], shape)
                for obs_key, _, shape in VIDEO_KEYS
            }
            obs["actions"] = prev_pred
            obs["joint_pos"] = joint_pos_seq[t]
            obs["joint_vel"] = np.zeros(77, dtype=np.float32)
            obs["eef_pos"] = np.stack(
                [gt_actions[state_idx, 0:3], gt_actions[state_idx, 7:10]], axis=0
            ).astype(np.float32)
            obs["eef_quat"] = np.stack(
                [gt_actions[state_idx, 3:7], gt_actions[state_idx, 10:14]], axis=0
            ).astype(np.float32)
            obs["gripper_pos"] = np.zeros(2, dtype=np.float32)

            t0 = time.perf_counter()
            pred = policy.act([obs])[0]
            latencies_ms[t] = (time.perf_counter() - t0) * 1000.0

            pred_actions[t] = pred
            prev_pred = pred
    finally:
        for cap in caps.values():
            cap.release()

    left_mae_cm = float(np.mean(np.abs(pred_actions[:, 0:3] - gt_actions[:, 0:3])) * 100.0)
    right_mae_cm = float(np.mean(np.abs(pred_actions[:, 7:10] - gt_actions[:, 7:10])) * 100.0)
    left_l2_cm = float(
        np.mean(np.linalg.norm(pred_actions[:, 0:3] - gt_actions[:, 0:3], axis=1)) * 100.0
    )
    right_l2_cm = float(
        np.mean(np.linalg.norm(pred_actions[:, 7:10] - gt_actions[:, 7:10], axis=1)) * 100.0
    )

    left_grip_acc = float(
        np.mean((pred_actions[:, 14] >= 0.0) == (gt_actions[:, 14] >= 0.0)) * 100.0
    )
    right_grip_acc = float(
        np.mean((pred_actions[:, 15] >= 0.0) == (gt_actions[:, 15] >= 0.0)) * 100.0
    )
    avg_latency_ms = float(np.mean(latencies_ms))

    return {
        "episode": ep_name,
        "steps": num_steps,
        "left_mae_cm": left_mae_cm,
        "right_mae_cm": right_mae_cm,
        "left_l2_cm": left_l2_cm,
        "right_l2_cm": right_l2_cm,
        "left_grip_acc": left_grip_acc,
        "right_grip_acc": right_grip_acc,
        "avg_latency_ms": avg_latency_ms,
    }


def print_scorecard(results: list[dict], policy_name: str) -> None:
    """Print a formatted evaluation scorecard."""
    print("\n" + "=" * 72)
    print(f"Offline Replay Evaluation Scorecard | Policy: {policy_name}")
    print("=" * 72)
    for r in results:
        print(
            f"Episode: {r['episode']} ({r['steps']} frames)\n"
            f"  Left Arm Pos MAE     : {r['left_mae_cm']:7.2f} cm  (L2: {r['left_l2_cm']:.2f} cm)\n"
            f"  Right Arm Pos MAE    : {r['right_mae_cm']:7.2f} cm  (L2: {r['right_l2_cm']:.2f} cm)\n"
            f"  Left Gripper Acc     : {r['left_grip_acc']:7.2f} %\n"
            f"  Right Gripper Acc    : {r['right_grip_acc']:7.2f} %\n"
            f"  Avg Inference Latency: {r['avg_latency_ms']:7.3f} ms/step  (30Hz budget: 33.3 ms)"
        )
        print("-" * 72)

    if len(results) > 1:
        total_steps = sum(r["steps"] for r in results)
        w = lambda k: sum(r[k] * r["steps"] for r in results) / total_steps
        print(
            f"Overall ({len(results)} episodes, {total_steps} frames):\n"
            f"  Left Arm Pos MAE     : {w('left_mae_cm'):7.2f} cm  (L2: {w('left_l2_cm'):.2f} cm)\n"
            f"  Right Arm Pos MAE    : {w('right_mae_cm'):7.2f} cm  (L2: {w('right_l2_cm'):.2f} cm)\n"
            f"  Left Gripper Acc     : {w('left_grip_acc'):7.2f} %\n"
            f"  Right Gripper Acc    : {w('right_grip_acc'):7.2f} %\n"
            f"  Avg Inference Latency: {w('avg_latency_ms'):7.3f} ms/step"
        )
        print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="Offline ground-truth replay evaluator.")
    parser.add_argument(
        "--demo-dir",
        type=Path,
        default=REPO_ROOT / "demo_preview",
        help="Local demo_preview directory (default: ./demo_preview)",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=1,
        help="Total episodes to evaluate; downloads extras to demo_preview/eval_set/ if > 1",
    )
    args = parser.parse_args()

    episodes = ensure_episodes(args.demo_dir, args.num_episodes)
    if not episodes:
        raise RuntimeError(f"No episodes found in {args.demo_dir}")

    policy = BaselineRulePolicy()
    results = [evaluate_episode(policy, name, path) for name, path in episodes]
    print_scorecard(results, type(policy).__name__)


if __name__ == "__main__":
    main()
