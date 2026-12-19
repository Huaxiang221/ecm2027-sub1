"""Extract a cross-scene 200-node baseline trajectory skeleton from LeRobot parquet files.

Reads all .parquet files under demo_preview/train_parquet/, resamples each episode
to 200 normalized progress nodes t in [0, 1], averages end-effector poses, gripper
commands, and converted base velocities across episodes, summarizes task phases,
and saves the result to examples/policy_docker/checkpoints/base_trajectory.npz.

Usage (from repository root):
    python scripts/extract_waypoints.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
NUM_NODES = 200


def convert_legacy_wheels_to_base_vel(wheels: np.ndarray) -> np.ndarray:
    """Convert 4-wheel legacy commands [w1, w2, w3, w4] to [vx, vy, wz]."""
    w1, w2, w3, w4 = wheels[:, 0], wheels[:, 1], wheels[:, 2], wheels[:, 3]
    vx = (w1 + w2 + w3 + w4) / 4.0
    vy = (-w1 + w2 + w3 - w4) / 4.0
    wz = (-w1 + w2 - w3 + w4) / 4.0
    return np.stack([vx, vy, wz], axis=1)


def _normalize_quats(quats: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(quats, axis=-1, keepdims=True)
    safe = np.where(norms < 1e-6, 1.0, norms)
    out = quats / safe
    bad = (norms[:, 0] < 1e-6) | (~np.all(np.isfinite(out), axis=-1))
    out[bad] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return out.astype(np.float32)


def _align_quat_sequence(quats: np.ndarray) -> np.ndarray:
    aligned = _normalize_quats(quats).copy()
    for i in range(1, len(aligned)):
        if float(np.dot(aligned[i], aligned[i - 1])) < 0.0:
            aligned[i] = -aligned[i]
    return aligned


def _resample_episode(actions: np.ndarray, num_nodes: int = NUM_NODES) -> dict[str, np.ndarray]:
    t_src = np.linspace(0.0, 1.0, len(actions), dtype=np.float64)
    t_dst = np.linspace(0.0, 1.0, num_nodes, dtype=np.float64)

    def interp_cols(arr: np.ndarray) -> np.ndarray:
        return np.stack([np.interp(t_dst, t_src, arr[:, c]) for c in range(arr.shape[1])], axis=1)

    left_pos = interp_cols(actions[:, 0:3]).astype(np.float32)
    left_quat = _normalize_quats(interp_cols(_align_quat_sequence(actions[:, 3:7])))
    right_pos = interp_cols(actions[:, 7:10]).astype(np.float32)
    right_quat = _normalize_quats(interp_cols(_align_quat_sequence(actions[:, 10:14])))
    left_grip = np.interp(t_dst, t_src, actions[:, 14]).astype(np.float32)
    right_grip = np.interp(t_dst, t_src, actions[:, 15]).astype(np.float32)
    base_vel = interp_cols(convert_legacy_wheels_to_base_vel(actions[:, 16:20])).astype(np.float32)

    return {
        "left_pos": left_pos,
        "left_quat": left_quat,
        "right_pos": right_pos,
        "right_quat": right_quat,
        "left_grip": left_grip,
        "right_grip": right_grip,
        "base_vel": base_vel,
    }


def _average_quats_across_episodes(quat_stack: np.ndarray) -> np.ndarray:
    """Average (E, N, 4) quaternions with hemisphere alignment to episode 0."""
    ref = quat_stack[0:1]
    dots = np.sum(quat_stack * ref, axis=-1, keepdims=True)
    aligned = np.where(dots < 0.0, -quat_stack, quat_stack)
    return _normalize_quats(np.mean(aligned, axis=0))


def _contiguous_intervals(mask: np.ndarray, min_len: int = 3) -> list[tuple[float, float]]:
    intervals = []
    start = None
    n = len(mask)
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= min_len:
                intervals.append((round(start / (n - 1), 2), round((i - 1) / (n - 1), 2)))
            start = None
    if start is not None and n - start >= min_len:
        intervals.append((round(start / (n - 1), 2), 1.0))
    return intervals


def main():
    train_dir = REPO_ROOT / "demo_preview" / "train_parquet"
    out_path = REPO_ROOT / "examples" / "policy_docker" / "checkpoints" / "base_trajectory.npz"

    parquet_files = sorted(train_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {train_dir}")

    resampled_eps = []
    ep_lengths = []
    for pfile in parquet_files:
        df = pd.read_parquet(pfile)
        ep_ids = df["episode_index"].unique() if "episode_index" in df.columns else [0]
        for ep_id in ep_ids:
            sub = df[df["episode_index"] == ep_id] if "episode_index" in df.columns else df
            actions = np.vstack(sub["action"].to_numpy()).astype(np.float32)
            ep_lengths.append(len(actions))
            resampled_eps.append(_resample_episode(actions, NUM_NODES))
            print(f"Loaded {pfile.name} (ep={ep_id}): {len(actions)} frames")

    avg_left_pos = np.mean([e["left_pos"] for e in resampled_eps], axis=0).astype(np.float32)
    avg_left_quat = _average_quats_across_episodes(np.stack([e["left_quat"] for e in resampled_eps], axis=0))
    avg_right_pos = np.mean([e["right_pos"] for e in resampled_eps], axis=0).astype(np.float32)
    avg_right_quat = _average_quats_across_episodes(np.stack([e["right_quat"] for e in resampled_eps], axis=0))
    avg_left_grip = np.mean([e["left_grip"] for e in resampled_eps], axis=0).astype(np.float32)
    avg_right_grip = np.mean([e["right_grip"] for e in resampled_eps], axis=0).astype(np.float32)
    avg_base_vel = np.mean([e["base_vel"] for e in resampled_eps], axis=0).astype(np.float32)
    avg_steps = np.float32(np.mean(ep_lengths))
    progress = np.linspace(0.0, 1.0, NUM_NODES, dtype=np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        progress=progress,
        left_pos=avg_left_pos,
        left_quat=avg_left_quat,
        right_pos=avg_right_pos,
        right_quat=avg_right_quat,
        left_grip=avg_left_grip,
        right_grip=avg_right_grip,
        base_vel=avg_base_vel,
        avg_steps=avg_steps,
    )

    print(f"\nSaved cross-scene skeleton ({len(resampled_eps)} episodes, {NUM_NODES} nodes) -> {out_path}")
    print(f"Average episode length: {float(avg_steps):.1f} frames ({float(avg_steps) / 30.0:.1f}s @ 30Hz)")
    print(f"Left Arm XYZ range : min={np.round(avg_left_pos.min(axis=0), 3)}, max={np.round(avg_left_pos.max(axis=0), 3)}")
    print(f"Right Arm XYZ range: min={np.round(avg_right_pos.min(axis=0), 3)}, max={np.round(avg_right_pos.max(axis=0), 3)}")
    print(f"Base motion phases (|vel|>0.08, t in [0,1]): {_contiguous_intervals(np.linalg.norm(avg_base_vel, axis=1) > 0.08)}")
    print(f"Left arm lifted phases (Z>1.15, t in [0,1]):   {_contiguous_intervals(avg_left_pos[:, 2] > 1.15)}")
    print(f"Right gripper closed phases (<0, t in [0,1]): {_contiguous_intervals(avg_right_grip < 0.0)}")


if __name__ == "__main__":
    main()
