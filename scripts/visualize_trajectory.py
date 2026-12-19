"""Visualize and compare an official LeRobot demo trajectory against BaselineRulePolicy.

Reads demo_preview/data/chunk-000/file-000.parquet, extracts the first episode's
left/right arm target trajectories, gripper commands, and converted base velocities,
runs BaselineRulePolicy for the same number of steps, and saves a comparison figure
to demo_preview/trajectory_comparison.png.

Usage (from repository root):
    python scripts/visualize_trajectory.py
"""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.policy_docker.example_policy import BaselineRulePolicy


def convert_legacy_wheels_to_base_vel(wheels: np.ndarray) -> np.ndarray:
    """Convert 4-wheel legacy commands [w1, w2, w3, w4] to [vx, vy, wz]."""
    w1, w2, w3, w4 = wheels[:, 0], wheels[:, 1], wheels[:, 2], wheels[:, 3]
    vx = (w1 + w2 + w3 + w4) / 4.0
    vy = (-w1 + w2 + w3 - w4) / 4.0
    wz = (-w1 + w2 - w3 + w4) / 4.0
    return np.stack([vx, vy, wz], axis=1)


def summarize_active_segments(mask: np.ndarray, min_len: int = 15) -> list[tuple[int, int]]:
    """Return contiguous (start, end) step intervals where mask is True."""
    segments = []
    start = None
    for idx, flag in enumerate(mask):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            if idx - start >= min_len:
                segments.append((start, idx - 1))
            start = None
    if start is not None and len(mask) - start >= min_len:
        segments.append((start, len(mask) - 1))
    return segments


def rollout_baseline(
    num_steps: int,
    joint_pos_seq: np.ndarray,
    init_eef_pos: np.ndarray,
    init_eef_quat: np.ndarray,
) -> np.ndarray:
    """Roll out BaselineRulePolicy for num_steps using initial pose and joint states."""
    policy = BaselineRulePolicy()
    head_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    left_rgb = np.zeros((224, 224, 3), dtype=np.uint8)
    right_rgb = np.zeros((224, 224, 3), dtype=np.uint8)
    prev_action = np.zeros(19, dtype=np.float32)

    out_actions = np.zeros((num_steps, 19), dtype=np.float32)
    cur_eef_pos = init_eef_pos.astype(np.float32).copy()
    cur_eef_quat = init_eef_quat.astype(np.float32).copy()

    for t in range(num_steps):
        obs = {
            "first_person_camera_rgb": head_rgb,
            "left_hand_camera_rgb": left_rgb,
            "right_hand_camera_rgb": right_rgb,
            "actions": prev_action,
            "joint_pos": joint_pos_seq[t].astype(np.float32),
            "joint_vel": np.zeros(77, dtype=np.float32),
            "eef_pos": cur_eef_pos,
            "eef_quat": cur_eef_quat,
            "gripper_pos": np.zeros(2, dtype=np.float32),
        }
        act = policy.act([obs])[0]
        out_actions[t] = act
        prev_action = act
        cur_eef_pos = np.stack([act[0:3], act[7:10]], axis=0)
        cur_eef_quat = np.stack([act[3:7], act[10:14]], axis=0)
    return out_actions


def plot_comparison(
    steps: np.ndarray,
    demo_left: np.ndarray,
    demo_right: np.ndarray,
    demo_grip: np.ndarray,
    demo_base_vel: np.ndarray,
    base_left: np.ndarray,
    base_right: np.ndarray,
    out_path: Path,
) -> None:
    """Save 3x2 trajectory and time-series comparison figure."""
    fig = plt.figure(figsize=(15, 13))

    # Row 1: 3D trajectories
    for col, (title, d_xyz, b_xyz) in enumerate(
        [
            ("Left Arm 3D Target Trajectory", demo_left, base_left),
            ("Right Arm 3D Target Trajectory", demo_right, base_right),
        ]
    ):
        ax = fig.add_subplot(3, 2, col + 1, projection="3d")
        ax.plot(d_xyz[:, 0], d_xyz[:, 1], d_xyz[:, 2], label="Official Demo", lw=1.5, color="#1f77b4")
        ax.plot(b_xyz[:, 0], b_xyz[:, 1], b_xyz[:, 2], label="BaselineRulePolicy", lw=1.5, ls="--", color="#ff7f0e")
        ax.scatter(d_xyz[0, 0], d_xyz[0, 1], d_xyz[0, 2], color="green", s=45, label="Demo Start")
        ax.scatter(d_xyz[-1, 0], d_xyz[-1, 1], d_xyz[-1, 2], color="red", s=45, label="Demo End")
        ax.set_title(title)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.legend(loc="best", fontsize=8)

    # Row 2: XYZ coordinate curves
    axis_colors = ("#d62728", "#2ca02c", "#1f77b4")
    axis_labels = ("X", "Y", "Z")
    for col, (title, d_xyz, b_xyz) in enumerate(
        [
            ("Left Arm XYZ vs Step", demo_left, base_left),
            ("Right Arm XYZ vs Step", demo_right, base_right),
        ]
    ):
        ax = fig.add_subplot(3, 2, 3 + col)
        for idx in range(3):
            ax.plot(steps, d_xyz[:, idx], color=axis_colors[idx], lw=1.3, label=f"Demo {axis_labels[idx]}")
            ax.plot(steps, b_xyz[:, idx], color=axis_colors[idx], lw=1.1, ls="--", alpha=0.8, label=f"Base {axis_labels[idx]}")
        ax.set_title(title)
        ax.set_xlabel("Step (30 Hz)")
        ax.set_ylabel("Position (m)")
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=3, fontsize=7, loc="best")

    # Row 3 Left: Gripper commands
    ax_grip = fig.add_subplot(3, 2, 5)
    ax_grip.plot(steps, demo_grip[:, 0], label="Left Gripper (action[14])", lw=1.3, color="#1f77b4")
    ax_grip.plot(steps, demo_grip[:, 1], label="Right Gripper (action[15])", lw=1.3, color="#9467bd")
    ax_grip.axhline(0.0, color="gray", ls=":", lw=1.0, label="Open (>=0) / Close (<0)")
    ax_grip.set_title("Official Demo Gripper Commands")
    ax_grip.set_xlabel("Step (30 Hz)")
    ax_grip.set_ylabel("Command")
    ax_grip.grid(True, alpha=0.3)
    ax_grip.legend(fontsize=8, loc="best")

    # Row 3 Right: Base velocity
    ax_vel = fig.add_subplot(3, 2, 6)
    ax_vel.plot(steps, demo_base_vel[:, 0], label="vx (m/s)", lw=1.2)
    ax_vel.plot(steps, demo_base_vel[:, 1], label="vy (m/s)", lw=1.2)
    ax_vel.plot(steps, demo_base_vel[:, 2], label="wz (rad/s)", lw=1.2)
    ax_vel.set_title("Official Demo Base Velocity (Converted from action[16:20])")
    ax_vel.set_xlabel("Step (30 Hz)")
    ax_vel.set_ylabel("Velocity")
    ax_vel.grid(True, alpha=0.3)
    ax_vel.legend(fontsize=8, loc="best")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parquet_path = REPO_ROOT / "demo_preview" / "data" / "chunk-000" / "file-000.parquet"
    out_img = REPO_ROOT / "demo_preview" / "trajectory_comparison.png"

    df = pd.read_parquet(parquet_path)
    if "episode_index" in df.columns:
        df = df[df["episode_index"] == df["episode_index"].iloc[0]].reset_index(drop=True)

    num_steps = len(df)
    steps = np.arange(num_steps)
    actions = np.vstack(df["action"].to_numpy()).astype(np.float32)
    joint_pos_seq = np.vstack(df["observation.state"].to_numpy()).astype(np.float32)

    demo_left = actions[:, 0:3]
    demo_left_quat = actions[:, 3:7]
    demo_right = actions[:, 7:10]
    demo_right_quat = actions[:, 10:14]
    demo_grip = actions[:, 14:16]
    demo_base_vel = convert_legacy_wheels_to_base_vel(actions[:, 16:20])

    init_eef_pos = np.stack([demo_left[0], demo_right[0]], axis=0)
    init_eef_quat = np.stack([demo_left_quat[0], demo_right_quat[0]], axis=0)
    baseline_actions = rollout_baseline(num_steps, joint_pos_seq, init_eef_pos, init_eef_quat)

    base_left = baseline_actions[:, 0:3]
    base_right = baseline_actions[:, 7:10]

    plot_comparison(
        steps,
        demo_left,
        demo_right,
        demo_grip,
        demo_base_vel,
        base_left,
        base_right,
        out_img,
    )

    print(f"Saved comparison plot: {out_img}")
    print(f"\n=== Official Demo Summary (Episode 0, {num_steps} steps @ 30 Hz = {num_steps / 30.0:.1f}s) ===")
    for name, arr in [("Left Arm XYZ (m)", demo_left), ("Right Arm XYZ (m)", demo_right)]:
        print(
            f"{name}: min={np.round(arr.min(axis=0), 3)}, max={np.round(arr.max(axis=0), 3)}, "
            f"start={np.round(arr[0], 3)}, end={np.round(arr[-1], 3)}"
        )
    print(
        f"Gripper (L, R): min={np.round(demo_grip.min(axis=0), 3)}, max={np.round(demo_grip.max(axis=0), 3)}"
    )
    print(
        f"Base Vel [vx, vy, wz]: min={np.round(demo_base_vel.min(axis=0), 3)}, "
        f"max={np.round(demo_base_vel.max(axis=0), 3)}"
    )

    base_moving = np.linalg.norm(demo_base_vel, axis=1) > 0.05
    left_closed = demo_grip[:, 0] < 0.0
    right_closed = demo_grip[:, 1] < 0.0
    print(f"Key Base-Motion Steps (|vel|>0.05): {summarize_active_segments(base_moving)}")
    print(f"Left Gripper Closed Steps (<0):     {summarize_active_segments(left_closed)}")
    print(f"Right Gripper Closed Steps (<0):    {summarize_active_segments(right_closed)}")

    print("\n=== BaselineRulePolicy Summary ===")
    print(f"Left Arm XYZ (m):  min={np.round(base_left.min(axis=0), 3)}, max={np.round(base_left.max(axis=0), 3)}")
    print(f"Right Arm XYZ (m): min={np.round(base_right.min(axis=0), 3)}, max={np.round(base_right.max(axis=0), 3)}")


if __name__ == "__main__":
    main()
