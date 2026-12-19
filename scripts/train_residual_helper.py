"""Train lightweight CPU-only Helper A models (Right Gripper Classifier + 6-dim Dual-Arm Residual Regressor).

Reads all .parquet files under demo_preview/train_parquet/, extracts compact
83-dim state + temporal context features, trains a StandardScaler + MLPClassifier
(right gripper) and StandardScaler + MLPRegressor (left + right arm residuals)
using scikit-learn, and exports pure-NumPy weights to
examples/policy_docker/checkpoints/helper_models.npz.

Usage (from repository root):
    python scripts/train_residual_helper.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
ACTIVE_JOINT_SLICE = slice(46, 77)  # 31 upper-body/arm/gripper joints


def build_feature_sequence(
    joint_pos: np.ndarray,
    gt_actions: np.ndarray,
    avg_steps: float,
) -> np.ndarray:
    """Build (T, 83) state + temporal context features matching online inference."""
    num_steps = len(joint_pos)
    t_idx = np.arange(num_steps, dtype=np.float32)
    t_norm = np.minimum(1.0, t_idx / max(1.0, avg_steps))[:, None]

    prev_idx = np.maximum(0, np.arange(num_steps) - 1)
    prev2_idx = np.maximum(0, np.arange(num_steps) - 2)

    eef_pos_prev = np.concatenate(
        [gt_actions[prev_idx, 0:3], gt_actions[prev_idx, 7:10]], axis=1
    )
    eef_pos_prev2 = np.concatenate(
        [gt_actions[prev2_idx, 0:3], gt_actions[prev2_idx, 7:10]], axis=1
    )
    eef_pos_delta = eef_pos_prev - eef_pos_prev2

    eef_quat_prev = np.concatenate(
        [gt_actions[prev_idx, 3:7], gt_actions[prev_idx, 10:14]], axis=1
    )

    active_jpos = joint_pos[:, ACTIVE_JOINT_SLICE]
    active_jdelta = active_jpos - joint_pos[prev_idx, ACTIVE_JOINT_SLICE]

    feats = np.concatenate(
        [t_norm, eef_pos_prev, eef_quat_prev, eef_pos_delta, active_jpos, active_jdelta],
        axis=1,
    )
    return feats.astype(np.float32)


def _pack_mlp(prefix: str, scaler: StandardScaler, mlp) -> dict[str, np.ndarray]:
    packed = {
        f"{prefix}_mean": scaler.mean_.astype(np.float32),
        f"{prefix}_scale": np.where(scaler.scale_ < 1e-6, 1.0, scaler.scale_).astype(np.float32),
        f"{prefix}_n_layers": np.array(len(mlp.coefs_), dtype=np.int32),
    }
    for i, (w, b) in enumerate(zip(mlp.coefs_, mlp.intercepts_)):
        packed[f"{prefix}_w{i}"] = w.astype(np.float32)
        packed[f"{prefix}_b{i}"] = b.astype(np.float32)
    return packed


def main():
    train_dir = REPO_ROOT / "demo_preview" / "train_parquet"
    traj_path = REPO_ROOT / "examples" / "policy_docker" / "checkpoints" / "base_trajectory.npz"
    out_path = REPO_ROOT / "examples" / "policy_docker" / "checkpoints" / "helper_models.npz"

    traj = np.load(traj_path)
    progress_grid = traj["progress"].astype(np.float64)
    base_left_pos_table = traj["left_pos"].astype(np.float64)
    base_right_pos_table = traj["right_pos"].astype(np.float64)
    avg_steps = float(traj["avg_steps"])

    parquet_files = sorted(train_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {train_dir}")

    x_list, y_grip_list, y_res_list = [], [], []
    for pfile in parquet_files:
        df = pd.read_parquet(pfile)
        ep_ids = df["episode_index"].unique() if "episode_index" in df.columns else [0]
        for ep_id in ep_ids:
            sub = df[df["episode_index"] == ep_id] if "episode_index" in df.columns else df
            joint_pos = np.vstack(sub["observation.state"].to_numpy()).astype(np.float32)
            gt_actions = np.vstack(sub["action"].to_numpy()).astype(np.float32)

            feats = build_feature_sequence(joint_pos, gt_actions, avg_steps)
            t_norms = feats[:, 0].astype(np.float64)
            base_left = np.stack(
                [np.interp(t_norms, progress_grid, base_left_pos_table[:, c]) for c in range(3)],
                axis=1,
            ).astype(np.float32)
            base_right = np.stack(
                [np.interp(t_norms, progress_grid, base_right_pos_table[:, c]) for c in range(3)],
                axis=1,
            ).astype(np.float32)

            y_grip = (gt_actions[:, 15] < 0.0).astype(np.int32)
            y_res_left = gt_actions[:, 0:3] - base_left
            y_res_right = gt_actions[:, 7:10] - base_right
            y_res = np.concatenate([y_res_left, y_res_right], axis=1).astype(np.float32)

            x_list.append(feats)
            y_grip_list.append(y_grip)
            y_res_list.append(y_res)

    X = np.vstack(x_list)
    y_grip = np.concatenate(y_grip_list)
    y_res = np.vstack(y_res_list)
    print(f"Training Helper A on {len(parquet_files)} files, {len(X)} frames, {X.shape[1]} features...")

    # Module 1: Right Gripper Binary Classifier
    grip_scaler = StandardScaler().fit(X)
    X_grip = grip_scaler.transform(X)
    grip_clf = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=80,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
    ).fit(X_grip, y_grip)
    print(f"Right Gripper Classifier train acc: {grip_clf.score(X_grip, y_grip) * 100:.2f}%")

    # Module 2: 6-dim Dual-Arm Residual Regressor [L_dx, L_dy, L_dz, R_dx, R_dy, R_dz]
    res_scaler = StandardScaler().fit(X)
    X_res = res_scaler.transform(X)
    res_reg = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=80,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
    ).fit(X_res, y_res)
    pred_res = res_reg.predict(X_res)
    left_mae_cm = float(np.mean(np.abs(pred_res[:, 0:3] - y_res[:, 0:3])) * 100.0)
    right_mae_cm = float(np.mean(np.abs(pred_res[:, 3:6] - y_res[:, 3:6])) * 100.0)
    print(f"Dual-Arm Residual Regressor train MAE -> Left: {left_mae_cm:.2f} cm, Right: {right_mae_cm:.2f} cm")

    payload = {}
    payload.update(_pack_mlp("grip", grip_scaler, grip_clf))
    payload.update(_pack_mlp("res", res_scaler, res_reg))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **payload)
    print(f"Saved Helper A weights -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
