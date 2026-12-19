"""Hybrid phased-waypoint + multi-view visual servoing + Helper A residual policy (CPU-only).

Combines:
- Main B: Cross-scene 200-node baseline trajectory skeleton (checkpoints/base_trajectory.npz)
  plus millisecond-level CPU visual servoing from head and wrist RGB cameras.
- Helper A: Lightweight pure-NumPy MLP models (checkpoints/helper_models.npz) predicting
  6-dim dual-arm position residuals (clamped to +/-12 cm) and right-gripper open/close timing.
  Gracefully falls back to pure Main B if helper_models.npz is unavailable.
"""

import os
from pathlib import Path

import grpc
import numpy as np

from robofinals.distributed import policy_v1_pb2 as pb
from robofinals.distributed.grpc_policy import PolicyClient


FIELD_SHAPES = {
    "first_person_camera_rgb": (np.uint8, (480, 640, 3)),
    "left_hand_camera_rgb": (np.uint8, (224, 224, 3)),
    "right_hand_camera_rgb": (np.uint8, (224, 224, 3)),
    "actions": (np.dtype("<f4"), (19,)),
    "joint_pos": (np.dtype("<f4"), (77,)),
    "joint_vel": (np.dtype("<f4"), (77,)),
    "eef_pos": (np.dtype("<f4"), (2, 3)),
    "eef_quat": (np.dtype("<f4"), (2, 4)),
    "gripper_pos": (np.dtype("<f4"), (2,)),
}

_MAX_POS_LIMIT = 9.5  # Strict contract limit is +/-10.0 m
_MAX_VEL_LIMIT = 9.5  # Strict contract limit is +/-10.0 m/s or rad/s
_MAX_VISUAL_ARM_COMP = 0.05  # +/-5 cm safety clamp on visual arm offset
_MAX_HELPER_RESIDUAL = 0.12  # +/-12 cm safety clamp on Helper A dual-arm residuals
_ACTIVE_JOINT_SLICE = slice(46, 77)  # 31 upper-body/arm/gripper joints

_CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
_DEFAULT_TRAJ_PATH = _CHECKPOINT_DIR / "base_trajectory.npz"
_DEFAULT_HELPER_PATH = _CHECKPOINT_DIR / "helper_models.npz"


def decode(observation):
    return {
        name: np.frombuffer(getattr(observation, name), dtype=dtype).reshape(shape).copy()
        for name, (dtype, shape) in FIELD_SHAPES.items()
    }


def _normalize_quat(q: np.ndarray) -> np.ndarray:
    """Normalize quaternion [x, y, z, w] with safe fallback to identity."""
    q = np.asarray(q, dtype=np.float64)
    if not np.all(np.isfinite(q)):
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    norm = float(np.linalg.norm(q))
    if norm < 1e-6:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return (q / norm).astype(np.float32)


def _head_target_offset(head_rgb: np.ndarray) -> tuple[float, float]:
    """Compute normalized (du, dv) in [-1, 1] of bright/foreground target in head RGB."""
    if head_rgb.size == 0:
        return 0.0, 0.0
    small = head_rgb[::8, ::8, :].astype(np.float32)
    luma = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
    total_mean = float(luma.mean())
    if total_mean < 1.0:
        return 0.0, 0.0
    thresh = total_mean + 0.8 * float(luma.std())
    weights = np.where(luma >= thresh, luma - total_mean, 0.0)
    w_sum = float(weights.sum())
    if w_sum < 1e-3:
        weights = luma
        w_sum = float(weights.sum())
        if w_sum < 1e-3:
            return 0.0, 0.0
    h, w = weights.shape
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    du = float(np.clip((weights * xs).sum() / w_sum, -1.0, 1.0))
    dv = float(np.clip((weights * ys).sum() / w_sum, -1.0, 1.0))
    return du, dv


def _wrist_proximity_score(wrist_rgb: np.ndarray) -> float:
    """Estimate near-field object presence in [0, 1] from wrist camera center crop."""
    if wrist_rgb.size == 0:
        return 0.0
    small = wrist_rgb[::4, ::4, :].astype(np.float32)
    center = small[14:42, 14:42, :]
    luma = 0.299 * center[:, :, 0] + 0.587 * center[:, :, 1] + 0.114 * center[:, :, 2]
    if float(luma.mean()) < 1.0:
        return 0.0
    gx = np.abs(np.diff(luma, axis=1)).mean()
    gy = np.abs(np.diff(luma, axis=0)).mean()
    score = (float(luma.std()) + float(gx + gy)) / 80.0
    return float(np.clip(score, 0.0, 1.0))


class _NumpyMLP:
    """Minimal pure-NumPy inference wrapper for exported scikit-learn MLPs."""

    def __init__(self, data: np.lib.npyio.NpzFile, prefix: str):
        self.mean = data[f"{prefix}_mean"].astype(np.float32)
        self.scale = data[f"{prefix}_scale"].astype(np.float32)
        n_layers = int(data[f"{prefix}_n_layers"])
        self.weights = [data[f"{prefix}_w{i}"].astype(np.float32) for i in range(n_layers)]
        self.biases = [data[f"{prefix}_b{i}"].astype(np.float32) for i in range(n_layers)]

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = (x - self.mean) / self.scale
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            h = np.maximum(0.0, h @ w + b)
        return h @ self.weights[-1] + self.biases[-1]


class HybridVisualWaypointPolicy:
    """Phased cross-scene waypoint tracker with visual servoing and Helper A MLPs."""

    def __init__(
        self,
        trajectory_path: str | Path | None = None,
        helper_path: str | Path | None = None,
    ):
        traj_file = Path(trajectory_path) if trajectory_path else _DEFAULT_TRAJ_PATH
        data = np.load(traj_file)
        self._progress = data["progress"].astype(np.float64)
        self._left_pos = data["left_pos"].astype(np.float64)
        self._left_quat = data["left_quat"].astype(np.float64)
        self._right_pos = data["right_pos"].astype(np.float64)
        self._right_quat = data["right_quat"].astype(np.float64)
        self._left_grip = data["left_grip"].astype(np.float64)
        self._right_grip = data["right_grip"].astype(np.float64)
        self._base_vel = data["base_vel"].astype(np.float64)
        self._avg_steps = max(1.0, float(data["avg_steps"]))
        self._env_states: dict[int, dict] = {}

        self._grip_mlp: _NumpyMLP | None = None
        self._res_mlp: _NumpyMLP | None = None
        hfile = Path(helper_path) if helper_path else _DEFAULT_HELPER_PATH
        try:
            if hfile.is_file():
                hdata = np.load(hfile)
                self._grip_mlp = _NumpyMLP(hdata, "grip")
                self._res_mlp = _NumpyMLP(hdata, "res")
        except Exception as exc:
            print(f"[HybridVisualWaypointPolicy] Helper A load failed ({exc}); using pure Main B.")
            self._grip_mlp = None
            self._res_mlp = None

    def reset(self, env_index: int):
        """Reset per-environment state when an episode terminates or truncates."""
        self._env_states.pop(env_index, None)

    def _get_state(self, env_index: int, eef_pos: np.ndarray, active_jpos: np.ndarray) -> dict:
        if env_index not in self._env_states:
            self._env_states[env_index] = {
                "step": 0,
                "prev_eef_pos": eef_pos.copy(),
                "prev_active_jpos": active_jpos.copy(),
            }
        return self._env_states[env_index]

    def _interp_vec(self, table: np.ndarray, t: float) -> np.ndarray:
        return np.array(
            [np.interp(t, self._progress, table[:, c]) for c in range(table.shape[1])],
            dtype=np.float32,
        )

    def act(self, observations: list[dict]) -> np.ndarray:
        batch_size = len(observations)
        actions = np.zeros((batch_size, 19), dtype=np.float32)

        for i, obs in enumerate(observations):
            eef_pos = np.asarray(obs["eef_pos"], dtype=np.float32)
            eef_quat = np.asarray(obs["eef_quat"], dtype=np.float32)
            active_jpos = np.asarray(obs["joint_pos"], dtype=np.float32)[_ACTIVE_JOINT_SLICE]

            state = self._get_state(i, eef_pos, active_jpos)
            step = state["step"]
            t = min(1.0, step / self._avg_steps)

            # 1. Main B: Phased trajectory skeleton lookup
            left_target = self._interp_vec(self._left_pos, t)
            left_quat = _normalize_quat(self._interp_vec(self._left_quat, t))
            right_target = self._interp_vec(self._right_pos, t)
            right_quat = _normalize_quat(self._interp_vec(self._right_quat, t))
            left_grip = float(np.interp(t, self._progress, self._left_grip))
            right_grip = float(np.interp(t, self._progress, self._right_grip))
            base_vel = self._interp_vec(self._base_vel, t)

            # 2. Main B: Multi-view visual servoing (pure CPU)
            du, dv = _head_target_offset(obs["first_person_camera_rgb"])
            left_prox = _wrist_proximity_score(obs["left_hand_camera_rgb"])
            right_prox = _wrist_proximity_score(obs["right_hand_camera_rgb"])

            # 3. Helper A: Data-driven residual & gripper classifier (if loaded)
            if self._grip_mlp is not None and self._res_mlp is not None:
                eef_delta = eef_pos - state["prev_eef_pos"]
                j_delta = active_jpos - state["prev_active_jpos"]
                feat = np.concatenate(
                    [
                        np.array([t], dtype=np.float32),
                        eef_pos.reshape(-1),
                        eef_quat.reshape(-1),
                        eef_delta.reshape(-1),
                        active_jpos,
                        j_delta,
                    ]
                )
                if np.all(np.isfinite(feat)):
                    res_delta = np.clip(
                        self._res_mlp.forward(feat),
                        -_MAX_HELPER_RESIDUAL,
                        _MAX_HELPER_RESIDUAL,
                    ).astype(np.float32)
                    if res_delta.shape[0] == 6:
                        left_target = left_target + res_delta[0:3]
                        right_target = right_target + res_delta[3:6]
                    else:
                        right_target = right_target + res_delta

                    logit = float(self._grip_mlp.forward(feat)[0])
                    prob_close = 1.0 / (1.0 + float(np.exp(-np.clip(logit, -30.0, 30.0))))
                    right_grip = -0.5 if prob_close >= 0.5 else 0.5

            state["prev_eef_pos"] = eef_pos.copy()
            state["prev_active_jpos"] = active_jpos.copy()

            # Chassis stability during manipulation vs visual steering during approach
            manip_phase = (right_grip < 0.0) or (float(np.linalg.norm(base_vel)) < 0.05)
            if manip_phase:
                base_vel[:] = 0.0
                comp_y = float(np.clip(-0.025 * du, -_MAX_VISUAL_ARM_COMP, _MAX_VISUAL_ARM_COMP))
                comp_z = float(np.clip(-0.025 * dv, -_MAX_VISUAL_ARM_COMP, _MAX_VISUAL_ARM_COMP))
                left_target[1] += comp_y
                left_target[2] += comp_z
                right_target[1] += comp_y
                right_target[2] += comp_z
            else:
                base_vel[1] += float(np.clip(-0.08 * du, -0.25, 0.25))
                base_vel[2] += float(np.clip(-0.25 * du, -0.5, 0.5))

            left_target[0] += 0.015 * (left_prox - 0.5)
            right_target[0] += 0.015 * (right_prox - 0.5)

            # 4. Safety clamping & assembly
            actions[i, 0:3] = np.clip(left_target, -_MAX_POS_LIMIT, _MAX_POS_LIMIT)
            actions[i, 3:7] = left_quat
            actions[i, 7:10] = np.clip(right_target, -_MAX_POS_LIMIT, _MAX_POS_LIMIT)
            actions[i, 10:14] = right_quat
            actions[i, 14] = np.float32(left_grip)
            actions[i, 15] = np.float32(right_grip)
            actions[i, 16:19] = np.clip(base_vel, -_MAX_VEL_LIMIT, _MAX_VEL_LIMIT)

            state["step"] = step + 1

        actions = np.nan_to_num(actions, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return actions


# Keep alias for backwards compatibility with existing evaluation/visualization scripts.
BaselineRulePolicy = HybridVisualWaypointPolicy


def main():
    endpoint = os.environ["ECM27_EVAL_ENDPOINT"]
    channel = grpc.insecure_channel(
        endpoint,
        options=[("grpc.max_receive_message_length", 64 * 1024 * 1024)],
    )
    grpc.channel_ready_future(channel).result(timeout=300 * 60)
    client = PolicyClient(channel)
    policy = HybridVisualWaypointPolicy()
    transition = client.get_observation(pb.Empty(), timeout=300 * 60)
    while True:
        for i, (terminated, truncated) in enumerate(
            zip(transition.terminated, transition.truncated)
        ):
            if terminated or truncated:
                policy.reset(i)
        observations = [decode(obs) for obs in transition.observations]
        action_rows = policy.act(observations)
        request = pb.ActionBatch(actions=[pb.Action(values=row) for row in action_rows])
        try:
            transition = client.step(request, timeout=300 * 60)
        except grpc.RpcError as error:
            if error.code() != grpc.StatusCode.FAILED_PRECONDITION:
                raise
            transition = client.get_observation(pb.Empty(), timeout=300 * 60)


if __name__ == "__main__":
    main()
