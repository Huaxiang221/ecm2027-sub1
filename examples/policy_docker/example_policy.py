"""Baseline policy container entrypoint for Chamber Service (CPU-only rule + vision baseline).

Implements a deterministic, gRPC-contract-compliant 19-dim policy using
end-effector state (eef_pos, eef_quat, gripper_pos) and lightweight visual
feedback from the head/wrist RGB cameras. Replace `BaselineRulePolicy` with
your trained model (e.g. ACT) when ready.
"""

import os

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


def _visual_yaw_error(head_rgb: np.ndarray) -> float:
    """Estimate normalized horizontal visual offset [-1, 1] from head RGB image."""
    if head_rgb.size == 0:
        return 0.0
    # Downsample by 4x for fast CPU-only processing
    small = head_rgb[::4, ::4, :].astype(np.float32)
    luma = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
    total = float(luma.sum())
    if total < 1e-3:
        return 0.0
    col_weights = luma.sum(axis=0)
    width = col_weights.shape[0]
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    return float(np.clip((col_weights * xs).sum() / total, -1.0, 1.0))


class BaselineRulePolicy:
    """Pure-CPU geometric + visual baseline compliant with the 19-dim gRPC contract."""

    def __init__(self):
        self._env_states: dict[int, dict] = {}

    def reset(self, env_index: int):
        """Reset per-environment state when an episode terminates or truncates."""
        self._env_states.pop(env_index, None)

    def _get_state(self, env_index: int) -> dict:
        if env_index not in self._env_states:
            self._env_states[env_index] = {"step": 0}
        return self._env_states[env_index]

    def act(self, observations: list[dict]) -> np.ndarray:
        batch_size = len(observations)
        actions = np.zeros((batch_size, 19), dtype=np.float32)

        for i, obs in enumerate(observations):
            state = self._get_state(i)
            step = state["step"]
            t = step * 0.02  # 50 Hz control step

            eef_pos = obs["eef_pos"]  # (2, 3): left, right
            eef_quat = obs["eef_quat"]  # (2, 4): [x, y, z, w]
            head_rgb = obs["first_person_camera_rgb"]

            # Gentle bounded scanning/reaching trajectory in robot root frame (metres)
            reach_x = 0.45 + 0.08 * float(np.sin(0.5 * t))
            left_target = np.array([reach_x, 0.22, 0.95 + 0.05 * float(np.cos(0.5 * t))], dtype=np.float32)
            right_target = np.array([reach_x, -0.22, 0.95 + 0.05 * float(np.cos(0.5 * t))], dtype=np.float32)

            # Blend slightly with current eef_pos if finite and within safe workspace
            if np.all(np.isfinite(eef_pos)) and np.max(np.abs(eef_pos)) < 5.0:
                left_target = 0.7 * left_target + 0.3 * eef_pos[0]
                right_target = 0.7 * right_target + 0.3 * eef_pos[1]

            actions[i, 0:3] = np.clip(left_target, -_MAX_POS_LIMIT, _MAX_POS_LIMIT)
            actions[i, 3:7] = _normalize_quat(eef_quat[0])

            actions[i, 7:10] = np.clip(right_target, -_MAX_POS_LIMIT, _MAX_POS_LIMIT)
            actions[i, 10:14] = _normalize_quat(eef_quat[1])

            # Alternate gripper open (>=0) / close (<0) every 2.0 seconds
            gripper_cmd = -0.5 if (step // 100) % 2 == 1 else 0.5
            actions[i, 14] = gripper_cmd
            actions[i, 15] = gripper_cmd

            # Visual yaw alignment + slow initial forward creep
            yaw_err = _visual_yaw_error(head_rgb)
            vx = 0.08 if step < 150 else 0.0
            vy = 0.0
            wz = -0.25 * yaw_err
            actions[i, 16:19] = np.clip([vx, vy, wz], -_MAX_VEL_LIMIT, _MAX_VEL_LIMIT)

            state["step"] = step + 1

        # Final safety sanitization against NaN/Inf
        actions = np.nan_to_num(actions, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return actions


def main():
    endpoint = os.environ["ECM27_EVAL_ENDPOINT"]
    channel = grpc.insecure_channel(
        endpoint,
        options=[("grpc.max_receive_message_length", 64 * 1024 * 1024)],
    )
    grpc.channel_ready_future(channel).result(timeout=300 * 60)
    client = PolicyClient(channel)
    policy = BaselineRulePolicy()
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
