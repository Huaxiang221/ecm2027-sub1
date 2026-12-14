"""Local no-GPU dummy evaluator server for smoke-testing policy Docker containers.

Reuses GrpcPolicyServer and a FakeEnv (adapted from robofinals/tests/test_grpc_policy.py)
without launching Isaac Sim or any 3D rendering.

Usage (from repository root):
    python scripts/dummy_eval_server.py --host 0.0.0.0 --port 50000 --num-envs 2 --reset-every 3
"""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robofinals.distributed.chamber_schema import (
    JOINT_DEFAULT_POS,
    JOINT_NAMES,
    OBSERVATION_SCHEMA,
)
from robofinals.distributed.grpc_policy import GrpcPolicyServer


class FakeEnv:
    """Minimal CPU-only environment matching the Chamber Service gRPC contract."""

    def __init__(self, num_envs: int = 2, reset_every: int = 3):
        self.num_envs = num_envs
        self.reset_every = reset_every
        self.step_count = 0
        self.action_space = SimpleNamespace(shape=(19,))
        self.unwrapped = SimpleNamespace(
            step_dt=0.02,
            scene={
                "robot": SimpleNamespace(
                    data=SimpleNamespace(
                        joint_names=JOINT_NAMES,
                        default_joint_pos=torch.tensor(
                            JOINT_DEFAULT_POS, dtype=torch.float32
                        ).repeat(num_envs, 1),
                        default_joint_vel=torch.zeros((num_envs, 77), dtype=torch.float32),
                    )
                )
            },
        )

    def _make_obs(self):
        policy = {
            name: torch.zeros(
                (self.num_envs, *shape),
                dtype=torch.uint8 if dtype == "uint8" else torch.float32,
            )
            for name, dtype, shape in OBSERVATION_SCHEMA
        }
        return {"policy": policy}

    def reset(self):
        self.step_count = 0
        return self._make_obs(), {}

    def step(self, action):
        self.step_count += 1
        done = (
            torch.tensor([self.step_count % self.reset_every == 0] * self.num_envs)
            if self.reset_every > 0
            else torch.zeros(self.num_envs, dtype=torch.bool)
        )
        print(
            f"[dummy_eval] step={self.step_count} action_shape={tuple(action.shape)} "
            f"done={done.tolist()}",
            flush=True,
        )
        obs = self._make_obs()
        reward = torch.zeros(self.num_envs, dtype=torch.float32)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool)
        info = {"final_obs": obs} if bool(done.any()) else {}
        return obs, reward, done, truncated, info

    def close(self):
        pass


def main():
    parser = argparse.ArgumentParser(description="Run a CPU-only dummy gRPC evaluator.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=50000, help="Bind port (default: 50000)")
    parser.add_argument("--num-envs", type=int, default=2, help="Number of fake envs (1-27)")
    parser.add_argument(
        "--reset-every",
        type=int,
        default=3,
        help="Trigger terminated=True every N steps to test policy reset (0 to disable)",
    )
    args = parser.parse_args()

    print(
        f"[dummy_eval] listening on {args.host}:{args.port} "
        f"(num_envs={args.num_envs}, reset_every={args.reset_every})",
        flush=True,
    )
    server = GrpcPolicyServer(
        lambda _cfg: FakeEnv(num_envs=args.num_envs, reset_every=args.reset_every),
        (args.host, args.port),
    )
    server.serve()


if __name__ == "__main__":
    main()
