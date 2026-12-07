"""Operator-controlled Cartesian teleoperation for the course Panda scene."""
import argparse
import time

import numpy as np

from env import PandaPickCubeEnv
from expert_scripted import ScriptedExpert
from teleop import save_npz_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--save-dir", default="dataset/manual")
    args = parser.parse_args()
    env = PandaPickCubeEnv()
    started = time.monotonic()
    try:
        obs = env.reset(seed=args.seed)
        # Reuse the solver only. Every target position and gripper command
        # comes from interactive input, without calling the expert's act().
        ik = ScriptedExpert(env)
        frames, actions = [], []
        print("Commands: x y z open|close [steps], or quit.")
        print("Order of coordinates: grasp point, cube, goal (metres).")
        done = False
        while not done:
            print(*(tuple(np.round(v, 4)) for v in (
                ik._grasp_point(),
                env.data.xpos[env._cube_body_id],
                env.data.xpos[env._target_body_id],
            )))
            command = input("> ").split()
            if command == ["quit"]:
                return
            x, y, z, gripper, *duration = command
            target = np.array([x, y, z], dtype=np.float64)
            for _ in range(int(duration[0]) if duration else 8):
                action = np.empty(8, dtype=np.float32)
                action[:7] = ik._ik_delta(target)
                action[-1] = {"open": 1.0, "close": -1.0}[gripper]
                frames.append(obs)
                actions.append(action)
                obs, success, done = env.step(action)
                if done:
                    break
        if success:
            save_npz_episode(args.save_dir, frames, actions, success)
            print(f"Success at step {len(actions)} after {time.monotonic()-started:.1f} seconds.")
        else:
            print(f"Failed after {len(actions)} steps: {env.get_rollout_diagnostic()}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
