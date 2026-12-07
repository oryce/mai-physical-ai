"""Evaluate saved policies under one common environment and seed schedule."""
import argparse
import json
from pathlib import Path

import imageio.v3 as iio
import jax
import numpy as np
from mujoco_playground import registry

from device_utils import apply_mjx_overrides_to_playground_cfg, configure_cpu_torch_bridge
from inference import ENV_NAME, build_runner, rollout_single_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    configure_cpu_torch_bridge()
    config = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(config)
    env = registry.load(ENV_NAME, config=config)
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    dict_obs = isinstance(env.observation_size, dict)

    for checkpoint in args.checkpoints:
        policy = build_runner(str(checkpoint), "cpu").get_inference_policy(device="cpu")
        results = []
        for seed in range(42, 52):
            trajectory, reward, grasp, success, error = rollout_single_episode(
                env, policy, jax.random.PRNGKey(seed), config.episode_length,
                dict_obs, reset, step,
            )
            results.append({
                "seed": seed, "steps": len(trajectory) - 1, "reward": reward,
                "grasp": grasp, "success": success, "final_error_m": error,
                "max_cube_z_m": max(float(state.data.qpos[11]) for state in trajectory),
                "initial_error_m": float(np.linalg.norm(
                    np.asarray(trajectory[0].info["target_pos"]) - np.asarray(trajectory[0].data.qpos[9:12])
                )),
            })
            if seed == 42:
                video_trajectory = trajectory[::2]
        output = checkpoint.parent
        (output / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"{checkpoint}: SR={sum(item['success'] for item in results)}/10", flush=True)
        frames = env.render(video_trajectory, height=480, width=640)
        iio.imwrite(output / "seed42.mp4", np.stack(frames), fps=1 / (2 * env.dt))


if __name__ == "__main__":
    main()
