"""Reproduce the robustness experiment from the Practice 1 repository root."""
import csv
from pathlib import Path

import imageio.v2 as imageio
import inference as inf

OUT = Path(__file__).resolve().parent
SEED = 42
EPISODES = 10

runner = inf.build_runner("logs/my_first_run/model_1000.pt", "cpu")
policy = runner.get_inference_policy(device="cpu")
cfg = inf.registry.get_default_config(inf.ENV_NAME)
inf.apply_mjx_overrides_to_playground_cfg(cfg)
env = inf.registry.load(inf.ENV_NAME, config=cfg)
dict_obs = isinstance(env.observation_size, dict)
reset = inf.jax.jit(env.reset)
step = inf.jax.jit(env.step)

def trial(name, cube_x=None, cube_y=None, noise=0.0, record=False):
    inf.torch.manual_seed(SEED)
    successes = 0
    writer = imageio.get_writer(OUT / f"{name}.mp4", fps=1 / env.dt / 2) if record else None
    try:
        for i in range(EPISODES):
            trajectory, reward, grasp, success, error = inf.rollout_single_episode(
                env, policy, inf.jax.random.PRNGKey(SEED + i), cfg.episode_length,
                dict_obs, reset, step, cube_x, cube_y, noise,
            )
            rows.writerow([name, cube_x, cube_y, noise, SEED+i, reward, int(grasp), int(success), error])
            successes += int(success)
            if writer:
                for frame in env.render(trajectory[::2], height=480, width=640):
                    writer.append_data(frame)
    finally:
        if writer:
            writer.close()
    print(name, cube_x, cube_y, noise, f"{successes}/{EPISODES}", flush=True)
    table.flush()
    return successes

with (OUT / "episodes.csv").open("x", newline="") as table:
    rows = csv.writer(table)
    rows.writerow(["scenario", "cube_x", "cube_y", "obs_noise", "seed", "reward", "grasp", "success", "final_error_m"])
    target = trial("exp1_indomain", record=True) / 2
    for name, candidates in [
        ("exp2_far", [(x, y, 0.) for x, y in [(.15,.1),(.25,.15),(.20,.125),(.30,.20),(.35,.25),(.40,.30),(.45,.35),(.22,.14),(.32,.23),(.37,.27)]]),
        ("exp3_noise", [(None, None, sigma) for sigma in [.02,.05,.1,.2,.3,.4,.15,.25,.35,.5]]),
    ]:
        best = None
        for index, parameters in enumerate(candidates):
            error = abs(trial(f"{name}_sweep_{index}", *parameters) - target)
            if best is None or error < best[0]:
                best = (error, parameters)
            if error == 0:
                break
        trial(name, *best[1], record=True)
