"""Extract learning curves and comparable evaluation metrics."""
import csv
import json
import re
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

REWARD_CHANGES = {
    "box_target_strong": ("box_target", 40.0),
    "qpos_strong": ("robot_target_qpos", 30.0),
    "floor_strong": ("no_floor_collision", 2.5),
}
RUNS = ("baseline", "shorter", *REWARD_CHANGES)


def verify_configurations():
    from copy import deepcopy

    baseline_dir = Path("logs/baseline")
    baseline_env = json.loads((baseline_dir / "environment.json").read_text())
    baseline_ppo = json.loads((baseline_dir / "config.json").read_text())
    for name in RUNS[1:]:
        path = Path("logs") / name
        expected_env = deepcopy(baseline_env)
        expected_ppo = deepcopy(baseline_ppo)
        if name == "shorter":
            expected_ppo["max_iterations"] = 40
        else:
            component, weight = REWARD_CHANGES[name]
            expected_env["settings"]["reward_config"]["scales"][component] = weight
        if json.loads((path / "environment.json").read_text()) != expected_env:
            raise ValueError(f"{name}: unexpected environment config")
        if json.loads((path / "config.json").read_text()) != expected_ppo:
            raise ValueError(f"{name}: unexpected PPO config")


def main():
    verify_configurations()
    summary = []
    curves = []
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), layout="constrained")
    for run in RUNS:
        path = Path("logs") / run
        console = (path / "console.log").read_text()
        elapsed = re.search(r"Обучение завершено за (\d+) с", console)
        if elapsed is None:
            raise ValueError(f"{run}: тренировка не завершена")
        env = json.loads((path / "environment.json").read_text())
        config = json.loads((path / "config.json").read_text())
        episodes = json.loads((path / "evaluation.json").read_text())
        assert [episode["seed"] for episode in episodes] == list(range(42, 52))
        assert all(episode["success"] == (episode["final_error_m"] < 0.05) for episode in episodes)
        events = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
        rewards = events.Scalars("Training/mean_reward")
        iterations = config["max_iterations"]
        assert rewards[-1].step == iterations - 1
        steps = [(r.step + 1) * env["num_envs"] * config["num_steps_per_env"] for r in rewards]
        values = [r.value for r in rewards]
        axes[0].plot(steps, values, label=run)
        axes[1].plot(steps, values, label=run)
        curves.extend(zip([run] * len(steps), steps, values))
        summary.append({
            "run": run, "mean_reward": values[-1],
            "seconds_learning": int(elapsed[1]), "transitions": steps[-1],
            "successes": sum(ep["success"] for ep in episodes),
            "grasps": sum(ep["grasp"] for ep in episodes),
            "median_error_m": median(ep["final_error_m"] for ep in episodes),
            "mean_eval_reward_default_scale": sum(ep["reward"] for ep in episodes) / len(episodes),
        })
    for row in summary:
        row["delta_mean_reward"] = row["mean_reward"] - summary[0]["mean_reward"]
        row["delta_sr_pp"] = (row["successes"] - summary[0]["successes"]) * 10
    for axis, title in zip(axes, ["Все запуски", "Детализация в диапазоне baseline"]):
        axis.set(title=title, xlabel="Переходы среды", ylabel="Средняя награда PPO")
        axis.grid(alpha=0.25)
        axis.legend()
    comparable = [v for run, _, v in curves if run in ("baseline", "shorter")]
    axes[1].set_ylim(min(comparable) * .9, max(comparable) * 1.1)
    fig.savefig("learning_curves.png", dpi=150)
    Path("metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    with Path("learning_curves.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["run", "environment_transitions", "mean_reward"])
        writer.writerows(curves)


if __name__ == "__main__":
    main()
