"""Validate the full experiment suite and print metrics under the common SR protocol."""
import argparse
import json
from pathlib import Path
from statistics import median

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

LOGS = Path("logs")
DEFAULT_SCALES = {
    "box_target": 8.0,
    "gripper_box": 4.0,
    "no_floor_collision": 0.25,
    "robot_target_qpos": 0.3,
}
VARIANTS = {
    "full_scale_64": (64, {}),
    "full_box_target": (4096, {"box_target": 40.0}),
    "full_qpos": (4096, {"robot_target_qpos": 30.0}),
    "full_floor": (4096, {"no_floor_collision": 2.5}),
}


def read(path):
    return json.loads(path.read_text())


def score(path, assessment_path=None):
    if not (path / "model_1000.pt").is_file():
        raise ValueError(f"{path}: missing final checkpoint")
    events = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
    rewards = events.Scalars("Training/mean_reward")
    if rewards[-1].step != 1000:
        raise ValueError(f"{path}: final training iteration must be 1000")
    evaluation = read((assessment_path or path) / "evaluation.json")
    if [ep["seed"] for ep in evaluation] != list(range(42, 52)):
        raise ValueError(f"{path}: incompatible evaluation seed sequence")
    errors = [ep["final_error_m"] for ep in evaluation]
    if any(ep["success"] != (error < 0.05) for ep, error in zip(evaluation, errors)):
        raise ValueError(f"{path}: inconsistent success threshold")
    return {
        "train_mean_reward": rewards[-1].value,
        "success_count": sum(ep["success"] for ep in evaluation),
        "grasp_count": sum(ep["grasp"] for ep in evaluation),
        "median_final_error_m": median(errors),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--box", default="full_box_target_retry1", help="Completed box run directory under logs")
    parser.add_argument("--floor", default="full_floor_rocm_retry1", help="Completed floor run directory under logs")
    parser.add_argument("--cpu-reference", action="store_true", help="Use the matched CPU re-evaluation of the reference")
    args = parser.parse_args()
    reference = LOGS / "default_reference"
    ppo = read(reference / "config.json")
    base = score(reference, LOGS / "default_reference_cpu" if args.cpu_reference else None)
    results = {"default_reference": {**base, "num_envs": 4096}}
    for name, (num_envs, scale_change) in VARIANTS.items():
        path = LOGS / {"full_box_target": args.box, "full_floor": args.floor}.get(name, name)
        env = read(path / "environment.json")
        scales = env["settings"]["reward_config"]["scales"]
        if env["num_envs"] != num_envs or scales != (DEFAULT_SCALES | scale_change):
            raise ValueError(f"{name}: environment count or reward scales do not match the protocol")
        if read(path / "config.json") != ppo:
            raise ValueError(f"{name}: saved PPO fields differ from the baseline")
        row = score(path)
        results[name] = {
            **row, "directory": str(path), "num_envs": num_envs,
            "physics_backend": env["settings"].get("impl"),
            "delta_train_mean_reward": row["train_mean_reward"] - base["train_mean_reward"],
            "delta_sr_pp": (row["success_count"] - base["success_count"]) * 10,
        }
    floor = results["full_floor"]
    results["hypothesis"] = {
        "higher_train_mean_reward": floor["delta_train_mean_reward"] > 0,
        "lower_sr": floor["delta_sr_pp"] < 0,
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
