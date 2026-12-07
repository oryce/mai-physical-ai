"""Summarize steady-state PPO timing while a full training run is still active."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    env = json.loads((run / "environment.json").read_text())
    ppo = json.loads((run / "config.json").read_text())
    console = (run / "console.log").read_text()
    seconds = [
        float(match) for match in re.findall(r"Iteration time:\s+(\d+(?:\.\d+)?)s", console)
    ]
    if len(seconds) < 6:
        parser.exit(1, "Need six completed iterations for the first warm estimate.\n")
    warm = seconds[1:6]
    with (run / "vram.csv").open(newline="") as stream:
        samples = list(csv.DictReader(stream))
    result = {
        "num_envs": env["num_envs"],
        "configured_iterations": ppo["max_iterations"],
        "first_iteration_seconds_including_jit": seconds[0],
        "warm_iterations_1_to_5_seconds": warm,
        "warm_median_seconds_per_iteration": median(warm),
        "warm_median_transitions_per_second": env["num_envs"] * ppo["num_steps_per_env"] / median(warm),
        "estimate_1001_seconds_from_learn_start": seconds[0] + (ppo["max_iterations"] - 1) * median(warm),
        "peak_sampled_gpu_vram_bytes": max(int(s["used_bytes"]) for s in samples),
        "baseline_gpu_vram_bytes": int(samples[0]["used_bytes"]),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
