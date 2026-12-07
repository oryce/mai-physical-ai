"""Build and validate independent frame caches for the two verified LeRobot splits."""
import argparse
from pathlib import Path

import numpy as np
import torch

from train_bc import EpisodeDataset


def verify_split(path, episodes, cache_dir):
    cached = EpisodeDataset(path, "both", frame_cache_dir=cache_dir)
    standard = EpisodeDataset(path, "both")
    assert standard.dataset.meta.total_episodes == episodes
    source = standard.dataset.meta
    points = {0, len(cached) - 1}
    videos = set()
    for episode in source.episodes:
        video = source.get_video_file_path(episode["episode_index"], "observation.images.front")
        if video not in videos:
            points.add(episode["dataset_from_index"])
            videos.add(video)
    rng = np.random.default_rng(42)
    points.update(rng.choice(len(cached), size=20, replace=False).tolist())
    for i in sorted(points):
        actual, expected = cached[i], standard[i]
        torch.testing.assert_close(actual["image"].float() / 255, expected["image"], rtol=0, atol=0)
        for key in ("action", "proprio"):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    print(f"{path}: RGB, proprio and action identical at {len(points)} sampled indices; "
          f"{len(cached)} frames across {len(videos)} MP4 segments", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=Path("../frame-cache"))
    args = parser.parse_args()
    train_attempts = np.random.RandomState(42).randint(0, 2**31, size=10071)
    eval_attempts = np.random.RandomState(100).randint(0, 2**31, size=202)
    assert not np.intersect1d(train_attempts, eval_attempts).size
    print("Train/eval collected with disjoint episode seeds.", flush=True)
    verify_split("dataset/train_10k", 10000, args.cache_dir)
    verify_split("dataset/eval", 200, args.cache_dir)


if __name__ == "__main__":
    main()
