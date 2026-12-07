"""Verify the stored LeRobot v3 row alignment and train-only statistics."""
import argparse
import json

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from train_bc import EpisodeDataset, compute_proprio_stats

IMAGE = "observation.images.front"


def verify(path, episodes):
    ds = LeRobotDataset("local/practice4", root=path, video_backend="torchcodec")
    assert ds.meta.info["codebase_version"] == "v3.0"
    assert ds.meta.total_episodes == episodes
    fields = {
        "observation.state": 8,
        "observation.proprio": 16,
        "action": 8,
    }
    source = ds.hf_dataset.with_format("numpy")
    for field, width in fields.items():
        feature = ds.meta.features[field]
        assert feature["dtype"] == "float32"
        assert tuple(feature["shape"]) == (width,)
        values = np.asarray(source[field])
        assert values.shape == (len(ds), width)
        assert np.isfinite(values).all()

    data = source.with_format("numpy", columns=["episode_index", "frame_index", "timestamp"])[:]
    video_paths = set()
    offset = 0
    sizes = []
    for i, episode in enumerate(ds.meta.episodes):
        start, stop = episode["dataset_from_index"], episode["dataset_to_index"]
        assert start == offset and stop > start and episode["episode_index"] == i
        size = stop - start
        assert np.all(data["episode_index"][start:stop] == i)
        np.testing.assert_array_equal(data["frame_index"][start:stop], np.arange(size))
        np.testing.assert_allclose(data["timestamp"][start:stop], np.arange(size) / ds.fps,
                                   atol=1e-5, rtol=0)
        video_length = episode[f"videos/{IMAGE}/to_timestamp"] - episode[f"videos/{IMAGE}/from_timestamp"]
        assert abs(video_length - size / ds.fps) < 1e-4
        video_path = ds.meta.get_video_file_path(i, IMAGE)
        if video_path not in video_paths:
            sample = ds[start]
            assert tuple(sample[IMAGE].shape) == (3, 84, 84)
            assert all(tuple(sample[field].shape) == (w,) for field, w in fields.items())
            video_paths.add(video_path)
        sizes.append(size)
        offset = stop
    assert offset == len(ds) == ds.meta.total_frames
    return {"path": path, "episodes": episodes, "frames": offset,
            "episode_length_min": min(sizes), "episode_length_max": max(sizes),
            "episode_length_mean": float(np.mean(sizes)), "mp4_segments": len(video_paths)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="dataset/train_10k")
    parser.add_argument("--eval", default="dataset/eval")
    parser.add_argument("--train-episodes", type=int, default=10000)
    parser.add_argument("--eval-episodes", type=int, default=200)
    args = parser.parse_args()
    train = verify(args.train, args.train_episodes)
    evaluation = verify(args.eval, args.eval_episodes)
    mean, std = compute_proprio_stats(EpisodeDataset(args.train, "proprio"))
    assert np.isfinite(mean.numpy()).all() and np.isfinite(std.numpy()).all()
    print(json.dumps({"train": train, "eval": evaluation, "train_proprio_mean": mean.tolist(),
                      "train_proprio_std": std.tolist()}, indent=2))


if __name__ == "__main__":
    main()
