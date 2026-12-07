"""Plot wrist-camera frames with their corresponding eight actions."""
import argparse

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode")
    parser.add_argument("--output", default="episode_frames.png")
    args = parser.parse_args()
    with np.load(args.episode) as episode:
        frames = episode["obs"]
        actions = episode["actions"]
        print(f"obs={frames.shape} {frames.dtype}, actions={actions.shape} {actions.dtype}")
        print(f"success={int(episode['success'])}, done={episode['dones'][-1]:g}")

    steps = np.unique(np.linspace(0, len(frames) - 1, num=4, dtype=int))
    fig, axes = plt.subplots(1, len(steps), figsize=(3 * len(steps), 3.4), squeeze=False)
    for axis, step in zip(axes[0], steps, strict=True):
        axis.imshow(frames[step])
        axis.set_title(f"Шаг {step}")
        action = actions[step]
        print(f"{step}: {action}")
        rows = [", ".join(f"{value:+.3f}" for value in row) for row in action.reshape(2, 4)]
        axis.set_xlabel("\n".join(rows), family="monospace", fontsize=9)
        axis.set_xticks([])
        axis.set_yticks([])
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
