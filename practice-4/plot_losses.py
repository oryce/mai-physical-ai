"""Plot the complete TensorBoard curves of the four same-split BC runs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

MODELS = ("bc_image", "bc_both_mlp", "bc_proprio", "bc_both_identity")
TAGS = ("train/loss", "eval/loss")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--output", type=Path, default=Path("../evidence/loss-curves.png"))
    args = parser.parse_args()
    curves = {}
    for model in args.models:
        run = EventAccumulator(str(args.logs / model), size_guidance={"scalars": 0}).Reload()
        curves[model] = {}
        for tag in TAGS:
            by_step = {point.step: point.value for point in run.Scalars(tag)}
            if sorted(by_step) != list(range(1, 101)):
                raise ValueError(f"{model} lacks the complete 100-epoch series {tag}")
            curves[model][tag] = sorted(by_step.items())

    fig, axes = plt.subplots(1, 2, sharex=True, figsize=(11, 4), layout="constrained")
    for tag, axis in zip(TAGS, axes, strict=True):
        for model in args.models:
            epoch, loss = zip(*curves[model][tag], strict=True)
            axis.plot(epoch, loss, label=model)
        axis.set(xlabel="Epoch", ylabel="MSE", title=tag, yscale="log")
        axis.grid(alpha=0.25)
    axes[1].legend(frameon=False)
    fig.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
