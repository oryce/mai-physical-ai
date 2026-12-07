"""Export the training and validation curves recorded by TensorBoard."""
from pathlib import Path

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

root = Path(__file__).resolve().parent
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for run, label in (("bc_1k", "bc_1k · своё обучение"), ("bc_10k", "bc_10k · архив курса")):
    path = root / "ap-physiclaai-3" / "logs" / run
    events = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
    for axis, (tag, title) in zip(
        axes, [("train/loss", "Обучение"), ("eval/loss", "Валидация")], strict=True,
    ):
        points = events.Scalars(tag)
        axis.plot([point.step for point in points], [point.value for point in points], label=label)
        axis.set(xlabel="Эпоха", ylabel="MSE", yscale="log", title=title)
        axis.grid(alpha=0.25)
        axis.legend()
fig.savefig(root / "evidence" / "loss_curves.png", dpi=170)
