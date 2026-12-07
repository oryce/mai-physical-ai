"""Обучение BC-модели (CNN + MLP) на LeRobotDataset v3.0.

Запуск:
    python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_1k --epochs 100 --batch_size 64 --lr 1e-4
    python3 train_bc.py --train_dir dataset/train_10k --eval_dir dataset/eval --exp_name bc_10k --epochs 100 --batch_size 64 --lr 1e-4
"""

import argparse
import hashlib
import json
import os
import resource
import tempfile
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from model import BCPolicy


def train_step(
    model,
    optimizer,
    obs_batch,
    action_batch,
    proprio_batch=None,
    *,
    amp=False,
):
    """Выполнить один шаг Adam по MSE действий."""
    optimizer.zero_grad()
    with torch.autocast(device_type=action_batch.device.type, dtype=torch.bfloat16, enabled=amp):
        if proprio_batch is None:
            prediction = model(obs_batch)
        elif obs_batch is None:
            prediction = model(proprio=proprio_batch)
        else:
            prediction = model(obs=obs_batch, proprio=proprio_batch)
        loss = nn.functional.mse_loss(prediction, action_batch)
    loss.backward()
    optimizer.step()
    return loss.item()


def parse_args():
    parser = argparse.ArgumentParser(description="Обучение BC-модели")
    parser.add_argument("--train_dir", type=str, required=True,
                        help="Корень тренировочного LeRobotDataset")
    parser.add_argument("--eval_dir", type=str, required=True,
                        help="Корень eval LeRobotDataset")
    parser.add_argument("--exp_name", type=str, required=True,
                        help="Название эксперимента (bc_1k, bc_10k)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--cache-frames", action="store_true")
    cache.add_argument("--frame-cache-dir", type=Path, help="Reuse disk-backed uint8 frame cache")
    parser.add_argument("--resume", action="store_true", help="Resume from the last completed epoch")
    parser.add_argument("--amp", action="store_true", help="Use BF16 autocast on the GPU")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--obs_mode",
        choices=["image", "both", "proprio"],
        default="image",
        help="Наблюдения BC-политики: image, both или proprio",
    )
    parser.add_argument(
        "--proprio_encoder_type",
        choices=["mlp", "identity"],
        default="mlp",
        help="Ablation proprio: MLP или прямая конкатенация после нормализации",
    )
    return parser.parse_args()


class EpisodeDataset(Dataset):
    """Наблюдения BC из локального LeRobotDataset v3."""

    def __init__(self, data_dir: str, obs_mode: str = "image", cache_frames: bool = False,
                 frame_cache_dir: Path | None = None):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        if obs_mode not in {"image", "both", "proprio"}:
            raise ValueError(f"Неизвестный obs_mode: {obs_mode}")
        self.obs_mode = obs_mode
        self.dataset = LeRobotDataset(
            repo_id="local/practice4",
            root=data_dir,
            video_backend="torchcodec",
        )
        self.frames = None
        if obs_mode != "proprio":
            if frame_cache_dir is not None:
                self.frames = self._mapped_frames(frame_cache_dir)
            elif cache_frames:
                self.frames = self._decode_frames(torch.empty(self._frame_shape(), dtype=torch.uint8))
        self.actions = self.proprio = None
        if self.frames is not None or obs_mode == "proprio":
            self.actions = self.read_column("action")
            if obs_mode != "image":
                self.proprio = self.read_column("observation.proprio")
        print(
            f"Loaded {self.dataset.meta.total_episodes} episodes, "
            f"{len(self)} steps from {data_dir}"
        )

    def read_column(self, name):
        column = self.dataset.hf_dataset.with_format("numpy", columns=[name])
        return torch.from_numpy(np.asarray(column[:][name], dtype=np.float32))

    def _frame_shape(self):
        height, width, channels = self.dataset.meta.features["observation.images.front"]["shape"]
        return len(self), channels, height, width

    def _mapped_frames(self, cache_dir):
        root = self.dataset.root.resolve()
        metadata = (root / "meta").rglob("*")
        videos = (root / "videos").rglob("*.mp4")
        source = []
        for candidate in sorted([*metadata, *videos]):
            if candidate.is_file():
                stat = candidate.stat()
                source.append((str(candidate.relative_to(root)), stat.st_size, stat.st_mtime_ns))
        identity = hashlib.sha256(json.dumps([str(root), source]).encode()).hexdigest()[:20]
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / f"{root.name}-{identity}.npy"
        if not path.exists():
            print(f"Decoding frame cache: {path}", flush=True)
            with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=f".{root.name}-", delete=False) as file:
                temp = Path(file.name)
            try:
                mapped = np.lib.format.open_memmap(
                    temp, mode="w+", dtype=np.uint8, shape=self._frame_shape()
                )
                self._decode_frames(torch.from_numpy(mapped))
                mapped.flush()
                del mapped
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
        mapped = np.load(path, mmap_mode="c", allow_pickle=False)
        if mapped.shape != self._frame_shape() or mapped.dtype != np.uint8:
            raise ValueError(f"Unexpected frame cache shape or type: {path}")
        print(f"Mapped frame cache: {path}", flush=True)
        return torch.from_numpy(mapped)

    def _decode_frames(self, frames):
        from torchcodec.decoders import VideoDecoder

        key = "observation.images.front"
        meta = self.dataset.meta
        source = self.dataset.hf_dataset.with_format("numpy", columns=["timestamp"])
        videos = defaultdict(list)
        for episode in meta.episodes:
            path = meta.get_video_file_path(episode["episode_index"], key)
            videos[path].append(episode)

        for path, episodes in videos.items():
            decoder = VideoDecoder(str(self.dataset.root / path), num_ffmpeg_threads=1)
            for episode in episodes:
                start, stop = episode["dataset_from_index"], episode["dataset_to_index"]
                timestamps = source[start:stop]["timestamp"] + episode[f"videos/{key}/from_timestamp"]
                indices = np.rint(timestamps * decoder.metadata.average_fps).astype(int).tolist()
                batch = decoder.get_frames_at(indices)
                if np.any(np.abs(batch.pts_seconds.numpy() - timestamps) >= self.dataset.tolerance_s):
                    raise ValueError(f"Video timestamps are out of sync for {path}, episode {episode['episode_index']}")
                frames[start:stop] = batch.data
        return frames

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        if self.actions is not None:
            result = {"action": self.actions[idx]}
            if self.frames is not None:
                result["image"] = self.frames[idx]
            if self.proprio is not None:
                result["proprio"] = self.proprio[idx]
            return result
        sample = self.dataset[idx]
        result = {
            "action": sample["action"].float(),
            "image": sample["observation.images.front"].float(),
        }
        if self.obs_mode == "both":
            result["proprio"] = sample["observation.proprio"].float()
        return result


def compute_proprio_stats(dataset):
    """Покомпонентные среднее и population std по тренировочным кадрам."""
    if isinstance(dataset, EpisodeDataset):
        values = dataset.proprio
        if values is None:
            values = dataset.read_column("observation.proprio")
    else:
        values = torch.stack([dataset[i]["proprio"] for i in range(len(dataset))])
    std, mean = torch.std_mean(values.float(), dim=0, unbiased=False)
    return mean, std


def unpack_batch(batch, device):
    image = batch.get("image")
    proprio = batch.get("proprio")
    if image is not None:
        image = image.to(device, non_blocking=True, memory_format=torch.channels_last)
        if image.dtype == torch.uint8:
            image = image.float().div_(255)
    return (
        image,
        proprio.to(device, non_blocking=True) if proprio is not None else None,
        batch["action"].to(device, non_blocking=True),
    )


@torch.no_grad()
def evaluate(model, eval_loader, criterion, device):
    """Средняя MSE по кадрам, включая неполный последний batch."""
    model.eval()
    total_loss = n_samples = 0
    for batch in eval_loader:
        image, proprio, actions = unpack_batch(batch, device)
        prediction = model(obs=image, proprio=proprio)
        total_loss += criterion(prediction, actions).item() * len(actions)
        n_samples += len(actions)
    return total_loss / n_samples


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    os.replace(temporary, path)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.amp and device != "cuda":
        raise ValueError("--amp requires a GPU")
    print(f"Device: {device} | train: {'BF16 autocast' if args.amp else 'FP32'} | eval: FP32")

    log_dir = Path("logs") / args.exp_name
    ckpt_dir = log_dir / "checkpoints"
    last_path = ckpt_dir / "last.pt"
    run_config = {
        "train_dir": str(Path(args.train_dir).resolve()),
        "eval_dir": str(Path(args.eval_dir).resolve()),
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "amp": args.amp,
        "device": device,
        "obs_mode": args.obs_mode,
        "proprio_encoder_type": args.proprio_encoder_type,
        "num_workers": args.num_workers,
    }
    checkpoint = None
    if args.resume:
        source = last_path if last_path.exists() else ckpt_dir / "best.pt"
        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
        if checkpoint["run_config"] != run_config:
            raise ValueError("Resume configuration differs from the saved training run")
    elif last_path.exists() or (ckpt_dir / "best.pt").exists():
        raise FileExistsError(f"Training checkpoints already exist in {ckpt_dir}; use --resume")

    dataset_args = {
        "obs_mode": args.obs_mode,
        "cache_frames": args.cache_frames,
        "frame_cache_dir": args.frame_cache_dir,
    }
    train_dataset = EpisodeDataset(args.train_dir, **dataset_args)
    eval_dataset = EpisodeDataset(args.eval_dir, **dataset_args)

    use_image = args.obs_mode != "proprio"
    use_proprio = args.obs_mode != "image"
    mean, std = compute_proprio_stats(train_dataset) if use_proprio else (None, None)

    pin = device == "cuda"
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin, drop_last=True,
        generator=generator,
    )
    eval_loader = DataLoader(
        eval_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin,
    )

    model = BCPolicy(
        use_image=use_image, use_proprio=use_proprio,
        proprio_mean=mean, proprio_std=std,
        proprio_encoder_type=args.proprio_encoder_type,
        pretrained=use_image and checkpoint is None,
    ).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    start_epoch = 1
    best_eval_loss = float("inf")
    best_epoch = 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        generator.set_state(checkpoint["loader_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if pin:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
        name, keys, position, has_gaussian, gaussian = checkpoint["numpy_rng"]
        np.random.set_state((name, np.array(keys, dtype=np.uint32), position, has_gaussian, gaussian))
        start_epoch = checkpoint["epoch"] + 1
        best_eval_loss = checkpoint["best_eval_loss"]
        best_epoch = checkpoint["best_epoch"]
        del checkpoint

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nОбучение: {args.exp_name}")
    print(f"  Train: {len(train_dataset)} steps | Eval: {len(eval_dataset)} steps")
    print(f"  Epochs: {start_epoch}–{args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
    print()

    with SummaryWriter(log_dir=log_dir, purge_step=start_epoch if args.resume else None) as writer:
        for epoch in range(start_epoch, args.epochs + 1):
            t0 = time.perf_counter()
            if pin:
                torch.cuda.reset_peak_memory_stats(device)
            model.train()
            train_loss_sum = 0.0
            wait_s = 0.0
            batches = iter(train_loader)
            for _ in range(len(train_loader)):
                wait_start = time.perf_counter()
                batch = next(batches)
                wait_s += time.perf_counter() - wait_start
                obs, proprio, actions = unpack_batch(batch, device)
                train_loss_sum += train_step(model, optimizer, obs, actions, proprio, amp=args.amp)

            train_loss = train_loss_sum / len(train_loader)
            eval_start = time.perf_counter()
            eval_loss = evaluate(model, eval_loader, criterion, device)
            eval_s = time.perf_counter() - eval_start

            improved = eval_loss < best_eval_loss
            if improved:
                best_eval_loss = eval_loss
                best_epoch = epoch

            name, keys, position, has_gaussian, gaussian = np.random.get_state()
            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "eval_loss": eval_loss,
                "train_loss": train_loss,
                "obs_mode": args.obs_mode,
                "proprio_encoder_type": args.proprio_encoder_type,
                "best_eval_loss": best_eval_loss,
                "best_epoch": best_epoch,
                "run_config": run_config,
                "loader_rng": generator.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if pin else None,
                "numpy_rng": (name, keys.tolist(), position, has_gaussian, gaussian),
            }
            writer.add_scalar("train/loss", train_loss, epoch)
            writer.add_scalar("eval/loss", eval_loss, epoch)
            writer.flush()
            if improved:
                save_checkpoint(ckpt_dir / "best.pt", state)
            save_checkpoint(last_path, state)

            elapsed = time.perf_counter() - t0
            rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            gpu = f" | GPU reserved peak {torch.cuda.max_memory_reserved(device) / 2**20:.0f} MiB" if pin else ""
            print(f"Epoch {epoch:3d}/{args.epochs} | "
                  f"train_loss: {train_loss:.6f} | eval_loss: {eval_loss:.6f} | "
                  f"{elapsed:.2f}s | train data wait {wait_s:.2f}s | eval {eval_s:.2f}s | "
                  f"RSS peak {rss_mib:.0f} MiB{gpu}", flush=True)

    print(f"Checkpoint saved: {last_path}")
    print(f"Best checkpoint: {ckpt_dir}/best.pt (epoch {best_epoch}, eval_loss={best_eval_loss:.6f})")


if __name__ == "__main__":
    main()
