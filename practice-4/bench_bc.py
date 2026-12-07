"""Measure short BC throughput on actual LeRobot frames; save no model weights."""
import argparse
import time

import torch
from torch.utils.data import DataLoader, Subset

from model import BCPolicy
from train_bc import EpisodeDataset, compute_proprio_stats, train_step, unpack_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", default="dataset/train_10k")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--mode", choices=["image", "both", "proprio"], default="both")
    parser.add_argument("--encoder", choices=["identity", "mlp"], default="mlp")
    parser.add_argument("--device", choices=["cpu", "rx9070xt"], default="rx9070xt")
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    if args.device == "rx9070xt":
        devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
        matches = [i for i, props in enumerate(devices)
                   if props.gcnArchName.split(":")[0] == "gfx1201"]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one gfx1201 device, found {matches}; visible devices={devices}")
        device = torch.device("cuda", matches[0])
        print(f"GPU: {device} {devices[matches[0]]}. Free and total VRAM: {torch.cuda.mem_get_info(device)}")
    else:
        device = torch.device("cpu")
    if args.amp and device.type != "cuda":
        parser.error("--amp requires the GPU")

    start = time.perf_counter()
    dataset = EpisodeDataset(args.train_dir, "proprio")
    use_image = args.mode != "proprio"
    use_proprio = args.mode != "image"
    mean, std = compute_proprio_stats(dataset) if use_proprio else (None, None)
    if not use_proprio:
        dataset.proprio = None
    count = min(len(dataset), 2048)
    if count < 64 or args.warmup < 1 or args.steps < 1:
        parser.error("Provide at least 64 frames and positive step counts")
    if use_image:
        from torchcodec.decoders import VideoDecoder

        ds = dataset.dataset
        image_key = "observation.images.front"
        frames = torch.empty((count, 3, 84, 84), dtype=torch.uint8)
        decoders = {}
        for episode in ds.meta.episodes:
            first = episode["dataset_from_index"]
            if first >= count:
                break
            last = min(count, episode["dataset_to_index"])
            path = ds.meta.get_video_file_path(episode["episode_index"], image_key)
            if path not in decoders:
                decoders[path] = VideoDecoder(str(ds.root / path), num_ffmpeg_threads=1)
            decoder = decoders[path]
            offset = round(episode[f"videos/{image_key}/from_timestamp"] * ds.fps)
            frames[first:last] = decoder.get_frames_at(list(range(offset, offset + last - first))).data
        dataset.frames = frames

    print(f"Loaded bench inputs: {count} / {len(dataset)} frames in {time.perf_counter() - start:.2f} s")
    model = BCPolicy(
        use_image=use_image, use_proprio=use_proprio, proprio_mean=mean, proprio_std=std,
        proprio_encoder_type=args.encoder, pretrained=use_image,
    ).to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    loader = DataLoader(
        Subset(dataset, range(count)), batch_size=64, shuffle=True, drop_last=True,
        generator=torch.Generator().manual_seed(42), pin_memory=device.type == "cuda",
    )
    batches = iter(loader)
    for i in range(args.warmup + args.steps):
        if i == args.warmup:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
        batch = next(batches, None)
        if batch is None:
            batches = iter(loader)
            batch = next(batches)
        image, proprio, action = unpack_batch(batch, device)
        loss = train_step(model, opt, image, action, proprio, amp=args.amp)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        print("GPU peak allocated/reserved bytes:",
              torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device))
    elapsed = time.perf_counter() - start
    rate = args.steps * 64 / elapsed
    print(f"{args.mode}/{args.encoder} {device}, BF16={args.amp}: {rate:.1f} frames/s; "
          f"{args.steps} batches in {elapsed:.2f} s, final bench loss={loss:.6f}")
    print(f"Train-only extrapolation for 100 epochs: {100 * (len(dataset) // 64) * 64 / rate / 3600:.2f} h")


if __name__ == "__main__":
    main()
