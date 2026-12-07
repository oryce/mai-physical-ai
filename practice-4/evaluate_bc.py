"""Reevaluate a saved BC checkpoint on the complete fixed eval split in FP32."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from inference import load_bc_policy
from train_bc import EpisodeDataset, evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--eval-dir", default="dataset/eval")
    parser.add_argument("--frame-cache-dir", default=Path("../frame-cache"), type=Path)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = parser.parse_args()
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model = load_bc_policy(str(args.checkpoint), args.device).to(memory_format=torch.channels_last)
    dataset = EpisodeDataset(args.eval_dir, obs_mode=state.get("obs_mode", "image"),
                             frame_cache_dir=args.frame_cache_dir)
    batches = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0,
                         pin_memory=args.device == "cuda")
    loss = evaluate(model, batches, torch.nn.MSELoss(), args.device)
    print(f"FP32 eval MSE: {loss:.8f} on {len(dataset)} frames; "
          f"epoch={state.get('epoch')}; checkpoint eval={state.get('eval_loss')}")


if __name__ == "__main__":
    main()
