#!/usr/bin/env python
"""Generate a competition submission from a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from weather_rain.inference import create_submission, load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/checkpoints/convnext_multitask.pt"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--calibration", type=float, default=None)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    device = torch.device(args.device)
    model, stats, checkpoint = load_checkpoint(args.checkpoint, device=device)
    calibration = args.calibration
    if calibration is None:
        calibration = float(checkpoint.get("submission_calibration", 0.7475))
    result = create_submission(
        model,
        stats,
        args.data_dir / "test.csv",
        args.data_dir / "images",
        args.output,
        calibration=calibration,
        device=device,
        num_workers=args.num_workers,
    )
    print(f"Saved {len(result)} predictions to {args.output} (calibration={calibration:.5f})")


if __name__ == "__main__":
    main()
