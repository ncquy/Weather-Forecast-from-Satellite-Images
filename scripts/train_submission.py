#!/usr/bin/env python
"""Train the reference model on all labeled images and write submission.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from weather_rain.inference import create_submission
from weather_rain.training import fit_model, save_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/checkpoints/convnext_multitask.pt"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=931)
    parser.add_argument("--calibration", type=float, default=0.7475)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    train_csv = args.data_dir / "train.csv"
    template_csv = args.data_dir / "test.csv"
    image_root = args.data_dir / "images"
    train_frame = pd.read_csv(train_csv)
    model, stats, metadata = fit_model(
        train_frame,
        image_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        pretrained=True,
        device=torch.device(args.device),
    )
    metadata["submission_calibration"] = args.calibration
    metadata["architecture"] = "convnext_tiny_multitask"
    save_checkpoint(model, stats, metadata, args.checkpoint)
    result = create_submission(
        model,
        stats,
        template_csv,
        image_root,
        args.output,
        calibration=args.calibration,
        device=torch.device(args.device),
        num_workers=args.num_workers,
    )
    print(f"Saved checkpoint: {args.checkpoint}")
    print(f"Saved {len(result)} predictions: {args.output}")
    print(result["Rain_amount"].describe().to_string())


if __name__ == "__main__":
    main()
