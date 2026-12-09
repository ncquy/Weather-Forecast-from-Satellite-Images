#!/usr/bin/env python
"""Reproduce a chronological scene holdout RMSE estimate."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from weather_rain.training import chronological_scene_split, fit_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=931)
    parser.add_argument("--train-fraction", type=float, default=0.82)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    frame = pd.read_csv(args.data_dir / "train.csv")
    fit, holdout = chronological_scene_split(frame, train_fraction=args.train_fraction)
    _, _, result = fit_model(
        fit,
        args.data_dir / "images",
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        validation_frame=holdout,
        device=torch.device(args.device),
    )
    print(f"Best temporal holdout RMSE: {result['best_holdout_rmse']:.6f}")
    print(f"Holdout calibration: {result['calibration']:.6f}")


if __name__ == "__main__":
    main()
