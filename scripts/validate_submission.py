#!/usr/bin/env python
"""Check submission columns, row order, missing values, and nonnegative outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path, nargs="?", default=Path("submission.csv"))
    parser.add_argument("--template", type=Path, default=Path("data/test.csv"))
    args = parser.parse_args()

    submission = pd.read_csv(args.submission)
    template = pd.read_csv(args.template)
    expected = ["Image", "Rain_amount"]
    if submission.columns.tolist() != expected:
        raise SystemExit(f"Expected columns {expected}, got {submission.columns.tolist()}")
    if not submission["Image"].equals(template["Image"]):
        raise SystemExit("Image rows or order do not match the template")
    if submission.isna().any().any():
        raise SystemExit("Submission contains missing values")
    if not np.isfinite(submission["Rain_amount"].to_numpy(dtype=np.float64)).all():
        raise SystemExit("Rain_amount contains non-finite values")
    if (submission["Rain_amount"] < 0).any():
        raise SystemExit("Rain_amount contains negative values")
    print(f"OK: {len(submission)} rows, correct columns/order, all predictions finite and nonnegative")


if __name__ == "__main__":
    main()
