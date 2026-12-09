"""Dataset loading, target transforms, and image preprocessing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import random
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


@dataclass(frozen=True)
class TargetStats:
    rate_mean: float
    rate_std: float
    coverage_mean: float
    coverage_std: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_value(cls, value: "TargetStats | dict | Sequence[float]") -> "TargetStats":
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls(**value)
        return cls(*map(float, value))


def target_stats(frame: pd.DataFrame) -> TargetStats:
    rate = np.log1p(frame["rainfall_rate_mm_h"].to_numpy(dtype=np.float64))
    coverage = np.log1p(frame["rain_coverage_pct"].to_numpy(dtype=np.float64))
    return TargetStats(
        rate_mean=float(rate.mean()),
        rate_std=float(rate.std() + 1e-6),
        coverage_mean=float(coverage.mean()),
        coverage_std=float(coverage.std() + 1e-6),
    )


def preprocess_image(path: Path, *, augment: bool = False) -> torch.Tensor:
    image = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    if augment:
        if random.random() < 0.5:
            image = image[:, ::-1]
        if random.random() < 0.5:
            image = image[::-1, :]
    image = np.ascontiguousarray(image[None].repeat(3, axis=0))
    image = (image - 0.449) / 0.226
    return torch.from_numpy(image)


def locate_image(image_root: Path, name: str) -> Path:
    for split in ("validation", "test", "training"):
        path = image_root / split / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"Image not found in training/validation/test: {name}")


class RainTrainDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_root: Path, stats: TargetStats, augment: bool):
        self.frame = frame.reset_index(drop=True)
        self.image_root = Path(image_root)
        self.stats = stats
        self.augment = augment

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image = preprocess_image(self.image_root / "training" / row.image, augment=self.augment)
        rate_log = (np.log1p(row.rainfall_rate_mm_h) - self.stats.rate_mean) / self.stats.rate_std
        coverage_log = (np.log1p(row.rain_coverage_pct) - self.stats.coverage_mean) / self.stats.coverage_std
        target = torch.tensor(
            [row.rain_amount / 10.0, float(row.rain), rate_log, coverage_log], dtype=torch.float32
        )
        return image, target


class RainImageDataset(Dataset):
    def __init__(self, names: Sequence[str], image_root: Path):
        self.names = list(names)
        self.image_root = Path(image_root)

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> torch.Tensor:
        return preprocess_image(locate_image(self.image_root, self.names[index]))
