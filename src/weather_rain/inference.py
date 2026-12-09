"""Checkpoint loading and submission prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import RainImageDataset, TargetStats
from .model import ConvNeXtRainModel, competition_prediction


def amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return torch.float16


@torch.inference_mode()
def predict_names(
    model: ConvNeXtRainModel,
    names: list[str],
    image_root: Path,
    stats: TargetStats,
    *,
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 8,
) -> np.ndarray:
    model.eval()
    loader = DataLoader(
        RainImageDataset(names, image_root),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    outputs = []
    dtype = amp_dtype(device)
    for images in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            prediction = model(images)
        outputs.append(prediction.float().cpu().numpy())
    decoded = np.concatenate(outputs)
    return competition_prediction(decoded, stats)


def load_checkpoint(path: Path, *, device: torch.device) -> tuple[ConvNeXtRainModel, TargetStats, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = ConvNeXtRainModel(pretrained=False)
    model.load_state_dict(checkpoint["state"])
    model.to(device)
    stats = TargetStats.from_value(checkpoint["stats"])
    return model, stats, checkpoint


def create_submission(
    model: ConvNeXtRainModel,
    stats: TargetStats,
    template_path: Path,
    image_root: Path,
    output_path: Path,
    *,
    calibration: float = 0.7475,
    device: torch.device,
    num_workers: int = 8,
) -> pd.DataFrame:
    template = pd.read_csv(template_path)
    if "Image" not in template.columns:
        raise ValueError("Submission template must contain an 'Image' column")
    prediction = predict_names(
        model,
        template["Image"].astype(str).tolist(),
        image_root,
        stats,
        device=device,
        num_workers=num_workers,
    )
    result = pd.DataFrame({"Image": template["Image"], "Rain_amount": np.maximum(prediction * calibration, 0.0)})
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, float_format="%.8f")
    return result
