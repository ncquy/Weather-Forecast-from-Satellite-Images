"""Training and chronological validation for the reference ConvNeXt solution."""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import RainImageDataset, RainTrainDataset, TargetStats, target_stats
from .inference import amp_dtype
from .model import ConvNeXtRainModel, competition_prediction


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def chronological_scene_split(frame: pd.DataFrame, train_fraction: float = 0.82):
    """Hold out the latest scene IDs to better mimic the unseen time period."""
    data = frame.copy()
    data["scene"] = data["image"].astype(str).str.split("_").str[0]
    scenes = sorted(data["scene"].unique())
    split_at = int(len(scenes) * train_fraction)
    fit_scenes = set(scenes[:split_at])
    fit = data[data["scene"].isin(fit_scenes)].drop(columns="scene").copy()
    holdout = data[~data["scene"].isin(fit_scenes)].drop(columns="scene").copy()
    return fit, holdout


def calibration_scale(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = np.maximum(np.asarray(prediction, dtype=np.float64), 0.0)
    target = np.asarray(target, dtype=np.float64)
    denominator = np.sum((prediction - prediction.mean()) ** 2)
    if denominator <= 1e-12:
        return 1.0
    return float(np.sum((prediction - prediction.mean()) * (target - target.mean())) / denominator)


@torch.inference_mode()
def _predict_frame(model, frame, image_root, stats, device, batch_size, num_workers):
    model.eval()
    loader = DataLoader(
        RainImageDataset(frame["image"].astype(str).tolist(), image_root),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    output = []
    dtype = amp_dtype(device)
    for images in loader:
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            logits = model(images.to(device, non_blocking=True))
        output.append(logits.float().cpu().numpy())
    return competition_prediction(np.concatenate(output), stats)


def fit_model(
    train_frame: pd.DataFrame,
    image_root: Path,
    *,
    epochs: int = 4,
    batch_size: int = 128,
    num_workers: int = 12,
    seed: int = 931,
    validation_frame: pd.DataFrame | None = None,
    pretrained: bool = True,
    device: torch.device | None = None,
):
    """Fit the model; with validation data, return the best calibrated checkpoint."""
    seed_everything(seed)
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    stats = target_stats(train_frame)
    dataset = RainTrainDataset(train_frame, image_root, stats, augment=True)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    model = ConvNeXtRainModel(pretrained=pretrained).to(device)
    head = list(model.base.classifier[2].parameters())
    head_ids = {id(parameter) for parameter in head}
    body = [parameter for parameter in model.parameters() if id(parameter) not in head_ids]
    optimizer = torch.optim.AdamW(
        [{"params": body, "lr": 5e-5}, {"params": head, "lr": 5e-4}],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(len(loader) * epochs, 1), eta_min=1e-6
    )
    dtype = amp_dtype(device)
    use_scaler = device.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler, init_scale=1024.0)
    best_rmse = float("inf")
    best_scale = 1.0
    best_state = None
    started = time.time()

    for epoch in range(epochs):
        model.train()
        losses = []
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                outputs = model(images)
                loss = nn.functional.mse_loss(outputs[:, 0].float(), targets[:, 0])
                loss = loss + 0.08 * nn.functional.binary_cross_entropy_with_logits(
                    outputs[:, 1].float(), targets[:, 1]
                )
                loss = loss + 0.02 * nn.functional.mse_loss(outputs[:, 2].float(), targets[:, 2])
                loss = loss + 0.02 * nn.functional.mse_loss(outputs[:, 3].float(), targets[:, 3])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(float(loss.detach()))

        message = f"epoch {epoch + 1}/{epochs} train_loss={np.mean(losses):.5f}"
        if validation_frame is not None:
            prediction = _predict_frame(
                model, validation_frame, image_root, stats, device, batch_size, num_workers
            )
            target = validation_frame["rain_amount"].to_numpy(dtype=np.float64)
            scale = calibration_scale(prediction, target)
            score = float(np.sqrt(np.mean((np.maximum(prediction * scale, 0.0) - target) ** 2)))
            message += f" holdout_RMSE={score:.6f} calibration={scale:.5f}"
            if score < best_rmse:
                best_rmse = score
                best_scale = scale
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(f"{message} elapsed={time.time() - started:.0f}s", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, stats, {"best_holdout_rmse": best_rmse, "calibration": best_scale, "seed": seed, "epochs": epochs}


def save_checkpoint(model, stats: TargetStats, metadata: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "stats": stats.to_dict(), **metadata}, path)
