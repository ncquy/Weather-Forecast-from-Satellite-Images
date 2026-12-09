# Weather Forecast from Satellite Images

Image-to-scalar regression for the course competition. Given one 256×256 grayscale GOES satellite image, the model estimates `Rain_amount`; submissions are scored by RMSE.

## Current best submitted solution

- **Public leaderboard:** `0.21`.
- **Model:** pretrained ConvNeXt-Tiny with auxiliary prediction heads for rain presence, rainfall rate, and rain coverage.
- **Submission:** [`submission.csv`](submission.csv), 10,993 rows in the competition template order.
- **Submission SHA-256:** `bde2da24927d4c1bed09aa1b496c2881206bbd78a2ff8f947b611aa61d12f5bf`.

The ResNet ensemble scored `0.22` on the public leaderboard. The selected ConvNeXt submission scored `0.21`.

## Repository layout

```text
.
├── README.md
├── docs/
│   ├── data_setup.md
│   ├── environment.md
│   └── experiments.md
├── scripts/
│   ├── evaluate_holdout.py
│   ├── predict_submission.py
│   ├── train_submission.py
│   └── validate_submission.py
├── src/weather_rain/
│   ├── data.py
│   ├── inference.py
│   ├── model.py
│   └── training.py
├── submission.csv
└── data/
```

Competition data and trained checkpoints are not included in Git. Dataset setup is documented in [data setup](docs/data_setup.md); software versions are listed in [reference environment](docs/environment.md).

## Setup

Use Python 3.10 or newer. A CUDA-enabled PyTorch installation is recommended for training.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Training requires a CUDA-enabled PyTorch build compatible with the installed driver. If dependency resolution selects a CPU-only build, install the matching CUDA build before `python -m pip install -e .`.

## Reproduce the selected solution

1. Download and extract the files as described in [data setup](docs/data_setup.md).
2. Re-run the chronological holdout experiment:

   ```bash
   python scripts/evaluate_holdout.py --data-dir data --device cuda:0
   ```

   This groups images by scene prefix and holds out the latest 18% of scenes. The selected multi-task model reached about `0.408` calibrated RMSE on this internal holdout. It is a local estimate; the competition validation labels are hidden.

3. Train on all labeled images and regenerate a submission:

   ```bash
   python scripts/train_submission.py \
     --data-dir data \
     --checkpoint artifacts/checkpoints/convnext_multitask.pt \
     --output submission_reproduced.csv \
     --epochs 4 \
     --batch-size 128 \
     --seed 931 \
     --calibration 0.7475
   ```

   `torchvision` downloads and caches the pretrained ConvNeXt-Tiny weights on the first run. The script writes a checkpoint and a new CSV. The checked-in `submission.csv` received a public score of `0.21`; a fresh run can vary slightly across PyTorch/CUDA versions and hardware.

4. Check submission format and row order:

   ```bash
   python scripts/validate_submission.py submission_reproduced.csv --template data/test.csv
   ```

To regenerate from an existing local checkpoint without training again:

```bash
python scripts/predict_submission.py \
  --data-dir data \
  --checkpoint artifacts/checkpoints/convnext_multitask.pt \
  --output submission_reproduced.csv
```

## Method

The encoder starts from ImageNet-pretrained ConvNeXt-Tiny weights. Grayscale pixels are replicated across three channels and normalized using the pretrained model's input convention. Random horizontal and vertical flips provide training augmentation.

The model has four outputs: scaled rain amount, rain/no-rain logit, standardized `log1p(rainfall_rate_mm_h)`, and standardized `log1p(rain_coverage_pct)`. Its training loss is:

```text
MSE(rain_amount / 10)
+ 0.08 × BCE(rain / no-rain)
+ 0.02 × MSE(log-rate)
+ 0.02 × MSE(log-coverage)
```

At inference, the rain estimate blends the direct amount output with the product of predicted rate and coverage (`70% / 30%`). A scalar calibration factor of `0.7475`, fitted on the chronological holdout, is then applied. More details and comparison scores are in [experiment results](docs/experiments.md).

## Reproducibility notes

- Random seed: `931` for the selected full-data fit.
- Optimizer: AdamW with encoder learning rate `5e-5`, output-head learning rate `5e-4`, weight decay `1e-4`.
- Scheduler: cosine annealing over four epochs.
- Loss, preprocessing, split logic, checkpoint loading, and CSV generation are implemented under `src/weather_rain/`.
- Validation labels are not available locally, so the public leaderboard score cannot be recomputed from the competition files.
