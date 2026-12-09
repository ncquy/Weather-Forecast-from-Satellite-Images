# Experiment results

## Evaluation design

Local model comparisons use one chronological scene holdout. A scene is the filename prefix before `_r..._c...`; scenes are sorted, the first 82% are used for fitting, and the latest 18% are held out. This better resembles future unseen scenes than a random image split. Predictions are calibrated by fitting a scalar on the holdout, so local calibrated scores are model-selection estimates and are not directly interchangeable with leaderboard scores.

## Results

| Model | Local calibrated RMSE | Public leaderboard RMSE | Outcome |
|---|---:|---:|---|
| Zero prediction | 0.826 | — | Local baseline |
| ResNet18, direct amount | 0.539 | — | Initial baseline |
| HistGradientBoosting on image features | 0.608–0.627 | — | Did not improve on the CNN |
| ConvNeXt-Tiny single-task | 0.417 | — | Useful neural baseline |
| ConvNeXt-Tiny multi-task | 0.408 | **0.21** | Selected submitted solution |
| ConvNeXt ensemble | 0.401 | — | Local improvement, not selected |
| ResNet18 multi-task ensemble | 0.342 | 0.22 | Later submission; lower local RMSE but worse public score |

The multi-task labels help because `rain_amount` is approximately `rainfall_rate_mm_h × rain_coverage_pct` in the supplied data (differences are only CSV rounding). The ResNet ensemble had a lower local RMSE but a higher public leaderboard RMSE than the ConvNeXt submission.

## Final artifact

`submission.csv` is restored to the ConvNeXt multi-task submission reported at `0.21`. It has 10,993 rows, matches the template order, has no missing predictions, and contains no negative values. Its SHA-256 is:

```text
bde2da24927d4c1bed09aa1b496c2881206bbd78a2ff8f947b611aa61d12f5bf
```

The model checkpoint used to reproduce its predictions is kept locally at `artifacts/checkpoints/convnext_multitask_full4.pt` and is excluded from Git because it exceeds GitHub's ordinary file-size limit. The source code and training instructions are included so it can be rebuilt from the data and cached/downloaded pretrained weights.
