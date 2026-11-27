# MVTec Anomaly Detection

## Goal

Explore simple, training-free baselines for **visual anomaly detection** on the [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) **Bottle** category.

The project compares how well classical residual methods can separate defect-free images from defective ones (`broken_large`, `broken_small`, `contamination`) using only statistics estimated from `train/good` images — no deep learning.

## Notebooks

| Notebook | Description |
|---|---|
| [`01_baseline_global_residual.ipynb`](01_baseline_global_residual.ipynb) | **Global pixel residual.** Fits a single mean image and per-channel std on `train/good`, then scores each test image with `max(|img − mean| / std)`. Inspects data, residual maps, and score histograms across test splits. |
| [`01_baseline_local_residual.ipynb`](01_baseline_local_residual.ipynb) | **Local tile residual.** Splits images into non-overlapping tiles, fits per-tile mean/std on `train/good`, and computes z-score residuals. Builds anomaly heatmaps and summarizes image-level scores by subset — more sensitive to localized defects than the global baseline. |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dataset expected under `data/bottle/` (train / test / ground_truth).
