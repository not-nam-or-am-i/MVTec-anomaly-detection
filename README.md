# MVTec Anomaly Detection

## Goal

Explore simple baselines for **visual anomaly detection** on the [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) **Bottle** category.

The project compares how well three methods separate defect-free images from defective ones (`broken_large`, `broken_small`, `contamination`) using `train/good` data as the reference.

## Notebooks

| Notebook | Description |
|---|---|
| [`01_baseline_global_residual.ipynb`](01_baseline_global_residual.ipynb) | **Global pixel residual.** Fits a single mean image and per-channel std on `train/good`, then scores each test image with `max(|img - mean| / std)`. |
| [`01_baseline_local_residual.ipynb`](01_baseline_local_residual.ipynb) | **Local tile residual.** Splits images into non-overlapping tiles, fits per-tile mean/std on `train/good`, and computes z-score residuals. |
| [`02_patchcore.ipynb`](02_patchcore.ipynb) | **PatchCore-style feature memory baseline.** Extracts deep patch features with a pretrained Wide-ResNet-50-2 backbone, builds a coreset memory bank, and scores test patches by nearest-neighbor distance. |

## Results

Image-level AUROC on the Bottle test set:

| Method | Image-level AUROC |
|---|---:|
| Global residual | 0.8992 |
| Local residual (`score_max`) | 0.9841 |
| PatchCore | 1.0000 |

The current results show a clear progression: the **global residual** baseline provides reasonable separation but still overlaps with normal images, the **local residual** baseline improves substantially by modeling spatially localized deviations, and **PatchCore** gives the best image-level performance among the three methods.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dataset expected under `data/bottle/` (`train`, `test`, `ground_truth`).
