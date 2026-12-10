# Supervised Classification vs Normal-Only Anomaly Detection for Laser-Weld Inspection under Limited Training Data

Code, data partitions and result files for the OCOM5300M research report
*"Comparative Evaluation of Supervised Classification and Normal-Only Anomaly Detection for Laser Welding Visual Quality Inspection under Limited Training Data"* (University of Leeds, 2026).

The study compares a pretrained **ResNet18** classifier (trained on OK and NG images) with **PatchCore** (memory bank built from OK images only) on 800 image-level-labelled laser-weld images, using nested training budgets of 10–280 images per class, five runs per budget, validation-only threshold selection and a locked 120-image test set.

> **Data availability.** The weld images are proprietary to the industrial partner and are **not** included. The repository contains the code, the frozen data partition (file names and labels only), image dimensions and all numerical results, so every table and statistic in the report can be reproduced without the images. Retraining the models requires the images.

## Repository structure

| Path | Content | Report section |
|---|---|---|
| `weld_study.py` | Full experimental pipeline: inventory and quality control, frozen partition and nested budgets, preprocessing, ResNet18 and PatchCore, threshold selection, test evaluation, summary tables | 3.1–3.6, 4.1–4.5 |
| `analysis/extra_analysis.py` | Supplementary statistics: McNemar tests per budget, augmentation paired comparison, error overlap, combined-decision rule, crop-width shortcut checks | 4.2–4.5 |
| `analysis/make_figures.py` | Reproduces Figures 1–8 (SVG and 600-dpi PNG); Figure 2 needs the images | all figures |
| `splits/partition.csv` | Frozen partition: 280 / 60 / 60 images per class (train / validation / test), seed 201944445 | 3.3 |
| `splits/train_order_run0–4.csv` | Seeded training order for each run; budget *k* = first *k* images per class | 3.3 |
| `results/results.csv` | One row per configuration (model × budget × run): metrics, threshold, epochs, timing | 4 |
| `results/predictions.csv` | Per-test-image scores and predictions for every configuration | 4.2–4.5 |
| `results/image_sizes.csv` | Width and height of all 800 images (no pixel data) | 3.2, 4.5 |
| `results/environment.json` | Software versions, GPU, seeds and settings recorded during the run | 4.1 |

## Setup

```bash
pip install -r requirements.txt
```

For GPU training, install `torch` and `torchvision` for your CUDA version from <https://pytorch.org> first. The reported results were produced with Python 3.11.5, PyTorch 2.0.0 (CUDA 11.8) and torchvision 0.15.1 on an NVIDIA Quadro RTX 3000 under Windows 10.

## Reproducing the results

**Without the images** (tables, statistics and Figures 1, 3–8):

```bash
python analysis/extra_analysis.py     # writes analysis/outputs/
python analysis/make_figures.py       # writes analysis/figures/
```

**With the images** (full retraining, about 25 minutes on the GPU above):

1. Place the images in `data/ok/` and `data/ng/` (or set the environment variable `WELD_DATA_DIR`).
2. Copy `splits/` to `outputs/splits/` so that the frozen partition is reused (the code never overwrites an existing partition).
3. Run `python weld_study.py`. The stages to run are selected with `RUN_STAGES` at the top of the file; results are written to `outputs/`.

Seeds are fixed and deterministic cuDNN algorithms are enforced, but GPU results can still differ slightly across hardware and library versions.

## Method summary

* **Preprocessing:** resize to 64 × 640 pixels (the crops are about 10:1 strips), ImageNet normalisation.
* **ResNet18:** ImageNet-pretrained, all layers fine-tuned, Adam (lr 1e-4, weight decay 1e-4), batch 32, early stopping on validation loss (patience 10), checkpoint with best validation F1. Optional augmentation (rotation ±3°, translation 2 %, brightness and contrast ±10 %) for the ablation.
* **PatchCore:** frozen WideResNet-50-2, layer2 + layer3 features with 3 × 3 local averaging, 1,536-dimensional patch embeddings, full memory bank (no coreset), image score = maximum nearest-neighbour patch distance. Implemented directly in PyTorch.
* **Evaluation:** threshold maximising validation F1, single evaluation on the locked test set, NG recall, false acceptance and false rejection rates, precision, F1, AUROC, exact McNemar tests and per-image error analysis.

## Citation

If you use this code, please cite the report above. See `LICENSE` for terms of use.
