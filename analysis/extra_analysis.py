"""
Supplementary analysis for the paper (Sections 4.2-4.5).

Reads only the released result files (no images needed):
  results/results.csv, results/predictions.csv, results/image_sizes.csv
and writes tables to analysis/outputs/ plus a plain-text summary.

It reproduces:
  * mean +/- SD of every metric per model and budget
  * exact McNemar tests (ResNet18 vs PatchCore) per budget and run
  * ResNet18 with vs without augmentation (paired AUROC differences)
  * full-budget error analysis (shared / model-specific / consistent errors)
  * the "either model flags NG" combination (exploratory)
  * the crop-width shortcut checks (width-only accuracy, narrow/wide error rates,
    AUROC on wide crops only, score-width correlation)

Usage:  python analysis/extra_analysis.py
"""
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)
NARROW_MAX = 388          # crops narrower than 389 px are "narrow" (best width-only threshold)
FULL = 280
lines = []


def log(text=""):
    print(text)
    lines.append(text)


def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


res = pd.read_csv(RES / "results.csv")
pred = pd.read_csv(RES / "predictions.csv")
sizes = pd.read_csv(RES / "image_sizes.csv")
pred["width"] = pred.file.map(sizes.set_index("file").width)

# ---------------------------------------------------------------- 1. summary per model and budget
metrics = ["ng_recall", "false_acceptance_rate", "false_rejection_rate", "precision", "f1",
           "auroc", "fn", "fp", "epochs", "fit_time_s", "infer_s_per_image"]
g = res.groupby(["model", "budget"])[metrics]
summary = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd")).reset_index()
summary.to_csv(OUT / "summary_by_model_budget.csv", index=False)
log("== AUROC (mean +/- SD) by budget ==")
for m in ["resnet18", "patchcore", "resnet18_aug"]:
    d = summary[summary.model == m]
    log(f"{m:13s} " + "  ".join(f"{b}:{a:.3f}±{s:.3f}" for b, a, s in zip(d.budget, d.auroc_mean, d.auroc_sd.fillna(0))))
log()

# ---------------------------------------------------------------- 2. McNemar ResNet18 vs PatchCore
w = pred[pred.model.isin(["resnet18", "patchcore"])].pivot_table(
    index=["budget", "run", "file", "label"], columns="model", values="pred").reset_index()
w["r_ok"] = w.resnet18 == w.label
w["p_ok"] = w.patchcore == w.label
rows = []
for (b, run), grp in w.groupby(["budget", "run"]):
    x, y = int((grp.r_ok & ~grp.p_ok).sum()), int((~grp.r_ok & grp.p_ok).sum())
    rows.append(dict(budget=b, run=run, resnet_right_patchcore_wrong=x,
                     resnet_wrong_patchcore_right=y, p_value=mcnemar_exact(x, y)))
mc = pd.DataFrame(rows)
mc.to_csv(OUT / "mcnemar_resnet_vs_patchcore.csv", index=False)
log("== McNemar ResNet18 vs PatchCore ==")
for b, grp in mc.groupby("budget"):
    log(f"budget {b:3d}: p = {grp.p_value.min():.3f}-{grp.p_value.max():.3f}, "
        f"runs with p<0.05: {(grp.p_value < 0.05).sum()}/5")
log()

# ---------------------------------------------------------------- 3. augmentation ablation
a = res[res.model.isin(["resnet18", "resnet18_aug"])].pivot_table(index=["budget", "run"], columns="model", values="auroc")
a["diff"] = a.resnet18_aug - a.resnet18
aug = a.groupby("budget")["diff"].agg(mean_auroc_change="mean", runs_lower=lambda s: int((s < 0).sum()))
aug.to_csv(OUT / "augmentation_paired_auroc.csv")
log("== Augmentation: change in AUROC (aug - no aug) ==")
log(aug.round(3).to_string())
log()

# ---------------------------------------------------------------- 4. error analysis at full budget
f = pred[(pred.budget == FULL) & pred.model.isin(["resnet18", "patchcore"])].copy()
f["wrong"] = (f.pred != f.label).astype(int)
err = f.pivot_table(index=["file", "label", "width"], columns="model", values="wrong",
                    aggfunc="sum", fill_value=0).reset_index()
err.columns.name = None
err = err[(err.resnet18 > 0) | (err.patchcore > 0)].copy()
err["category"] = np.where((err.resnet18 > 0) & (err.patchcore > 0), "shared",
                           np.where(err.resnet18 > 0, "ResNet18 only", "PatchCore only"))
err.sort_values(["category", "file"]).to_csv(OUT / "error_analysis_full_budget.csv", index=False)
log(f"== Error analysis at budget {FULL} ==")
for cat, grp in err.groupby("category"):
    log(f"{cat:15s} images {len(grp):2d} (NG {int((grp.label == 1).sum())} / OK {int((grp.label == 0).sum())}), "
        f"consistent ResNet18 {int((grp.resnet18 >= 4).sum())}, consistent PatchCore {int((grp.patchcore >= 4).sum())}")
log(f"total {len(err)}; consistently wrong: ResNet18 {int((err.resnet18 >= 4).sum())}, PatchCore {int((err.patchcore >= 4).sum())}")
log()

# ---------------------------------------------------------------- 5. combined rule (exploratory)
log("== Either model flags NG (exploratory, full budget) ==")
for run, grp in w[w.budget == FULL].groupby("run"):
    flag = (grp.resnet18 == 1) | (grp.patchcore == 1)
    log(f"run {run}: released NG {int((~flag & (grp.label == 1)).sum())}, rejected OK {int((flag & (grp.label == 0)).sum())}")
log()

# ---------------------------------------------------------------- 6. crop-width shortcut
log("== Crop-width shortcut ==")
best = (0, None)
for t in sorted(sizes.width.unique()):                     # first (smallest) best threshold
    acc = ((sizes.width >= t) == (sizes.label == 1)).mean()
    if acc > best[0]:
        best = (acc, t)
log(f"width-only rule (NG if width >= {best[1]} px) accuracy on all 800 images: {best[0]:.1%}")
test = pred.drop_duplicates("file")
test = test[test.file.isin(f.file)]
log(f"test set: narrow OK {int(((test.width <= NARROW_MAX) & (test.label == 0)).sum())}, "
    f"narrow NG {int(((test.width <= NARROW_MAX) & (test.label == 1)).sum())}")
f["narrow"] = f.width <= NARROW_MAX
rate = f.groupby(["model", "label", "narrow"]).wrong.mean().unstack()
rate.to_csv(OUT / "error_rate_by_crop_group.csv")
log("error rate by model / label / narrow crop:\n" + rate.round(3).to_string())
for m in ["resnet18", "resnet18_aug", "patchcore"]:
    q = pred[(pred.budget == FULL) & (pred.model == m)]
    all_auc = np.mean([roc_auc_score(g.label, g.score) for _, g in q.groupby("run")])
    wide = q[q.width > NARROW_MAX]
    wide_auc = np.mean([roc_auc_score(g.label, g.score) for _, g in wide.groupby("run")])
    ok = q[q.label == 0]
    log(f"{m:13s} AUROC all {all_auc:.3f} | wide crops only {wide_auc:.3f} | "
        f"corr(score, width) among OK {np.corrcoef(ok.score, ok.width)[0, 1]:.2f}")

(OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
print(f"\nWritten to {OUT}")
