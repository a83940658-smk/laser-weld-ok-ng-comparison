"""
Laser-weld OK/NG study: ResNet18 (supervised) vs PatchCore (normal-only)
One-file version of the seven-stage framework in Section 3.1.

Usage:
  1. pip install -r requirements.txt
     (for GPU, install torch/torchvision from https://pytorch.org for your CUDA version)
  2. Put the images in ./data/ok and ./data/ng (not included: proprietary data).
  3. Choose the stages in RUN_STAGES and run:  python weld_study.py

The frozen partition used in the paper is provided in ./splits. Copy it to
outputs/splits before running the "train" stage to reuse exactly the same split
(stage_split() never overwrites an existing partition).

Outputs go to the folder "outputs" next to this file.
"""
import copy
import csv
import hashlib
import json
import os
import platform
import random
import statistics
import time
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import (ResNet18_Weights, Wide_ResNet50_2_Weights, resnet18,
                                wide_resnet50_2)

# =====================================================================================
# CONFIGURATION
# =====================================================================================
# Which stages to run. Run "inventory" first and read outputs/qc_summary.txt before training.
RUN_STAGES = ["inventory", "split", "train", "summary"]
# Restrict training for a quick first test, e.g. MODELS = ["patchcore"], BUDGETS_TO_RUN = [10, 280]
MODELS = ["resnet18", "resnet18_aug", "patchcore"]

# Folder with the two class sub-folders "ok" and "ng". The images are proprietary and are
# NOT part of this repository; place them in ./data (or set the WELD_DATA_DIR variable).
DATA_DIR = Path(os.environ.get("WELD_DATA_DIR", Path(__file__).resolve().parent / "data"))
OUT_DIR = Path(os.environ.get("WELD_OUT_DIR", Path(__file__).resolve().parent / "outputs"))
SPLIT_DIR = OUT_DIR / "splits"
REPORT_DIR = OUT_DIR / "report"

CLASSES = {"ok": 0, "ng": 1}                 # NG is the positive class
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

BASE_SEED = 201944445                        # fixed seed for the frozen partition
N_RUNS = int(os.environ.get("WELD_N_RUNS", 5))
RUN_SEEDS = [BASE_SEED + 1000 * (i + 1) for i in range(N_RUNS)]
SPLIT_PER_CLASS = {"train": int(os.environ.get("WELD_N_TRAIN", 280)),
                   "val": int(os.environ.get("WELD_N_VAL", 60)),
                   "test": int(os.environ.get("WELD_N_TEST", 60))}
BUDGETS = [int(b) for b in os.environ.get("WELD_BUDGETS", "10,20,40,80,160,280").split(",")]
BUDGETS_TO_RUN = BUDGETS                     # change to a subset for a quick test

# Images are thin strips (~310-415 x 30-43 px, ~10:1); a 1:10 canvas avoids squeezing them.
IMG_H, IMG_W = 64, 640
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# On a 1:10 strip, 3 degrees shifts the ends by ~17 px of 64 px height; consider 1.0.
AUG = dict(rotate_deg=3.0, translate=0.02, brightness=0.10, contrast=0.10)

PRETRAINED = os.environ.get("WELD_PRETRAINED", "1") == "1"
RESNET = dict(lr=1e-4, weight_decay=1e-4, batch_size=32,
              max_epochs=int(os.environ.get("WELD_MAX_EPOCHS", 100)), patience=10)
PATCHCORE = dict(local_kernel=3, batch_size=8, memory_chunk=32768)
NUM_WORKERS = 0                              # safest on Windows

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================================================
# STAGE 1 - INVENTORY AND QUALITY CONTROL
# =====================================================================================
def describe(values):
    values = sorted(values)
    q = statistics.quantiles(values, n=4) if len(values) > 1 else [values[0]] * 3
    return f"min {values[0]}, Q1 {q[0]:.0f}, median {q[1]:.0f}, Q3 {q[2]:.0f}, max {values[-1]}"


def stage_inventory():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for cls, label in CLASSES.items():
        folder = DATA_DIR / cls
        if not folder.is_dir():
            raise SystemExit(f"Missing class folder: {folder}")
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            rec = dict(file=f"{cls}/{p.name}", cls=cls, label=label, width="", height="",
                       mode="", md5="", include=1, issue="")
            try:
                with Image.open(p) as im:
                    im.load()
                    rec.update(width=im.width, height=im.height, mode=im.mode)
                rec["md5"] = hashlib.md5(p.read_bytes()).hexdigest()
            except Exception as exc:
                rec.update(include=0, issue=f"unreadable: {exc}")
            rows.append(rec)

    # duplicates: same class -> keep first; across classes -> label conflict, drop all
    by_hash = defaultdict(list)
    for r in rows:
        if r["md5"]:
            by_hash[r["md5"]].append(r)
    for group in by_hash.values():
        if len(group) > 1:
            if len({r["cls"] for r in group}) > 1:
                for r in group:
                    r.update(include=0, issue="identical image in both classes")
            else:
                for r in group[1:]:
                    r.update(include=0, issue=f"duplicate of {group[0]['file']}")

    with open(OUT_DIR / "inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [f"Data folder: {DATA_DIR}", ""]
    for cls in CLASSES:
        rs = [r for r in rows if r["cls"] == cls]
        ok = [r for r in rs if r["width"] != ""]
        lines.append(f"[{cls}] files: {len(rs)}, readable: {len(ok)}, "
                     f"included: {sum(r['include'] for r in rs)}")
        if ok:
            lines.append(f"  width : {describe([r['width'] for r in ok])}")
            lines.append(f"  height: {describe([r['height'] for r in ok])}")
            lines.append(f"  aspect: {describe([round(r['width'] / r['height'], 1) for r in ok])}")
            lines.append(f"  colour modes: {dict(Counter(r['mode'] for r in ok))}")
            bands = Counter(f"{(r['width'] // 50) * 50}-{(r['width'] // 50) * 50 + 49}px" for r in ok)
            lines.append(f"  width bands: {dict(sorted(bands.items()))}")
        lines.append("")

    # shortcut check: can image width alone separate OK from NG?
    sized = [(r["width"], r["label"]) for r in rows if r["width"] != "" and r["include"]]
    best_acc, best_t = 0.0, None
    for t in sorted({w for w, _ in sized}):
        for ng_if_wider in (True, False):
            acc = sum(((w >= t) if ng_if_wider else (w < t)) == (l == 1) for w, l in sized) / len(sized)
            if acc > best_acc:
                best_acc, best_t = acc, t
    lines.append(f"Width-only shortcut: best width threshold ({best_t}px) classifies "
                 f"{best_acc:.1%} of images correctly (50% = no shortcut).")
    issues = [r for r in rows if r["issue"]]
    lines.append(f"Flagged files: {len(issues)}")
    lines += [f"  {r['file']}: {r['issue']}" for r in issues]
    text = "\n".join(lines)
    (OUT_DIR / "qc_summary.txt").write_text(text, encoding="utf-8")
    print(text)


# =====================================================================================
# STAGE 2 - FROZEN STRATIFIED PARTITION AND NESTED TRAINING BUDGETS
# =====================================================================================
def stage_split(force=False):
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    part_path = SPLIT_DIR / "partition.csv"
    if part_path.exists() and not force:
        print(f"{part_path} exists and is frozen (call stage_split(force=True) to rebuild).")
    else:
        with open(OUT_DIR / "inventory.csv", encoding="utf-8") as f:
            inv = [r for r in csv.DictReader(f) if r["include"] == "1"]
        rng = random.Random(BASE_SEED)
        need = sum(SPLIT_PER_CLASS.values())
        out = []
        for cls, label in CLASSES.items():
            files = sorted(r["file"] for r in inv if r["cls"] == cls)
            if len(files) < need:
                raise SystemExit(f"{cls}: {len(files)} images, but the split needs {need}")
            rng.shuffle(files)
            start = 0
            for split, n in SPLIT_PER_CLASS.items():
                out += [dict(file=fn, label=label, split=split) for fn in files[start:start + n]]
                start += n
        with open(part_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["file", "label", "split"])
            w.writeheader()
            w.writerows(out)
    print(f"Partition version (sha256): {hashlib.sha256(part_path.read_bytes()).hexdigest()[:12]}")

    with open(part_path, encoding="utf-8") as f:
        part = list(csv.DictReader(f))
    train = [r for r in part if r["split"] == "train"]
    # one seeded order per run; budget k = first k per class -> nested subsets
    for i, seed in enumerate(RUN_SEEDS):
        rng = random.Random(seed)
        out = []
        for label in sorted({r["label"] for r in train}):
            files = sorted(r["file"] for r in train if r["label"] == label)
            rng.shuffle(files)
            out += [dict(file=fn, label=label, rank=k) for k, fn in enumerate(files)]
        with open(SPLIT_DIR / f"train_order_run{i}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["file", "label", "rank"])
            w.writeheader()
            w.writerows(out)
    for split in SPLIT_PER_CLASS:
        n = [sum(1 for r in part if r["split"] == split and r["label"] == str(l)) for l in CLASSES.values()]
        print(f"  {split:5s}: OK {n[0]}, NG {n[1]}")


# =====================================================================================
# SHARED: DATA, PREPROCESSING, SEEDING, THRESHOLD, METRICS
# =====================================================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split_items(split):
    rows = _read(SPLIT_DIR / "partition.csv")
    return sorted((r["file"], int(r["label"])) for r in rows if r["split"] == split)


def train_items(run, budget, labels=(0, 1)):
    rows = _read(SPLIT_DIR / f"train_order_run{run}.csv")
    return [(r["file"], int(r["label"])) for r in rows
            if int(r["rank"]) < budget and int(r["label"]) in labels]


def eval_transform():
    return T.Compose([T.Resize((IMG_H, IMG_W), antialias=True), T.ToTensor(),
                      T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def train_transform(augment):
    if not augment:
        return eval_transform()
    return T.Compose([
        T.Resize((IMG_H, IMG_W), antialias=True),
        T.ColorJitter(brightness=AUG["brightness"], contrast=AUG["contrast"]),
        T.RandomAffine(degrees=AUG["rotate_deg"], translate=(AUG["translate"], AUG["translate"])),
        T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class WeldDataset(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        file, label = self.items[i]
        with Image.open(DATA_DIR / file) as im:
            img = im.convert("RGB")
        return self.transform(img), label


def select_threshold(y, s):
    """Threshold maximising validation F1; ties -> higher NG recall."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    u = np.unique(s)
    cands = np.concatenate([[u[0] - 1e-6], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-6]])
    best, best_key = cands[0], (-1.0, -1.0)
    for t in cands:
        p = s >= t
        tp = np.sum(p & (y == 1)); fp = np.sum(p & (y == 0)); fn = np.sum(~p & (y == 1))
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        if (f1, rec) > best_key:
            best, best_key = t, (f1, rec)
    return float(best)


def evaluate(y, s, thr):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    p = s >= thr
    tp = int(np.sum(p & (y == 1))); fn = int(np.sum(~p & (y == 1)))
    fp = int(np.sum(p & (y == 0))); tn = int(np.sum(~p & (y == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, ng_recall=recall,
                false_acceptance_rate=fn / (tp + fn) if (tp + fn) else 0.0,
                false_rejection_rate=fp / (fp + tn) if (fp + tn) else 0.0,
                precision=precision,
                f1=2 * precision * recall / (precision + recall) if (precision + recall) else 0.0,
                accuracy=(tp + tn) / len(y),
                auroc=roc_auc_score(y, s) if len(set(y.tolist())) == 2 else float("nan"))


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


# =====================================================================================
# STAGE 4a - RESNET18 (SUPERVISED, OK + NG)
# =====================================================================================
def build_resnet():
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if PRETRAINED else None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


@torch.no_grad()
def resnet_predict(model, items):
    model.eval()
    loader = DataLoader(WeldDataset(items, eval_transform()), batch_size=64, shuffle=False,
                        num_workers=NUM_WORKERS)
    probs, loss = [], 0.0
    for x, y in loader:
        logits = model(x.to(DEVICE))
        loss += F.cross_entropy(logits, y.to(DEVICE), reduction="sum").item()
        probs.append(torch.softmax(logits, 1)[:, 1].cpu())
    return torch.cat(probs).numpy(), loss / len(items)


@torch.no_grad()
def time_per_image(fn, items, n=20):
    ds = WeldDataset(items[:n], eval_transform())
    for _ in range(3):
        fn(ds[0][0].unsqueeze(0).to(DEVICE))
    sync()
    t = time.perf_counter()
    for i in range(len(ds)):
        fn(ds[i][0].unsqueeze(0).to(DEVICE))
    sync()
    return (time.perf_counter() - t) / len(ds)


def run_resnet(run, seed, budget, augment):
    set_seed(seed)
    tr, va, te = train_items(run, budget), split_items("val"), split_items("test")
    loader = DataLoader(WeldDataset(tr, train_transform(augment)), batch_size=RESNET["batch_size"],
                        shuffle=True, generator=torch.Generator().manual_seed(seed),
                        num_workers=NUM_WORKERS)
    model = build_resnet().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=RESNET["lr"], weight_decay=RESNET["weight_decay"])
    y_val = np.array([l for _, l in va])

    best_state, best_f1, best_f1_loss = None, -1.0, float("inf")
    best_loss, stale, epochs = float("inf"), 0, 0
    t0 = time.perf_counter()
    for epoch in range(RESNET["max_epochs"]):
        model.train()
        for x, y in loader:
            if len(y) < 2:                     # BatchNorm cannot train on one image
                continue
            opt.zero_grad()
            F.cross_entropy(model(x.to(DEVICE)), y.to(DEVICE)).backward()
            opt.step()
        epochs = epoch + 1
        p_val, val_loss = resnet_predict(model, va)
        val_f1 = evaluate(y_val, p_val, 0.5)["f1"]
        if val_f1 > best_f1 or (val_f1 == best_f1 and val_loss < best_f1_loss):
            best_state, best_f1, best_f1_loss = copy.deepcopy(model.state_dict()), val_f1, val_loss
        if val_loss < best_loss - 1e-6:
            best_loss, stale = val_loss, 0
        else:
            stale += 1
            if stale >= RESNET["patience"]:
                break
    fit_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()

    p_val, _ = resnet_predict(model, va)
    thr = select_threshold(y_val, p_val)           # validation only
    p_test, _ = resnet_predict(model, te)          # test used once
    metrics = evaluate(np.array([l for _, l in te]), p_test, thr)
    metrics.update(threshold=thr, epochs=epochs, fit_time_s=fit_time,
                   infer_s_per_image=time_per_image(model, te),
                   n_train_ok=sum(l == 0 for _, l in tr), n_train_ng=sum(l == 1 for _, l in tr),
                   memory_bank_patches="")
    preds = [dict(file=f, label=l, score=float(s), pred=int(s >= thr)) for (f, l), s in zip(te, p_test)]
    return metrics, preds


# =====================================================================================
# STAGE 4b - PATCHCORE (NORMAL-ONLY, OK IMAGES ONLY)
# WideResNet-50-2 frozen; layer2 + layer3 with 3x3 local averaging; layer3 upsampled to the
# layer2 grid; 1,536-dim patch embeddings; full memory bank (no coreset);
# image score = max over patches of the L2 distance to the nearest memory patch.
# =====================================================================================
class PatchCore(nn.Module):
    def __init__(self):
        super().__init__()
        net = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1 if PRETRAINED else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3 = net.layer2, net.layer3
        self.k = PATCHCORE["local_kernel"]
        self.memory = None
        self.to(DEVICE).eval()

    @torch.no_grad()
    def embed(self, x):
        f2 = self.layer2(self.stem(x))
        f3 = self.layer3(f2)
        if self.k > 1:
            f2 = F.avg_pool2d(f2, self.k, stride=1, padding=self.k // 2)
            f3 = F.avg_pool2d(f3, self.k, stride=1, padding=self.k // 2)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        emb = torch.cat([f2, f3], 1)                       # B x 1536 x h x w
        return emb.permute(0, 2, 3, 1).reshape(x.shape[0], -1, emb.shape[1])

    def loader(self, items):
        return DataLoader(WeldDataset(items, eval_transform()), batch_size=PATCHCORE["batch_size"],
                          shuffle=False, num_workers=NUM_WORKERS)

    @torch.no_grad()
    def fit(self, ok_items):
        self.memory = torch.cat([self.embed(x.to(DEVICE)).reshape(-1, 1536)
                                 for x, _ in self.loader(ok_items)])

    @torch.no_grad()
    def score_batch(self, x):
        q = self.embed(x)
        b, p, d = q.shape
        q = q.reshape(-1, d)
        nearest = torch.full((q.shape[0],), float("inf"), device=DEVICE)
        step = PATCHCORE["memory_chunk"]
        for i in range(0, self.memory.shape[0], step):
            nearest = torch.minimum(nearest, torch.cdist(q, self.memory[i:i + step]).min(1).values)
        return nearest.reshape(b, p).max(1).values

    @torch.no_grad()
    def score(self, items):
        return torch.cat([self.score_batch(x.to(DEVICE)).cpu() for x, _ in self.loader(items)]).numpy()


def run_patchcore(run, seed, budget):
    tr = train_items(run, budget, labels=(0,))         # OK only
    va, te = split_items("val"), split_items("test")
    model = PatchCore()
    t0 = time.perf_counter()
    model.fit(tr)
    fit_time = time.perf_counter() - t0
    thr = select_threshold(np.array([l for _, l in va]), model.score(va))
    s_test = model.score(te)
    metrics = evaluate(np.array([l for _, l in te]), s_test, thr)
    metrics.update(threshold=thr, epochs=0, fit_time_s=fit_time,
                   infer_s_per_image=time_per_image(model.score_batch, te),
                   n_train_ok=len(tr), n_train_ng=0, memory_bank_patches=int(model.memory.shape[0]))
    preds = [dict(file=f, label=l, score=float(s), pred=int(s >= thr)) for (f, l), s in zip(te, s_test)]
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return metrics, preds


# =====================================================================================
# STAGES 5-6 - RUN ALL CONFIGURATIONS (resumable)
# =====================================================================================
def append_csv(path, rows):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)


def stage_train():
    results, preds_path = OUT_DIR / "results.csv", OUT_DIR / "predictions.csv"
    env = dict(python=platform.python_version(), torch=torch.__version__,
               torchvision=torchvision.__version__, os=platform.platform(),
               device=torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
               pretrained=PRETRAINED, image_size=[IMG_H, IMG_W], base_seed=BASE_SEED,
               run_seeds=RUN_SEEDS, budgets=BUDGETS, augmentation=AUG)
    (OUT_DIR / "environment.json").write_text(json.dumps(env, indent=2))
    print(json.dumps(env, indent=2))
    done = set()
    if results.exists():
        done = {(r["model"], int(r["budget"]), int(r["run"])) for r in _read(results)}

    for budget in BUDGETS_TO_RUN:
        for run, seed in enumerate(RUN_SEEDS):
            for model in MODELS:
                if (model, budget, run) in done:
                    continue
                t = time.perf_counter()
                if model == "patchcore":
                    metrics, preds = run_patchcore(run, seed, budget)
                else:
                    metrics, preds = run_resnet(run, seed, budget, augment=(model == "resnet18_aug"))
                key = dict(model=model, budget=budget, run=run, seed=seed)
                append_csv(results, [{**key, **metrics}])
                append_csv(preds_path, [{**key, **p} for p in preds])
                print(f"{model:13s} budget {budget:3d} run {run}: NG recall {metrics['ng_recall']:.3f}, "
                      f"FN {metrics['fn']}, FP {metrics['fp']}, AUROC {metrics['auroc']:.3f} "
                      f"({time.perf_counter() - t:.0f}s)")


# =====================================================================================
# STAGE 7 - REPORTING: TABLES, FIGURE 2, McNEMAR TESTS, ERROR ANALYSIS
# =====================================================================================
METRICS = ["ng_recall", "false_acceptance_rate", "false_rejection_rate", "precision", "f1",
           "auroc", "fn", "fp", "infer_s_per_image", "fit_time_s"]
LABELS = {"resnet18": "ResNet18", "resnet18_aug": "ResNet18 + aug", "patchcore": "PatchCore"}


def fmt(m, s, d=3):
    return f"{m:.{d}f} ± {s:.{d}f}" if pd.notna(s) else f"{m:.{d}f}"


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def stage_summary():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(OUT_DIR / "results.csv")
    pred = pd.read_csv(OUT_DIR / "predictions.csv")
    full = res["budget"].max()
    n_ng = int(res["tp"].iloc[0] + res["fn"].iloc[0])
    g = res.groupby(["model", "budget"])[METRICS]
    summ = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std")).reset_index()
    summ.to_csv(REPORT_DIR / "table_budget_summary.csv", index=False)
    lines = [f"Full budget: {full}/class; NG test images: {n_ng}; one NG image = "
             f"{100 / n_ng:.1f} percentage points of NG recall", ""]

    # Table 1
    t1 = {}
    for m in ["resnet18", "patchcore"]:
        r = summ[(summ.model == m) & (summ.budget == full)]
        if r.empty:
            continue
        r = r.iloc[0]
        t1[LABELS[m]] = {
            "NG recall": fmt(r.ng_recall_mean, r.ng_recall_std),
            f"Accepted NG images (/{n_ng})": fmt(r.fn_mean, r.fn_std, 1),
            "False acceptance rate": fmt(r.false_acceptance_rate_mean, r.false_acceptance_rate_std),
            "Rejected OK images": fmt(r.fp_mean, r.fp_std, 1),
            "Precision": fmt(r.precision_mean, r.precision_std),
            "F1-score": fmt(r.f1_mean, r.f1_std),
            "AUROC": fmt(r.auroc_mean, r.auroc_std),
            "Inference time (s/image)": f"{r.infer_s_per_image_mean:.3f}"}
    if t1:
        pd.DataFrame(t1).to_csv(REPORT_DIR / "table1_full_budget.csv")
        lines += ["Table 1 (full budget)", pd.DataFrame(t1).to_string(), ""]

    # Table 2
    rows = []
    for b in sorted(res.budget.unique()):
        row = {"Budget per class": b}
        for m in ["resnet18", "resnet18_aug"]:
            r = summ[(summ.model == m) & (summ.budget == b)]
            if not r.empty:
                r = r.iloc[0]
                row[LABELS[m]] = f"{fmt(r.ng_recall_mean, r.ng_recall_std)} (≈{r.fn_mean:.1f} released)"
        rows.append(row)
    t2 = pd.DataFrame(rows)
    t2.to_csv(REPORT_DIR / "table2_augmentation.csv", index=False)
    lines += ["Table 2 (augmentation, NG recall)", t2.to_string(index=False), ""]

    # Figure 2
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for m, style in [("resnet18", "o-"), ("patchcore", "s-"), ("resnet18_aug", "^--")]:
        d = summ[summ.model == m].sort_values("budget")
        for ax, met in zip(axes, ["ng_recall", "false_acceptance_rate"]):
            if not d.empty:
                ax.errorbar(d.budget, d[f"{met}_mean"], yerr=d[f"{met}_std"], fmt=style,
                            capsize=3, label=LABELS[m])
    ticks = sorted(res.budget.unique())
    for ax, title in zip(axes, ["NG recall", "False acceptance rate"]):
        ax.set_xscale("log"); ax.set_xticks(ticks); ax.set_xticklabels(ticks)
        ax.set_xlabel("Training budget (independent samples per class)")
        ax.set_title(title); ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "figure2_budget.png", dpi=200)

    # paired exact McNemar test (same run, same test images)
    tests = []
    pr = pred[pred.model.isin(["resnet18", "patchcore"])]
    for (b, run), grp in pr.groupby(["budget", "run"]):
        w = grp.pivot_table(index="file", columns="model", values="pred")
        if w.shape[1] < 2:
            continue
        lab = grp.drop_duplicates("file").set_index("file")["label"].loc[w.index]
        r_ok, p_ok = w["resnet18"] == lab, w["patchcore"] == lab
        b1, c1 = int((r_ok & ~p_ok).sum()), int((~r_ok & p_ok).sum())
        tests.append(dict(budget=b, run=run, resnet_right_patchcore_wrong=b1,
                          resnet_wrong_patchcore_right=c1, p_value=mcnemar_exact(b1, c1)))
    if tests:
        tdf = pd.DataFrame(tests)
        tdf.to_csv(REPORT_DIR / "paired_tests.csv", index=False)
        lines += [f"McNemar p-values at full budget (per run): "
                  f"{tdf[tdf.budget == full].p_value.round(3).tolist()}", ""]

    # error analysis at full budget
    p = pred[pred.budget == full].copy()
    p["wrong"] = (p.pred != p.label).astype(int)
    err = p.pivot_table(index=["file", "label"], columns="model", values="wrong",
                        aggfunc="sum", fill_value=0).reset_index()
    err.columns.name = None
    n_runs = p.run.nunique()
    for m in ["resnet18", "patchcore"]:
        if m not in err:
            err[m] = 0

    def category(r):
        a, b = r["resnet18"], r["patchcore"]
        if a == 0 and b == 0:
            return "never wrong"
        if a > 0 and b > 0:
            return "shared error"
        return "ResNet18 only" if a > 0 else "PatchCore only"

    err["category"] = err.apply(category, axis=1)
    err["consistent_resnet18"] = err["resnet18"] >= n_runs - 1
    err["consistent_patchcore"] = err["patchcore"] >= n_runs - 1
    err = err[err.category != "never wrong"].sort_values(["category", "file"])
    err.to_csv(REPORT_DIR / "error_analysis.csv", index=False)
    lines += [f"Error analysis at full budget ({n_runs} runs): {err.category.value_counts().to_dict()}",
              f"Consistently misclassified (>= {n_runs - 1}/{n_runs} runs): "
              f"ResNet18 {int(err.consistent_resnet18.sum())}, "
              f"PatchCore {int(err.consistent_patchcore.sum())}"]
    text = "\n".join(lines)
    (REPORT_DIR / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nReport written to {REPORT_DIR}")


# =====================================================================================
if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    if "inventory" in RUN_STAGES:
        stage_inventory()
    if "split" in RUN_STAGES:
        stage_split()
    if "train" in RUN_STAGES:
        stage_train()
    if "summary" in RUN_STAGES:
        stage_summary()
