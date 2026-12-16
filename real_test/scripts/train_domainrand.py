"""FIX A (no real labels): fine-tune a simulation-trained model with strong domain
randomisation, so that it cannot rely on simulation-specific texture, contrast, vessel size
or vessel position. Uses ONLY simulated data (training split; model selection on the
simulated validation split). The real frames stay an untouched external test.

Augmentations (fixed before any real-data result of this model was seen), on top of the
original ones (flip, +-3 dB gain/ramp, mild blur):
  - zoom 0.75-1.6 (log-uniform) and shift +-30 px, black (-45 dB) fill   [vessel size/position, FOV edges]
  - gamma 0.5-2.0 (log-uniform) on the [0, 1] input                      [display / compression curve]
  - dynamic-range scale 0.6-1.4                                          [display dynamic range]
  - Gaussian blur sigma 0-2.5 px, p = 0.6                                [speckle reduction, resolution]
  - 2-8 bright thin streaks outside the vessels, p = 0.5                 [fascia, tissue interfaces]
  - smoothed multiplicative noise (10%), p = 0.5                         [texture]
  - black lateral bands 0-50 px, p = 0.3                                 [narrower field of view]

    python train_domainrand.py --exp 6 --seed 0 --init ../../DL/dl_runs_nomirror \
        --data ../../dataset/dvt_dataset.h5 --out ../runs/domainrand
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DL = os.path.join(HERE, "..", "..", "DL")
sys.path.insert(0, DL)

import numpy as np
import torch
from monai.losses import DiceCELoss
from scipy.ndimage import affine_transform, binary_dilation, gaussian_filter
from torch.utils.data import DataLoader, Dataset

from data import DVTDataset, seed_worker
from train import make_model, validate

STRONG = {"zoom": (0.75, 1.6), "shift_px": 30, "gamma": (0.5, 2.0), "range": (0.6, 1.4),
          "p_blur": 0.6, "blur": (0.0, 2.5), "p_streak": 0.5, "n_streak": (2, 8),
          "p_noise": 0.5, "noise": 0.10, "p_band": 0.3, "band_px": 50}


def logu(lo, hi):
    return float(np.exp(np.random.uniform(np.log(lo), np.log(hi))))


def strong_aug(x, y):
    """x (1, H, W) in [0, 1], y (1, H, W) labels."""
    x, y = x[0].copy(), y[0].copy()
    H, W = x.shape
    img = (gaussian_filter((x > 0.1).astype(np.float32), 3) > 0.5).astype(np.float32)   # imaged sector (base gain lifts the floor up to ~0.1)
    s = logu(*STRONG["zoom"])
    c = np.array([H / 2, W / 2]) + np.random.uniform(-STRONG["shift_px"], STRONG["shift_px"], 2)
    A = np.eye(2) / s
    off = c - A @ np.array([H / 2, W / 2])
    x = affine_transform(x, A, off, order=1, mode="constant", cval=0.0)
    y = affine_transform(y, A, off, order=0, mode="constant", cval=0)
    inside = affine_transform(img, A, off, order=0, mode="constant", cval=0) > 0.5
    if np.random.rand() < STRONG["p_streak"]:
        ves = binary_dilation(y > 0, iterations=4)
        yy, xx = np.mgrid[0:H, 0:W]
        for _ in range(np.random.randint(*STRONG["n_streak"])):
            cy, cx = np.random.uniform(0, H), np.random.uniform(0, W)
            L, t = np.random.uniform(20, 120), np.random.uniform(0.7, 2.0)
            a = np.deg2rad(np.random.uniform(-20, 20))
            u = (xx - cx) * np.cos(a) + (yy - cy) * np.sin(a)
            v = -(xx - cx) * np.sin(a) + (yy - cy) * np.cos(a)
            streak = np.exp(-(v / t) ** 2) * (np.abs(u) < L / 2)
            x = x + np.random.uniform(0.15, 0.45) * streak * ~ves * inside
    if np.random.rand() < STRONG["p_noise"]:
        x = x * (1 + gaussian_filter(np.random.randn(H, W), 1.0) * STRONG["noise"] * 2.5)
    x = x.clip(0, 1) ** logu(*STRONG["gamma"])
    x = 1 - (1 - x) * np.random.uniform(*STRONG["range"])
    if np.random.rand() < STRONG["p_blur"]:
        x = gaussian_filter(x, np.random.uniform(*STRONG["blur"]))
    x = np.where(inside, x, 0.0)
    if np.random.rand() < STRONG["p_band"]:
        l, r = np.random.randint(0, STRONG["band_px"] + 1, 2)
        x[:, :l] = 0
        if r:
            x[:, -r:] = 0
    return x.clip(0, 1)[None].astype(np.float32), y[None]


class Strong(Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        x, y = strong_aug(x.numpy(), y.numpy())
        return torch.from_numpy(x), torch.from_numpy(np.ascontiguousarray(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", required=True, help="runs dir holding exp{E}/seed{S}/best.pt (simulation model)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-batches", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(4)
    run = os.path.join(a.out, f"exp{a.exp}", f"seed{a.seed}")
    os.makedirs(run, exist_ok=True)

    tr = Strong(DVTDataset(a.data, "train", a.exp, augment=True))
    va = DVTDataset(a.data, "val", a.exp)
    g = torch.Generator().manual_seed(a.seed)
    tl = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                    worker_init_fn=seed_worker, generator=g)
    vl = DataLoader(va, batch_size=a.batch, num_workers=a.workers)
    model = make_model(a.exp)
    ck = os.path.join(a.init, f"exp{a.exp}", f"seed{a.seed}", "best.pt")
    model.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    json.dump({"args": vars(a), "strong_aug": STRONG, "init": ck, "started": time.strftime("%Y-%m-%d %H:%M")},
              open(os.path.join(run, "config.json"), "w"), indent=1)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True, weight=torch.tensor([0.1, 1.0, 1.5, 2.5]))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    best, log, t0 = -1.0, [], time.time()
    pc0, md0 = validate(model, vl, "cpu")
    print(f"start (sim model): val Dice {md0:.3f} {np.round(pc0, 3).tolist()}", flush=True)
    for ep in range(1, a.epochs + 1):
        model.train(); losses = []
        for b, (x, y) in enumerate(tl):
            if a.max_batches and b >= a.max_batches:
                break
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward(); opt.step(); losses.append(loss.item())
        sched.step()
        pc, md = validate(model, vl, "cpu")
        flag = ""
        if md > best:
            best = md; flag = " *"
            torch.save({"model": model.state_dict(), "exp": a.exp, "epoch": ep}, os.path.join(run, "best.pt"))
        log.append({"epoch": ep, "loss": float(np.mean(losses)), "val_mean_dice": md,
                    "val_dice": [float(v) for v in pc], "s": round(time.time() - t0)})
        print(f"epoch {ep:3d} loss {np.mean(losses):.4f} val Dice {md:.3f} {np.round(pc, 3).tolist()}"
              f"  {time.time() - t0:.0f}s{flag}", flush=True)
        json.dump(log, open(os.path.join(run, "log.json"), "w"), indent=1)
    print(f"best val mean Dice {best:.3f}", flush=True)


if __name__ == "__main__":
    main()
