"""FIX B (few real labels): fine-tune the simulation-trained probe-2 model (Exp 6) on the
hand-traced real frames, mixed with simulated images so it keeps the thrombus class.

The traces give artery and whole vein (lumen + any clot), not a reliable clot outline, so
real images use a MARGINAL loss over {background, artery, vein-or-thrombus}: the model's
patent-vein and thrombus probabilities are summed, so a real image never teaches the model
whether a vein contains clot. Simulated images keep the original 4-class Dice+CE loss.

Evaluation: K-fold cross-validation over the traced frames (one frame per subject, so folds
are split by subject, stratified by DVT label); held-out predictions are saved for scoring
against the traces. A final model trained on ALL traced frames is saved as a runs directory
(exp6/seed{S}/best.pt) so that fit_on_val.py and real_infer.py can apply it to the untraced
videos (independent subjects) for detection.

Real inputs use the linear 60 dB mapping of real_infer.py. Real augmentation: left-right flip,
zoom 0.85-1.2, +-3 dB gain. Settings fixed before any fine-tuned result was seen.

    python finetune_real.py --ann ../annotation --base ../results/baseline --init ../../DL/dl_runs_nomirror \
        --data ../../dataset/dvt_dataset.h5 --out ../runs/finetune
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "DL"))
sys.path.insert(0, HERE)

import numpy as np
import torch
import torch.nn.functional as F
from monai.losses import DiceCELoss
from scipy.ndimage import affine_transform
from torch.utils.data import DataLoader

from data import DVTDataset, seed_worker
from real_infer import DB_FLOOR, db_linear
from train import make_model

EXP = 6


def real_inputs(base):
    z = np.load(os.path.join(base, "real_preds.npz"))
    g, ins = z["grey"].astype(np.float32), z["inside"]
    return np.stack([db_linear(a, b) for a, b in zip(g, ins)]) / DB_FLOOR + 1.0     # (N, H, W) in [0, 1]


def aug_real(x, y, rng):
    if rng.random() < 0.5:
        x, y = x[:, ::-1], y[:, ::-1]
    s = float(np.exp(rng.uniform(np.log(0.85), np.log(1.2))))
    H, W = x.shape
    A = np.eye(2) / s
    off = np.array([H / 2, W / 2]) - A @ np.array([H / 2, W / 2])
    x = affine_transform(np.ascontiguousarray(x), A, off, order=1, cval=0.0)
    y = affine_transform(np.ascontiguousarray(y), A, off, order=0, cval=0)
    x = (x + rng.uniform(-3, 3) / DB_FLOOR * (x > 0)).clip(0, 1)
    return x, y


def marginal_loss(logits, y):
    """y: 0 bg, 1 artery, 2 vein (any), on real images. CE + soft Dice on 3 merged classes."""
    p = F.softmax(logits, 1)
    q = torch.stack([p[:, 0], p[:, 1], p[:, 2] + p[:, 3]], 1).clamp_min(1e-6)
    w = torch.tensor([0.1, 1.0, 1.0])
    ce = F.nll_loss(torch.log(q), y, weight=w)
    oh = F.one_hot(y, 3).permute(0, 3, 1, 2).float()
    inter, den = (q * oh).sum((0, 2, 3)), (q + oh).sum((0, 2, 3))
    dice = 1 - ((2 * inter + 1) / (den + 1))[1:].mean()
    return ce + dice


def train_one(init_ck, xr, yr, sim_dl, iters, lr, seed, n_real, log_every=50):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(EXP)
    if init_ck:
        model.load_state_dict(torch.load(init_ck, map_location="cpu")["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters)
    sim_loss = DiceCELoss(to_onehot_y=True, softmax=True, weight=torch.tensor([0.1, 1.0, 1.5, 2.5]))
    sim_it = iter(sim_dl)
    t0 = time.time()
    for it in range(1, iters + 1):
        model.train()
        k = rng.choice(len(xr), n_real, replace=len(xr) < n_real)
        pairs = [aug_real(xr[i], yr[i], rng) for i in k]
        xb = torch.from_numpy(np.stack([p[0] for p in pairs])[:, None].astype(np.float32))
        yb = torch.from_numpy(np.stack([p[1] for p in pairs]).astype(np.int64))
        try:
            xs, ys = next(sim_it)
        except StopIteration:
            sim_it = iter(sim_dl); xs, ys = next(sim_it)
        opt.zero_grad()
        out = model(torch.cat([xb, xs]))
        loss_r = marginal_loss(out[:len(xb)], yb)
        loss_s = sim_loss(out[len(xb):], ys)
        (loss_r + loss_s).backward()
        opt.step(); sched.step()
        if it % log_every == 0:
            print(f"    iter {it:4d} real {loss_r.item():.3f} sim {loss_s.item():.3f}  {time.time() - t0:.0f}s", flush=True)
    model.eval()
    return model


@torch.no_grad()
def predict(model, x):
    t = torch.from_numpy(x[:, None].astype(np.float32))
    return np.concatenate([F.softmax(model(t[i:i + 8]), 1).numpy() for i in range(0, len(t), 8)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--base", required=True, help="results/baseline (real frames on the model grid)")
    ap.add_argument("--init", required=True, help="runs dir with exp6/seed{S}/best.pt, or 'none' (random init)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n-real", type=int, default=4)
    ap.add_argument("--n-sim", type=int, default=4)
    ap.add_argument("--skip-final", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(4)
    os.makedirs(a.out, exist_ok=True)
    tm = np.load(os.path.join(a.ann, "trace_masks.npz"))
    man = {f["key"]: f for f in json.load(open(os.path.join(a.ann, "annotation_manifest.json")))["frames"]}
    xall = real_inputs(a.base)
    idx = tm["idx"]
    xr = xall[idx]
    yr = np.where(tm["mask"] == 3, 2, tm["mask"]).astype(np.int64)            # whole vein = 2
    lab = np.array([man[k]["thrombosis"] for k in tm["key"]])
    init = None if a.init == "none" else os.path.join(a.init, f"exp{EXP}", f"seed{a.seed}", "best.pt")

    sim = DVTDataset(a.data, "train", EXP, augment=True)
    g = torch.Generator().manual_seed(a.seed)
    sim_dl = DataLoader(sim, batch_size=a.n_sim, shuffle=True, num_workers=2, drop_last=True,
                        worker_init_fn=seed_worker, generator=g)

    # stratified folds over traced frames (one frame per subject)
    rng = np.random.default_rng(a.seed)
    fold = np.zeros(len(idx), int)
    for c in (0, 1):
        w = rng.permutation(np.where(lab == c)[0])
        fold[w] = np.arange(len(w)) % a.folds
    cv_prob = np.zeros((len(idx), 4, *xr.shape[1:]), np.float16)
    json.dump({"args": vars(a), "n_traced": int(len(idx)), "fold": fold.tolist(), "keys": tm["key"].tolist(),
               "started": time.strftime("%Y-%m-%d %H:%M")}, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    for f in range(a.folds):
        tr, te = fold != f, fold == f
        print(f"fold {f}: train {tr.sum()} / held out {te.sum()} frames", flush=True)
        m = train_one(init, xr[tr], yr[tr], sim_dl, a.iters, a.lr, a.seed + 100 * f, a.n_real)
        cv_prob[te] = predict(m, xr[te]).astype(np.float16)
        np.savez_compressed(os.path.join(a.out, "cv_preds.npz"), key=tm["key"], idx=idx, fold=fold,
                            prob=cv_prob, done=np.array(f + 1))
    if not a.skip_final:
        print("final model on all traced frames", flush=True)
        m = train_one(init, xr, yr, sim_dl, a.iters, a.lr, a.seed + 999, a.n_real)
        d = os.path.join(a.out, f"exp{EXP}", f"seed{a.seed}")
        os.makedirs(d, exist_ok=True)
        torch.save({"model": m.state_dict(), "exp": EXP, "trained_on_traced_keys": tm["key"].tolist()},
                   os.path.join(d, "best.pt"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
