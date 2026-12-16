"""EXPLORATORY (post hoc, 2026-12-14): what the trained models look at.

maps      Integrated gradients (IG; Sundararajan et al. 2017) of each seed, averaged over the
          3 seeds of an experiment. Target: the summed log-probability of the THROMBUS class
          over the reference thrombus mask (the same pixels for every model, so the maps are
          comparable; for a model that misses the clot it shows what speaks against it).
          Baseline: a black image (-45 dB in every channel), 32 midpoint steps. Completeness
          (sum of IG = f(x) - f(baseline)) is checked and reported. Per map: the share of
          |IG| inside the vein dilated by 2 mm ("focus"), and for 4-channel models the share
          of |IG| carried by each transmit-receive path.
ablation  For the 4-path models (Exp 4, 7): set one input path (or both cross paths) to black
          and re-run the ensemble on every test image with a thrombus, clean and under
          probe-2 pose errors. The drop in Dice says how much the model relies on that path.
          (A black channel is outside the training distribution: the drop is an upper bound
          on reliance, compared between conditions rather than read in absolute terms.)

    python saliency.py maps --data ../dataset/dvt_test.h5 --runs dl_runs_nomirror \
        --fitted dl_runs_nomirror/results_test/fitted_on_val.json --samples 1079 1002 \
        --out dl_runs_nomirror/results_test_saliency
    python saliency.py ablation ...same... --conds clean rot2 rot4 lat1.00
    python saliency.py figures --out dl_runs_nomirror/results_test_saliency --figs dl_runs_nomirror/figures \
        --tables ../report/tables
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
from scipy.ndimage import binary_dilation

from data import DB_FLOOR, DVTDataset
from evaluate import dice, ensemble, load_models, write_csv

PATHS = ["T1R1", "T1R2", "T2R1", "T2R2"]
ABLATE = {"none": [], "T1R1": [0], "T1R2": [1], "T2R1": [2], "T2R2": [3], "cross (T1R2+T2R1)": [1, 2],
          "probe-2 receive (T1R2+T2R2)": [1, 3]}
torch.set_num_threads(os.cpu_count())


def inputs(ds, idx):
    """Network inputs exactly as DVTDataset.__getitem__ makes them (no augmentation)."""
    x = ds.x[0, idx].astype(np.float32).clip(-DB_FLOOR, 0) / DB_FLOOR + 1.0
    return torch.from_numpy(np.ascontiguousarray(x))


def integrated_gradients(model, x, mask, steps=32, batch=16):
    """x (C,H,W) tensor, mask (H,W) bool. Returns IG (C,H,W) and the completeness gap."""
    base = torch.zeros_like(x)
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    m = torch.from_numpy(mask.astype(np.float32))
    target = lambda xx: (torch.log_softmax(model(xx), 1)[:, 3] * m).sum((1, 2))
    grads = torch.zeros_like(x)
    for a in alphas.split(batch):
        xx = (base + a[:, None, None, None] * (x - base)).requires_grad_(True)
        g, = torch.autograd.grad(target(xx).sum(), xx)
        grads += g.sum(0)
    ig = (x - base) * grads / steps
    with torch.no_grad():
        f1, f0 = target(x[None]).item(), target(base[None]).item()
    return ig.numpy(), float(ig.sum().item() - (f1 - f0)), f1 - f0


def cmd_maps(a):
    rows, maps = [], {}
    for cond, exps in (("clean", a.exps), (a.offset_cond, a.offset_exps)):
        for e in exps:
            ds = DVTDataset(a.data, "test", e, conds=[cond])
            pos = {int(s): i for i, s in enumerate(ds.sample_id)}
            idx = [pos[s] for s in a.samples]
            X = inputs(ds, idx)
            models = load_models(e, a.runs, "cpu")
            for k, sid in enumerate(a.samples):
                t0 = time.time()
                y = ds.y[idx[k]]
                thr, vein = y == 3, (y == 2) | (y == 3)
                roi = binary_dilation(vein, np.ones((3, 3), bool), iterations=20)       # ~2 mm
                igs, gaps, deltas = [], [], []
                for _, m in models:
                    ig, gap, delta = integrated_gradients(m, X[k], thr, steps=a.steps)
                    igs.append(ig); gaps.append(gap); deltas.append(delta)
                ig = np.mean(igs, 0)
                maps[f"{cond}_exp{e}_s{sid}"] = ig.astype(np.float32)
                absig = np.abs(ig)
                r = {"cond": cond, "exp": e, "sample_id": sid, "focus_vein_roi": float(absig.sum(0)[roi].sum() / absig.sum()),
                     "pos_share_in_roi": float(np.clip(ig.sum(0), 0, None)[roi].sum() / np.clip(ig.sum(0), 0, None).sum()),
                     "completeness_rel_gap": float(np.max(np.abs(gaps) / np.maximum(np.abs(deltas), 1e-6)))}
                if ig.shape[0] == 4:
                    for c, p in enumerate(PATHS):
                        r[f"share_{p}"] = float(absig[c].sum() / absig.sum())
                rows.append(r)
                print(f"{cond} Exp {e} sample {sid}: focus {r['focus_vein_roi']:.2f}, completeness gap "
                      f"{r['completeness_rel_gap']:.3f}, {time.time() - t0:.0f} s", flush=True)
    os.makedirs(a.out, exist_ok=True)
    write_csv(os.path.join(a.out, "ig_summary.csv"), rows)
    np.savez_compressed(os.path.join(a.out, "ig_maps.npz"), **maps)


def cmd_ablation(a):
    fitted = json.load(open(a.fitted))
    rows = []
    for e in (4, 7):
        models = load_models(e, a.runs, "cpu")
        temps = fitted[str(e)]["temperatures"]
        for cond in a.conds:
            t0 = time.time()
            ds = DVTDataset(a.data, "test", e, conds=[cond])
            idx = np.flatnonzero([(ds.y[i] == 3).any() for i in range(ds.n)])
            X = inputs(ds, idx)
            for name, chans in ABLATE.items():
                Xa = X.clone()
                Xa[:, chans] = 0.0
                with torch.no_grad():
                    zs = [torch.cat([m(b) for b in Xa.split(16)]).numpy() for _, m in models]
                pred = ensemble(zs, temps)[0].argmax(1)
                for k, i in enumerate(idx):
                    g = ds.y[i]
                    rows.append({"exp": e, "cond": cond, "ablated": name, "sample_id": int(ds.sample_id[i]),
                                 "phantom_id": int(ds.phantom_id[i]), "dice_thrombus": dice(pred[k] == 3, g == 3),
                                 "dice_patent vein": dice(pred[k] == 2, g == 2),
                                 "dice_whole_vein": dice((pred[k] == 2) | (pred[k] == 3), (g == 2) | (g == 3))})
            print(f"Exp {e} {cond}: {len(idx)} images x {len(ABLATE)} variants, {time.time() - t0:.0f} s", flush=True)
            os.makedirs(a.out, exist_ok=True)
            write_csv(os.path.join(a.out, "ablation_per_image.csv"), rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["maps", "ablation"])
    ap.add_argument("--data", default="../dataset/dvt_test.h5")
    ap.add_argument("--runs", default="dl_runs_nomirror")
    ap.add_argument("--fitted", default="dl_runs_nomirror/results_test/fitted_on_val.json")
    ap.add_argument("--out", default="dl_runs_nomirror/results_test_saliency")
    ap.add_argument("--samples", type=int, nargs="+", default=[1079, 1002])
    ap.add_argument("--exps", type=int, nargs="+", default=[1, 6, 2, 3, 4, 7])
    ap.add_argument("--offset-cond", default="rot4")
    ap.add_argument("--offset-exps", type=int, nargs="+", default=[3, 4, 7])
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--conds", nargs="+", default=["clean", "rot2", "rot4", "lat1.00"])
    a = ap.parse_args()
    {"maps": cmd_maps, "ablation": cmd_ablation}[a.cmd](a)
