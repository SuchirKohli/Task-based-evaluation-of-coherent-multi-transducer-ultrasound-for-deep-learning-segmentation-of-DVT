"""EXTERNAL REAL-DATA TEST (added 2026-12-15, after the simulation study was closed).

Runs the frozen SINGLE-PROBE ensembles (Exp 6 = T2R2, Exp 1 = T1R1) on real clinical
B-mode frames of the common femoral vein from the public ThrombUS+ Dataset #1
(Zenodo record 17659415, CC BY 4.0; Mindray TEX20, L12-3 linear probes). Two-probe inputs
(Exp 2-5, 7, 8) cannot be formed from single-probe clinical data and are not tested.

Nothing is trained, refitted or tuned on real data: temperatures and the detection
threshold come from results_test/fitted_on_val.json (validation fit); preprocessing
choices below were fixed before looking at any model output.

ThrombUS+ has video-level labels (Thrombosis 0/1, Compressibility), no masks, so the test is
DETECTION (predicted thrombus area vs the frozen threshold, and its AUROC) plus qualitative
review of the segmentations.

Preprocessing, per video:
  frame   among frames in the first 30% of the clip (before the compression manoeuvre),
          the one with the fewest colour-Doppler pixels, excluding blank frames;
  grey    luminance of the decoded RGB frame (burned-in text is left in place);
  grid    resampled with the DICOM pixel spacing (Sequence of Ultrasound Regions) onto the
          simulation grid: depth 8-52 mm below the skin line (row 0 of the frame), lateral
          +-26 mm about the frame centre, 256 x 256 (0.1725 x 0.2039 mm). Outside the real
          field of view the input is -45 dB (black);
  dB      two mappings, both reported:
            linear : dB = (g - p99.6(g)) / 255 * 60  (a 60 dB display range), clipped to -45;
            hist   : grey levels histogram-matched (inside the field of view) to the pooled
                     dB histogram of the simulated training images of the same input.

    python real_infer.py --root ../../dataset/real --runs ../../DL/dl_runs_nomirror \
        --fitted ../../DL/dl_runs_nomirror/results_test/fitted_on_val.json \
        --sim ../../dataset/dvt_dataset.h5 --out ../results/baseline
"""
import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DL = os.path.join(HERE, "..", "..", "DL")
sys.path.insert(0, DL)

import cv2
import h5py
import numpy as np
import pydicom
import torch
from pydicom.pixels import pixel_array

from evaluate import ensemble, load_models, write_csv

N_PX = 256
Z0, Z1 = 8.0, 52.0            # mm below the skin
Y_HALF = 26.0                 # mm
PX_Z, PX_Y = (Z1 - Z0) / (N_PX - 1), 2 * Y_HALF / (N_PX - 1)
DB_FLOOR = 45.0
EXP_INPUT = {1: "T1R1", 6: "T2R2"}


def select(rows, n_neg, seed):
    """CFV videos, one per subject: every thrombosis-positive subject, n_neg negatives."""
    cfv = [r for r in rows if r["Anatomical Site"] == "CFV"]
    pos, seen = [], set()
    for r in cfv:
        if r["Thrombosis"] == "1" and r["SubjectID"] not in seen:
            pos.append(r); seen.add(r["SubjectID"])
    neg_pool, nseen = [], set()
    for r in cfv:
        if r["Thrombosis"] == "0" and r["SubjectID"] not in seen and r["SubjectID"] not in nseen:
            neg_pool.append(r); nseen.add(r["SubjectID"])
    rng = np.random.default_rng(seed)
    neg = [neg_pool[i] for i in sorted(rng.choice(len(neg_pool), min(n_neg or len(pos), len(neg_pool)), replace=False))]
    return pos + neg


def probe_name(ds):
    v = getattr(ds, "TransducerData", "")
    v = v[0] if isinstance(v, (list, tuple)) or type(v).__name__ == "MultiValue" else v
    return str(v).split(",")[0].strip()


def pick_frame(path, ds):
    n = int(getattr(ds, "NumberOfFrames", 1))
    cand = np.unique(np.linspace(0, max(0, int(0.3 * n) - 1), min(12, max(1, int(0.3 * n)))).astype(int))
    best = None
    for i in cand:
        f = pixel_array(path, index=int(i)) if n > 1 else pixel_array(path)
        if f.ndim == 2:
            f = np.repeat(f[..., None], 3, -1)
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        if g.mean() < 15 or (g > 40).mean() < 0.2:          # blank / frozen-black frame
            continue
        colour = float(((f.max(-1).astype(int) - f.min(-1)) > 30).mean())
        if best is None or colour < best[0]:
            best = (colour, int(i), g)
    if best is None:
        return None
    return {"frame": best[1], "n_frames": n, "colour_frac": best[0], "grey": best[2]}


def resample(g, dx_mm, dz_mm):
    # anti-alias: blur to the target resolution before point sampling
    sz, sy = PX_Z / dz_mm, PX_Y / dx_mm
    if sz > 1 or sy > 1:
        g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), sigmaX=max(0.5 * (sy - 1), 0.01), sigmaY=max(0.5 * (sz - 1), 0.01))
    H, W = g.shape
    zz = Z0 + PX_Z * np.arange(N_PX)
    yy = -Y_HALF + PX_Y * np.arange(N_PX)
    my, mx = np.meshgrid(zz / dz_mm, yy / dx_mm + (W - 1) / 2, indexing="ij")
    out = cv2.remap(g.astype(np.float32), mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0)
    inside = (mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)
    return out, inside


def db_linear(g, inside, dr=60.0):
    ref = np.percentile(g[inside], 99.6) if inside.any() else 255.0
    db = (g - ref) / 255.0 * dr
    db[~inside] = -DB_FLOOR
    return db.clip(-DB_FLOOR, 0)


def db_hist(g, inside, sim_sorted):
    db = np.full(g.shape, -DB_FLOOR, np.float32)
    v = g[inside]
    if v.size:
        r = (np.argsort(np.argsort(v, kind="stable"), kind="stable") + 0.5) / v.size
        db[inside] = np.interp(r, (np.arange(sim_sorted.size) + 0.5) / sim_sorted.size, sim_sorted)
    return db.clip(-DB_FLOOR, 0)


def sim_histogram(h5_path, key, n=300, seed=0):
    with h5py.File(h5_path, "r") as f:
        d = f[f"cond/clean/{key}"]
        idx = np.sort(np.random.default_rng(seed).choice(d.shape[0], min(n, d.shape[0]), replace=False))
        x = np.asarray(d[idx], np.float32).clip(-DB_FLOOR, 0).ravel()
    return np.sort(x[:: max(1, x.size // 2_000_000)])


@torch.no_grad()
def predict(models, temps, x):
    t = torch.from_numpy((x / DB_FLOOR + 1.0)[:, None].astype(np.float32))
    zs = [np.concatenate([m(t[i:i + 8]).float().numpy() for i in range(0, len(t), 8)]) for _, m in models]
    return ensemble(zs, temps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--fitted", required=True)
    ap.add_argument("--sim", required=True, help="development HDF5 (for histogram matching)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-neg", type=int, default=0, help="negatives (0 = as many as positives)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--exps", type=int, nargs="+", default=[1, 6])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(4)
    t0 = time.time()

    rows = list(csv.DictReader(open(os.path.join(a.root, "train.csv"))))
    sel = select(rows, a.n_neg, a.seed)
    print(f"{len(sel)} videos ({sum(r['Thrombosis'] == '1' for r in sel)} positive)", flush=True)

    meta, grey, inside = [], [], []
    for k, r in enumerate(sel):
        path = os.path.join(a.root, "train", r["File Name"])
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        reg = ds.SequenceOfUltrasoundRegions[0]
        dx, dz = float(reg.PhysicalDeltaX) * 10, float(reg.PhysicalDeltaY) * 10      # cm -> mm
        fr = pick_frame(path, ds)
        if fr is None:
            print("  skip (no usable frame)", r["SubjectID"], flush=True)
            continue
        g, ins = resample(fr["grey"], dx, dz)
        H, W = fr["grey"].shape
        meta.append({"subject": r["SubjectID"], "file": r["File Name"], "thrombosis": int(r["Thrombosis"]),
                     "compressibility": int(r["Compressibility"]), "limb": r["Limb"],
                     "probe": probe_name(ds), "maker": str(getattr(ds, "Manufacturer", "")),
                     "dx_mm": round(dx, 4), "depth_mm": round(H * dz, 1), "width_mm": round(W * dx, 1),
                     "frame": fr["frame"], "n_frames": fr["n_frames"], "colour_frac": round(fr["colour_frac"], 4)})
        grey.append(g); inside.append(ins)
        if (k + 1) % 10 == 0:
            print(f"  decoded {k + 1}/{len(sel)}  {time.time() - t0:.0f}s", flush=True)
    grey, inside = np.stack(grey), np.stack(inside)

    fitted = json.load(open(a.fitted))
    save = {"grey": grey.astype(np.float16), "inside": inside}
    for exp in a.exps:
        key = EXP_INPUT[exp]
        models = load_models(exp, a.runs, "cpu")
        temps = fitted[str(exp)]["temperatures"]
        thr = fitted[str(exp)]["det_threshold_mm2"]
        sim = sim_histogram(a.sim, key)
        for mode in ("linear", "hist"):
            x = np.stack([db_linear(g, i) if mode == "linear" else db_hist(g, i, sim) for g, i in zip(grey, inside)])
            p, mi = predict(models, temps, x)
            pred = p.argmax(1)
            area = PX_Z * PX_Y
            for m, pr, pp, mm, ins in zip(meta, pred, p, mi, inside):
                vessel = pr >= 1
                m[f"exp{exp}_{mode}_thr_mm2"] = round(float((pr == 3).sum() * area), 2)
                m[f"exp{exp}_{mode}_vein_mm2"] = round(float(((pr == 2) | (pr == 3)).sum() * area), 2)
                m[f"exp{exp}_{mode}_art_mm2"] = round(float((pr == 1).sum() * area), 2)
                m[f"exp{exp}_{mode}_detect"] = int((pr == 3).sum() * area > thr)
                m[f"exp{exp}_{mode}_mi_vessel"] = round(float(mm[vessel].mean()) if vessel.any() else 0.0, 4)
                m[f"exp{exp}_{mode}_mi_fov"] = round(float(mm[ins].mean()), 4)
            save[f"x_exp{exp}_{mode}"] = x.astype(np.float16)
            save[f"pred_exp{exp}_{mode}"] = pred.astype(np.uint8)
            save[f"pthr_exp{exp}_{mode}"] = p[:, 3].astype(np.float16)
            save[f"mi_exp{exp}_{mode}"] = mi.astype(np.float16)
            print(f"exp{exp} {mode} done  {time.time() - t0:.0f}s", flush=True)
    write_csv(os.path.join(a.out, "real_per_video.csv"), meta)
    np.savez_compressed(os.path.join(a.out, "real_preds.npz"), subject=np.array([m["subject"] for m in meta]), **save)
    json.dump({"n": len(meta), "seed": a.seed, "runs": a.runs, "thresholds": {e: fitted[str(e)]["det_threshold_mm2"] for e in a.exps},
               "seconds": round(time.time() - t0)}, open(os.path.join(a.out, "real_infer.json"), "w"), indent=1)
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
