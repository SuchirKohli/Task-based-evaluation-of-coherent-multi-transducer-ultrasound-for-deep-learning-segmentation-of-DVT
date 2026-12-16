"""Evaluate trained experiments and compare them (TRAINING_PLAN.md sections 4-5).

    # development check on the validation split (allowed any number of times):
    python evaluate.py --data ../dataset/dvt_dataset.h5 --split val --out results_val

    # the one-time test evaluation on the independent test set:
    python evaluate.py --data ../dataset/dvt_test.h5 --split test --dev-data ../dataset/dvt_dataset.h5 \
                       --out results_test [--mirror-test]

THE MODEL. For each experiment, the reported model is the ensemble of its trained seeds
(runs/expN/seed*/best.pt): softmax probabilities of the temperature-scaled seeds are
averaged and the arg-max is the segmentation. Per-seed results are reported only as
training variability (SD across seeds).

FITTED ON VALIDATION ONLY (never on test): one temperature for the ensemble (minimises the
NLL of the averaged probabilities inside the vessel region of the clean validation images) and the thrombus-
detection threshold (predicted thrombus area, mm^2; maximises Youden's J on validation).
With --split val the same data both fits and evaluates them: that is a development
check, not a result.

PER IMAGE (every condition in the file, e.g. clean, snr40, probe-2 offsets):
  Dice and HD95 (mm) for artery, patent vein and thrombus (NaN when the class is absent
  from both label and prediction); thrombus area error (%); false-positive thrombus area
  in healthy veins; detection score = predicted thrombus area; detection decision at the
  validation threshold; uncertainty = mean ensemble mutual information over pixels
  predicted as vein or thrombus (epistemic; 3 members only, so a coarse estimate).

STATISTICS. The unit of analysis is the PHANTOM: an image metric is averaged over the
phantom's poses before CIs and tests. 95% CIs are bootstrap percentiles over phantoms.
Paired comparisons (PAIRS below) use the Wilcoxon signed-rank test on phantom means (Dice)
or a paired bootstrap over phantoms (AUC), in the clean and 40 dB conditions only (offsets
and mirroring are descriptive curves with CIs). p-values are Holm-corrected:
  family 'primary'  : clean condition, PRIMARY below (Exp 3 vs 2 and Exp 3 vs 6, thrombus and
                      patent-vein Dice);
  family 'calibration': Exp 7 vs 4, 8 vs 3, 7 vs 8 under the probe-2 offsets CAL_CONDS
                      (thrombus and patent-vein Dice), the one exception to "offsets are
                      descriptive" (pre-registered 2026-12-12);
  family 'secondary': every other comparison reported, corrected together.

OUTPUT (--out): per_image.csv, summary.csv, comparisons.csv, subgroups.csv,
calibration.csv, reliability.csv, risk_coverage.csv, fitted_on_val.json, report.txt.
With --split test the script refuses to run a second time into the same --out
(the test set is evaluated once); --force overrides and is recorded in report.txt.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import time

import numpy as np
import torch
from monai.metrics import compute_hausdorff_distance
from scipy.ndimage import binary_dilation
from scipy.stats import wilcoxon
from torch.utils.data import DataLoader

from data import CLASSES, EXPERIMENTS, DVTDataset, PATH_SWAP, read_meta
from train import make_model

HERE = os.path.dirname(os.path.abspath(__file__))
FG = ["artery", "patent vein", "thrombus"]
# Comparisons (decided 2026-12-10 before the test set existed; TRAINING_PLAN.md decision log).
# (experiment, reference). Exp 1 = probe 1 alone (often misses the vein), Exp 6 = probe 2 alone
# (sees the vein), Exp 2 = incoherent two-probe (same coverage as CoMTUS, no coherence).
PAIRS = [(3, 2), (3, 6), (3, 1), (2, 1), (4, 1), (5, 1), (6, 1), (2, 6), (4, 6), (5, 6), (4, 3), (5, 3)]
# Primary family: what coherence adds (3 vs 2) and what a second probe adds over the probe
# that already sees the vein (3 vs 6), on the two vein-side structures.
PRIMARY = {(3, 2, "dice_thrombus"), (3, 6, "dice_thrombus"), (3, 2, "dice_patent vein"), (3, 6, "dice_patent vein")}
TESTED_CONDS = ("clean", "snr40")
# Calibration-aware extension (decided 2026-12-12, before any test result; decision log 11).
# Family 'calibration': does offset-aware training keep performance under a probe-2 pose error?
# Tested in three pre-chosen mid-range errors (about lambda/2 axial, 1 lambda lateral, 2 deg),
# Dice only; the same pairs in clean / 40 dB go to 'secondary' (does the training cost anything
# when calibration is perfect?).
CAL_PAIRS = [(7, 4), (8, 3), (7, 8)]
CAL_CONDS = ("ax0.25", "lat0.50", "rot2")
CAL_METRICS = {"dice_thrombus", "dice_patent vein"}
N_BINS = 15                       # reliability-diagram bins
ROI_DILATE = 10                   # px: calibration ROI = labelled vessels dilated by ~2 mm


# ------------------------------------------------------------------ inference
def load_models(exp, runs, device):
    ckpts = sorted(glob.glob(os.path.join(runs, f"exp{exp}", "seed*", "best.pt")))
    models = []
    for ck in ckpts:
        m = make_model(exp).to(device)
        m.load_state_dict(torch.load(ck, map_location=device)["model"])
        m.eval()
        models.append((int(os.path.basename(os.path.dirname(ck))[4:]), m))
    return models


@torch.no_grad()
def logits_of(model, ds, device, mirror=False):
    """Logits for every item of ds, (N, 4, H, W) float32. With mirror=True the dataset
    already flipped the inputs; logits are flipped back so they align with the labels."""
    out = []
    for x, _ in DataLoader(ds, batch_size=16):
        z = model(x.to(device)).float().cpu()
        out.append(z.flip(-1) if mirror else z)
    return torch.cat(out).numpy()


def softmax(z, t=1.0):
    z = z / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def vessel_roi(y):
    """Labelled vessels dilated by ROI_DILATE px: calibration is measured here, because
    the far background (most pixels, trivially correct) would make any model look calibrated."""
    st = np.ones((3, 3), bool)
    return np.stack([binary_dilation(yi > 0, st, iterations=ROI_DILATE) for yi in y])


def fit_temperature_ensemble(zs, y, roi):
    """One temperature shared by all members, minimising the NLL of the AVERAGED probabilities
    inside the ROI (the ensemble is the reported model, so it is what gets calibrated)."""
    zz = [np.moveaxis(z, 1, -1)[roi] for z in zs]                  # each (P, 4)
    yy = y[roi]
    if len(yy) > 400_000:
        k = np.random.default_rng(0).choice(len(yy), 400_000, replace=False)
        zz, yy = [z[k] for z in zz], yy[k]
    best = (np.inf, 1.0)
    for t in np.exp(np.linspace(np.log(0.25), np.log(8.0), 61)):
        p = np.mean([softmax(z, t) for z in zz], axis=0)
        nll = -np.mean(np.log(p[np.arange(len(yy)), yy] + 1e-12))
        best = min(best, (nll, float(t)))
    return best[1]


def ensemble(zs, temps):
    """Average of the members' temperature-scaled softmax; mutual information per pixel."""
    ps = np.stack([softmax(z, t) for z, t in zip(zs, temps)])      # (S, N, 4, H, W)
    p = ps.mean(0)
    ent = lambda q: -(q * np.log(q + 1e-12)).sum(-3)
    mi = ent(p) - np.mean([ent(q) for q in ps], axis=0)            # (N, H, W)
    return p, mi


# ------------------------------------------------------------------ metrics
def dice(p, g):
    s = p.sum() + g.sum()
    return np.nan if s == 0 else 2.0 * np.logical_and(p, g).sum() / s


def hd95(p, g, spacing):
    if p.sum() == 0 or g.sum() == 0:
        return np.nan
    t = lambda a: torch.from_numpy(a[None, None].astype(np.float32))
    return float(compute_hausdorff_distance(t(p), t(g), percentile=95, spacing=spacing))


def ece(p, y, roi):
    """Top-label expected calibration error inside the ROI, plus the reliability bins."""
    conf = p.max(1)[roi]
    corr = (p.argmax(1) == y)[roi]
    edges = np.linspace(0, 1, N_BINS + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, N_BINS - 1)
    e, bins = 0.0, []
    for b in range(N_BINS):
        m = idx == b
        if m.any():
            e += m.mean() * abs(corr[m].mean() - conf[m].mean())
            bins.append((b, float(conf[m].mean()), float(corr[m].mean()), int(m.sum())))
    return float(e), bins


def auc(score, label):
    """ROC AUC by the Mann-Whitney statistic (ties count one half)."""
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def youden_threshold(score, label):
    cands = np.unique(np.concatenate([[0.0], score]))
    best = (-np.inf, 0.0)
    for c in cands:
        dec = score > c
        j = dec[label].mean() + (~dec[~label]).mean() - 1
        best = max(best, (j, float(c)))
    return best[1]


def image_rows(exp, cond, ds_meta, idx, y, pred, prob, mi, thr, px_area, spacing):
    rows = []
    for k, i in enumerate(idx):
        g, p = y[k], pred[k]
        r = {"exp": exp, "cond": cond}
        for key in ("sample_id", "phantom_id", "pose_id", "clot_type", "fat_mm", "clot_frac", "vein_z_mm"):
            v = ds_meta[key][i]
            r[key] = v.item() if hasattr(v, "item") else v
        for c in (1, 2, 3):
            r[f"dice_{CLASSES[c]}"] = dice(p == c, g == c)
            r[f"hd95_{CLASSES[c]}_mm"] = hd95(p == c, g == c, spacing)
        ga, pa = (g == 3).sum() * px_area, (p == 3).sum() * px_area
        r["has_thrombus"] = bool(ga > 0)
        r["thrombus_area_err_pct"] = 100 * (pa - ga) / ga if ga > 0 else np.nan
        r["thrombus_fp_area_mm2"] = pa if ga == 0 else np.nan
        r["det_score_mm2"] = pa
        r["det_positive"] = bool(pa > thr)
        r["det_correct"] = r["det_positive"] == r["has_thrombus"]
        vein = (p == 2) | (p == 3)
        r["uncertainty_mi"] = float(mi[k][vein].mean()) if vein.any() else float(mi[k].mean())
        rows.append(r)
    return rows


# ------------------------------------------------------------------ statistics
def phantom_means(rows, key):
    """{phantom_id: mean over that phantom's images, ignoring NaN}; phantoms with only NaN dropped."""
    d = {}
    for r in rows:
        d.setdefault(r["phantom_id"], []).append(r[key])
    out = {}
    for pid, v in d.items():
        v = np.array(v, dtype=float)
        if np.isfinite(v).any():
            out[pid] = float(np.nanmean(v))
    return out


def boot_ci(values, n_boot, rng, stat=np.mean):
    v = np.asarray(values, float)
    if len(v) < 2:
        return (np.nan, np.nan)
    b = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n_boot)]
    return tuple(np.percentile(b, [2.5, 97.5]))


def boot_auc(rows_by_pid, pids, n_boot, rng, other=None):
    """AUC (or paired AUC difference vs 'other') with a bootstrap over phantoms."""
    def collect(rbp, ps):
        rr = [r for p in ps for r in rbp[p]]
        return (np.array([r["det_score_mm2"] for r in rr]), np.array([r["has_thrombus"] for r in rr]))
    def stat(ps):
        a = auc(*collect(rows_by_pid, ps))
        return a - auc(*collect(other, ps)) if other is not None else a
    est = stat(pids)
    b = np.array([stat(list(rng.choice(pids, len(pids)))) for _ in range(n_boot)])
    b = b[np.isfinite(b)]
    ci = tuple(np.percentile(b, [2.5, 97.5])) if len(b) else (np.nan, np.nan)
    p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())) if other is not None and len(b) else np.nan
    return est, ci, p


def holm(pvals):
    p = np.asarray(pvals, float)
    adj = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def file_md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="HDF5 to evaluate")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--dev-data", default=None, help="development HDF5 whose 'val' split fits T and threshold "
                                                     "(default: --data)")
    ap.add_argument("--exps", type=int, nargs="+", default=sorted(EXPERIMENTS))
    ap.add_argument("--conds", nargs="+", default=None, help="conditions to evaluate (default: all in --data)")
    ap.add_argument("--runs", default=os.path.join(HERE, "runs"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--mirror-test", action="store_true", help="also evaluate the clean images mirrored")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--force", action="store_true", help="allow re-running a test evaluation")
    args = ap.parse_args()
    dev = args.dev_data or args.data
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(2026)

    # ---- run-once guard and leakage checks
    os.makedirs(args.out, exist_ok=True)
    marker = os.path.join(args.out, "TEST_EVALUATED.json")
    if args.split == "test" and os.path.exists(marker) and not args.force:
        raise SystemExit(f"{marker} exists: the test set was already evaluated "
                         f"({json.load(open(marker))['time']}). Use --force only with a documented reason.")
    meta, dmeta = read_meta(args.data), read_meta(dev)
    conds = args.conds or meta["conditions"]
    if args.split == "test":
        test_p = set(meta["phantom_id"][meta["split"] == "test"])
        dev_p = set(dmeta["phantom_id"][np.isin(dmeta["split"], ["train", "val"])])
        if os.path.abspath(dev) != os.path.abspath(args.data) and test_p & dev_p:
            print(f"note: phantom IDs {sorted(test_p & dev_p)[:5]}... occur in both files; checking anatomy")
        # near-duplicate check: identical vessel geometry would mean a shared anatomy
        geo = lambda m, s: {tuple(np.round([m[k][i] for k in ("art_y_mm", "art_z_mm", "vein_y_mm", "vein_z_mm",
                                                               "vein_r_mm")], 4)) for i in s}
        dup = geo(meta, np.flatnonzero(meta["split"] == "test")) & \
            geo(dmeta, np.flatnonzero(np.isin(dmeta["split"], ["train", "val"])))
        if dup:
            raise SystemExit(f"{len(dup)} test anatomies also occur in the development data: leakage")

    report = [f"evaluate.py  {time.strftime('%Y-%m-%d %H:%M')}  split={args.split}  data={args.data} "
              f"(md5 {file_md5(args.data)})  dev={dev}  conditions={conds}"]
    if args.split == "val":
        report.append("DEVELOPMENT CHECK: temperature and threshold are fitted and evaluated on the same "
                      "validation data, so these numbers are optimistic. Not a result.")
    if args.force:
        report.append("--force: test evaluation re-run (state the reason in the README).")

    rows, seed_rows, calib_rows, rel_rows, fitted = [], [], [], [], {}
    for exp in args.exps:
        models = load_models(exp, args.runs, device)
        if not models:
            print(f"Exp {exp}: no checkpoints, skipped")
            continue
        # ---- fit on clean validation images of the development file
        vds = DVTDataset(dev, "val", exp, conds=["clean"])
        vz = [logits_of(m, vds, device) for _, m in models]
        vroi = vessel_roi(vds.y)
        temps = [fit_temperature_ensemble(vz, vds.y, vroi)] * len(vz)
        vp, _ = ensemble(vz, temps)
        px_area = vds.pixel_mm[0] * vds.pixel_mm[1]
        vscore = (vp.argmax(1) == 3).sum((1, 2)) * px_area
        thr = youden_threshold(vscore, (vds.y == 3).any((1, 2)))      # label: thrombus in the ground truth
        fitted[exp] = {"seeds": [s for s, _ in models], "temperatures": temps, "det_threshold_mm2": thr}
        print(f"Exp {exp}: seeds {fitted[exp]['seeds']}, T = {np.round(temps, 2).tolist()}, "
              f"detection threshold {thr:.2f} mm^2 (fitted on validation)")

        cond_list = [(c, False) for c in conds] + ([("clean", True)] if args.mirror_test else [])
        for cond, mirror in cond_list:
            name = cond + ("+mirror" if mirror else "")
            ds = DVTDataset(args.data, args.split, exp, conds=[cond], mirror=mirror)
            zs = [logits_of(m, ds, device, mirror) for _, m in models]
            idx = np.arange(ds.n)
            roi = vessel_roi(ds.y)
            # per-seed results: training variability only
            for (seed, _), z in zip(models, zs):
                pr = z.argmax(1)
                sr = {"exp": exp, "cond": name, "seed": seed}
                for c in (1, 2, 3):
                    kk = [k for k in idx if c != 3 or (ds.y[k] == 3).any()]
                    sr[f"dice_{CLASSES[c]}"] = float(np.nanmean([dice(pr[k] == c, ds.y[k] == c) for k in kk]))
                seed_rows.append(sr)
            p, mi = ensemble(zs, temps)
            pred = p.argmax(1)
            rows += image_rows(exp, name, ds.meta, idx, ds.y, pred, p, mi, thr, px_area, ds.pixel_mm)
            # calibration of the ensemble, before (T = 1) and after temperature scaling
            for label, pp in (("T=1", ensemble(zs, [1.0] * len(zs))[0]), ("temperature-scaled", p)):
                e, bins = ece(pp, ds.y, roi)
                calib_rows.append({"exp": exp, "cond": name, "probabilities": label, "ece_vessel_roi": e})
                rel_rows += [{"exp": exp, "cond": name, "probabilities": label, "bin": b, "mean_conf": mc,
                              "accuracy": acc, "n_pixels": n} for b, mc, acc, n in bins]
            print(f"  {name}: {ds.n} images done", flush=True)

    if not rows:
        raise SystemExit("no trained experiments found")
    exps = sorted({r["exp"] for r in rows})
    names = sorted({r["cond"] for r in rows}, key=lambda c: (c != "clean", c))
    sel = lambda e, c: [r for r in rows if r["exp"] == e and r["cond"] == c]

    # ---- summary: phantom-level means with bootstrap CIs
    summary = []
    for c in names:
        for e in exps:
            rr = sel(e, c)
            pids = sorted({r["phantom_id"] for r in rr})
            byp = {p: [r for r in rr if r["phantom_id"] == p] for p in pids}
            s = {"cond": c, "exp": e, "name": EXPERIMENTS[e]["name"], "n_images": len(rr), "n_phantoms": len(pids)}
            for k in FG:
                # thrombus metrics only on images that have a thrombus (healthy veins: detection, FP area)
                src = [r for r in rr if r["has_thrombus"]] if k == "thrombus" else rr
                for metric in (f"dice_{k}", f"hd95_{k}_mm"):
                    pm = list(phantom_means(src, metric).values())
                    s[metric] = float(np.mean(pm)) if pm else np.nan
                    s[metric + "_ci"] = "[%.3f, %.3f]" % boot_ci(pm, args.n_boot, rng)
                sd = [x[f"dice_{k}"] for x in seed_rows if x["exp"] == e and x["cond"] == c]
                s[f"dice_{k}_sd_seeds"] = float(np.std(sd)) if sd else np.nan
            ae = list(phantom_means([r for r in rr if r["has_thrombus"]], "thrombus_area_err_pct").values())
            s["thrombus_abs_area_err_pct_median"] = float(np.median(np.abs(ae))) if ae else np.nan
            a, ci, _ = boot_auc(byp, pids, args.n_boot, rng)
            s["det_auc"], s["det_auc_ci"] = a, "[%.3f, %.3f]" % ci
            pos = [r["det_positive"] for r in rr if r["has_thrombus"]]
            neg = [not r["det_positive"] for r in rr if not r["has_thrombus"]]
            s["det_sensitivity"] = float(np.mean(pos)) if pos else np.nan
            s["det_specificity"] = float(np.mean(neg)) if neg else np.nan
            s["n_images_healthy"] = len(neg)
            summary.append(s)

    # ---- paired comparisons (phantom level), Holm-corrected per family. Tests only in the
    # TESTED_CONDS; offsets and mirroring are reported descriptively (curves with CIs).
    comps = []
    tasks = [(c, e, ref) for c in names if c in TESTED_CONDS for e, ref in PAIRS + CAL_PAIRS]
    tasks += [(c, e, ref) for c in names if c in CAL_CONDS for e, ref in CAL_PAIRS]

    def family(c, e, ref, key):
        if c in CAL_CONDS:
            return "calibration" if key in CAL_METRICS else "secondary"
        return "primary" if (c == "clean" and (e, ref, key) in PRIMARY) else "secondary"

    for c, e, ref in tasks:
            if e not in exps or ref not in exps:
                continue
            rr, base = sel(e, c), sel(ref, c)
            for k in FG:
                key = f"dice_{k}"
                src = [r for r in rr if r["has_thrombus"]] if k == "thrombus" else rr
                bsrc = [r for r in base if r["has_thrombus"]] if k == "thrombus" else base
                a, b = phantom_means(src, key), phantom_means(bsrc, key)
                common = sorted(set(a) & set(b))
                if len(common) < 6:
                    continue
                d = np.array([a[p] - b[p] for p in common])
                p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                comps.append({"cond": c, "exp": e, "vs": ref, "metric": key, "n_phantoms": len(common),
                              "mean_diff": float(d.mean()), "ci": "[%.3f, %.3f]" % boot_ci(d, args.n_boot, rng),
                              "test": "Wilcoxon signed-rank", "p_raw": float(p),
                              "family": family(c, e, ref, key)})
            byp = {p: [r for r in rr if r["phantom_id"] == p] for p in {r["phantom_id"] for r in rr}}
            bbyp = {p: [r for r in base if r["phantom_id"] == p] for p in {r["phantom_id"] for r in base}}
            pids = sorted(set(byp) & set(bbyp))
            est, ci, p = boot_auc(byp, pids, args.n_boot, rng, other=bbyp)
            comps.append({"cond": c, "exp": e, "vs": ref, "metric": "det_auc", "n_phantoms": len(pids),
                          "mean_diff": est, "ci": "[%.3f, %.3f]" % ci, "test": "paired bootstrap",
                          "p_raw": p, "family": family(c, e, ref, "det_auc")})
    for fam in ("primary", "calibration", "secondary"):
        ii = [i for i, x in enumerate(comps) if x["family"] == fam]
        for i, ph in zip(ii, holm([comps[i]["p_raw"] for i in ii])):
            comps[i]["p_holm"] = float(ph)
            comps[i]["significant_0.05"] = bool(ph < 0.05)

    # ---- subgroups (clean condition, descriptive: phantom-level mean per subgroup)
    subs = []
    vz = np.array([r["vein_z_mm"] for r in rows if r["cond"] == "clean"], float)
    tert = np.percentile(vz, [100 / 3, 200 / 3]) if len(vz) else [np.nan, np.nan]
    depth = lambda z: "shallow" if z < tert[0] else ("middle" if z < tert[1] else "deep")
    for e in exps:
        rr = sel(e, "clean")
        groups = {"fat_mm": lambda r: f"{r['fat_mm']:g} mm", "pose_id": lambda r: f"pose {r['pose_id']}",
                  "clot_type": lambda r: r["clot_type"], "vein_depth": lambda r: depth(r["vein_z_mm"])}
        for gname, fn in groups.items():
            for lev in sorted({fn(r) for r in rr}):
                g = [r for r in rr if fn(r) == lev]
                s = {"exp": e, "subgroup": gname, "level": lev, "n_images": len(g),
                     "n_phantoms": len({r["phantom_id"] for r in g})}
                for k in FG:
                    gk = [r for r in g if r["has_thrombus"]] if k == "thrombus" else g   # as in summary.csv
                    pm = list(phantom_means(gk, f"dice_{k}").values())
                    s[f"dice_{k}"] = float(np.mean(pm)) if pm else np.nan
                subs.append(s)

    # ---- risk-coverage: defer the most uncertain images first
    rc = []
    for c in names:
        for e in exps:
            rr = sorted(sel(e, c), key=lambda r: r["uncertainty_mi"])
            n, aurc = len(rr), 0.0
            for m in range(1, n + 1):
                kept = rr[:m]
                risk = 1 - np.mean([r["det_correct"] for r in kept])
                fgd = np.nanmean([np.nanmean([r[f"dice_{k}"] for k in FG]) for r in kept])
                aurc += risk / n
                rc.append({"cond": c, "exp": e, "coverage": m / n, "detection_error": float(risk),
                           "mean_fg_dice": float(fgd)})
            for s in summary:
                if s["exp"] == e and s["cond"] == c:
                    s["aurc_detection"] = float(aurc)

    # ---- write
    write_csv(os.path.join(args.out, "per_image.csv"), rows)
    write_csv(os.path.join(args.out, "per_seed.csv"), seed_rows)
    write_csv(os.path.join(args.out, "summary.csv"), summary)
    write_csv(os.path.join(args.out, "comparisons.csv"), comps)
    write_csv(os.path.join(args.out, "subgroups.csv"), subs)
    write_csv(os.path.join(args.out, "calibration.csv"), calib_rows)
    write_csv(os.path.join(args.out, "reliability.csv"), rel_rows)
    write_csv(os.path.join(args.out, "risk_coverage.csv"), rc)
    json.dump({str(k): v for k, v in fitted.items()}, open(os.path.join(args.out, "fitted_on_val.json"), "w"), indent=1)

    report.append("\nDice: phantom-level mean [95% bootstrap CI]; +/- SD across seeds")
    for c in names:
        report.append(f"\n== condition: {c} ==")
        report.append(f"{'experiment':24s} {'artery':>26s} {'patent vein':>26s} {'thrombus':>26s} {'det AUC':>22s}")
        for s in [s for s in summary if s["cond"] == c]:
            cell = lambda k: f"{s[f'dice_{k}']:.3f} {s[f'dice_{k}_ci']} ±{s[f'dice_{k}_sd_seeds']:.3f}"
            report.append(f"{s['name']:24s} " + " ".join(f"{cell(k):>26s}" for k in FG)
                          + f" {s['det_auc']:.3f} {s['det_auc_ci']:>15s}")
    if comps:
        report.append("\nPaired comparisons (phantom level; Holm-corrected within family)")
        for x in sorted(comps, key=lambda x: (x["family"] != "primary", x["cond"] != "clean", x["cond"],
                                              x["vs"], x["exp"])):
            report.append(f"  [{x['family']:9s}] {x['cond']:12s} Exp {x['exp']} vs {x['vs']} {x['metric']:16s} "
                          f"diff {x['mean_diff']:+.3f} {x['ci']}  p {x['p_raw']:.3g} -> Holm {x['p_holm']:.3g}"
                          f"  (n={x['n_phantoms']})")
    report.append("\nCalibration (top-label ECE in the vessel ROI): "
                  + "; ".join(f"Exp {x['exp']} {x['cond']} {x['probabilities']} {x['ece_vessel_roi']:.3f}"
                              for x in calib_rows if x["cond"] == "clean"))
    txt = "\n".join(report)
    open(os.path.join(args.out, "report.txt"), "w").write(txt + "\n")
    print(txt)
    if args.split == "test":
        json.dump({"time": time.strftime("%Y-%m-%d %H:%M"), "data_md5": file_md5(args.data),
                   "forced": args.force}, open(marker, "w"))
    print(f"\nwrote results to {args.out}")


if __name__ == "__main__":
    main()
