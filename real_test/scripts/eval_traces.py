"""Score every method's segmentation of the real frames against the hand traces.

Per traced frame: Dice of artery, of whole vein (patent vein + thrombus vs traced vein incl.
clot), of any vessel (all foreground), and the artery/vein swap fraction (share of traced vessel
pixels that the model labels as the OTHER vessel). Frame-level bootstrap 95% CIs (one frame
per subject, so frames = subjects). Frames flagged 'no vessel identifiable' are excluded from
the Dice averages.

    python eval_traces.py --ann ../annotation --out ../results/traces \
        --full baseline_exp6_linear=../results/baseline/real_preds.npz:pred_exp6_linear ... \
        --cv finetune=../runs/finetune/cv_preds.npz
"""
import argparse
import csv
import os

import numpy as np

N_BOOT, SEED = 2000, 2026


def dice(p, g):
    s = p.sum() + g.sum()
    return np.nan if s == 0 else 2 * np.logical_and(p, g).sum() / s


def scores(pred, gt):
    art_g, vein_g = gt == 1, gt >= 2
    art_p, vein_p = pred == 1, pred >= 2
    ves_g = art_g | vein_g
    swap = (np.logical_and(art_g, vein_p).sum() + np.logical_and(vein_g, art_p).sum()) / max(ves_g.sum(), 1)
    return {"dice_artery": dice(art_p, art_g), "dice_vein": dice(vein_p, vein_g),
            "dice_vessel": dice(pred > 0, ves_g), "swap": swap if ves_g.any() else np.nan}


def ci(v, rng):
    v = v[np.isfinite(v)]
    if not v.size:
        return np.nan, np.nan, np.nan
    b = [np.mean(v[rng.integers(0, v.size, v.size)]) for _ in range(N_BOOT)]
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--full", nargs="*", default=[], help="NAME=npz:key, prediction for all frames (indexed by idx)")
    ap.add_argument("--cv", nargs="*", default=[], help="NAME=cv_preds.npz (held-out probabilities of traced frames)")
    ap.add_argument("--table", default=None)
    ap.add_argument("--labels", nargs="*", default=[], help="NAME=display label for the table")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tm = np.load(os.path.join(a.ann, "trace_masks.npz"))
    keys, idx, gt, none = tm["key"], tm["idx"], tm["mask"], tm["flags"][:, 0].astype(bool)
    preds = {}
    for s in a.full:
        name, rest = s.split("=", 1); path, key = rest.rsplit(":", 1)
        preds[name] = np.load(path)[key][idx]
    for s in a.cv:
        name, path = s.split("=", 1)
        z = np.load(path)
        if int(z["done"]) < len(np.unique(z["fold"])):
            raise SystemExit(f"{path}: only {int(z['done'])} folds finished")
        order = {k: i for i, k in enumerate(z["key"])}
        preds[name] = z["prob"].astype(np.float32).argmax(1)[[order[k] for k in keys]]
    rows, summ = [], []
    rng = np.random.default_rng(SEED)
    for name, P in preds.items():
        per = []
        for j in range(len(keys)):
            r = {"method": name, "key": keys[j], "idx": int(idx[j]), "no_vessel_flag": int(none[j])}
            r.update(scores(P[j], gt[j]))
            per.append(r)
        rows += per
        s = {"method": name}
        for m in ("dice_artery", "dice_vein", "dice_vessel", "swap"):
            v = np.array([r[m] for r in per if not r["no_vessel_flag"]], float)
            s[m], s[m + "_lo"], s[m + "_hi"] = ci(v, rng)
            s["n_" + m] = int(np.isfinite(v).sum())
        summ.append(s)
        print(f"{name:28s} artery {s['dice_artery']:.2f} [{s['dice_artery_lo']:.2f}, {s['dice_artery_hi']:.2f}]  "
              f"vein {s['dice_vein']:.2f} [{s['dice_vein_lo']:.2f}, {s['dice_vein_hi']:.2f}]  "
              f"any vessel {s['dice_vessel']:.2f} [{s['dice_vessel_lo']:.2f}, {s['dice_vessel_hi']:.2f}]  "
              f"swap {s['swap']:.2f}  (n={s['n_dice_vessel']})")
    for fn, data in (("trace_scores_per_frame.csv", rows), ("trace_scores_summary.csv", summ)):
        with open(os.path.join(a.out, fn), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader(); w.writerows(data)
    if a.table:
        lab = dict(s.split("=", 1) for s in a.labels)
        f = lambda s, m: f"{s[m]:.2f} ({s[m + '_lo']:.2f}--{s[m + '_hi']:.2f})"
        L = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Model & Artery Dice & Vein Dice & Any-vessel Dice & Artery/vein swap \\", r"\midrule"]
        for s in summ:
            L.append(f"{lab.get(s['method'], s['method'])} & {f(s, 'dice_artery')} & {f(s, 'dice_vein')} & "
                     f"{f(s, 'dice_vessel')} & {100 * s['swap']:.0f}\\% \\\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        open(a.table, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
