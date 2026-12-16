"""Example images: input, reference label and prediction for every experiment (FP 4c).

    python qualitative.py --data ../dataset/dvt_test.h5 --split test --results results_test \
                          --runs runs --out figures [--cond clean]

Rows are chosen from results/per_image.csv, never by eye: the thrombus images with
the best, median and worst Dice averaged over the experiments, plus the healthy image
with the largest false-positive thrombus area. Every panel uses the same display
window (-45 to 0 dB) and the same label colours. Predictions come from each
experiment's 3-seed ensemble with the temperatures in results/fitted_on_val.json.
Exps 4 and 7 have 4 input channels; the T1R1 channel is shown under the prediction.
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from data import DVTDataset, EXPERIMENTS
from evaluate import ensemble, load_models, logits_of

# label colours: validated as a set (all pairs) with the dataviz palette checker
CLS = {1: ("artery", "#f2a600"), 2: ("patent vein", "#257de0"), 3: ("thrombus", "#ec4647")}
SHORT = {1: "T1R1", 2: "Incoherent", 3: "CoMTUS", 4: "4-path", 5: "F-DMAS", 6: "T2R2",
         7: "4-path cal-aware", 8: "CoMTUS cal-aware"}


def pick_rows(per_image, cond):
    rows = [r for r in per_image if r["cond"] == cond]
    by = {}
    for r in rows:
        by.setdefault(int(r["sample_id"]), []).append(r)
    thr, healthy = [], []
    for sid, rr in by.items():
        if rr[0]["has_thrombus"] == "True":
            d = [float(r["dice_thrombus"]) for r in rr if r["dice_thrombus"] not in ("", "nan")]
            if d:
                thr.append((np.mean(d), sid))
        else:
            fp = [float(r["thrombus_fp_area_mm2"] or 0) for r in rr]
            healthy.append((np.mean(fp), sid))
    thr.sort()
    picks = []
    if thr:
        picks += [("best thrombus Dice", thr[-1][1]), ("median thrombus Dice", thr[len(thr) // 2][1]),
                  ("worst thrombus Dice", thr[0][1])]
    if healthy:
        picks.append(("healthy, largest false-positive area", max(healthy)[1]))
    return picks


def overlay(ax, img, lab, title):
    ax.imshow(img, cmap="gray", vmin=-45, vmax=0, aspect="auto", interpolation="nearest")
    for c, (_, col) in CLS.items():
        m = (lab == c).astype(float)
        if m.any():
            ax.contour(m, levels=[0.5], colors=[col], linewidths=1.1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=8, color="#1f1f1f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--results", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--cond", default="clean")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--exps", type=int, nargs="+", default=None, help="subset of experiments (default: all)")
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    ap.add_argument("--samples", type=int, nargs="+", default=None,
                    help="show these sample IDs instead of the rule-based picks (e.g. training images, "
                         "which have no per_image.csv); Dice is computed here from the prediction")
    ap.add_argument("--row-labels", nargs="+", default=None, help="labels for the --samples rows")
    ap.add_argument("--no-title", action="store_true", help="omit the figure title (for composite figures)")
    ap.add_argument("--no-legend", action="store_true", help="omit the label-colour legend")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fitted = json.load(open(os.path.join(a.results, "fitted_on_val.json")))
    if a.samples:
        labs = a.row_labels or [f"{a.split} sample"] * len(a.samples)
        picks = list(zip(labs, a.samples))
    else:
        per_image = list(csv.DictReader(open(os.path.join(a.results, "per_image.csv"))))
        picks = pick_rows(per_image, a.cond)
    exps = a.exps or sorted(int(e) for e in fitted)
    device = "cpu"

    preds, inputs, gt, idx = {}, {}, None, None
    for e in exps:
        ds = DVTDataset(a.data, a.split, e, conds=[a.cond])
        if idx is None:
            pos = {int(s): i for i, s in enumerate(ds.sample_id)}
            idx = [pos[sid] for _, sid in picks]
            gt = ds.y[idx]
            px_mm2 = float(ds.pixel_mm[0] * ds.pixel_mm[1])
        models = load_models(e, a.runs, device)
        temps = fitted[str(e)]["temperatures"]
        sub = torch_subset(ds, idx)
        zs = [logits_of(m, sub, device) for _, m in models]
        preds[e] = ensemble(zs, temps)[0].argmax(1)
        x = ds.x[0, idx].astype(np.float32)
        inputs[e] = x[:, 0]                      # Exp 4: T1R1 channel

    ncol = len(exps) + 1
    fig, axs = plt.subplots(len(picks), ncol, figsize=(1.9 * ncol, 2.0 * len(picks)), squeeze=False)
    for i, (why, sid) in enumerate(picks):
        overlay(axs[i, 0], inputs[exps[0]][i], gt[i], f"reference label\n(on T1R1), sample {sid}")
        axs[i, 0].set_ylabel(why, fontsize=8)
        for j, e in enumerate(exps, start=1):
            p, g = preds[e][i] == 3, gt[i] == 3       # same Dice and FP-area definitions as evaluate.py
            if g.any():
                dtxt = f"thr. Dice {2 * (p & g).sum() / (p.sum() + g.sum()):.2f}"
            else:
                dtxt = f"FP {p.sum() * px_mm2:.1f} mm²"
            overlay(axs[i, j], inputs[e][i], preds[e][i], f"Exp {e} {SHORT[e]}\n{dtxt}")
    handles = [Line2D([], [], color=c, lw=2, label=n) for n, c in CLS.values()]
    if not a.no_legend:
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    how = (f"Samples {', '.join(map(str, a.samples))} given on the command line."
           if a.samples else "Rows chosen from the per-image results (not by eye).")
    if not a.no_title:
        fig.suptitle(f"Condition '{a.cond}', {a.split} split, display window -45 to 0 dB, 44 x 52 mm. {how}",
                     fontsize=8.5, y=1.0)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    name = f"fig_examples_{a.cond.replace('+', '_')}{a.tag}"
    fig.savefig(os.path.join(a.out, name + ".png"), dpi=200, bbox_inches="tight")
    with open(os.path.join(a.out, name + ".csv"), "w") as fh:
        fh.write("row,reason,sample_id\n" + "".join(f"{i},{w},{s}\n" for i, (w, s) in enumerate(picks)))
    print("wrote", name)


def torch_subset(ds, idx):
    from torch.utils.data import Subset
    # Subset over items; with a single condition and no augmentation, item i == sample i
    return Subset(ds, idx)


if __name__ == "__main__":
    main()
