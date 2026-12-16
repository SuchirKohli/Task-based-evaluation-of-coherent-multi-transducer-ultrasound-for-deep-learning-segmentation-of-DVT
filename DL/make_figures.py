"""Report figures from evaluate.py outputs (no model inference here; see qualitative.py).

    python make_figures.py --results results_test [--separation results_separation \
                           --manifest ../dataset/test_manifest.csv] --out figures

Figures (PNG, 200 dpi) and the data behind each (CSV, same name):
  fig_main_clean        Dice per structure and detection AUC, clean test images, phantom-level
                        mean and 95% bootstrap CI per experiment (Q1).
  fig_offset            Dice (thrombus, patent vein) and detection AUC against the probe-2
                        calibration offset: axial, lateral, rotation (Q2a). 0 = clean.
  fig_separation        Dice against probe separation (Q2b); phantoms valid at every pose only;
                        training separations shaded.
  fig_noise             clean vs 40 dB vs mirrored, per experiment (robustness).
  fig_reliability       pixel reliability diagrams in the vessel region, before/after
                        temperature scaling (clean).
  fig_risk_coverage     detection error when the most uncertain images are deferred (clean).

Colours (validated for colour-vision deficiency with the dataviz palette checker; all pairs
pass): Exp 1, the baseline, is neutral grey; Exps 2-5 are yellow, blue, aqua, red. Every
series also has its own marker and a direct label, so identity never depends on colour.
"""
import argparse
import csv
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import EXPERIMENTS

STYLE = {1: ("#6b6b6b", "o"), 2: ("#f2a600", "s"), 3: ("#257de0", "D"), 4: ("#00b894", "^"), 5: ("#ec4647", "v"),
         6: ("#2b2b2b", "X"),
         7: ("#00b894", "^"), 8: ("#257de0", "D")}     # calibration-aware: parent's colour, dashed line
LS = {7: "--", 8: "--"}
SHORT = {1: "T1R1", 2: "Incoherent", 3: "CoMTUS", 4: "4-path", 5: "F-DMAS", 6: "T2R2",
         7: "4-path cal-aware", 8: "CoMTUS cal-aware"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SEPARATION_MM = {1: 28, 2: 32, 3: 34, 4: 22, 5: 40, 6: 44}     # 2 x probe_y of each test pose
TRAIN_SEP = (28, 34)

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "lines.linewidth": 2, "lines.markersize": 5})


def read_csv(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def ci(s):
    m = re.findall(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?|nan", str(s))
    return (float(m[0]), float(m[1])) if len(m) == 2 else (np.nan, np.nan)


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def save(fig, out, name, rows):
    place_labels(fig)
    fig.savefig(os.path.join(out, name + ".png"), dpi=200, bbox_inches="tight")
    write_csv(os.path.join(out, name + ".csv"), rows)
    plt.close(fig)
    print("wrote", name)


_LABELS = {}


def end_label(ax, x, y, e):
    """Queue a direct label at a line end; place_labels() spaces them so none overlap."""
    if np.isfinite(y):
        _LABELS.setdefault(ax, []).append((x, y, SHORT[e]))


def place_labels(fig, min_gap=0.075):
    """Spread each axis' end labels vertically (min_gap = fraction of the y range), then draw them
    with a thin leader to the line end when moved."""
    for ax, items in _LABELS.items():
        if ax.figure is not fig:
            continue
        lo, hi = ax.get_ylim()
        gap = min_gap * (hi - lo)
        items = sorted(items, key=lambda t: t[1])
        ys = [t[1] for t in items]
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + gap)
        shift = max(0.0, ys[-1] - hi) if ys else 0.0
        ys = [y - shift for y in ys]
        for (x, y0, txt), y in zip(items, ys):
            ax.annotate(txt, (x, y0), xytext=(x, y), textcoords="data", va="center", ha="left",
                        fontsize=7.5, color=INK, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=GRID, lw=0.6) if abs(y - y0) > 1e-12 else None)
            ax.texts[-1].set_position((x, y))
            ax.texts[-1].xyann = (x, y)
        # offset text right of the end point
        for t in ax.texts[-len(items):]:
            t.set_transform(ax.transData + matplotlib.transforms.ScaledTranslation(4 / 72, 0, fig.dpi_scale_trans))
    for ax in [a for a in _LABELS if a.figure is fig]:
        del _LABELS[ax]


# ------------------------------------------------------------------ Q1
def fig_main(summary, out):
    rows = [s for s in summary if s["cond"] == "clean"]
    exps = sorted(int(s["exp"]) for s in rows)
    metrics = [("dice_artery", "Artery Dice"), ("dice_patent vein", "Patent-vein Dice"),
               ("dice_thrombus", "Thrombus Dice\n(images with thrombus)"), ("det_auc", "Thrombus detection AUC")]
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.6), sharey=True)
    data = []
    for ax, (k, title) in zip(axs, metrics):
        for yi, e in enumerate(exps):
            s = next(r for r in rows if int(r["exp"]) == e)
            lo, hi = ci(s[k + "_ci"])
            c, m = STYLE[e]
            ax.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle="round")
            ax.plot(s[k], yi, m, color=c, ms=7, mec="white", mew=1)
            data.append({"metric": k, "exp": e, "mean": s[k], "ci_lo": lo, "ci_hi": hi, "n_phantoms": s["n_phantoms"]})
        ax.set_title(title, fontsize=9, color=INK)
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(range(len(exps)), [f"Exp {e}  {SHORT[e]}" for e in exps])
    axs[0].invert_yaxis()
    fig.suptitle("Clean test images: phantom-level mean and 95% bootstrap CI", fontsize=9.5, color=INK, y=1.13)
    save(fig, out, "fig_main_clean", data)


def fig_noise(summary, out):
    conds = [c for c in ("clean", "snr40", "clean+mirror") if any(s["cond"] == c for s in summary)]
    if len(conds) < 2:
        return
    exps = sorted({int(s["exp"]) for s in summary})
    fig, axs = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True)
    data = []
    for ax, k, title in zip(axs, ["dice_thrombus", "dice_patent vein"], ["Thrombus Dice", "Patent-vein Dice"]):
        for e in exps:
            ys, los, his = [], [], []
            for c in conds:
                s = next((r for r in summary if int(r["exp"]) == e and r["cond"] == c), None)
                y = s[k] if s else np.nan
                lo, hi = ci(s[k + "_ci"]) if s else (np.nan, np.nan)
                ys.append(y); los.append(lo); his.append(hi)
                data.append({"metric": k, "exp": e, "cond": c, "mean": y, "ci_lo": lo, "ci_hi": hi})
            x = np.arange(len(conds)) + (e - 3) * 0.07
            col, m = STYLE[e]
            ax.errorbar(x, ys, yerr=[np.subtract(ys, los), np.subtract(his, ys)], fmt=m + LS.get(e, "-"), color=col,
                        ms=5, lw=1.5, capsize=0, elinewidth=1.2)
            end_label(ax, x[-1], ys[-1], e)
        ax.set_xticks(range(len(conds)), [{"clean": "clean", "snr40": "40 dB noise", "clean+mirror": "mirrored"}[c]
                                          for c in conds])
        ax.set_title(title, fontsize=9, color=INK)
    save(fig, out, "fig_noise", data)


# ------------------------------------------------------------------ Q2a
def parse_offset(c):
    for pre, kind in (("ax", "axial (mm)"), ("lat", "lateral (mm)"), ("rot", "rotation (deg)")):
        if c.startswith(pre):
            try:
                return kind, float(c[len(pre):])
            except ValueError:
                return None
    return None


def fig_offset(summary, out):
    kinds = ["axial (mm)", "lateral (mm)", "rotation (deg)"]
    offs = {k: sorted({parse_offset(s["cond"])[1] for s in summary if parse_offset(s["cond"]) and
                       parse_offset(s["cond"])[0] == k}) for k in kinds}
    kinds = [k for k in kinds if offs[k]]
    if not kinds:
        print("no offset conditions in results: fig_offset skipped")
        return
    exps = sorted({int(s["exp"]) for s in summary})
    # detection AUC is omitted: it stays >= 0.99 for every two-probe model at every offset (see summary.csv)
    metrics = [("dice_thrombus", "Thrombus Dice"), ("dice_patent vein", "Patent-vein Dice")]
    fig, axs = plt.subplots(len(metrics), len(kinds), figsize=(3.4 * len(kinds), 2.3 * len(metrics)),
                            sharey="row", squeeze=False)
    data = []
    for j, kind in enumerate(kinds):
        xs = [0.0] + offs[kind]
        conds = ["clean"] + [next(s["cond"] for s in summary if parse_offset(s["cond"]) == (kind, v)) for v in offs[kind]]
        for i, (k, title) in enumerate(metrics):
            ax = axs[i, j]
            for e in exps:
                ys, los, his = [], [], []
                for c in conds:
                    s = next(r for r in summary if int(r["exp"]) == e and r["cond"] == c)
                    lo, hi = ci(s[k + "_ci"])
                    ys.append(s[k]); los.append(lo); his.append(hi)
                    data.append({"offset": kind, "value": xs[conds.index(c)], "metric": k, "exp": e,
                                 "mean": s[k], "ci_lo": lo, "ci_hi": hi})
                col, m = STYLE[e]
                ax.plot(xs, ys, m + LS.get(e, "-"), color=col, ms=5, mec="white", mew=0.8,
                        label=f"Exp {e} {SHORT[e]}")
            if i == 0:
                ax.set_title(f"probe-2 {kind.split()[0]} offset", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(title)
            if i == len(metrics) - 1:
                ax.set_xlabel(kind)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Assumed probe-2 pose wrong by the offset (channel data unchanged); phantom-level means "
                 "(95% CIs in fig_offset.csv)", fontsize=9, color=INK, y=1.0)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, out, "fig_offset", data)


# ------------------------------------------------------------------ Q2b
def fig_separation(per_image, manifest, out, n_boot=2000):
    man = read_csv(manifest)
    ok = {}
    for r in man:
        ok.setdefault(int(r["phantom_id"]), []).append(int(r["pose_geometry_ok"]))
    keep = {p for p, v in ok.items() if all(v)}
    rows = [r for r in per_image if r["cond"] == "clean" and int(r["phantom_id"]) in keep]
    poses = sorted({int(r["pose_id"]) for r in rows})
    exps = sorted({int(r["exp"]) for r in rows})
    rng = np.random.default_rng(2026)
    metrics = [("dice_thrombus", "Thrombus Dice (images with thrombus)"), ("dice_patent vein", "Patent-vein Dice")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    data = []
    for ax, (k, title) in zip(axs, metrics):
        ax.axvspan(*TRAIN_SEP, color="#f2f2f2", zorder=0)
        ax.text(np.mean(TRAIN_SEP), 0.02, "training\nseparations", ha="center", va="bottom", fontsize=7, color=INK2,
                transform=ax.get_xaxis_transform())
        for e in exps:
            xs, ys, los, his = [], [], [], []
            for q in sorted(poses, key=lambda q: SEPARATION_MM[q]):
                src = [r for r in rows if int(r["exp"]) == e and int(r["pose_id"]) == q
                       and (k != "dice_thrombus" or r["has_thrombus"] in (True, "True", 1.0))]
                v = np.array([r[k] for r in src], float)
                v = v[np.isfinite(v)]          # one image per phantom and pose, so this is phantom level
                if not len(v):
                    continue
                b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
                lo, hi = np.percentile(b, [2.5, 97.5])
                xs.append(SEPARATION_MM[q]); ys.append(v.mean()); los.append(lo); his.append(hi)
                data.append({"metric": k, "exp": e, "pose_id": q, "separation_mm": SEPARATION_MM[q],
                             "in_training": TRAIN_SEP[0] <= SEPARATION_MM[q] <= TRAIN_SEP[1],
                             "mean": v.mean(), "ci_lo": lo, "ci_hi": hi, "n_phantoms": len(v)})
            col, m = STYLE[e]
            if e in (1, 3):                     # bands for the baseline and CoMTUS only, for legibility
                ax.fill_between(xs, los, his, color=col, alpha=0.12, lw=0)
            ax.plot(xs, ys, m + LS.get(e, "-"), color=col, ms=5, mec="white", mew=0.8, label=f"Exp {e} {SHORT[e]}")
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("probe separation (mm)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(f"Probe separation, clean test images, {len(keep)} phantoms valid at every pose; "
                 "bands = 95% bootstrap CI (Exp 1 and 3; all CIs in fig_separation.csv)", fontsize=9, color=INK, y=1.02)
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))
    save(fig, out, "fig_separation", data)


# ------------------------------------------------------------------ calibration / deferral
def fig_reliability(rel, calib, out):
    rel = [r for r in rel if r["cond"] == "clean"]
    exps = sorted({int(r["exp"]) for r in rel})
    if not exps:
        return
    fig, axs = plt.subplots(1, len(exps), figsize=(2.4 * len(exps), 2.6), sharey=True, squeeze=False)
    for ax, e in zip(axs[0], exps):
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (3, 3)))
        for lab, ls in (("T=1", (0, (2, 2))), ("temperature-scaled", "-")):
            rr = sorted((r for r in rel if int(r["exp"]) == e and r["probabilities"] == lab), key=lambda r: r["bin"])
            ece = next((c["ece_vessel_roi"] for c in calib if int(c["exp"]) == e and c["cond"] == "clean"
                        and c["probabilities"] == lab), np.nan)
            ax.plot([r["mean_conf"] for r in rr], [r["accuracy"] for r in rr], ls=ls, color=STYLE[e][0], lw=1.6,
                    label=f"{'raw' if lab == 'T=1' else 'scaled'} (ECE {ece:.3f})")
        ax.set_title(f"Exp {e} {SHORT[e]}", fontsize=9, color=INK)
        ax.set_xlabel("confidence")
        ax.legend(fontsize=6.5, loc="upper left")
    axs[0, 0].set_ylabel("accuracy")
    save(fig, out, "fig_reliability", [r for r in rel])


def fig_risk_coverage(rc, out):
    rc = [r for r in rc if r["cond"] == "clean"]
    exps = sorted({int(r["exp"]) for r in rc})
    if not exps:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for e in exps:
        rr = sorted((r for r in rc if int(r["exp"]) == e), key=lambda r: r["coverage"])
        col, m = STYLE[e]
        ax.plot([r["coverage"] for r in rr], [r["detection_error"] for r in rr], LS.get(e, "-"), color=col, lw=1.8,
                label=f"Exp {e} {SHORT[e]}")
    ax.set_xlabel("coverage (fraction of images kept, least uncertain first)")
    ax.set_ylabel("thrombus detection error")
    ax.set_xlim(0, 1.0)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.5, frameon=False)
    save(fig, out, "fig_risk_coverage", rc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="evaluate.py output folder (dvt_test.h5)")
    ap.add_argument("--separation", default=None, help="evaluate.py output folder (dvt_test_separation.h5)")
    ap.add_argument("--manifest", default=None, help="test_manifest.csv (for the all-poses-valid rule)")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summary = read_csv(os.path.join(a.results, "summary.csv"))
    fig_main(summary, a.out)
    fig_noise(summary, a.out)
    fig_offset(summary, a.out)
    fig_reliability(read_csv(os.path.join(a.results, "reliability.csv")),
                    read_csv(os.path.join(a.results, "calibration.csv")), a.out)
    fig_risk_coverage(read_csv(os.path.join(a.results, "risk_coverage.csv")), a.out)
    if a.separation:
        fig_separation(read_csv(os.path.join(a.separation, "per_image.csv")), a.manifest, a.out)


if __name__ == "__main__":
    main()
