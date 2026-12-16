"""Training curves for the report: loss and validation mean foreground Dice per epoch,
mean over the 3 seeds of each experiment (thin lines: single seeds).

    python plot_training_curves.py --runs dl_runs_nomirror --out dl_runs_nomirror/figures

Exps 7-8 validate on clean, 40 dB and calibration-error images, so their validation Dice is not
on the same images as Exps 1-6.
"""
import argparse, csv, glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from make_figures import STYLE, LS, SHORT

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
rows = []
for e in range(1, 9):
    logs = sorted(glob.glob(os.path.join(a.runs, f"exp{e}", "seed*", "log.csv")))
    if not logs:
        continue
    col, m = STYLE[e]
    for ax, k in zip(axs, ["loss", "val_mean_dice"]):
        curves = []
        for f in logs:
            r = list(csv.DictReader(open(f)))
            x = [int(t["epoch"]) for t in r]; y = [float(t[k]) for t in r]
            ax.plot(x, y, LS.get(e, "-"), color=col, lw=0.5, alpha=0.35)
            curves.append(y)
        n = min(map(len, curves))
        mean = np.mean([c[:n] for c in curves], 0)
        ax.plot(range(1, n + 1), mean, LS.get(e, "-"), color=col, lw=1.8, label=f"Exp {e} {SHORT[e]}")
        for i, v in enumerate(mean, 1):
            rows.append({"exp": e, "metric": k, "epoch": i, "mean_over_seeds": v})
axs[0].set_title("training loss (Dice + CE)", fontsize=9); axs[0].set_xlabel("epoch")
axs[1].set_title("validation mean foreground Dice", fontsize=9); axs[1].set_xlabel("epoch")
axs[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.5, frameon=False)
for ax in axs:
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(a.out, "fig_training_curves.png"), dpi=200, bbox_inches="tight")
with open(os.path.join(a.out, "fig_training_curves.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("wrote fig_training_curves (mean curve truncated to the shortest seed)")
