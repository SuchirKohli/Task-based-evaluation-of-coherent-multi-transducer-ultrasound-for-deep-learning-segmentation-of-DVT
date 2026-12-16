"""Figures and tables for saliency.py (exploratory, post hoc).

    python saliency_figures.py --sal dl_runs_nomirror/results_test_saliency \
        --test dl_runs_nomirror/results_test --figs dl_runs_nomirror/figures --tables ../report/tables
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter

from data import DVTDataset
from make_figures import INK, INK2

SHORT = {1: "T1R1", 2: "Incoherent", 3: "CoMTUS", 4: "4-path", 5: "F-DMAS", 6: "T2R2",
         7: "4-path cal-aware", 8: "CoMTUS cal-aware"}
PATHS = ["T1R1", "T1R2", "T2R1", "T2R2"]
# diverging map with a transparent centre: purple = evidence against thrombus, orange = for
DIV = LinearSegmentedColormap.from_list("po", ["#5e3c99", "#b2abd2", "#f7f7f7", "#fdb863", "#e66101"])
THR_C, VEIN_C = "#00d5ff", "#ffffff"
RNG = np.random.default_rng(2026)
NICE = {"clean": "clean", "rot2": "rotation 2°", "rot4": "rotation 4°", "lat1.00": "lateral 1 mm"}


def load(p):
    return list(csv.DictReader(open(p)))


def boot(v, n=2000):
    v = np.asarray(v, float)
    b = [v[RNG.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def crop_box(y, pad=28):
    """Rows/cols around both vessels (+pad px, ~3 mm), so the panels show the anatomy, not the field."""
    r, c = np.nonzero(y > 0)
    return slice(max(r.min() - pad, 0), r.max() + pad + 1), slice(max(c.min() - pad, 0), c.max() + pad + 1)


def show_map(ax, bg, ig, y, title, box=None):
    """Grey B-mode, then the signed attribution with opacity rising with magnitude."""
    s = gaussian_filter(ig, 1.0)
    if box is not None:
        bg, s, y = bg[box], s[box], y[box]
    ax.imshow(bg, cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    lim = np.percentile(np.abs(s), 99.5) or 1.0
    v = np.clip(s / lim, -1, 1)
    rgba = DIV((v + 1) / 2)
    rgba[..., 3] = np.abs(v) ** 0.6 * 0.95
    ax.imshow(rgba, aspect="auto", interpolation="nearest")
    for m, c, ls in (((y == 2) | (y == 3), VEIN_C, "--"), (y == 3, THR_C, "-")):
        if m.any():
            ax.contour(m.astype(float), levels=[0.5], colors=[c], linewidths=0.8, linestyles=ls)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=7.5, color=INK)


def bg_image(data, exp, cond, sid, ch=0):
    ds = DVTDataset(data, "test", exp, conds=[cond])
    i = {int(s): k for k, s in enumerate(ds.sample_id)}[sid]
    x = ds.x[0, i].astype(np.float32).clip(-45, 0) / 45 + 1
    return x[ch], ds.y[i]


def fig_maps(a, maps, summ, dice):
    samples = sorted({int(r["sample_id"]) for r in summ}, key=lambda s: [1079, 1002].index(s) if s in (1079, 1002) else s)
    exps = [1, 6, 2, 3, 4, 7]
    off = sorted({r["cond"] for r in summ} - {"clean"})[0]
    fig, axs = plt.subplots(2 * len(samples), len(exps) + 1, figsize=(1.75 * (len(exps) + 1), 1.95 * 2 * len(samples)))
    for si, sid in enumerate(samples):
        for ri, cond in enumerate(("clean", off)):
            row = axs[2 * si + ri]
            bg, y = bg_image(a.data, 3, cond, sid)
            box = crop_box(y)
            row[0].imshow(bg[box], cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
            for m, c, ls in (((y == 2) | (y == 3), VEIN_C, "--"), (y == 3, THR_C, "-")):
                row[0].contour(m[box].astype(float), levels=[0.5], colors=[c], linewidths=0.8, linestyles=ls)
            row[0].set_xticks([]); row[0].set_yticks([])
            cname = "clean" if cond == "clean" else f"{off[3:]}° rotation error" if off.startswith("rot") else off
            row[0].set_title(f"sample {sid}, {cname}\nCoMTUS input, reference", fontsize=7.5, color=INK)
            for j, e in enumerate(exps, start=1):
                key = f"{cond}_exp{e}_s{sid}"
                if key not in maps:
                    row[j].axis("off")
                    if j == 1:
                        row[j].text(0.02, 0.5, "maps under the pose\nerror: Exp 3, 4, 7 only", fontsize=7,
                                    color=INK2, transform=row[j].transAxes, va="center")
                    continue
                r = next(x for x in summ if x["cond"] == cond and int(x["exp"]) == e and int(x["sample_id"]) == sid)
                d = dice.get((e, cond, sid), np.nan)
                show_map(row[j], bg, maps[key].sum(0), y,
                         f"Exp {e} {SHORT[e]}\nDice {d:.2f}, focus {float(r['focus_vein_roi']):.2f}", box)
    h = [Line2D([], [], color="#e66101", lw=4, label="supports thrombus"),
         Line2D([], [], color="#5e3c99", lw=4, label="opposes thrombus"),
         Line2D([], [], color=THR_C, lw=1.5, label="reference thrombus"),
         Line2D([], [], color="#9a9a9a", lw=1.5, ls="--", label="reference vein (white)")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.025, 1, 1), h_pad=0.6, w_pad=0.3)
    fig.savefig(os.path.join(a.figs, "fig_saliency.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_saliency")


def fig_paths(a, maps, summ, sid=1002):
    off = sorted({r["cond"] for r in summ} - {"clean"})[0]
    fig, axs = plt.subplots(4, 4, figsize=(7.2, 7.6))
    for ri, (e, cond) in enumerate(((4, "clean"), (4, off), (7, "clean"), (7, off))):
        ig = maps[f"{cond}_exp{e}_s{sid}"]
        r = next(x for x in summ if x["cond"] == cond and int(x["exp"]) == e and int(x["sample_id"]) == sid)
        for c, p in enumerate(PATHS):
            bg, y = bg_image(a.data, 4, cond, sid, ch=c)
            share = float(r[f"share_{p}"])
            show_map(axs[ri, c], bg, ig[c], y, f"{p}: {100 * share:.0f}% of |attribution|", crop_box(y))
        cname = "clean" if cond == "clean" else f"{off[3:]}° rotation"
        axs[ri, 0].set_ylabel(f"Exp {e} {SHORT[e]}\n{cname}", fontsize=8, color=INK)
    fig.tight_layout(h_pad=0.5, w_pad=0.3)
    fig.savefig(os.path.join(a.figs, "fig_saliency_paths.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_saliency_paths")


def ablation(a):
    rows = load(os.path.join(a.sal, "ablation_per_image.csv"))
    conds = list(dict.fromkeys(r["cond"] for r in rows))
    # "probe-2 receive" (T1R2+T2R2) gave the same result as T2R2 alone: kept in the CSV, not shown
    variants = [v for v in dict.fromkeys(r["ablated"] for r in rows) if not v.startswith("probe-2")]
    out, res = [], {}
    for e in ("4", "7"):
        for c in conds:
            sel = [r for r in rows if r["exp"] == e and r["cond"] == c]
            by = {}
            for r in sel:
                by.setdefault((r["ablated"], int(r["phantom_id"])), []).append(float(r["dice_thrombus"]))
            pm = {k: np.mean(v) for k, v in by.items()}
            pids = sorted({p for _, p in pm})
            base = np.array([pm[("none", p)] for p in pids])
            res[(e, c, "none")] = (base.mean(), *boot(base))
            for v in variants[1:]:
                d = np.array([pm[(v, p)] for p in pids]) - base
                res[(e, c, v)] = (d.mean(), *boot(d))
                out.append({"exp": e, "cond": c, "ablated": v, "mean_drop": d.mean(), "lo": res[(e, c, v)][1],
                            "hi": res[(e, c, v)][2], "intact": base.mean(), "n_phantoms": len(pids)})
    with open(os.path.join(a.sal, "ablation_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    cl = {"clean": "clean", "rot2": r"rot.\ 2$^\circ$", "rot4": r"rot.\ 4$^\circ$", "lat1.00": r"lat.\ 1\,mm",
          "ax0.50": r"ax.\ 0.5\,mm", "rot1": r"rot.\ 1$^\circ$"}
    L = [r"\begin{tabular}{@{}l " + "c" * (2 * len(conds)) + r"@{}}", r"\toprule",
         r" & \multicolumn{%d}{c}{Exp 4 (4 paths)} & \multicolumn{%d}{c}{Exp 7 (4 paths, cal.-aware)}\\" % (len(conds), len(conds)),
         r"\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}" % (1 + len(conds), 2 + len(conds), 1 + 2 * len(conds)),
         r"Input path set to black & " + " & ".join([cl.get(c, c) for c in conds] * 2) + r"\\", r"\midrule",
         r"none (intact thrombus Dice) & " + " & ".join(f"{res[(e, c, 'none')][0]:.2f}" for e in ("4", "7") for c in conds) + r"\\",
         r"\addlinespace"]
    for v in variants[1:]:
        L.append(v + " & " + " & ".join(f"{res[(e, c, v)][0]:+.2f}" for e in ("4", "7") for c in conds)
                 .replace("+", "$+$").replace("-", "$-$") + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(a.tables, "tab_ablation.tex"), "w") as fh:
        fh.write("% generated by DL/saliency_figures.py -- do not edit\n" + "\n".join(L) + "\n")
    print("wrote tab_ablation")

    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.0), sharey=True)
    cols = {"clean": "#6b6b6b", "rot2": "#fdb863", "rot4": "#e66101", "lat1.00": "#5e3c99", "rot1": "#f7d9b0",
            "ax0.50": "#b2abd2"}
    w = 0.8 / len(conds)
    for ax, e in zip(axs, ("4", "7")):
        for k, c in enumerate(conds):
            xs = np.arange(len(variants) - 1) + (k - (len(conds) - 1) / 2) * w
            m = [res[(e, c, v)][0] for v in variants[1:]]
            lo = [res[(e, c, v)][0] - res[(e, c, v)][1] for v in variants[1:]]
            hi = [res[(e, c, v)][2] - res[(e, c, v)][0] for v in variants[1:]]
            ax.bar(xs, m, w * 0.92, color=cols.get(c, "#999"), yerr=[lo, hi], error_kw=dict(lw=0.8, ecolor=INK2),
                   label=f"{NICE.get(c, c)} (intact {res[(e, c, 'none')][0]:.2f})")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(np.arange(len(variants) - 1))
        ax.set_xticklabels([v.replace(" (", "\n(") for v in variants[1:]], fontsize=7)
        ax.set_title(f"Exp {e} {SHORT[int(e)]}", fontsize=9, color=INK)
        ax.legend(fontsize=6.5, title="condition", title_fontsize=6.5, loc="lower left")
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("change in thrombus Dice\nwhen the path is blacked out")
    fig.tight_layout()
    fig.savefig(os.path.join(a.figs, "fig_ablation.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_ablation")
    for r in out:
        print(f"  Exp {r['exp']} {r['cond']:<8} {r['ablated']:<28} {r['mean_drop']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
              f"  (intact {r['intact']:.3f}, n {r['n_phantoms']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sal", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--data", default="../dataset/dvt_test.h5")
    ap.add_argument("--figs", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--only", choices=["maps", "ablation"], default=None)
    a = ap.parse_args()
    if a.only != "ablation":
        maps = dict(np.load(os.path.join(a.sal, "ig_maps.npz")))
        summ = load(os.path.join(a.sal, "ig_summary.csv"))
        dice = {(int(r["exp"]), r["cond"], int(r["sample_id"])): float(r["dice_thrombus"])
                for r in load(os.path.join(a.test, "per_image.csv"))}
        fig_maps(a, maps, summ, dice)
        fig_paths(a, maps, summ)
        print("IG summary:")
        for r in summ:
            print("  " + ", ".join(f"{k} {float(v):.3f}" if k not in ("cond",) else f"{v}" for k, v in r.items() if v != ""))
    if a.only != "maps" and os.path.exists(os.path.join(a.sal, "ablation_per_image.csv")):
        ablation(a)


if __name__ == "__main__":
    main()
