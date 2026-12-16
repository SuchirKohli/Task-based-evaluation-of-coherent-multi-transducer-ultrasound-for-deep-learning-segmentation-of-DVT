"""Summarise the external real-data test (real_infer.py): detection metrics with subject-level
bootstrap CIs, a LaTeX table and an example figure.

    python real_analysis.py --res dl_runs_nomirror/results_real --tables ../report/tables \
        --figs dl_runs_nomirror/figures --copy-to ../report/figures
"""
import argparse
import csv
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DL = os.path.join(HERE, "..", "..", "DL")
sys.path.insert(0, DL)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from evaluate import auc

N_BOOT = 2000
SEED = 2026
EXT = [-26, 26, 52, 8]         # imshow extent (y_min, y_max, z_max, z_min) in mm
CLS_COL = [(0, 0, 0, 0), (0.85, 0.2, 0.2, 0.55), (0.2, 0.5, 1.0, 0.55), (1.0, 0.85, 0.0, 0.75)]


def rate(x):
    return float(np.mean(x)) if len(x) else np.nan


def boot(fn, n, rng):
    v = []
    for _ in range(N_BOOT):
        k = rng.integers(0, n, n)
        try:
            v.append(fn(k))
        except Exception:
            pass
    v = np.array([u for u in v if np.isfinite(u)])
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if v.size else (np.nan, np.nan)


def metrics(rows, exp, mode, rng):
    y = np.array([r["thrombosis"] for r in rows], bool)
    s = np.array([r[f"exp{exp}_{mode}_thr_mm2"] for r in rows], float)
    d = np.array([r[f"exp{exp}_{mode}_detect"] for r in rows], int)
    v = np.array([r[f"exp{exp}_{mode}_vein_mm2"] for r in rows], float)
    out = {"exp": exp, "mode": mode, "n_pos": int(y.sum()), "n_neg": int((~y).sum())}
    out["auroc"] = auc(s, y)
    out["auroc_ci"] = boot(lambda k: auc(s[k], y[k]) if 0 < y[k].sum() < len(k) else np.nan, len(y), rng)
    out["sens"] = rate(d[y]); out["spec"] = rate(1 - d[~y])
    out["sens_ci"] = boot(lambda k: rate(d[k][y[k]]), len(y), rng)
    out["spec_ci"] = boot(lambda k: rate(1 - d[k][~y[k]]), len(y), rng)
    a_ = np.array([r[f"exp{exp}_{mode}_art_mm2"] for r in rows], float)
    tot = a_.sum() + v.sum()
    out["share"] = (a_.sum() / tot, (v.sum() - s.sum()) / tot, s.sum() / tot)   # artery, patent vein, thrombus
    out["vein_mm2_median"] = float(np.median(v))
    out["thr_mm2_med_pos"] = float(np.median(s[y])); out["thr_mm2_med_neg"] = float(np.median(s[~y]))
    return out


def fmt_ci(v, ci, pct=False):
    f = (lambda u: f"{100 * u:.0f}") if pct else (lambda u: f"{u:.2f}")
    return f"{f(v)} ({f(ci[0])}--{f(ci[1])})"


def load_rows(res_dir):
    rows = list(csv.DictReader(open(os.path.join(res_dir, "real_per_video.csv"))))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v) if "." in v else int(v)
            except (ValueError, TypeError):
                pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--figs", required=True)
    ap.add_argument("--copy-to", default=None)
    ap.add_argument("--examples", type=int, default=6)
    ap.add_argument("--extra", nargs="*", default=[], help="LABEL=results_dir rows (Exp 6) appended to the table")
    a = ap.parse_args()
    os.makedirs(a.tables, exist_ok=True); os.makedirs(a.figs, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(a.res, "real_per_video.csv"))))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v) if "." in v else int(v)
            except (ValueError, TypeError):
                pass
    rng = np.random.default_rng(SEED)
    res = [metrics(rows, e, m, rng) for e in (6, 1) for m in ("linear", "hist")]

    rep = []
    for o in res:
        rep.append(f"Exp {o['exp']} {o['mode']:6s}: AUROC {fmt_ci(o['auroc'], o['auroc_ci'])}, "
                   f"sens {fmt_ci(o['sens'], o['sens_ci'], True)}%, spec {fmt_ci(o['spec'], o['spec_ci'], True)}%, "
                   f"vessel-pixel share art/vein/thr {'/'.join(f'{100 * u:.0f}' for u in o['share'])}%, median vein area {o['vein_mm2_median']:.1f} mm2, "
                   f"median thrombus area pos/neg {o['thr_mm2_med_pos']:.1f}/{o['thr_mm2_med_neg']:.1f} mm2")
    n_pos, n_neg = res[0]["n_pos"], res[0]["n_neg"]
    rep.insert(0, f"{len(rows)} CFV videos from {len(rows)} subjects ({n_pos} DVT-positive, {n_neg} negative); "
                  f"probes {sorted(set(r['probe'] for r in rows))}; pixel {min(r['dx_mm'] for r in rows):.3f}-"
                  f"{max(r['dx_mm'] for r in rows):.3f} mm; depth {min(r['depth_mm'] for r in rows):.0f}-"
                  f"{max(r['depth_mm'] for r in rows):.0f} mm")
    open(os.path.join(a.res, "real_report.txt"), "w").write("\n".join(rep) + "\n")
    print("\n".join(rep))

    name = {6: "Probe 2 (Exp 6)", 1: "Probe 1 (Exp 1)"}
    mname = {"linear": "linear, 60 dB", "hist": "histogram-matched"}
    L = [r"\begin{tabular}{llcccc}", r"\toprule",
         r"Model & Intensity mapping & AUROC & Sensitivity (\%) & Specificity (\%) & Artery / vein / thrombus (\% of vessel px) \\", r"\midrule"]
    for o in res:
        o["label"] = name[o["exp"]]
    for spec in a.extra:
        lab, d = spec.split("=", 1)
        xr = load_rows(d)
        for m in ("linear", "hist"):
            o = metrics(xr, 6, m, np.random.default_rng(SEED)); o["label"] = lab; res.append(o)
            rep.append(f"{lab} {m:6s}: AUROC {fmt_ci(o['auroc'], o['auroc_ci'])}, sens {fmt_ci(o['sens'], o['sens_ci'], True)}%, "
                       f"spec {fmt_ci(o['spec'], o['spec_ci'], True)}%, share art/vein/thr {'/'.join(f'{100 * u:.0f}' for u in o['share'])}%")
            print(rep[-1])
    open(os.path.join(a.res, "real_report.txt"), "w").write("\n".join(rep) + "\n")
    for o in res:
        L.append(f"{o['label']} & {mname[o['mode']]} & {fmt_ci(o['auroc'], o['auroc_ci'])} & "
                 f"{fmt_ci(o['sens'], o['sens_ci'], True)} & {fmt_ci(o['spec'], o['spec_ci'], True)} & "
                 f"{' / '.join(f'{100 * u:.0f}' for u in o['share'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(a.tables, "tab_real.tex"), "w").write("\n".join(L) + "\n")

    # ---- example figure: rows = cases, cols = real frame | input (Exp 6, hist) | prediction overlay x 2 mappings
    z = np.load(os.path.join(a.res, "real_preds.npz"))
    y = np.array([r["thrombosis"] for r in rows])
    s = np.array([r["exp6_hist_thr_mm2"] for r in rows])
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    k = a.examples // 2
    pick = list(pos[np.argsort(-s[pos])][:1]) + list(pos[np.argsort(s[pos])][:1]) + \
        list(np.random.default_rng(SEED).choice(pos, k - 2, replace=False)) + \
        list(neg[np.argsort(-s[neg])][:1]) + list(np.random.default_rng(SEED + 1).choice(neg, k - 1, replace=False))
    pick = list(dict.fromkeys(int(i) for i in pick))
    cols = [("x_exp6_linear", "pred_exp6_linear", "Exp 6, linear 60 dB"),
            ("x_exp6_hist", "pred_exp6_hist", "Exp 6, histogram-matched"),
            ("x_exp1_hist", "pred_exp1_hist", "Exp 1, histogram-matched")]
    fig, ax = plt.subplots(len(pick), len(cols), figsize=(2.3 * len(cols), 2.05 * len(pick)), squeeze=False)
    for i, j in enumerate(pick):
        r = rows[j]
        for c, (xk, pk, title) in enumerate(cols):
            A = ax[i, c]
            A.imshow(z[xk][j].astype(float), cmap="gray", vmin=-45, vmax=0, extent=EXT, interpolation="nearest")
            A.imshow(z[pk][j], cmap=ListedColormap(CLS_COL), vmin=-0.5, vmax=3.5, extent=EXT, interpolation="nearest")
            A.set_xticks([]); A.set_yticks([])
            if i == 0:
                A.set_title(title, fontsize=8)
            ex = int(xk.split("_")[1][3:]); md = xk.split("_")[2]
            A.text(-25, 50.5, f"thr {r[f'exp{ex}_{md}_thr_mm2']:.0f} mm$^2$", color="w", fontsize=6.5)
        lab = "DVT" if r["thrombosis"] else "no DVT"
        ax[i, 0].set_ylabel(f"{r['subject']}\n{lab}", fontsize=7.5)
    fig.text(0.5, 0.005, "red artery, blue patent vein, yellow thrombus; field 52 mm wide, depth 8-52 mm",
             ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.015, 1, 1), h_pad=0.3, w_pad=0.3)
    out = os.path.join(a.figs, "fig_real_examples.png")
    fig.savefig(out, dpi=200); plt.close(fig)
    if a.copy_to:
        shutil.copy(out, a.copy_to)
    print("wrote", out)


if __name__ == "__main__":
    main()
