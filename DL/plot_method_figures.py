"""Method figures for the report (no model inference):

  fig_simulation    one development phantom: k-Wave sound-speed map with the two probes, plane-wave
                    directions and the imaged region; the reference label; and the T1R1, T2R2 and
                    CoMTUS DAS B-modes of the same sample.
  fig_architecture  the MONAI U-Net as configured in train.py, with the shapes traced from the model.

    python plot_method_figures.py --sample 29 --dataset ../dataset --out dl_runs_nomirror/figures
"""
import argparse
import json
import os

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

INK, INK2 = "#1f1f1f", "#6b6b6b"
CLS_COL = ["#ffffff", "#f2a600", "#257de0", "#ec4647"]     # background, artery, patent vein, thrombus


# ------------------------------------------------------------------ simulation
def load_sample(root, sid):
    with h5py.File(os.path.join(root, "colab_export", "samples", f"sample_{sid:04d}.mat")) as h:
        c = np.array(h["c"]).T                                   # (Nx axial, Ny lateral)
        cfg = json.loads("".join(map(chr, np.array(h["cfg_json"]).ravel())))
    with h5py.File(os.path.join(root, "samples", f"sample_{sid:04d}.mat")) as h:
        s = {k: np.array(h[k]).T for k in ("gt_img", "b_T1R1", "b_T2R2", "b_comtus")}   # (z, y)
        s["x_skin"] = float(np.array(h["x_skin"]).ravel()[0])
        s["elem"] = np.array(h["geom/elem_pos"])                   # (2, 128): axial x, lateral y (m)
        s["probe"] = np.array(h["elem_probe"] if "elem_probe" in h else h["geom/elem_probe"]).ravel()
        s["steer"] = np.array(h["geom/steer_angles"]).ravel()
        s["y_img"] = np.array(h["y_img_vec"]).ravel()
        s["z_img"] = np.array(h["z_img_vec"]).ravel()
    return c, cfg, s


def fig_simulation(root, sid, out):
    c, cfg, s = load_sample(root, sid)
    with h5py.File(os.path.join(root, "colab_export", "samples", f"sample_{sid:04d}.mat")) as h:
        rho = np.array(h["rho"]).T
    f0, ppw, c0 = cfg["f0"], cfg["ppw"], 1540.0
    lam = c0 / f0
    dx = lam / ppw
    Nx, Ny = c.shape
    PML = 20
    z = ((np.arange(Nx) - Nx // 2) * dx - s["x_skin"]) * 1e3      # depth below the probe centres (mm)
    y = (np.arange(Ny) - (Ny - 1) / 2) * dx * 1e3
    ext_m = [y[0], y[-1], z[-1], z[0]]
    ext_i = [s["y_img"][0] * 1e3, s["y_img"][-1] * 1e3, s["z_img"][-1] * 1e3, s["z_img"][0] * 1e3]

    # tissue classes read from the k-Wave maps themselves
    reg = np.full(c.shape, 2)                                     # muscle (1540 m/s, speckled density)
    reg[(c == c0) & (rho == 1050)] = 0                            # couplant: no speckle
    reg[c == 1478] = 1                                            # fat
    reg[c == 1555] = 3                                            # blood (artery / patent vein lumen)
    reg[c == 1565] = 5                                            # thrombus
    reg[c == 1640] = 6                                            # vessel wall
    yy, zz = np.meshgrid(y, z)
    vy, vz, vr = (np.array(cfg["vein"]) * 1e3)
    reg[(reg == 3) & ((yy - vy) ** 2 + (zz - vz) ** 2 < (vr + 0.1) ** 2)] = 4   # vein lumen
    COL = ["#cde4f5", "#fbdc8c", "#e59e99", "#d62728", "#3168e0", "#8b4a17", "#ffffff"]
    P1, P2 = "#00873c", "#8a1fa6"

    fig = plt.figure(figsize=(13.2, 6.0))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.9, 1, 1], wspace=0.28, hspace=0.30)
    ax = fig.add_subplot(gs[:, 0])
    p = PML * dx * 1e3
    ax.add_patch(Rectangle((y[0] - p, z[0] - p), y[-1] - y[0] + 2 * p, z[-1] - z[0] + 2 * p, color="#d9d9d9", zorder=0))
    ax.imshow(reg, extent=ext_m, cmap=ListedColormap(COL), vmin=-0.5, vmax=6.5, interpolation="nearest", zorder=1)
    ax.text(y[-1] + p / 2, (z[0] + z[-1]) / 2, f"PML ({PML} cells, absorbing)", rotation=90, ha="center", va="center",
            fontsize=6.5, color=INK2, zorder=3)

    # skin circle (tangent to both probe faces)
    tilt = abs(cfg["probe_tilt_deg"]) * np.pi / 180
    R = cfg["probe_y"] / np.sin(tilt) * 1e3
    zc = R * np.cos(tilt)
    t = np.linspace(-0.62, 0.62, 400)
    ax.plot(R * np.sin(t), zc - R * np.cos(t), ":", color="k", lw=0.9, zorder=3)

    ez, ey = (s["elem"][0] - s["x_skin"]) * 1e3, s["elem"][1] * 1e3
    n_el = int((s["probe"] == 1).sum())
    ap_mm = n_el * lam / 2 * 1e3
    for pnum, col, ha in ((1, P1, "left"), (2, P2, "right")):
        m = s["probe"] == pnum
        ax.plot(ey[m], ez[m], "-", color=col, lw=5, solid_capstyle="butt", zorder=5)
        d = np.array([ey[m][-1] - ey[m][0], ez[m][-1] - ez[m][0]]); d /= np.linalg.norm(d)
        nrm = np.array([-d[1], d[0]]); nrm = nrm if nrm[1] > 0 else -nrm
        th0 = np.arctan2(nrm[0], nrm[1])
        cy, cz = ey[m].mean(), ez[m].mean()
        for a in s["steer"]:
            th = th0 + a
            L = 11 if a == 0 else 9
            if a == 0:
                ax.annotate("", (cy + L * np.sin(th), cz + L * np.cos(th)), (cy, cz),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, mutation_scale=12), zorder=6)
            else:
                ax.plot([cy, cy + L * np.sin(th)], [cz, cz + L * np.cos(th)], ":", color=col, lw=1.0, zorder=6)
        steer = int(round(np.degrees(np.abs(s["steer"]).max())))
        ax.text(cy + (-2.2 if pnum == 1 else 2.2), cz + 9.0, f"{len(s['steer'])} plane waves\n$-${steer}$^\\circ$ to $+${steer}$^\\circ$",
                color=col, fontsize=6.3, ha="right" if pnum == 1 else "left", va="top", zorder=7,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
        tdeg = np.degrees(th0)
        ax.text(y[0] - p if pnum == 1 else y[-1] + p, z[0] - p - 0.6,
                f"Probe {pnum}: {n_el} el., pitch $\\lambda$/2, {ap_mm:.1f} mm\ncentre y = {cy:+.0f} mm, tilt {tdeg:+.0f}$^\\circ$",
                color=col, fontsize=7, weight="bold", ha=ha, va="bottom", zorder=7)

    box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75)
    ax.add_patch(Rectangle((ext_i[0], ext_i[3]), ext_i[1] - ext_i[0], ext_i[2] - ext_i[3], fill=False,
                           ec="k", lw=1.1, ls="--", zorder=4))
    ax.text(ext_i[0] + 1, ext_i[2] - 1, f"Image FOV  256 $\\times$ 256 px (y $\\pm${ext_i[1]:.0f} mm, z {ext_i[3]:.0f}$-${ext_i[2]:.0f} mm)",
            fontsize=7, ha="left", va="bottom", zorder=7, bbox=box)
    fat = cfg["fat_thickness"] * 1e3
    ax.text(0, -R + zc + fat / 2 + 0.3 - R * (1 - np.cos(0)) * 0, f"Subcutaneous fat\n{fat:.0f} mm (c = 1478, $\\rho$ = 950)",
            fontsize=7, color="#6b4e00", ha="center", va="center", zorder=7, bbox=box)
    ax.text(ext_i[0] + 1, ext_i[2] - 4.2, "Muscle (c = 1540, $\\rho$ = 1050, speckle)", fontsize=7, color="#7a1f1a",
            ha="left", va="bottom", zorder=7, bbox=box)
    ay, az, ar = np.array(cfg["art"]) * 1e3
    ax.text(ay, az - ar - 1.2, f"Femoral artery (r = {ar:.1f} mm)", fontsize=7, color="#b01515", weight="bold",
            ha="center", va="bottom", zorder=7, bbox=box)
    ax.text(vy, vz + vr + 1.3, f"Femoral vein (r = {vr:.1f} mm)", fontsize=7, color="#1d4fc4", weight="bold",
            ha="center", va="top", zorder=7, bbox=box)
    phi = np.radians(cfg["clot_dir_deg"])
    ax.text(vy + 0.5 * vr * np.cos(phi), vz + 0.5 * vr * np.sin(phi), "clot", color="w", fontsize=6.5, ha="center", va="center", zorder=7)
    ax.text(vy - 0.5 * vr * np.cos(phi), vz - 0.5 * vr * np.sin(phi), "patent", color="w", fontsize=6.5, ha="center", va="center", zorder=7)
    ax.set_xlim(y[0] - p, y[-1] + p); ax.set_ylim(z[-1] + p, z[0] - p - 6.5)
    ax.set_xlabel("lateral y (mm)", fontsize=8.5); ax.set_ylabel("depth z below probe centres (mm)", fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    ax.set_yticks(np.arange(0, 51, 10))
    ax.set_title(f"(a) k-Wave domain, sample {sid}\n{Nx} $\\times$ {Ny} grid (+{PML}-cell PML), "
                 f"$\\Delta x$ = {dx * 1e3:.3f} mm ($\\lambda$/{ppw:g} at {f0 / 1e6:g} MHz)", fontsize=8.5, color=INK)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    hs = [Patch(fc=COL[i], ec="#888", lw=0.5, label=l) for i, l in
          ((0, "Couplant"), (1, "Fat"), (2, "Muscle"), (3, "Artery lumen"), (4, "Vein lumen"), (5, "Thrombus"), (6, "Vessel wall"))]
    hs += [Line2D([], [], color=P1, lw=4, label="Probe 1"), Line2D([], [], color=P2, lw=4, label="Probe 2"),
           Line2D([], [], color="k", ls="--", lw=1, label="Image FOV")]
    ax.legend(handles=hs, ncol=5, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=True,
              handlelength=1.6, columnspacing=1.0)

    panels = [("gt_img", "(b) reference label"), ("b_T1R1", "(c) T1R1: probe 1 alone"),
              ("b_T2R2", "(d) T2R2: probe 2 alone"), ("b_comtus", "(e) CoMTUS DAS: all 4 paths")]
    for k, (key, title) in enumerate(panels):
        a = fig.add_subplot(gs[k // 2, 1 + k % 2])
        if key == "gt_img":
            a.imshow(s[key], extent=ext_i, cmap=ListedColormap(CLS_COL), vmin=-0.5, vmax=3.5, interpolation="nearest")
            for lab, col, yy_ in (("artery", CLS_COL[1], 0.94), ("patent vein", CLS_COL[2], 0.84), ("thrombus", CLS_COL[3], 0.74)):
                a.text(0.03, yy_, lab, color=col, transform=a.transAxes, fontsize=7.5, weight="bold")
        else:
            a.imshow(s[key], extent=ext_i, cmap="gray", vmin=-45, vmax=0, interpolation="nearest")
        a.set_title(title, fontsize=9, color=INK)
        a.tick_params(labelsize=7)
        if k % 2 == 0:
            a.set_ylabel("depth (mm)", fontsize=8)
        if k // 2 == 1:
            a.set_xlabel("lateral (mm)", fontsize=8)
    fig.suptitle(f"Simulation: probe separation {2 * cfg['probe_y'] * 1e3:.0f} mm, tilt {cfg['probe_tilt_deg']}$^\\circ$, "
                 f"fat {cfg['fat_thickness'] * 1e3:.0f} mm, partial clot ({cfg['clot_frac'] * 100:.0f}% of the lumen). "
                 "B-modes: -45 to 0 dB.", fontsize=9, color=INK, y=0.985)
    fig.savefig(os.path.join(out, "fig_simulation.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_simulation")


# ------------------------------------------------------------------ architecture
def fig_architecture(out):
    # shapes as traced from train.make_model (MONAI UNet, channels 32-512, strides 2, num_res_units 2)
    enc = [(32, 128), (64, 64), (128, 32), (256, 16)]
    dec = [(128, 32), (64, 64), (32, 128), (4, 256)]
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.set_xlim(0, 28.5); ax.set_ylim(-1.0, 9.2); ax.axis("off")
    H = {256: 3.0, 128: 2.4, 64: 1.8, 32: 1.3, 16: 0.9}
    W = lambda ch: 0.35 + 0.22 * np.log2(max(ch, 4) / 4)
    Y = {256: 7.0, 128: 5.6, 64: 4.2, 32: 2.8, 16: 1.3}
    C_ENC, C_DEC, C_BOT, C_IO = "#d6e6fb", "#fde3c4", "#e9d7f5", "#eeeeee"

    def box(xc, size, ch, col, label, sub=None):
        w, h = W(ch), H[size]
        ax.add_patch(FancyBboxPatch((xc - w / 2, Y[size] - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=col, ec=INK2, lw=0.8))
        ax.text(xc, Y[size] + h / 2 + 0.12, label, ha="center", va="bottom", fontsize=7.5, color=INK)
        if sub:
            ax.text(xc, Y[size] - h / 2 - 0.12, sub, ha="center", va="top", fontsize=6.8, color=INK2)
        return xc, w

    def arrow(p, q, col=INK2, ls="-", rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=col, lw=0.9, ls=ls,
                                     connectionstyle=f"arc3,rad={rad}"))

    # input
    xin, win = box(0.8, 256, 1, C_IO, "input", "1 ch (4 for\npaths) @ 256$^2$")
    xs_enc = [3.0, 5.3, 7.6, 9.9]
    prev = (xin + win / 2, Y[256])
    enc_pos = []
    for (ch, sz), xc in zip(enc, xs_enc):
        _, w = box(xc, sz, ch, C_ENC, f"{ch} @ {sz}$^2$", "ResUnit, stride 2")
        arrow(prev, (xc - w / 2, Y[sz]))
        prev = (xc + w / 2, Y[sz]); enc_pos.append((xc, w, sz))
    xb, wb = box(12.6, 16, 512, C_BOT, "512 @ 16$^2$", "ResUnit, stride 1\n(bottleneck)")
    arrow(prev, (xb - wb / 2, Y[16]))
    # decoder: input to each up block is concat(skip, below)
    xs_dec = [15.4, 18.0, 20.6, 23.2]
    skip_ch = [256 + 512, 128 + 128, 64 + 64, 32 + 32]
    prev = (xb + wb / 2, Y[16])
    for (ch, sz), xc, (ex, ew, esz), cin in zip(dec, xs_dec, enc_pos[::-1], skip_ch):
        _, w = box(xc, sz, ch, C_DEC if ch != 4 else C_IO, f"{ch} @ {sz}$^2$",
                   f"ConvT stride 2 + ResUnit\n(input: concat, {cin} ch)" if ch != 4 else
                   f"ConvT stride 2 + conv\n(input: concat, {cin} ch)")
        arrow(prev, (xc - w / 2, Y[sz]))
        # skip connection from the encoder block at the same depth as this block's input
        arrow((ex, Y[esz] + H[esz] / 2 + 0.55), (xc - w / 2 - 0.15, Y[esz] + H[esz] / 2 + 0.55), col="#257de0", ls="--")
        prev = (xc + w / 2, Y[sz])
    ax.text(12.6, 8.9, "skip connections: concatenate encoder features (dashed)", ha="center", fontsize=7.5, color="#257de0")
    # post-processing
    arrow(prev, (24.6, Y[256]))
    ax.text(24.75, Y[256], "logits $\\rightarrow$ softmax\n$\\rightarrow$ mean of 3 seeds\n$\\rightarrow$ temperature $T$\n$\\rightarrow$ arg-max\n\n4 classes: background,\nartery, patent vein,\nthrombus",
            ha="left", va="center", fontsize=7.6, color=INK)
    # legend for blocks
    ax.text(0.2, -0.7, "ResUnit = [Conv 3$\\times$3 $\\rightarrow$ BatchNorm $\\rightarrow$ PReLU] $\\times$2 + residual conv "
            "(decoder: $\\times$1, identity residual).   ConvT = transposed conv 3$\\times$3.   "
            "6.50 M parameters.   Box height $\\propto$ spatial size, width $\\propto$ log channels.",
            fontsize=7.4, color=INK2, ha="left")
    fig.savefig(os.path.join(out, "fig_architecture.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_architecture")


# ------------------------------------------------------------------ images for the PlotNeuralNet drawing
def export_arch_images(h5, runs, results, sid, out):
    """Input (CoMTUS DAS B-mode) and Exp 3 ensemble prediction for one training sample, as
    256 x 256 PNGs placed at the two ends of report/architecture/architecture.tex."""
    import torch
    from torch.utils.data import Subset
    from data import DVTDataset
    from evaluate import ensemble, load_models, logits_of
    ds = DVTDataset(h5, "train", 3, conds=["clean"])
    i = [int(s) for s in ds.sample_id].index(sid)
    temps = json.load(open(os.path.join(results, "fitted_on_val.json")))["3"]["temperatures"]
    with torch.no_grad():
        zs = [logits_of(m, Subset(ds, [i]), "cpu") for _, m in load_models(3, runs, "cpu")]
    pred = ensemble(zs, temps)[0].argmax(1)[0]
    x = ds.x[0, i].astype(np.float32)[0]                       # dB
    rgb = np.array([[0.13, 0.13, 0.13], [0.95, 0.65, 0.0], [0.15, 0.49, 0.88], [0.93, 0.27, 0.28]])
    plt.imsave(os.path.join(out, "arch_input.png"), x, cmap="gray", vmin=-45, vmax=0)
    plt.imsave(os.path.join(out, "arch_output.png"), rgb[pred])
    p3, g3 = pred == 3, ds.y[i] == 3
    print("wrote arch_input.png, arch_output.png; thrombus Dice",
          round(float(2 * (p3 & g3).sum() / (p3.sum() + g3.sum())), 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=29)
    ap.add_argument("--dataset", default="../dataset")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--arch-images", default=None, help="also write the PlotNeuralNet input/output images here")
    ap.add_argument("--h5", default="../dataset/dvt_dataset.h5")
    ap.add_argument("--runs", default="dl_runs_nomirror")
    ap.add_argument("--results", default="dl_runs_nomirror/results_val")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_simulation(a.dataset, a.sample, a.out)
    fig_architecture(a.out)
    if a.arch_images:
        os.makedirs(a.arch_images, exist_ok=True)
        export_arch_images(a.h5, a.runs, a.results, a.sample, a.arch_images)
