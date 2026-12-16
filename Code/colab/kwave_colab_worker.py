"""Colab / GPU worker: run the k-Wave simulations for exported samples.

    python kwave_colab_worker.py EXPORT_DIR OUT_DIR [--part K/N] [--cpu] [--only NAME ...] [--max-hours H]

--part K/N runs the K-th of N contiguous blocks of the (sorted) samples, e.g.
--part 1/2 and --part 2/2 for two Colab sessions or accounts.

EXPORT_DIR is the folder written by simulate_comtus_dvt_v5.m with cfg.colab_export
(samples/, geometry/, refmedia/). For every samples/<name>.mat without a finished
OUT_DIR/<name>_rf.h5, the worker runs, for each transmitting probe and steering
angle, the phantom simulation and the reference simulation (reference results are
cached in OUT_DIR/refcache/ and shared between samples), and writes

    OUT_DIR/<name>_rf.h5   dataset rf_data, shape (angles, 2, Nt, 128), float32
                           = per-element channel data, phantom minus reference.
                           MATLAB's h5read returns it as 128 x Nt x 2 x angles.

Beamforming is done afterwards in MATLAB with cfg.colab_import (same code as the
local pipeline). Safe to interrupt: outputs are written to *.part and renamed when
complete, so a rerun skips finished samples and resumes the rest.
"""
import argparse
import shutil
import tempfile
import glob
import json
import os
import socket
import time

import h5py
import numpy as np

from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder2D import kspaceFirstOrder2D
from kwave.options.simulation_execution_options import SimulationExecutionOptions
from kwave.options.simulation_options import SimulationOptions

from kwave_gpu_test import correct_source_scaling, source_index_bug_present


def load_mat(path):
    """Read a MATLAB -v7.3 file; undo h5py's transposition of 2-D arrays."""
    d = {}
    with h5py.File(path, "r") as f:
        for k in f.keys():
            if k.startswith("#"):
                continue
            a = np.array(f[k])
            if a.dtype == np.uint16 and a.ndim == 2 and 1 in a.shape:      # MATLAB char array
                d[k] = "".join(map(chr, a.ravel()))
            elif a.size == 1:
                d[k] = a.item()
            else:
                d[k] = a.T if a.ndim == 2 else a
    return d


class Runner:
    def __init__(self, gpu, fix_source):
        self.gpu, self.fix = gpu, fix_source

    def run(self, G, c, rho, alpha_coeff, alpha_power, src_p):
        """One k-Wave run; returns per-element channel data (128 x Nt)."""
        mask = G["mask"].astype(bool)
        kgrid = kWaveGrid([int(G["Nx"]), int(G["Ny"])], [G["dx"], G["dy"]])
        kgrid.setTime(int(G["Nt"]), G["dt"])
        medium = kWaveMedium(sound_speed=c.astype(np.float32), density=rho.astype(np.float32),
                             alpha_coeff=alpha_coeff, alpha_power=alpha_power)
        if self.fix:
            src_p = correct_source_scaling(src_p, c, mask)
        source = kSource()
        source.p_mask = mask
        source.p = src_p                        # rows in MATLAB (column-major) point order
        source.p_mode = "additive"
        sensor = kSensor(mask)
        sensor.record = ["p"]
        # k-wave-python 0.6.2 never deletes its solver input/output files (the
        # delete_data branch in executor.py is commented out), ~150 MB per run.
        # Use a private temp folder per run and remove it once the data is in memory.
        tmp = tempfile.mkdtemp(prefix="kwave_run_")
        try:
            sim = SimulationOptions(pml_inside=False, pml_size=int(G["pml_size"]),
                                    data_cast="single", save_to_disk=True, data_path=tmp)
            exe = SimulationExecutionOptions(is_gpu_simulation=self.gpu, show_sim_log=False)
            out = kspaceFirstOrder2D(kgrid=kgrid, source=source, sensor=sensor, medium=medium,
                                     simulation_options=sim, execution_options=exe)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        p = np.asarray(out["p"], dtype=np.float32)
        if p.shape[0] != mask.sum():
            p = p.T
        return G["W"] @ p


def element_signals(G, probe, angle):
    """Transmit signals for all 128 elements (only the transmitting probe is non-zero)."""
    n_t, nT = int(G["Nt"]), int(G["n_elem_per_probe"])
    base = np.ravel(G["base"]).astype(np.float32)
    shifts = np.asarray(G["shifts"]).reshape(nT, -1)[:, angle].astype(int)
    apod = np.ravel(G["tx_apod"])
    sig = np.zeros((2 * nT, n_t), dtype=np.float32)
    for k in range(nT):
        L = min(base.size, n_t - shifts[k])
        sig[probe * nT + k, shifts[k]:shifts[k] + L] = G["source_amp"] * apod[k] * base[:L]
    return sig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--cpu", action="store_true", help="use the OpenMP binary instead of CUDA")
    ap.add_argument("--only", nargs="*", help="sample names to run (default: all)")
    ap.add_argument("--max-hours", type=float, default=1e9, help="stop starting new samples after this")
    ap.add_argument("--part", default="1/1", help="K/N: run the K-th of N contiguous blocks of samples")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out_dir, "refcache"), exist_ok=True)
    fix = source_index_bug_present()
    print(f"k-wave-python source-scaling bug detected: {fix} -> correction {'ON' if fix else 'OFF'}")
    runner = Runner(gpu=not args.cpu, fix_source=fix)
    geoms, t_start = {}, time.time()

    files = sorted(glob.glob(os.path.join(args.export_dir, "samples", "*.mat")))
    if args.only:
        files = [f for f in files if os.path.splitext(os.path.basename(f))[0] in args.only]
    k, n = (int(v) for v in args.part.split("/"))
    files = np.array_split(np.array(files, dtype=object), n)[k - 1].tolist()
    if files:
        print(f"part {k}/{n}: {os.path.basename(files[0])} ... {os.path.basename(files[-1])}")
    todo = [f for f in files if not os.path.exists(
        os.path.join(args.out_dir, os.path.splitext(os.path.basename(f))[0] + "_rf.h5"))]
    print(f"{len(files)} samples exported, {len(todo)} to run")

    for n_done, f in enumerate(todo):
        if (time.time() - t_start) / 3600 > args.max_hours:
            print("time limit reached; rerun to continue")
            break
        P = load_mat(f)
        name = os.path.splitext(os.path.basename(f))[0]
        gk = P["geom_key"]
        if gk not in geoms:
            geoms[gk] = load_mat(os.path.join(args.export_dir, "geometry", f"geom_{gk}.mat"))
        G = geoms[gk]
        R = load_mat(os.path.join(args.export_dir, "refmedia", f"ref_{P['ref_key']}.mat"))
        n_ang, n_t = int(G["num_angles"]), int(G["Nt"])
        rf = np.zeros((n_ang, 2, n_t, 2 * int(G["n_elem_per_probe"])), dtype=np.float32)
        t0, n_runs, n_hits = time.time(), 0, 0
        for a in range(n_ang):
            for p in range(2):
                src_p = (G["S"] @ element_signals(G, p, a)).astype(np.float32)
                ph = runner.run(G, P["c"], P["rho"], P["alpha_coeff"], P["alpha_power"], src_p)
                ref_file = os.path.join(args.out_dir, "refcache", f"{P['ref_key']}_p{p + 1}_a{a + 1}.npy")
                if os.path.exists(ref_file):
                    ref = np.load(ref_file)
                    n_hits += 1
                else:
                    ref = runner.run(G, R["c"], R["rho"], R["alpha_coeff"], R["alpha_power"], src_p)
                    np.save(ref_file + ".part.npy", ref)
                    os.replace(ref_file + ".part.npy", ref_file)
                    n_runs += 1
                n_runs += 1
                rf[a, p] = (ph - ref).T             # (Nt, 128)
        out = os.path.join(args.out_dir, name + "_rf.h5")
        with h5py.File(out + ".part", "w") as h:
            h.create_dataset("rf_data", data=rf, compression="gzip", compression_opts=4, shuffle=True,
                             chunks=(1, 1) + rf.shape[2:])         # lossless
            h.attrs["ref_group"] = P["ref_key"]
            h.attrs["geom_key"] = gk
            h.attrs["engine"] = "k-wave-python " + ("CPU/OpenMP" if args.cpu else "GPU/CUDA")
            h.attrs["source_scaling_fix"] = int(fix)
            h.attrs["host"] = socket.gethostname()
            h.attrs["seconds"] = time.time() - t0
        os.replace(out + ".part", out)
        dt = time.time() - t0
        print(f"[{n_done + 1}/{len(todo)}] {name}: {n_runs} runs ({n_hits} cached refs) in {dt:.0f} s "
              f"({dt / max(n_runs, 1):.1f} s/run)", flush=True)


if __name__ == "__main__":
    main()
