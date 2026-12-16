"""Run one exported k-Wave transmit with k-wave-python and compare it with MATLAB.

Usage:
    python kwave_gpu_test.py colab_test_case.mat --gpu     # Colab / any CUDA GPU
    python kwave_gpu_test.py colab_test_case.mat           # CPU (compiled OpenMP binary)

The test case (made by export_colab_test_case.m) holds sample001's medium,
the phantom-free reference medium, the probe-1 / 0-degree element signals and
two matrices that replace kWaveArray:
    source.p = S @ sig            (n_mask x Nt)
    elements = W @ sensor_p       (128 x Nt)
It runs the phantom and the reference, subtracts them exactly as the MATLAB
script does, and compares the result with MATLAB's rf_data(:, :, 1, 3).
"""
import argparse
import shutil
import tempfile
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


def load_case(path):
    """Read a MATLAB -v7.3 file. MATLAB is column-major, so h5py sees every
    2-D array transposed; undo that so shapes match MATLAB (e.g. S is n_mask x 128)."""
    d = {}
    with h5py.File(path, "r") as f:
        for k in f.keys():
            if k.startswith("#"):
                continue
            a = np.array(f[k])
            d[k] = a.item() if a.size == 1 else (a.T if a.ndim == 2 else a)
    return d


def source_index_bug_present():
    """k-wave-python 0.6.2 scales an additive pressure source by the sound speed
    one grid point further along x than the source point (off-by-one index, found
    2026-12-06 by diffing its solver input file against MATLAB k-Wave's).
    Detect it on a tiny heterogeneous grid, so the correction below switches
    itself off if a later k-wave-python release fixes the bug."""
    import os
    import tempfile
    n = 16
    kgrid = kWaveGrid([n, n], [1e-4, 1e-4])
    kgrid.setTime(4, 1e-8)
    c = np.full((n, n), 1500.0, dtype=np.float32)
    c[9, 8] = 1600.0                            # speed just past the source point (8, 8)
    medium = kWaveMedium(sound_speed=c, density=np.full((n, n), 1000.0, dtype=np.float32))
    mask = np.zeros((n, n), dtype=bool)
    mask[8, 8] = True
    source = kSource()
    source.p_mask = mask
    source.p = np.ones((1, 4), dtype=np.float32)
    source.p_mode = "additive"
    sensor = kSensor(mask)
    with tempfile.TemporaryDirectory() as d:
        opt = SimulationOptions(pml_inside=True, pml_size=2, data_cast="single", save_to_disk=True,
                                save_to_disk_exit=True, data_path=d, input_filename="probe.h5")
        kspaceFirstOrder2D(kgrid=kgrid, source=source, sensor=sensor, medium=medium,
                           simulation_options=opt, execution_options=SimulationExecutionOptions())
        with h5py.File(os.path.join(d, "probe.h5"), "r") as f:
            scaled = float(np.array(f["p_source_input"]).ravel()[0])
    used_c = 2 * kgrid.dt / (2 * 1e-4 * scaled)     # scale = 2 dt / (N c dx), N = 2
    return abs(used_c - 1600.0) < abs(used_c - 1500.0)


def correct_source_scaling(src_p, c, mask):
    """Pre-multiply each source row by c[next point] / c[source point] so that,
    after k-wave-python divides by the wrong speed, the row is scaled by the
    speed at its own point, exactly as MATLAB k-Wave does. Rows are in MATLAB
    (column-major) point order."""
    idx = np.flatnonzero(mask.ravel(order="F"))
    cf = c.astype(np.float64).ravel(order="F")
    return (src_p * (cf[idx + 1] / cf[idx])[:, None]).astype(np.float32)


def run_once(case, c, rho, gpu, src_p, mask, order, fix_source=False):
    Nx, Ny = int(case["Nx"]), int(case["Ny"])
    kgrid = kWaveGrid([Nx, Ny], [case["dx"], case["dy"]])
    kgrid.setTime(int(case["Nt"]), case["dt"])
    medium = kWaveMedium(sound_speed=c.astype(np.float32), density=rho.astype(np.float32),
                         alpha_coeff=case["alpha_coeff"], alpha_power=case["alpha_power"])
    source = kSource()
    source.p_mask = mask
    if fix_source:
        src_p = correct_source_scaling(src_p, c, mask)
    source.p = src_p[order]                    # rows in the order k-wave-python enumerates the mask
    source.p_mode = "additive"                 # MATLAB k-Wave default
    sensor = kSensor(mask)
    sensor.record = ["p"]
    tmp = tempfile.mkdtemp(prefix="kwave_run_")        # k-wave-python 0.6.2 leaves its files behind
    sim = SimulationOptions(pml_inside=False, pml_size=int(case["pml_size"]),
                            data_cast="single", save_to_disk=True, data_path=tmp)
    exe = SimulationExecutionOptions(is_gpu_simulation=gpu, show_sim_log=False)
    t0 = time.time()
    try:
        out = kspaceFirstOrder2D(kgrid=kgrid, source=source, sensor=sensor, medium=medium,
                                 simulation_options=sim, execution_options=exe)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    elapsed = time.time() - t0
    p = np.asarray(out["p"])
    n_mask = int(mask.sum())
    if p.shape[0] != n_mask:                   # (Nt, n_mask) -> (n_mask, Nt)
        p = p.T
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    return p[inv], elapsed                     # back to MATLAB (column-major) point order


def compare(rf_py, rf_ml):
    rel = np.linalg.norm(rf_py - rf_ml) / np.linalg.norm(rf_ml)
    corr = np.corrcoef(rf_py.ravel(), rf_ml.ravel())[0, 1]
    return rel, corr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="?", default="colab_test_case.mat")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--no-fix", action="store_true", help="skip the source-scaling correction")
    args = ap.parse_args()
    fix = (not args.no_fix) and source_index_bug_present()
    print(f"k-wave-python source-scaling index bug detected: {source_index_bug_present() if args.no_fix else fix}"
          f" -> correction {'ON' if fix else 'OFF'}")

    case = load_case(args.case)
    mask = case["mask"].astype(bool)
    S, W, sig = case["S"], case["W"], case["sig"]
    src_p = (S @ sig).astype(np.float32)       # n_mask x Nt, MATLAB point order
    print(f"grid {int(case['Nx'])} x {int(case['Ny'])}, Nt {int(case['Nt'])}, "
          f"{mask.sum()} mask points, {'GPU' if args.gpu else 'CPU'}")

    # Point order: MATLAB enumerates mask points column-major (Fortran). Try that
    # first; if the result does not match MATLAB, retry assuming row-major.
    n = mask.size
    idx_f = np.flatnonzero(mask.ravel(order="F"))
    orders = {"column-major": np.arange(idx_f.size)}
    # position of each row-major point in the column-major list
    lin_c = np.flatnonzero(mask.ravel(order="C"))
    rr, cc = np.unravel_index(lin_c, mask.shape, order="C")
    f_index_of_c = np.searchsorted(idx_f, np.ravel_multi_index((rr, cc), mask.shape, order="F"))
    orders["row-major"] = f_index_of_c

    for name, order in orders.items():
        p_ph, t_ph = run_once(case, case["c_ph"], case["rho_ph"], args.gpu, src_p, mask, order, fix)
        p_ref, t_ref = run_once(case, case["c_ref"], case["rho_ref"], args.gpu, src_p, mask, order, fix)
        rf_py = W @ (p_ph - p_ref)
        rel, corr = compare(rf_py, case["rf_matlab"])
        print(f"[{name} point order] phantom run {t_ph:.1f} s, reference run {t_ref:.1f} s")
        print(f"    vs MATLAB: relative error {rel:.2e}, correlation {corr:.6f}")
        if rel < 1e-3:
            print(f"PASS: k-wave-python reproduces MATLAB. Time per k-Wave run ~{(t_ph + t_ref) / 2:.1f} s")
            np.save("rf_python.npy", rf_py)
            return
    print("FAIL: relative error vs MATLAB is above 1e-3; see the numbers above.")


if __name__ == "__main__":
    main()
