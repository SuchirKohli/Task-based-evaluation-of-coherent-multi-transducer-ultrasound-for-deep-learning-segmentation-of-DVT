"""Pack beamformed samples into one HDF5 file for training or testing.

    # development set (train + val), clean and 40 dB-noise images:
    python build_dataset_h5.py --cond clean=../dataset/samples --cond snr40=../dataset/samples_snr40 \
                               --manifest ../dataset/manifest.csv --split-rule trainval \
                               --out ../dataset/dvt_dataset.h5

    # independent test set, training poses: clean, 40 dB and the 11 probe-2 offsets
    python build_dataset_h5.py --ids 1001-1120 --cond clean=../dataset/test_samples \
        --cond snr40=../dataset/test_samples_snr40 --cond ax0.05=../dataset/test_offsets/ax0.05 ... \
        --manifest ../dataset/test_manifest.csv --split-rule all-test --out ../dataset/dvt_test.h5

    # probe-separation study: all 6 poses, clean only
    python build_dataset_h5.py --ids 1001-1240 --cond clean=../dataset/test_samples \
        --manifest ../dataset/test_manifest.csv --split-rule all-test --out ../dataset/dvt_test_separation.h5

Each --cond NAME=DIR is one imaging condition of the SAME samples (e.g. clean vs
40 dB noise, or a probe-2 offset). Every DIR must hold the same sample IDs.

Layout of the output file:
    cond/<NAME>/T1R1, T2R2, incoh, comtus, fdmas   (N, 256, 256) float16, B-mode dB in [-45, 0]
    cond/<NAME>/paths                               (N, 4, 256, 256) float16, per-path B-modes
                                                    [T1R1, T1R2, T2R1, T2R2] (Exp 4)
    gt                                              (N, 256, 256) uint8: 0 bg, 1 artery,
                                                    2 patent vein lumen, 3 thrombus
    meta/<column>                                   every manifest column, plus 'split'
Images are (z, y): row 0 is the shallowest depth (8 mm), column 0 is y = -26 mm.
Pixel size 0.1725 mm (z) x 0.2039 mm (y).

Split rules:
    manifest  keep the manifest's split column.
    trainval  manifest 'test' phantoms are moved to 'train'; 'val' is unchanged. The
              independent test set is generated separately, so the development set
              needs no held-out test split (TRAINING_PLAN.md section 2.1).
    all-test  every sample is 'test' (the independent test set).

The per-path B-modes are made from sub_iq (the normalised, gain-corrected complex
sub-images) with the same dB mapping MATLAB uses for b_T1R1: 20 log10(|s| / p99.6),
clipped at -45 dB. The ground truth must be identical across conditions; this is checked.
"""
import argparse
import csv
import glob
import os
import time

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = ["T1R1", "T2R2", "incoh", "comtus", "fdmas"]


def read_2d(f, key):
    """MATLAB stores column-major, so h5py sees (y, z): transpose back to (z, y)."""
    return np.array(f[key]).T


def to_db(env):
    ref = np.percentile(env, 99.6) + np.finfo(float).eps
    return np.maximum(20 * np.log10(env / ref + 1e-30), -45.0)


def per_path_db(f):
    """sub_iq is MATLAB 256x256x2x2 complex (z, y, tx probe, rx probe). h5py reads a
    compound (real, imag) array with the axes reversed: (rx, tx, y, z)."""
    a = np.array(f["sub_iq"])
    s = a["real"] + 1j * a["imag"]
    s = s.transpose(1, 0, 3, 2)                       # (tx, rx, z, y)
    order = [(0, 0), (0, 1), (1, 0), (1, 1)]          # T1R1, T1R2, T2R1, T2R2
    return np.stack([to_db(np.abs(s[i, j])) for i, j in order])


def sample_ids(d, keep=None):
    files = glob.glob(os.path.join(d, "sample_*.mat"))
    ids = sorted(int(os.path.basename(f)[7:11]) for f in files)
    return [i for i in ids if keep is None or keep[0] <= i <= keep[1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", action="append", required=True, help="NAME=DIR, repeatable")
    ap.add_argument("--manifest", default=os.path.join(HERE, "..", "dataset", "manifest.csv"))
    ap.add_argument("--split-rule", choices=["manifest", "trainval", "all-test"], default="trainval")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "dataset", "dvt_dataset.h5"))
    ap.add_argument("--ids", default=None, help="sample ID range FIRST-LAST (default: all in the folders)")
    args = ap.parse_args()
    keep = tuple(int(v) for v in args.ids.split("-")) if args.ids else None

    conds = dict(c.split("=", 1) for c in args.cond)
    ids = None
    for name, d in conds.items():
        s = sample_ids(d, keep)
        if not s:
            raise SystemExit(f"no sample_*.mat in {d}")
        if ids is not None and s != ids:
            raise SystemExit(f"condition {name}: sample IDs differ from the first condition")
        ids = s
    n = len(ids)

    rows = {int(r["sample_id"]): r for r in csv.DictReader(open(args.manifest))}
    missing = [i for i in ids if i not in rows]
    if missing:
        raise SystemExit(f"{len(missing)} samples not in the manifest, e.g. {missing[:5]}")
    cols = list(next(iter(rows.values())).keys())

    split = []
    for i in ids:
        s = rows[i]["split"]
        if args.split_rule == "trainval" and s == "test":
            s = "train"
        elif args.split_rule == "all-test":
            s = "test"
        split.append(s)
    print(f"{n} samples, conditions {list(conds)}; split counts "
          + ", ".join(f"{k} {split.count(k)}" for k in sorted(set(split))))

    with h5py.File(args.out + ".part", "w") as out:
        gt = out.create_dataset("gt", (n, 256, 256), dtype="u1")
        for ci, (name, d) in enumerate(conds.items()):
            g = out.create_group(f"cond/{name}")
            imgs = {m: g.create_dataset(m, (n, 256, 256), dtype="f2") for m in MODES}
            paths = g.create_dataset("paths", (n, 4, 256, 256), dtype="f2")
            g.attrs["source_dir"] = os.path.abspath(d)
            for k, sid in enumerate(ids):
                with h5py.File(os.path.join(d, f"sample_{sid:04d}.mat"), "r") as f:
                    for m in MODES:
                        imgs[m][k] = read_2d(f, "b_" + m)
                    paths[k] = per_path_db(f)
                    lab = np.rint(read_2d(f, "gt_img")).astype(np.uint8)
                if ci == 0:
                    gt[k] = lab
                elif not np.array_equal(gt[k], lab):
                    raise SystemExit(f"sample {sid}: ground truth differs between conditions")
                if (k + 1) % 50 == 0 or k + 1 == n:
                    print(f"  {name}: {k + 1}/{n}", flush=True)

        meta = out.create_group("meta")
        for c in cols:
            vals = [rows[i][c] for i in ids] if c != "split" else split
            try:
                arr = np.array([float(v) for v in vals])
                if np.all(arr == np.round(arr)) and c.endswith("_id") or c in ("seed",):
                    arr = arr.astype(np.int32)
                else:
                    arr = arr.astype(np.float32)
            except ValueError:
                arr = np.array(vals, dtype="S")
            meta.create_dataset(c, data=arr)
        out.attrs["pixel_mm"] = (44.0 / 255, 52.0 / 255)      # (z, y)
        out.attrs["db_range"] = (-45.0, 0.0)
        out.attrs["classes"] = "0 background, 1 artery, 2 patent vein lumen, 3 thrombus"
        out.attrs["conditions"] = list(conds)
        out.attrs["split_rule"] = args.split_rule
        out.attrs["manifest"] = os.path.abspath(args.manifest)
        out.attrs["created"] = time.strftime("%Y-%m-%d %H:%M")
    os.replace(args.out + ".part", args.out)
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
