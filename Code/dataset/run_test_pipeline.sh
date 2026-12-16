#!/bin/bash
# Independent test set: everything between "Colab finished" and "evaluate once".
#
#   bash Code/dataset/run_test_pipeline.sh            (from DLMI/, after downloading
#                                                     My Drive/JHU/ACCM/dataset_rf_test
#                                                     to DLMI/dataset/dataset_rf_test)
# Session 1 only (1001-1120) is enough for dvt_test.h5; re-run after session 2 is downloaded
# to import 1121-1240 (~25 min) and build dvt_test_separation.h5. Copy session-2 files into
# dataset_rf_test only while this script is NOT running (a half-copied file would be read).
# Steps (each one resumable; finished files are skipped on a re-run):
#   1. check the 240 rf files (count, shapes, finite, engine, source fix)
#   2. import / beamform clean           -> dataset/test_samples          (~50 min)
#   3. import / beamform 40 dB, 1001-1120 -> dataset/test_samples_snr40    (~25 min)
#   4. probe-2 offsets, 1001-1120, 11 conditions -> dataset/test_offsets   (~5.5 h)
#   5. build dataset/dvt_test.h5 (13 conditions) and dvt_test_separation.h5
# Log: dataset/test_pipeline_log.txt. Nothing here trains or evaluates a model.
set -euo pipefail
cd "$(dirname "$0")/../.."                       # DLMI/
ROOT="$PWD"
PY="${PY:-python3}"
LOG="$ROOT/dataset/test_pipeline_log.txt"
RF="$ROOT/dataset/dataset_rf_test"
exec > >(tee -a "$LOG") 2>&1
echo "=== test pipeline started $(date '+%F %T') ==="

# ---- 1. rf files
"$PY" - "$RF" "$ROOT/dataset/test_manifest.csv" <<'EOF'
import csv, glob, os, sys
import h5py, numpy as np
rf, man = sys.argv[1], sys.argv[2]
ids = sorted(int(r["sample_id"]) for r in csv.DictReader(open(man)))
have = {int(os.path.basename(f)[7:11]) for f in glob.glob(os.path.join(rf, "sample_*_rf.h5"))}
missing = [i for i in ids if i not in have]
print(f"rf files: {len(have)} of {len(ids)}; missing: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
bad = []
exports = os.path.join(os.path.dirname(man), "test_colab_export", "samples")
for i in sorted(have):
    with h5py.File(os.path.join(rf, f"sample_{i:04d}_rf.h5"), "r") as f:
        a = np.array(f["rf_data"])
        why = []
        if a.ndim != 4 or a.shape[:2] != (5, 2) or a.shape[3] != 128: why.append(f"shape {a.shape}")
        elif not np.isfinite(a).all(): why.append("non-finite")
        elif not (np.abs(a).reshape(10, -1).max(1) > 0).all(): why.append("a transmit is all zero")
        if "GPU" not in str(f.attrs.get("engine", "")): why.append(f"engine {f.attrs.get('engine')}")
        if int(f.attrs.get("source_scaling_fix", 0)) != 1: why.append("source fix off")
        ex = os.path.join(exports, f"sample_{i:04d}.mat")
        if os.path.exists(ex):
            with h5py.File(ex, "r") as e:
                gk = "".join(map(chr, np.array(e["geom_key"]).ravel()))
            if gk != str(f.attrs.get("geom_key")): why.append("geom_key differs from the export")
        if why:
            bad.append((i, why))
print(f"files failing checks: {bad}")
if missing[:1] and min(missing) <= 1120:
    sys.exit("main test samples (1001-1120) are missing: download them first")
if bad:
    sys.exit("fix the failing rf files before importing")
EOF

# ---- 2-4. MATLAB: import clean + 40 dB, then the probe-2 offsets
matlab -batch "addpath('$ROOT/Code/dataset'); \
  o = struct('mode','import','ppw',5,'manifest','$ROOT/dataset/test_manifest.csv', \
             'rf_dir','$RF','out_dir','$ROOT/dataset/test_samples'); \
  generate_dataset([], o); \
  o.snr_db = 40; o.out_dir = '$ROOT/dataset/test_samples_snr40'; generate_dataset(1001:1120, o); \
  rebeamform_offsets('$ROOT/dataset/test_samples', '$ROOT/dataset/test_offsets', 1001:1120);"

# ---- 5. HDF5 files for evaluation
cd "$ROOT/DL"
CONDS=(--cond clean=../dataset/test_samples --cond snr40=../dataset/test_samples_snr40)
for d in ../dataset/test_offsets/*/; do n=$(basename "$d"); CONDS+=(--cond "$n=$d"); done
# Built once: a re-run (for session 2) must not rewrite it, or its md5 changes after evaluation.
if [ -f ../dataset/dvt_test.h5 ]; then
  echo "dvt_test.h5 exists: kept as is"
else
  "$PY" build_dataset_h5.py --ids 1001-1120 "${CONDS[@]}" --manifest ../dataset/test_manifest.csv \
        --split-rule all-test --out ../dataset/dvt_test.h5
fi
n_sep=$(ls ../dataset/test_samples/sample_1*.mat 2>/dev/null | wc -l)
if [ -f ../dataset/dvt_test_separation.h5 ]; then
  echo "dvt_test_separation.h5 exists: kept as is"
elif [ "$n_sep" -eq 240 ]; then
  "$PY" build_dataset_h5.py --ids 1001-1240 --cond clean=../dataset/test_samples \
        --manifest ../dataset/test_manifest.csv --split-rule all-test --out ../dataset/dvt_test_separation.h5
else
  echo "separation file NOT built: $n_sep of 240 test samples imported (re-run this script when session 2 is downloaded)"
fi
md5sum ../dataset/dvt_test*.h5
echo "=== test pipeline finished $(date '+%F %T') ==="
