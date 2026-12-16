#!/bin/bash
# Calibration-aware TRAINING data for DL Exp 7 / 8 (TRAINING_PLAN.md decision log 11).
#
#   bash Code/dataset/run_calib_train_data.sh          (from DLMI/; ~2.5 h on the laptop)
#
# Re-beamforms the 300 development samples once more with a random probe-2 pose error
# (rf data and labels unchanged; only the beamformer's probe-2 pose is wrong):
#   cal_a  from the clean channel data   (rand_seed 1)
#   cal_b  from the 40 dB channel data   (rand_seed 2, independent draws)
# per sample: lateral ~ U(-1, 1) mm, axial ~ U(-0.5, 0.5) mm, rotation ~ U(-4, 4) deg, all at
# once; the values are in dataset/calib_train/<cond>/offsets.csv and in each file's bf_offset.
# Ranges = the largest single-axis errors of the test sweep (Q2a), drawn two-sided and combined.
# Then builds dataset/dvt_dataset_cal.h5 = clean, snr40, cal_a, cal_b (same split as
# dvt_dataset.h5: train 252 / val 48). Resumable: finished files are skipped on a re-run.
# Uses dataset/samples and dataset/samples_snr40 only; nothing in the test set is touched.
set -euo pipefail
cd "$(dirname "$0")/../.."                       # DLMI/
ROOT="$PWD"
PY="${PY:-python3}"
LOG="$ROOT/dataset/calib_train_log.txt"
exec > >(tee -a "$LOG") 2>&1
echo "=== calibration-aware training data started $(date '+%F %T') ==="

matlab -batch "addpath('$ROOT/Code/dataset'); \
  a = struct('name','cal_a','shift_mm',1.0,'axial_mm',0.5,'rot_deg',4,'rand_seed',1); \
  b = struct('name','cal_b','shift_mm',1.0,'axial_mm',0.5,'rot_deg',4,'rand_seed',2); \
  rebeamform_offsets('$ROOT/dataset/samples',       '$ROOT/dataset/calib_train', 1:300, a); \
  rebeamform_offsets('$ROOT/dataset/samples_snr40', '$ROOT/dataset/calib_train', 1:300, b);"

cd "$ROOT/DL"
"$PY" build_dataset_h5.py --cond clean=../dataset/samples --cond snr40=../dataset/samples_snr40 \
      --cond cal_a=../dataset/calib_train/cal_a --cond cal_b=../dataset/calib_train/cal_b \
      --manifest ../dataset/manifest.csv --split-rule trainval --out ../dataset/dvt_dataset_cal.h5
md5sum ../dataset/dvt_dataset_cal.h5
echo "=== calibration-aware training data finished $(date '+%F %T') ==="
