#!/bin/bash
# One-time test evaluation (2026-12-12). Logs to test_eval_log.txt.
P="${PYTHON:-python}"   # set PYTHON to use another interpreter
cd "$(dirname "$0")"
set -e
echo "=== start $(date) ==="
$P evaluate.py --data ../dataset/dvt_test.h5 --split test --dev-data ../dataset/dvt_dataset.h5 \
   --runs dl_runs_nomirror --out dl_runs_nomirror/results_test --mirror-test
echo "=== main done $(date) ==="
$P evaluate.py --data ../dataset/dvt_test_separation.h5 --split test --dev-data ../dataset/dvt_dataset.h5 \
   --runs dl_runs_nomirror --out dl_runs_nomirror/results_test_separation
echo "=== separation done $(date) ==="
# Mirror-augmentation ablation (Supplementary Table S9): needs the 15 first-round models in dl_runs/
# (supplementary_weights.zip on the v1.0 release); skipped if they are absent.
if ls dl_runs/exp1/seed0/best.pt >/dev/null 2>&1; then
  $P evaluate.py --data ../dataset/dvt_test.h5 --split test --dev-data ../dataset/dvt_dataset.h5 \
     --runs dl_runs --exps 1 2 3 4 5 --conds clean snr40 --out dl_runs/results_test --mirror-test
  echo "=== mirrored ablation done $(date) ==="
else
  echo "=== dl_runs/ not found: mirrored ablation skipped ==="
fi
