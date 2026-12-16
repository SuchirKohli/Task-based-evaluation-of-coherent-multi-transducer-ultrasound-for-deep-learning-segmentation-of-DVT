#!/bin/bash
# One-time test evaluation (2026-12-12). Logs to test_eval_log.txt.
P=/tmp/claude-1000/s/628943175097/scratchpad/kwenv/bin/python
cd "$(dirname "$0")"
set -e
echo "=== start $(date) ==="
$P evaluate.py --data ../dataset/dvt_test.h5 --split test --dev-data ../dataset/dvt_dataset.h5 \
   --runs dl_runs_nomirror --out dl_runs_nomirror/results_test --mirror-test
echo "=== main done $(date) ==="
$P evaluate.py --data ../dataset/dvt_test_separation.h5 --split test --dev-data ../dataset/dvt_dataset.h5 \
   --runs dl_runs_nomirror --out dl_runs_nomirror/results_test_separation
echo "=== separation done $(date) ==="
$P evaluate.py --data ../dataset/dvt_test.h5 --split test --dev-data ../dataset/dvt_dataset.h5 \
   --runs dl_runs --exps 1 2 3 4 5 --conds clean snr40 --out dl_runs/results_test --mirror-test
echo "=== mirrored ablation done $(date) ==="
