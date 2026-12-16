#!/bin/bash
P="${PYTHON:-python}"   # set PYTHON to use another interpreter
cd "$(dirname "$0")"
for c in clean rot4 lat1.00; do
 $P qualitative.py --data ../dataset/dvt_test.h5 --split test --results dl_runs_nomirror/results_test --runs dl_runs_nomirror --cond $c --out dl_runs_nomirror/figures
done
