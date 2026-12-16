#!/bin/bash
P="${PYTHON:-python}"   # set PYTHON to use another interpreter
cd "$(dirname "$0")"
while pgrep -f run_qual.sh >/dev/null; do sleep 10; done
for c in clean rot4; do
 $P qualitative.py --data ../dataset/dvt_test.h5 --split test --results dl_runs_nomirror/results_test --runs dl_runs_nomirror --cond $c --out dl_runs_nomirror/figures --exps 1 6 2 3 4 7 --tag _report
done
