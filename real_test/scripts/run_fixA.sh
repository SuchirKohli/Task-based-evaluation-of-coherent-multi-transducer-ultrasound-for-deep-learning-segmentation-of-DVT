#!/bin/bash
# Fix A: domain-randomised fine-tuning of Exp 6 on simulation only, 3 seeds, CPU.
cd "$(dirname "$0")"
P=${PYTHON:-python}
mkdir -p ../logs ../runs
for s in 0 1 2; do
  $P train_domainrand.py --exp 6 --seed $s --init ../../DL/dl_runs_nomirror \
     --data ../../dataset/dvt_dataset.h5 --out ../runs/domainrand > ../logs/fixA_seed$s.txt 2>&1 || exit 1
done
echo ALLDONE >> ../logs/fixA_seed2.txt
