# External test on clinical images (ThrombUS+)

Kept separate from the simulation work. Data: `../dataset/real/` (ThrombUS+ Dataset #1 train split, Zenodo 17659415, CC BY 4.0; not redistributed).
Run any script that reads the DICOMs with `python -I`. Paths below are relative to `scripts/`.

| Step | Command | Output |
|---|---|---|
| Baseline (frozen Exp 1, 6) | `python -I real_infer.py --root ../../dataset/real --runs ../../DL/dl_runs_nomirror --fitted ../../DL/dl_runs_nomirror/results_test/fitted_on_val.json --sim ../../dataset/dvt_dataset.h5 --out ../results/baseline` | `results/baseline/` |
| Fix A train | `PYTHON=<python> ./run_fixA.sh` (train_domainrand.py, seeds 0-2, ~1 h/seed on CPU) | `runs/domainrand/exp6/seed*/` |
| Fix A fit + infer | `fit_on_val.py --runs ../runs/domainrand --exps 6 --data ../../dataset/dvt_dataset.h5 --out ../runs/domainrand/fitted_on_val.json`; `real_infer.py ... --runs ../runs/domainrand --exps 6 --out ../results/fixA` | `results/fixA/` |
| Table + figure | `real_analysis.py --res ../results/baseline --tables ../results --figs ../figures --copy-to ../../report/figures --extra "Probe 2, domain-randomised (fix A)=../results/fixA"` | `results/tab_real.tex` (copy to `report/tables/`), `figures/fig_real_examples.png` |
| Fix B (dropped 2026-12-16, not run) | open `annotation/trace_vessels.html`, export to `annotation/traces.json`; `traces_to_masks.py --ann ../annotation`; `finetune_real.py`; `eval_traces.py` | `runs/`, trace scores |

Results (73 patients, 38 DVT): AUROC 0.38-0.55 baseline, 0.53-0.57 fix A; probe-2 models call ~97% of vessel pixels vein, probe-1 model ~75% artery.
