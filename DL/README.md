# DVT segmentation: training pipeline (Exp 1–8)

4-class segmentation: 0 background, 1 artery, 2 patent vein lumen, 3 thrombus. Images are 256 × 256 (z × y, 0.1725 × 0.2039 mm), simulated in `../Code` and beamformed in MATLAB.

| File | Purpose |
| :--- | :--- |
| `build_dataset_h5.py` | Packs beamformed samples into one HDF5: one group per imaging condition (`cond/clean`, `cond/snr40`, later probe-2 offsets), each with the five B-modes and the 4 per-path B-modes; labels; all manifest metadata; split. |
| `data.py` | Experiment definitions and the `DVTDataset` loader. Maps [−45, 0] dB → [0, 1]; in training, draws clean or 40 dB per sample and applies augmentation (see below). |
| `train.py` | MONAI UNet (32–512, 2 residual units), class-weighted DiceCE (0.1/1/1.5/2.5), AdamW 3e-4, cosine schedule, batch 16, 80 epochs, best-val-Dice checkpoint, early stop. Reads train/val only. Output: `runs/expN/seedS/` (weights, log, `config.json` with data md5 and package versions). |
| `evaluate.py` | 3-seed ensemble per experiment; temperature and detection threshold fitted on validation only. Per image and condition: Dice, HD95, thrombus area error, false-positive area, detection, uncertainty. Phantom-level bootstrap CIs, Wilcoxon / paired-bootstrap tests vs Exp 1 with Holm correction, subgroups, calibration (ECE, reliability), risk–coverage. `--split test` runs once only and checks for anatomy leakage. |
| `make_figures.py` | Figures from an evaluation folder (each with a CSV of its data): main clean comparison, noise, probe-2 offset curves, probe separation, reliability, risk–coverage. |
| `qualitative.py` | Example images (best / median / worst thrombus Dice and the worst healthy false positive) with each experiment's prediction contour. |
| `colab_train.ipynb` | Trains Exp 1–6 × 3 seeds on a Colab GPU (no mirroring, `dl_runs_nomirror/`), then Exp 7–8 once `dvt_dataset_cal.h5` is uploaded, then a validation-only development check. Resumable. |
| `TRAINING_PLAN.md` | What we test, why, how it is validated, and what we will not claim. Decision logs of 2026-12-09, -10 and -12. |

**Augmentation (all experiments):**
- Each draw is the clean or the 40 dB-noise image of the sample (noise added to the channel data before beamforming; no image-domain noise). Exp 7–8 also draw `cal_a` / `cal_b` (random probe-2 pose error).
- **No left-right mirror** (`--no-flip`; decision of 2026-12-12). Mirroring made two-probe models swap artery and vein, and every image has the same orientation. The mirrored runs of 2026-12-10 (`dl_runs/`, Exp 1–5) are kept as an ablation. When mirroring is on, the 4-path input also swaps its probe channels (T1R1↔T2R2, T1R2↔T2R1).
- Gain offset ±3 dB, linear depth ramp ±3 dB, Gaussian blur σ 0.5–1 px (p = 0.2).

| Exp | Input |
| :--- | :--- |
| 1 | `T1R1`: single probe (baseline) |
| 2 | `incoh`: incoherent sum of T1R1 and T2R2 |
| 3 | `comtus`: coherent CoMTUS DAS |
| 4 | `paths`: 4 channels T1R1, T1R2, T2R1, T2R2 |
| 5 | `fdmas`: CoMTUS F-DMAS |
| 6 | `T2R2`: probe 2 alone (the probe over the vein; added 2026-12-10) |
| 7 | `paths`, calibration-aware: trained on `dvt_dataset_cal.h5` (clean, snr40, cal_a, cal_b) |
| 8 | `comtus`, calibration-aware (control for Exp 7) |

**Calibration-aware data** (`../Code/dataset/run_calib_train_data.sh`): the 300 development samples, re-beamformed with probe 2's assumed pose wrong by lateral U(±1 mm), axial U(±0.5 mm), rotation U(±4°), all at once; one draw per sample from the clean rf (`cal_a`, seed 1) and one from the 40 dB rf (`cal_b`, seed 2). Output `../dataset/dvt_dataset_cal.h5`, same split as `dvt_dataset.h5`.

**Splits** are by phantom. Development file `../dataset/dvt_dataset.h5` (727 MB, md5 `3378c4f20d508f6df70ba5dbf18ae79a`): train 84 phantoms (252 images), val 16 phantoms (48 images); the manifest's test phantoms were moved to training because an independent test set is generated separately after training (`TRAINING_PLAN.md` §2.1).

Build: `python build_dataset_h5.py --cond clean=../dataset/samples --cond snr40=../dataset/samples_snr40 --split-rule trainval --out ../dataset/dvt_dataset.h5`

**Checks (2026-12-06, on the beamformed validation copies of sample001):**
- The per-path T1R1 and T2R2 channels equal MATLAB's `b_T1R1` and `b_T2R2` to within 0.03 dB (float16 rounding).
- Labels land at the expected pixels.
- Training, multi-seed training and evaluation all run end to end.
- On 4 copies of one anatomy, validation Dice rises from 0.03 to 0.95 within 40 epochs, so the labels, loss and model are wired correctly.

**Checks (2026-12-12):**
- `rebeamform_offsets` random mode on sample 0001: the draw is reproducible (it matches an independent `RandStream` draw); the image equals a fixed-offset run with the same values (max difference 8e-5 dB, from CSV rounding); T1R1 is unchanged; 14 s per image.
- `train.py` runs for Exp 7 and 8 (4-channel and 1-channel). Exp 7 refuses a data file without `cal_a`/`cal_b`.

**Checks (2026-12-09, after the rewrite, CPU):**
- `train.py` runs for Exp 1 and Exp 4 (1 epoch, 2 batches) and writes weights and `config.json`.
- `evaluate.py --split val --mirror-test` runs end to end (clean, snr40, clean+mirror) and writes all tables.
- A fake test file made from validation phantoms is rejected as leakage. With the anatomy altered, the first `--split test` run completes and the second is refused.

**Test evaluation (2026-12-12/13), report and figures:**
```
./run_test_eval.sh                       # once: main test, separation, mirrored ablation
python make_figures.py --results dl_runs_nomirror/results_test --separation dl_runs_nomirror/results_test_separation \
       --manifest ../dataset/test_manifest.csv --out dl_runs_nomirror/figures
python qualitative.py --data ../dataset/dvt_test.h5 --split test --results dl_runs_nomirror/results_test \
       --runs dl_runs_nomirror --out dl_runs_nomirror/figures --exps 1 6 2 3 4 7 --tag _report [--cond rot4]
python qualitative.py --data ../dataset/dvt_dataset.h5 --split train --results dl_runs_nomirror/results_val \
       --runs dl_runs_nomirror --out dl_runs_nomirror/figures --exps 1 6 2 3 4 7 --samples 29 2 11 --tag _train_report
python plot_training_curves.py --runs dl_runs_nomirror --out dl_runs_nomirror/figures
python plot_method_figures.py --sample 29 --dataset ../dataset --out dl_runs_nomirror/figures   # simulation figure
python make_report_tables.py --test dl_runs_nomirror/results_test --sep-fig dl_runs_nomirror/figures/fig_separation.csv \
       --mirrored dl_runs/results_test --val dl_runs_nomirror/results_val --out tables
# exploratory (post hoc, 2026-12-14): frozen ensembles re-run on clean test images (~9 min CPU), then analyses (~2 min)
python exploratory_infer.py --data ../dataset/dvt_test.h5 --runs dl_runs_nomirror \
       --fitted dl_runs_nomirror/results_test/fitted_on_val.json --ref dl_runs_nomirror/results_test/per_image.csv \
       --out dl_runs_nomirror/results_test_exploratory
python exploratory_analysis.py --test dl_runs_nomirror/results_test --expl dl_runs_nomirror/results_test_exploratory \
       --figs dl_runs_nomirror/figures --tables tables
python saliency.py maps --steps 64 && python saliency.py ablation   # IG maps (~11 min) + input-path ablation, Exp 4/7 (~25 min), CPU
python saliency_figures.py --sal dl_runs_nomirror/results_test_saliency --test dl_runs_nomirror/results_test \
       --figs dl_runs_nomirror/figures --tables tables
```
`recompute_subgroups.py` fixed a reporting error in `subgroups.csv` after the test run (see `TRAINING_PLAN.md`).
`exploratory_*.py` are post hoc analyses (power, subgroup gains, boundary errors, uncertainty vs error, ensemble vs single model, whole-vein Dice) and `saliency*.py` (integrated gradients, input-path ablation); they change no model or threshold and are labelled exploratory in the report.
