# DL training plan: what we test, how we validate, what we may claim

Status: **decisions made 2026-12-09; code implemented** (`build_dataset_h5.py`, `data.py`, `train.py`, `evaluate.py`, `colab_train.ipynb`). This file records the reasoning; results and changes go in `../README.md`.

**Decision log (2026-12-09):**
| # | Decision | Reason |
| :--- | :--- | :--- |
| 1 | "Second-view offset" is studied in **both** senses: (a) calibration error of probe 2 and (b) physical probe separation/angle (extra test poses). Both are **test-only**. | The instructor's wording allows both readings. Training stays on the 3 original poses, so (b) measures generalization to unseen geometry. |
| 2 | **Independent test set, generated after training.** Cross-validation is optional (secondary, if time). | Freezing every training choice before test data exist rules out test-set tuning. CV estimates split-to-split variability; it is internal validation and weaker evidence than a separate dataset (L27). |
| 3 | Mirror augmentation for **all** experiments. | Removes the artery-left-of-vein position shortcut. |
| 4 | Train on a **random mix of clean and 40 dB-noise** images; image-domain Gaussian noise removed. | The clean set has no electronic noise (`snr_db = Inf`); the visible graininess is speckle, which is tissue signal. Noise belongs in the channel data, before beamforming, and should be added once. |
| 5 | 3 seeds per experiment; the 3-seed ensemble is the reported model. | Seed SD = training variability; the ensemble gives epistemic uncertainty. |
| 6 | Calibration-error-aware training **skipped for now**; revisit if time allows. | Not needed for Q1/Q2; lowest priority. |

**Decision log (2026-12-10, after the validation-only check of the 15 trained runs; no test data exist yet):**
| # | Decision | Reason |
| :--- | :--- | :--- |
| 7 | **Add Exp 6: T2R2** (probe 2 alone). Keep Exp 1 (T1R1). | T1R1 sits on the artery side and misses much of the vein: on average 60% of the patent vein is inside its imaged region, and 39% of images show less than half of it (pose 2: 36%). T2R2 sees 97–100% of the vein. Comparing CoMTUS with T1R1 alone would credit CoMTUS with what is really field-of-view coverage. Keeping both shows how much a single probe depends on where it is placed. |
| 8 | **New primary comparisons:** Exp 3 vs Exp 2 (what coherence adds, same coverage) and Exp 3 vs Exp 6 (what a second probe adds over the probe that sees the vein), on thrombus Dice and patent-vein Dice; Holm over these 4. Everything else, including vs Exp 1, is secondary. Detection AUC moves to secondary. | Validation detection AUC is 1.000 for every two-probe input (ceiling), so it cannot separate methods. Tests run in the clean and 40 dB conditions only; offset and mirror conditions are descriptive curves with CIs, to keep the multiple-testing burden meaningful. |
| 9 | **Temperature scaling:** one temperature for the 3-seed ensemble (fitted on the averaged probabilities), instead of one per seed. | With per-seed temperatures, the ensemble ECE got *worse* after scaling for Exps 2 and 4 (0.017 → 0.022, 0.012 → 0.025): averaging the seeds already softens confidence, so the reported model must be calibrated as a whole. |

**Decision log (2026-12-12; test simulations running, no test data imported or evaluated):**
| # | Decision | Reason |
| :--- | :--- | :--- |
| 10 | **No left-right mirror augmentation** (reverses item 3). Exp 1–6 are retrained without it (`dl_runs_nomirror/`, the reported models). The 15 mirrored runs (`dl_runs/`, Exp 1–5) are kept as an **ablation**. | On validation, two-probe models swapped artery and vein identity in healthy images (phantom 85: artery labelled vein; phantom 68: vein labelled artery). Exp 1 did not, because its lit region always lies on the artery's side. In the simulation, artery and vein look alike, so after mirroring the only cue left is a weak size difference. Mirroring removes the "artery is on the left" shortcut, but every image, training and test alike, has the same orientation (one leg, fixed probe order), so position is a valid cue here and not a shortcut that fails at test time. Limitation stated in the report: a real system would have to know which leg and which probe it is using. |
| 11 | **Calibration-error-aware training added** (reverses item 6). **Exp 7** = 4-path input, **Exp 8** = CoMTUS DAS input (control), both trained on clean, snr40, `cal_a` and `cal_b` (`dvt_dataset_cal.h5`): half of all training and validation draws come from images beamformed with a random probe-2 pose error. Pre-registered comparison family `calibration`: Exp 7 vs 4, 8 vs 3, 7 vs 8, on thrombus and patent-vein Dice, at offsets `ax0.25`, `lat0.50`, `rot2` (Holm over that family). The same pairs in clean and 40 dB go to `secondary`, to check whether the training costs anything when calibration is perfect. | Q2a asks how much each method depends on calibration. This asks whether learning can remove that dependence. Exp 8 separates the effect of the augmentation from the effect of keeping the paths separate. Error model: lateral U(±1 mm), axial U(±0.5 mm), rotation U(±4°), drawn together and two-sided, one draw per sample and noise level. The ranges are the largest single-axis errors in the test sweep, so the test offsets lie inside the training range: this measures robustness to a known error range, not extrapolation. |


**Test evaluation and changes after it (2026-12-12/13):**
- Test evaluated once, 2026-12-12 22:00 to 2026-12-13 00:17 (`run_test_eval.sh`, log `test_eval_log.txt`): `dl_runs_nomirror/results_test` (dvt_test.h5, md5 1857e4d2...), `dl_runs_nomirror/results_test_separation` (md5 d393d187...), `dl_runs/results_test` (mirrored ablation, Exp 1-5, clean and 40 dB). No re-run, no model, threshold or analysis change afterwards.
- 2026-12-13, **reporting fix only**: `subgroups.csv` averaged thrombus Dice over healthy images too (Dice 0 when any false-positive pixel). `evaluate.py` fixed; the four existing `subgroups.csv` were recomputed from `per_image.csv` with `recompute_subgroups.py` (old file kept as `subgroups_v1.csv`). Artery and vein subgroup values are unchanged; `summary.csv`, `comparisons.csv` and all tests were never affected (they already used images with thrombus only).
- 2026-12-14, **exploratory (post hoc) analyses**, not pre-registered, no multiplicity correction, labelled exploratory in the report (supplement S4): power of the primary comparisons, CoMTUS gain by subgroup and clot size, HD95/area/FP errors, uncertainty vs error (incl. under offsets), ensemble vs single model, whole-vein Dice and thrombus/lumen confusion. `exploratory_infer.py` re-ran the frozen ensembles on the clean test images with the validation-fitted temperatures (reproduced `per_image.csv` thrombus Dice exactly); `exploratory_analysis.py` writes `results_test_exploratory/`, figures and `report/tables/tab_{power,gain,clotsize,boundary,uncert,ensemble,wholevein}.tex`. No model, threshold or pre-registered result changed. Same day, also exploratory: `saliency.py` (integrated gradients, 2 test images; input-path ablation of Exp 4/7 on all 90 thrombus test images, clean/rot2/rot4/lat1.00) → `results_test_saliency/`. Finding: Exp 4 depends almost only on T2R2; cal-aware Exp 7 also uses T1R1 (unaffected by probe-2 pose error); neither re-weights paths per image. This replaced an untested mechanism sentence in the report ("down-weights misaligned cross paths").
- Figures: `make_figures.py` offset and separation plots use a legend instead of end labels (labels collided), and the offset plot drops the detection-AUC row (>= 0.99 for every two-probe model). `qualitative.py` gained `--exps`, `--tag` and `--samples` (training-split examples) and computes the shown Dice from the prediction. New: `plot_training_curves.py`, `make_report_tables.py` (report tables from the CSVs), `plot_method_figures.py` (simulation and architecture figures).

**Sources:**
- Course lecture W14L27 *Trustworthy and Translational Medical AI*, cited as "L27 slide N".
- Course guidelines `../Final_Project.pdf`, cited as "FP".
- The instructor's approval note (Prof. Uneri):
  - k-Wave fidelity is "sufficient for this project";
  - "would be interesting to see **performance as a function of a second-view offset**";
  - "**performance is secondary**";
  - "I expect you will have decent performance on a **separate validated dataset with no calibration errors**".

---

## 1. What are we trying to achieve?

**Deep learning is not reconstructing the images.** The images are reconstructed by physics-based beamforming, which stays fixed:
- single-probe DAS;
- incoherent compounding;
- coherent CoMTUS DAS;
- CoMTUS F-DMAS.

Deep learning is the **downstream task** used to compare those reconstructions, and to test how a learned fusion of the two probes' raw views compares with the physics-based fusion.

**Research questions:**
- **Q1, perfect calibration:** does coherent two-probe reconstruction (CoMTUS) make vessels and thrombus easier to segment than one probe, than incoherent compounding, or than a network fusing the four raw transmit/receive views?
- **Q2, second-view offset (the instructor's suggestion):** how does performance degrade when the second probe's assumed position is wrong? Coherent CoMTUS adds the two probes' echoes in phase, so it needs their positions to within about λ/10 (≈ 50 µm). Incoherent compounding should be far less sensitive. A single probe is unaffected by definition. Where is the crossover?

**Why a task instead of image metrics (L27 slide 15):** CNR and PSF width are task-agnostic. They can improve while the clinical task does not. The simulation work already showed CoMTUS is 32–43% sharper laterally. Segmentation and thrombus detection test whether that sharpness matters for the DVT question.

**Why deep learning is appropriate (FP 1b):** segmenting vessels and thrombus in speckled ultrasound images is a standard deep-learning task. A fixed segmentation network also gives an equal-footing "observer" for comparing reconstructions. It is the only way to test learned fusion of the raw views (Exp 4).

**Claim template (L27 slide 16):** *task, population, figure of merit, level of evidence*. Our level of evidence is **proof of concept with internal validation on simulated data**. No clinical claim (§8).

---

## 2. Data, partitions and leakage control (L27 slide 7; FP 2)

### 2.1 Partitions

| Set | Source | Size | Use |
| :--- | :--- | :--- | :--- |
| Training | existing 300 samples | 84 phantoms × 3 poses = 252 | fit the networks |
| Validation | existing 300 samples | 16 phantoms × 3 poses = 48 | checkpoint choice, temperature scaling, detection threshold |
| **Test, independent** | **new generation run** (master seed 2027, same parameter ranges), simulated **after training** | **40 phantoms × 3 training poses = 120** (10 healthy, 20 partial, 10 occlusive; samples 1001–1120), plus the same 40 phantoms at **3 new probe separations** (samples 1121–1240) for Q2b | evaluated **once**, at the end |

Train/validation: the manifest's validation phantoms (16, stratified by clot type) are kept; its 16 "test" phantoms move to training (`build_dataset_h5.py --split-rule trainval`), because the independent set replaces that split. **Test design, frozen 2026-12-09 before any training result** (`Code/dataset/make_manifest.m`, preset `'test'` → `dataset/test_manifest.csv`, export `dataset/test_colab_export/`, Colab `dataset/colab_test_dataset.ipynb` + `test_upload.zip`):
- Phantom IDs 101–140 and speckle seeds 1101–1140, so neither overlaps the development set. No test vessel geometry equals a development one (checked).
- Anatomy is rejection-sampled against the 3 training poses only, so the test anatomy has the training distribution.
- New poses (probe y, tilt): (11 mm, 11°), (20 mm, 16°), (22 mm, 15°), giving **separations of 22, 40 and 44 mm** against 28, 32 and 34 mm in training. Their tilt (11–16°) and skin radius R = y/sin(tilt) (58–85 mm) stay inside the training range (10–18°, 51–92 mm), so separation is the only new factor.
- Rejected candidates: a 24° tilt puts the probe tip on the grid's top edge (source next to the absorbing layer); 11 mm at 16° gives R = 40 mm, a thigh smaller than any in training. Check figure: `output/test_set_poses.png`.
- 38 of the 40 phantoms pass the geometry rules at all 6 poses; 2 fail at 44 mm (a vessel within 1.5 mm of the fat layer). **Q2b is analysed on those 38 phantoms** (paired across poses), with all 40 as a sensitivity check.
- At the 44 mm separation, the probe edge is 2 mm from the grid's side boundary (training poses: ≥ 7 mm). This is noted as a caveat.

**Why a newly generated test set** instead of a split or cross-validation of the 300:
- It is the instructor's "separate validated dataset".
- It is produced by an independent run that is generated, imported and checked before any model sees it.
- It is larger than a 16-phantom split.

**Cost:** about 2.5 GPU-hours on Colab (one session), plus about 1 hour of export and import on the laptop.

**Cross-validation (optional, secondary):** 5-fold CV of the 300 for Exp 1 and 3 (1 seed, ~10 runs, ~45 GPU-min) would show whether the Exp 3 − Exp 1 gap holds across splits. It is reported as internal validation, never as the main result.

### 2.2 Leakage controls

| Leak (L27 slide 7) | Our situation | Control |
| :--- | :--- | :--- |
| Patient overlap / near-duplicates | The 3 poses of one phantom share vessels and clot | Split by phantom. The test phantoms come from a different generation run. |
| Preprocessing on all data | Inputs are mapped [−45, 0] dB → [0, 1] by a fixed formula. Each image's dB scale is set from its own 99.6th percentile. | No dataset statistics |
| Test-set tuning | Hyperparameters, checkpoint, detection threshold, temperature | Fixed in advance (§3) or chosen on validation only. The test set does not exist until training is finished. `evaluate.py --split test` refuses to run twice into the same output folder without `--force`, and refuses a test file whose vessel geometry matches any development phantom. |
| Shared reference simulations | Same 12 (pose, fat) reference runs across sets | Not a leak: no anatomy or labels, and bit-identical to fresh runs. It limits the test to *known* acquisition settings (§8). |

### 2.3 Reference standard and its uncertainty (FP 2c)

- **Labels:** the labels are the simulation's own tissue map, resampled to the image grid by nearest neighbour. They are exact by construction: there is no annotator and no inter-observer variability.
- **Remaining uncertainty:**
  - *Grid resampling:* the label grid is 0.1027 mm and the image grid is 0.17 × 0.20 mm, so boundaries are uncertain by about one image pixel.
  - *Clot vs. blood boundary:* the beamformer assumes c = 1540 m/s while the fat layer is slower, which shifts structures in the image by about 0.1–0.2 mm relative to the labels.
  - *Undefined Dice:* Dice is undefined when a class is absent from both the label and the prediction (e.g. thrombus in a healthy vein). Those cases are excluded, and the false-positive area is reported instead.

---

## 3. Model and training (fixed in advance; FP 3a–b)

| Item | Choice | Why |
| :--- | :--- | :--- |
| Network | MONAI UNet, channels 32–512, 2 residual units, batch norm | Standard and small enough for 255 training images. Identical for every experiment, so only the input differs. |
| Loss | Dice + cross-entropy, class weights 0.1 / 1.0 / 1.5 / 2.5 | Class imbalance: thrombus is the smallest class |
| Optimiser | AdamW 3e-4, weight decay 1e-4, cosine schedule, 80 epochs, batch 16, early stop (patience 20) on validation mean Dice | Common defaults; **no hyperparameter search** |
| Seeds | 3 per experiment | Training noise is reported separately; the 3 models form an ensemble for uncertainty (§5) |
| Experiments (inputs) | 1 T1R1 · 2 incoherent · 3 CoMTUS DAS · 4 four views (T1R1, T1R2, T2R1, T2R2) · 5 CoMTUS F-DMAS | Same labels and network; only the reconstruction changes. **Baseline = Exp 1.** |
| Cost | 5 experiments × 3 seeds = 15 trainings ≈ 1 GPU-hour | |

### 3.1 Augmentation: "augment for the shift you expect" (L27 slide 10)

| Expected shift | Augmentation |
| :--- | :--- |
| Gain / TGC differences | gain offset uniform ±3 dB; linear depth ramp, top-to-bottom change uniform ±3 dB |
| Electronic noise | each draw picks the clean or the 40 dB-noise beamformed image (p = 0.5); no image-domain noise |
| Left vs right leg, probe order | **none** (decision 10, 2026-12-12): every image has the same orientation; the mirrored runs are an ablation |
| Focusing / resolution variation | Gaussian blur σ 0.5–1 px, p = 0.2 |

**Mirroring (decided 2026-12-09, reversed 2026-12-12).** The artery is always left of the vein in our phantoms, so a network can use position to tell the vessels apart. That was first treated as a shortcut (L27 slides 4 and 6) and removed by mirroring. But mirroring made two-probe models confuse artery and vein, and the test set has the same fixed orientation, so position is a legitimate cue for this setup. The mirrored runs are reported as an ablation, and `evaluate.py --mirror-test` measures how much each model relies on orientation.

### 3.2 Extension (added 2026-12-12, decision 11): calibration-error-aware training

The 300 development samples are re-beamformed once more with a random probe-2 pose error (`Code/dataset/run_calib_train_data.sh`, about 2.5 h on the laptop, 14 s per image): `cal_a` from the clean channel data, `cal_b` from the 40 dB channel data, with independent draws. The drawn values are recorded in `dataset/calib_train/<cond>/offsets.csv`. Exp 7 (4-path) and Exp 8 (CoMTUS) train and validate on clean, snr40, `cal_a` and `cal_b`, with all other settings as in §3. The question is whether the network can **learn to tolerate** a calibration error that breaks coherent CoMTUS (Q2a), and whether that needs the separate paths (Exp 7) or works on the coherent image too (Exp 8). This goes "beyond a minimal baseline" (FP grading: Approach).

---

## 4. Experiments and evaluation (FP 3c, 4)

### 4.1 Q1: reconstruction comparison, perfect calibration (independent test set)

**Primary endpoints** (pre-specified; tested first):
1. **Thrombus Dice**, Exp 3 vs Exp 1, on phantoms with a thrombus.
2. **Thrombus-detection AUC** per image (score = predicted thrombus area), Exp 3 vs Exp 1.

**Secondary:**
- **Artery and lumen:** Dice and HD95 (mm).
- **Thrombus burden:** occlusion-fraction error against the ground-truth `clot_frac`.
- **Detection operating point:** sensitivity and specificity at an area threshold fixed on validation data.
- **Comparisons:** all five experiments; Exp 4 vs Exp 3 (learned vs physics fusion).

### 4.2 Q2a: performance vs second-view (calibration) offset

The test set is re-beamformed with probe 2's assumed position **deliberately wrong**. The channel data and labels are unchanged; only the beamformer's geometry changes. No retraining and no new k-Wave runs.

| Offset of probe 2 (`Code/dataset/rebeamform_offsets.m`) | Values | In wavelengths (λ = 0.51 mm) |
| :--- | :--- | :--- |
| **Axial**: along its normal, into the tissue | 0.05, 0.1, 0.25, 0.5 mm | λ/10 – λ |
| Lateral: along its face | 0.1, 0.25, 0.5, 1.0 mm | λ/5 – 2λ |
| Rotation about its centre | 1, 2, 4° | |

**Why axial was added (2026-12-09).** On sample 0001, a lateral shift changes the echo path to points below the probe only by about the sine of the angle to the point. An axial shift changes it almost one-for-one. Measured as the correlation of the vessel-region envelope with the no-offset image:

| Offset | Incoherent | CoMTUS | F-DMAS |
| :--- | :--- | :--- | :--- |
| 0.1 mm axial | 0.964 | 0.948 | 0.923 |
| 0.1 mm lateral | 0.998 | 0.998 | 0.996 |
| 1.0 mm lateral | 0.917 | 0.866 | 0.803 |

So 0.1 mm axial ≈ 1 mm lateral. T1R1 is identical in every condition, and zero offset reproduces the stored images exactly. One sign per offset (positive).

**Result:** one curve per experiment, Dice (and detection AUC) vs offset, with bootstrap 95% bands. T1R1 should stay flat; that is the built-in control, and it checks the pipeline. The question is where each two-probe method falls below the single-probe baseline.

**Cost:** about 15 s of beamforming per sample per condition. 120 test samples × 11 conditions ≈ 5.5 h on the laptop.

### 4.2b Q2b: performance vs probe separation and angle

The 40 test phantoms are also simulated at 3 new probe separations (22, 40 and 44 mm; design in §2.1). Result: Dice and detection AUC against separation, at 6 points. The 28, 32 and 34 mm training separations are in-distribution and the new ones out-of-distribution, and the figure marks which is which. Analysed on the 38 phantoms valid at all 6 poses. Built as a separate file (`dvt_test_separation.h5`, all 240 test samples, clean) and evaluated once. Cost: 120 Colab samples (~2.5 GPU-h) plus 12 reference runs.

### 4.3 Other stress tests (robustness, L27 slides 10–11)

| Shift | How | Why |
| :--- | :--- | :--- |
| Electronic noise 40 / 35 dB | noise added before beamforming | front-end noise |
| Speed-of-sound mismatch | beamform with c = 1500 / 1580 m/s | patient-specific tissue speed |
| Mirrored test images | flip, with probe channels swapped | shortcut check (does the model need the artery on the left?) |

### 4.4 Statistics (to avoid over-reporting)

- **Reported model:** the 3-seed ensemble (mean of temperature-scaled softmax). The SD of per-seed results is reported as training variability.
- **Thrombus metrics** (Dice, HD95, area error) only on images with a thrombus; healthy veins enter through detection specificity and false-positive area.
- **Unit of analysis = phantom:** the 3 poses are averaged per phantom before tests. With 40 test phantoms, that is n = 40.
- **Training variability:** the SD across the 3 seeds is reported separately from the spread across phantoms.
- **Confidence intervals:** 95% CIs by bootstrap over phantoms (2,000 resamples).
- **Tests:** paired Wilcoxon signed-rank on phantom-level values, with **Holm correction** in two families: *primary* (clean, Exp 3 vs Exp 1, thrombus Dice and detection AUC) and *secondary* (all other reported comparisons, together). Detection AUC differences use a paired bootstrap over phantoms.
- **Effect sizes:** mean paired differences with CIs, not p-values alone.
- **Small cohort:** limits are stated explicitly, e.g. specificity from 10 healthy phantoms carries a wide CI (FP 4b).

### 4.5 Subgroups (fairness analogue, L27 slide 3)

Results are reported per subgroup, to check that an average gain isn't driven by one easy condition:
- fat thickness (5 / 10 / 15 / 20 mm);
- probe pose;
- clot type;
- vessel depth (tertiles).

### 4.6 Qualitative results (FP 4c)

- **Coverage:** examples from training, validation and test data.
- **Layout:** input, reference label and prediction side by side for every experiment, with a fixed display window [−45, 0] dB and fixed label colours.
- **Cases:** at least one success and one failure per experiment, plus the worst 3 test phantoms.

---

## 5. Calibration, uncertainty and deferral (L27 slides 8–13)

| Item | How |
| :--- | :--- |
| Calibration | Pixel-wise reliability diagram and ECE per class. **Temperature scaling** is fitted on validation data; test ECE is reported before and after. |
| Epistemic uncertainty | Disagreement of the 3-seed ensemble (variance, mutual information) |
| Selective prediction | Per-image uncertainty inside the predicted vessels → risk–coverage curve for thrombus detection |
| Uncertainty under shift | Does uncertainty rise with second-view offset, noise and speed-of-sound mismatch? (An OOD score flags unfamiliar inputs; it does not make familiar ones correct.) |

---

## 6. Report mapping (FP "Written report"; CLAIM 2024)

| FP section | Content from this plan |
| :--- | :--- |
| 1 Introduction | DVT surveillance and the case for wearable multi-probe imaging; §1 questions; why deep learning |
| 2 Materials | Simulation (`../README.md`, `../Code`), parameter ranges and references, partitions (§2.1), reference standard (§2.3), representativeness (§8) |
| 3 Methods | §3 model and training; §4 experiments, metrics, units, thresholds, aggregation; software environment |
| 4 Results | §4.1 table with CIs and tests; §4.2 offset curves; §4.3 stress tests; §5 calibration; §4.6 figures |
| 5 Discussion | Findings, failures, limitations (§8), next steps (real scans, 3-D, flow) |
| 6 References | k-Wave, k-wave-python (+ the bug found), MONAI, CoMTUS papers, F-DMAS, CLAIM, RELAINCE, FUTURE-AI |

**Software deliverables (FP):**
- all code (MATLAB simulation and beamforming; Python training);
- a README with an environment specification (`requirements.txt` with versions, MATLAB/k-Wave versions);
- dataset organization and regeneration instructions;
- trained weights and configs for every reported model.

---

## 7. Timeline

1. ✅ Import clean + 40 dB (2026-12-09) → ✅ build `dvt_dataset.h5` (md5 `3378c4f2…`).
2. ✅ Train Exp 1–5 × 3 seeds with mirroring (2026-12-10), now the ablation; validation-only check.
3. ✅ Test set designed and frozen (2026-12-09); Colab session 1 (1001–1120) done 2026-12-12, session 2 running.
4. Laptop: `run_calib_train_data.sh` (~2.5 h), then `run_test_pipeline.sh` (~7 h; re-run after session 2 for the separation file). Colab, meanwhile: Exp 1–6 without mirroring (18 runs), then Exp 7–8 (6 runs) once `dvt_dataset_cal.h5` is uploaded.
5. Evaluate once on test (`dvt_test.h5`, then `dvt_test_separation.h5`); `make_figures.py`, `qualitative.py`; write the report.
6. If time: 5-fold CV (secondary).

---

## 8. What we will not claim

- Performance on real patients, or DVT-diagnosis sensitivity/specificity in people.
- Generalization outside the simulated ranges: the 4 fat thicknesses, 3 probe poses, 3 MHz, 2-D, healthy vessel walls.
- That simulated speckle, thrombus echogenicity or wall contrast match real tissue (k-Wave fidelity: "sufficient for this project", not realistic).
- That one experiment beats another unless the Holm-corrected paired test and the bootstrap CI agree. Otherwise: "no detectable difference at n = 40 phantoms".
