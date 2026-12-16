# Task-based evaluation of coherent multi-transducer ultrasound for deep-learning segmentation of deep-vein thrombosis

Suchir Kohli. ME.210.707 Deep Learning for Medical Imaging, Johns Hopkins University.

This repository holds the code, configurations and report for a simulation study:
does coherent multi-transducer ultrasound (CoMTUS) improve deep-learning segmentation of the
femoral vein and thrombus, and how accurately must the two probes be calibrated?

- **Report:** [`report/report_main.pdf`](report/report_main.pdf) and [`report/supplementary.pdf`](report/supplementary.pdf).
- **Main result:** two probes are needed to segment both vessels because together they cover the anatomy, but
  coherence adds no measurable benefit over incoherent compounding (CoMTUS DAS +0.008 thrombus Dice, 95% CI −0.004 to
  0.022). Every two-probe fusion already lost accuracy at 1° of probe-2 rotation, the smallest error tested, and
  training a four-path fusion with random pose errors largely removes that dependence.

## Repository layout

| Folder | Contents |
| :--- | :--- |
| `Code/` | MATLAB simulation: phantom generator, k-Wave acquisition (`simulate_comtus_dvt_v5.m`), IQ delay-and-sum and F-DMAS beamformer (`comtus_beamform.m`, `comtus_reconstruct.m`), dataset generation and re-beamforming with probe-2 pose errors (`dataset/`). |
| `Code/colab/` | GPU simulation worker (k-wave-python, including the source-scaling correction) and its exactness test. |
| `dataset/` | Phantom manifests (`manifest.csv`, development, seed 2026; `test_manifest.csv`, independent test, seed 2027) and the Colab notebooks that ran the simulations. The simulated data are not stored here (see below). |
| `DL/` | Deep-learning pipeline: dataset packing, training, evaluation, figures, tables, exploratory analyses. See [`DL/README.md`](DL/README.md) for every command and [`DL/TRAINING_PLAN.md`](DL/TRAINING_PLAN.md) for the dated decision log. |
| `DL/dl_runs_nomirror/` | Configuration (`config.json`), training log and summary of each of the 24 trained models (8 experiments × 3 seeds), the fitted temperatures and thresholds (`results_test/fitted_on_val.json`) and the test summary. |
| `real_test/` | External check of the single-probe models on the public ThrombUS+ clinical dataset (Supplementary Section S5). |
| `report/` | The report and supplement (PDF). |

## Environment

One Python environment (Python 3.11) runs evaluation, analysis, figures, the clinical check and the k-wave-python
worker. `requirements.txt` pins the exact versions that produced the reported results; it was checked by installing it
into a fresh environment and loading a trained model.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu   # CPU-only PyTorch
```

- **Training** was run on Google Colab (NVIDIA T4, Python 3.13, PyTorch 2.14.1 with CUDA 13.0, MONAI 1.6.2),
  2–3 s per epoch; `DL/colab_train.ipynb` sets up its own environment.
- **Simulation and beamforming** need MATLAB R2026a with k-Wave 1.4.1 (not installable with pip).
- Shell scripts use the `python` on your path; set `PYTHON` (or `PY` for the scripts in `Code/dataset/`) to use another.

## Quick start: evaluate the trained models

1. Install the environment (above).
2. Download the four HDF5 files (see *Data* below) into `dataset/`.
3. Download `trained_weights.zip` from the [v1.0 release](https://github.com/SuchirKohli/Task-based-evaluation-of-coherent-multi-transducer-ultrasound-for-deep-learning-segmentation-of-DVT/releases/tag/v1.0) and unzip it into `DL/`.
4. Run the one-time test evaluation, which writes `DL/dl_runs_nomirror/results_test/` and
   `results_test_separation/` (it refuses to overwrite an existing test evaluation):
   ```bash
   bash DL/run_test_eval.sh
   ```
5. Figures, tables and the exploratory analyses: see the commands in [`DL/README.md`](DL/README.md).

## Data

The four HDF5 files below contain every image, label and metadata field used for training and testing, and are all
that is needed to retrain and evaluate. Their MD5 checksums are recorded in each model's `config.json`.

| File | Size | Contents |
| :--- | :--- | :--- |
| `dvt_dataset.h5` | 727 MB | Development set: 100 phantoms × 3 poses, clean and 40 dB (train 84 / validation 16 phantoms) |
| `dvt_dataset_cal.h5` | 1.4 GB | Development set plus two random probe-2 pose-error draws (training data for Exp 7–8) |
| `dvt_test.h5` | 1.8 GB | Independent test set: 40 phantoms × 3 poses, 14 conditions |
| `dvt_test_separation.h5` | 299 MB | Test phantoms at the three unseen probe separations (22, 40, 44 mm) |

**Download:** [Google Drive folder](https://drive.google.com/drive/folders/14yeOakoWTi5c_sYSJ_Gkghs0A3IySwHS?usp=sharing).
Place the files in `dataset/`.

**Clinical images** (only for `real_test/`): ThrombUS+ Ultrasound Dataset #1, training set (Didaskalou, Portokallidis
and Kaldoudi, Zenodo, 2025, [doi:10.5281/zenodo.17659415](https://doi.org/10.5281/zenodo.17659415), CC BY 4.0).
Download it from Zenodo into `dataset/real/`; it is not redistributed here.

## Trained weights

Both files are attached to the [v1.0 release](https://github.com/SuchirKohli/Task-based-evaluation-of-coherent-multi-transducer-ultrasound-for-deep-learning-segmentation-of-DVT/releases/tag/v1.0).

| File | Size | Contents | Unzip |
| :--- | :--- | :--- | :--- |
| `trained_weights.zip` | 576 MB | The 24 main models (8 experiments × 3 seeds) with their configurations and the fitted temperatures and thresholds | `unzip trained_weights.zip -d DL/` |
| `supplementary_weights.zip` | 432 MB | The 15 mirror-augmented models of the mirroring ablation (Exp 1–5 × 3 seeds, Supplementary Table S9) and the 3 domain-randomised Exp 6 models of the clinical check (Supplementary Section S5) | `unzip supplementary_weights.zip` (from the repository root) |

## Regenerating the data from scratch

Run everything from the repository root. The simulations use **5 points per wavelength** (`'ppw', 5`); the generator's
default of 4 does not reproduce the report. The k-Wave runs need a GPU (the development set took two Colab GPU
sessions, the test set two more).

**1. Phantoms.** The manifests are already in `dataset/`. To redraw them (identical result), first move the
existing files away, because `make_manifest` refuses to overwrite a manifest:
```matlab
addpath('Code/dataset');
make_manifest();                 % dataset/manifest.csv (development, seed 2026)
make_manifest('', 'test');       % dataset/test_manifest.csv (independent test, seed 2027)
```

**2. Export the k-Wave inputs** (MATLAB, a few minutes each):
```matlab
addpath('Code/dataset');
generate_dataset([], struct('mode', 'export', 'ppw', 5));                         % -> dataset/colab_export/
generate_dataset([], struct('mode', 'export', 'ppw', 5, ...
    'manifest', 'dataset/test_manifest.csv', 'export_dir', 'dataset/test_colab_export'));
run('Code/colab/export_colab_test_case.m');                                        % -> Code/colab/colab_test_case.mat
```

**3. Build the upload bundles** that the Colab notebooks expect (`dataset_upload.zip` and `test_upload.zip`):
```bash
for which in dev test; do
  src=dataset/colab_export; out=dataset/dataset_upload.zip
  [ $which = test ] && src=dataset/test_colab_export && out=dataset/test_upload.zip
  tmp=$(mktemp -d)
  cp Code/colab/kwave_colab_worker.py Code/colab/kwave_gpu_test.py Code/colab/colab_test_case.mat "$tmp"/
  cp -r "$src" "$tmp"/export
  (cd "$tmp" && zip -qr "$OLDPWD/$out" .) && rm -rf "$tmp"
done
```

**4. Simulate on Colab.** Upload `dataset_upload.zip` and run `dataset/colab_dataset.ipynb` (two sessions,
`SESSION = 1` and `2`); upload `test_upload.zip` and run `dataset/colab_test_dataset.ipynb`. Download the outputs:
the development channel data into `dataset/colab_rf/`, the test channel data into `dataset/dataset_rf_test/`.

**5. Import and beamform the development set** (MATLAB, about 1 h per condition):
```matlab
addpath('Code/dataset');
generate_dataset([], struct('mode', 'import', 'ppw', 5));                                   % -> dataset/samples/
generate_dataset([], struct('mode', 'import', 'ppw', 5, 'snr_db', 40, ...
    'out_dir', 'dataset/samples_snr40'));                                                   % -> dataset/samples_snr40/
```

**6. Pack the development set, then build the calibration-error training data and the test set** (bash; these call
MATLAB and Python):
```bash
(cd DL && python build_dataset_h5.py --cond clean=../dataset/samples --cond snr40=../dataset/samples_snr40 \
    --split-rule trainval --out ../dataset/dvt_dataset.h5)
bash Code/dataset/run_calib_train_data.sh    # -> dataset/dvt_dataset_cal.h5 (~2.5 h)
bash Code/dataset/run_test_pipeline.sh       # -> dataset/dvt_test.h5 and dataset/dvt_test_separation.h5 (~7 h)
```

**7. Train** with `DL/colab_train.ipynb`. It expects `dvt_dataset.h5`, `dvt_dataset_cal.h5` and the training code as
`DL_code.zip` in Google Drive; build the zip with:
```bash
(cd DL && zip -q ../DL_code.zip *.py README.md TRAINING_PLAN.md)
```

## Citation

If you use this code, please cite the report (`report/report_main.pdf`).
