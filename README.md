# Task-based evaluation of coherent multi-transducer ultrasound for deep-learning segmentation of deep-vein thrombosis

Suchir Kohli. ME.210.707 Deep Learning for Medical Imaging, Johns Hopkins University.

This repository holds the code, configurations and report for a simulation study:
does coherent multi-transducer ultrasound (CoMTUS) improve deep-learning segmentation of the
femoral vein and thrombus, and how accurately must the two probes be calibrated?

- **Report:** [`report/report_main.pdf`](report/report_main.pdf) and [`report/supplementary.pdf`](report/supplementary.pdf).
- **Main result:** a second probe is essential because it covers the vein, but coherence adds no measurable
  benefit over incoherent compounding. Every two-probe fusion needs probe-2 rotation known to better than about 1°,
  and training a four-path fusion with random pose errors largely removes that requirement.

## Repository layout

| Folder | Contents |
| :--- | :--- |
| `Code/` | MATLAB simulation: phantom generator, k-Wave acquisition (`simulate_comtus_dvt_v5.m`), IQ delay-and-sum and F-DMAS beamformer (`comtus_beamform.m`, `comtus_reconstruct.m`), re-beamforming with probe-2 pose errors (`dataset/rebeamform_offsets.m`). |
| `Code/colab/` | GPU simulation worker (k-wave-python, including the source-scaling correction) and the Colab notebooks that ran it. |
| `dataset/` | Phantom manifests (`manifest.csv`, development, seed 2026; `test_manifest.csv`, independent test, seed 2027) and the Colab notebooks used to simulate them. The simulated data themselves are not stored here (see below). |
| `DL/` | Deep-learning pipeline: dataset packing, training, evaluation, figures, tables, exploratory analyses. See [`DL/README.md`](DL/README.md) for every command and [`DL/TRAINING_PLAN.md`](DL/TRAINING_PLAN.md) for the dated decision log. |
| `DL/dl_runs_nomirror/` | Configuration (`config.json`), training log and summary of each of the 24 trained models (8 experiments × 3 seeds), the fitted temperatures and thresholds (`results_test/fitted_on_val.json`) and the test summary. |
| `real_test/` | External check of the single-probe models on the public ThrombUS+ clinical dataset (Supplementary Section S5). |
| `report/` | The report and supplement (PDF). |

## Environment

- **Simulation:** MATLAB R2026a with k-Wave 1.4.1, and k-wave-python 0.6.2 on a GPU (Google Colab).
- **Training:** Python 3.13, PyTorch 2.14.1 (CUDA 13.0), MONAI 1.6.2 on an NVIDIA T4 (Google Colab), 2–3 s per epoch.
- **Evaluation and analysis:** CPU is enough.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

The full step-by-step pipeline, with the command for each step, is in Supplementary Section S7 and in
[`DL/README.md`](DL/README.md). In outline:

1. **Draw phantoms:** `Code/dataset/make_manifest.m` (the manifests are already in `dataset/`).
2. **Simulate:** export k-Wave inputs with `Code/dataset/generate_dataset.m` (mode `export`), run them on a GPU with
   `dataset/colab_dataset.ipynb` and `dataset/colab_test_dataset.ipynb`, then import and beamform with
   `generate_dataset.m` (mode `import`).
3. **Calibration errors:** `Code/dataset/run_calib_train_data.sh` (training data for Exp 7–8) and
   `Code/dataset/run_test_pipeline.sh` (test conditions).
4. **Pack:** `DL/build_dataset_h5.py` → `dvt_dataset.h5`, `dvt_dataset_cal.h5`, `dvt_test.h5`, `dvt_test_separation.h5`.
5. **Train:** `DL/colab_train.ipynb` (calls `DL/train.py` for each experiment and seed).
6. **Evaluate once on the test set:** `DL/run_test_eval.sh`.
7. **Figures and tables:** `DL/make_figures.py`, `DL/qualitative.py`, `DL/plot_method_figures.py`,
   `DL/make_report_tables.py`; exploratory analyses with `DL/exploratory_*.py` and `DL/saliency*.py`.

## Data and trained weights

- **Simulated data** (about 4.2 GB of HDF5 files) are not stored in this repository. They can be regenerated from the
  manifests with the code above; each run's `config.json` records the MD5 checksum of the data it was trained on.
  <!-- TODO: add a download link for the HDF5 files if they are shared. -->
- **Trained weights** of all 24 models (8 experiments × 3 seeds, `best.pt`, 26 MB each), with their configurations and
  the fitted temperatures and thresholds, are attached to the [v1.0 release](https://github.com/SuchirKohli/Task-based-evaluation-of-coherent-multi-transducer-ultrasound-for-deep-learning-segmentation-of-DVT/releases/tag/v1.0) as
  `trained_weights.zip` (576 MB). Unzip it into `DL/`, so that the files land in `DL/dl_runs_nomirror/expN/seedS/`:
  ```bash
  unzip trained_weights.zip -d DL/
  ```
- **Clinical images:** ThrombUS+ Ultrasound Dataset #1, training set (Didaskalou, Portokallidis and Kaldoudi,
  Zenodo, 2025, [doi:10.5281/zenodo.17659415](https://doi.org/10.5281/zenodo.17659415), CC BY 4.0). Download it from
  Zenodo into `dataset/real/`; it is not redistributed here.

## Citation

If you use this code, please cite the report (`report/report_main.pdf`).
