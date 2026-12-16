"""Fit the ensemble temperature and the thrombus-detection threshold of new models on the
SIMULATED validation split, exactly as evaluate.py does for the original models (clean
validation images; temperature by NLL in the vessel ROI; threshold at maximum Youden J).
No real data are used. Output has the format of results_test/fitted_on_val.json.

    python fit_on_val.py --runs ../runs/domainrand --exps 6 --data ../../dataset/dvt_dataset.h5 \
        --out ../runs/domainrand/fitted_on_val.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "DL"))

import numpy as np
import torch

from data import DVTDataset
from evaluate import ensemble, fit_temperature_ensemble, load_models, logits_of, vessel_roi, youden_threshold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--exps", type=int, nargs="+", default=[6])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    fitted = {}
    for exp in a.exps:
        models = load_models(exp, a.runs, "cpu")
        vds = DVTDataset(a.data, "val", exp, conds=["clean"])
        vz = [logits_of(m, vds, "cpu") for _, m in models]
        temps = [fit_temperature_ensemble(vz, vds.y, vessel_roi(vds.y))] * len(vz)
        vp, _ = ensemble(vz, temps)
        score = (vp.argmax(1) == 3).sum((1, 2)) * vds.pixel_mm[0] * vds.pixel_mm[1]
        thr = youden_threshold(score, (vds.y == 3).any((1, 2)))
        fitted[str(exp)] = {"seeds": [s for s, _ in models], "temperatures": temps, "det_threshold_mm2": thr}
        print(f"Exp {exp}: seeds {fitted[str(exp)]['seeds']}, T {temps[0]:.2f}, threshold {thr:.2f} mm2", flush=True)
    json.dump(fitted, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
