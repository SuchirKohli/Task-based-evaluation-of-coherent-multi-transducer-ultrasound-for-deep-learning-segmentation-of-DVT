"""EXPLORATORY (post hoc, added 2026-12-14 after the one-time test evaluation): re-run the
trained ensembles on the CLEAN test images to obtain quantities the pre-registered
evaluation did not save. Nothing is refitted: temperatures come from the validation fit
recorded in results_test/fitted_on_val.json; no model, threshold or choice is changed.

Per image and experiment it writes (exploratory_per_image.csv):
  - whole-vein Dice: prediction in {patent vein, thrombus} vs label in {patent vein, thrombus}
    (the vessel outline regardless of clot/lumen split), for the ensemble and each seed;
  - per-seed Dice for artery / patent vein / thrombus (single model vs ensemble);
  - confusion of thrombus pixels: fraction of labelled thrombus predicted as thrombus,
    patent vein, artery or background; fraction of labelled patent lumen predicted as thrombus.
Ensemble predictions are saved (preds_clean.npz) for later figures / saliency.
A consistency check compares the re-computed ensemble thrombus Dice with per_image.csv.

    python exploratory_infer.py --data ../dataset/dvt_test.h5 --runs dl_runs_nomirror \
        --fitted dl_runs_nomirror/results_test/fitted_on_val.json \
        --ref dl_runs_nomirror/results_test/per_image.csv --out dl_runs_nomirror/results_test_exploratory
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from data import CLASSES, DVTDataset
from evaluate import dice, ensemble, load_models, logits_of, write_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--fitted", required=True)
    ap.add_argument("--ref", required=True, help="per_image.csv of the pre-registered evaluation")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exps", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(os.cpu_count())
    fitted = json.load(open(args.fitted))
    ref = {(int(r["exp"]), int(r["sample_id"])): r for r in csv.DictReader(open(args.ref)) if r["cond"] == "clean"}

    rows, preds, max_dev = [], {}, 0.0
    for exp in args.exps:
        t0 = time.time()
        models = load_models(exp, args.runs, "cpu")
        temps = fitted[str(exp)]["temperatures"]
        ds = DVTDataset(args.data, "test", exp, conds=["clean"])
        zs = [logits_of(m, ds, "cpu") for _, m in models]
        p, _ = ensemble(zs, temps)
        pred = p.argmax(1).astype(np.uint8)
        seed_pred = [z.argmax(1).astype(np.uint8) for z in zs]
        preds[f"exp{exp}"] = pred
        for k in range(ds.n):
            g = ds.y[k]
            r = {"exp": exp}
            for key in ("sample_id", "phantom_id", "pose_id", "clot_type", "fat_mm", "clot_frac", "vein_z_mm"):
                v = ds.meta[key][k]
                r[key] = v.item() if hasattr(v, "item") else v
            gv = (g == 2) | (g == 3)
            r["has_thrombus"] = bool((g == 3).any())
            r["dice_whole_vein"] = dice((pred[k] == 2) | (pred[k] == 3), gv)
            for (seed, _), sp in zip(models, seed_pred):
                r[f"dice_whole_vein_seed{seed}"] = dice((sp[k] == 2) | (sp[k] == 3), gv)
                for c in (1, 2, 3):
                    r[f"dice_{CLASSES[c]}_seed{seed}"] = dice(sp[k] == c, g == c)
            gt = g == 3
            for c in range(4):
                r[f"thr_as_{CLASSES[c]}"] = float((pred[k][gt] == c).mean()) if gt.any() else np.nan
            gl = g == 2
            r["lumen_as_thrombus"] = float((pred[k][gl] == 3).mean()) if gl.any() else np.nan
            # consistency with the pre-registered evaluation
            d3 = dice(pred[k] == 3, g == 3)
            d_ref = float(ref[(exp, int(r["sample_id"]))]["dice_thrombus"])
            if np.isfinite(d3) and np.isfinite(d_ref):
                max_dev = max(max_dev, abs(d3 - d_ref))
            rows.append(r)
        print(f"Exp {exp}: {ds.n} images, {time.time() - t0:.0f} s, max |thrombus Dice - per_image.csv| "
              f"so far {max_dev:.2e}", flush=True)

    write_csv(os.path.join(args.out, "exploratory_per_image.csv"), rows)
    np.savez_compressed(os.path.join(args.out, "preds_clean.npz"),
                        sample_id=np.array([r["sample_id"] for r in rows if r["exp"] == args.exps[0]]), **preds)
    json.dump({"time": time.strftime("%Y-%m-%d %H:%M"), "data": args.data, "exps": args.exps,
               "max_abs_dev_thrombus_dice_vs_preregistered": max_dev,
               "note": "exploratory, post hoc; no refitting"},
              open(os.path.join(args.out, "exploratory_infer.json"), "w"), indent=1)
    print("done; max deviation from per_image.csv:", max_dev)


if __name__ == "__main__":
    main()
