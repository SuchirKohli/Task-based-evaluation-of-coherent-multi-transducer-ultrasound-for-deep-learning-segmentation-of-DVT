"""Convert traces.json (exported by trace_vessels.html) into label masks on the model grid.

Labels: 0 background, 1 artery, 2 vein lumen (traced vein minus traced clot), 3 clot (only where
the annotator traced one). For DVT-positive frames without a traced clot the vein interior may
still contain clot, so segmentation is scored on the WHOLE VEIN (2 or 3), artery, and any vessel.

    python traces_to_masks.py --ann ../annotation
"""
import argparse
import json
import os

import cv2
import numpy as np

N = 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.ann, "annotation_manifest.json")))
    tr = json.load(open(os.path.join(a.ann, "traces.json")))
    W, H = tr["display"]
    keys, idx, masks, flags, n_poly = [], [], [], [], []
    for f in man["frames"]:
        t = tr["traces"].get(f["key"])
        if not t or (not t["polys"] and not t["flags"].get("none")):
            continue                                        # not traced
        m = np.zeros((N, N), np.uint8)
        layers = {c: np.zeros((N, N), np.uint8) for c in ("artery", "vein", "clot")}
        for p in t["polys"]:
            pts = np.array(p["pts"], np.float64)
            g = np.stack([(pts[:, 0] + 0.5) * N / W - 0.5, (pts[:, 1] + 0.5) * N / H - 0.5], 1)
            cv2.fillPoly(layers[p["cls"]], [np.round(g * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
        m[layers["artery"] > 0] = 1
        m[layers["vein"] > 0] = 2
        m[(layers["clot"] > 0) & (layers["vein"] > 0)] = 3
        m[(layers["clot"] > 0) & (layers["vein"] == 0)] = 3          # clot traced without a vein outline
        keys.append(f["key"]); idx.append(f["idx"]); masks.append(m)
        flags.append([int(bool(t["flags"].get(k))) for k in ("none", "av", "poor")])
        n_poly.append(len(t["polys"]))
    out = os.path.join(a.ann, "trace_masks.npz")
    np.savez_compressed(out, key=np.array(keys), idx=np.array(idx), mask=np.stack(masks),
                        flags=np.array(flags), flag_names=np.array(["none", "av_unsure", "poor"]))
    px = 0.1725 * 0.2039
    ms = np.stack(masks)
    print(f"{len(keys)} traced frames -> {out}; polygons {sum(n_poly)}; "
          f"median artery {np.median((ms == 1).sum((1, 2)) * px):.0f} mm2, "
          f"median vein {np.median(((ms == 2) | (ms == 3)).sum((1, 2)) * px):.0f} mm2; "
          f"frames with clot traced {int(((ms == 3).sum((1, 2)) > 0).sum())}; flags {np.array(flags).sum(0).tolist()}")


if __name__ == "__main__":
    main()
