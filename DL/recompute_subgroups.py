"""Recompute subgroups.csv from per_image.csv (no inference).

2026-12-13: evaluate.py averaged subgroup thrombus Dice over all images, including healthy
ones (Dice 0 if any false-positive pixel). Fixed in evaluate.py; this script applies the same
fixed rule to an existing results folder and keeps the old file as subgroups_v1.csv.

    python recompute_subgroups.py RESULTS_DIR
"""
import csv, os, shutil, sys
import numpy as np

FG = ["artery", "patent vein", "thrombus"]


def main(d):
    rows = list(csv.DictReader(open(os.path.join(d, "per_image.csv"))))
    for r in rows:
        r["has_thrombus"] = r["has_thrombus"] == "True"
        for k in ("fat_mm", "vein_z_mm"):
            r[k] = float(r[k])
    clean = [r for r in rows if r["cond"] == "clean"]
    vz = np.array([r["vein_z_mm"] for r in clean])
    tert = np.percentile(vz, [100 / 3, 200 / 3])
    depth = lambda z: "shallow" if z < tert[0] else ("middle" if z < tert[1] else "deep")
    groups = {"fat_mm": lambda r: f"{r['fat_mm']:g} mm", "pose_id": lambda r: f"pose {r['pose_id']}",
              "clot_type": lambda r: r["clot_type"], "vein_depth": lambda r: depth(r["vein_z_mm"])}
    out = []
    for e in sorted({int(r["exp"]) for r in clean}):
        rr = [r for r in clean if int(r["exp"]) == e]
        for gname, fn in groups.items():
            for lev in sorted({fn(r) for r in rr}):
                g = [r for r in rr if fn(r) == lev]
                s = {"exp": e, "subgroup": gname, "level": lev, "n_images": len(g),
                     "n_phantoms": len({r["phantom_id"] for r in g})}
                for k in FG:
                    gk = [r for r in g if r["has_thrombus"]] if k == "thrombus" else g
                    pm = {}
                    for r in gk:
                        v = float(r[f"dice_{k}"]) if r[f"dice_{k}"] not in ("", "nan") else np.nan
                        pm.setdefault(r["phantom_id"], []).append(v)
                    vals = [np.nanmean(v) for v in pm.values() if np.isfinite(v).any()]
                    s[f"dice_{k}"] = float(np.mean(vals)) if vals else np.nan
                out.append(s)
    p = os.path.join(d, "subgroups.csv")
    if not os.path.exists(os.path.join(d, "subgroups_v1.csv")):
        shutil.copy(p, os.path.join(d, "subgroups_v1.csv"))
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    print("rewrote", p)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        main(d)
