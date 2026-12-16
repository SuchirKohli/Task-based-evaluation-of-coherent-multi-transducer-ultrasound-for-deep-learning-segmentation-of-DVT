"""Dataset and experiment definitions for the DVT segmentation experiments.

Reasoning for every choice here is in TRAINING_PLAN.md section 3.
"""
import h5py
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset

# Experiment -> input dataset name inside cond/<NAME>/ of the HDF5 file
EXPERIMENTS = {
    1: {"name": "T1R1 (single probe)", "input": "T1R1"},
    2: {"name": "Incoherent sum", "input": "incoh"},
    3: {"name": "CoMTUS DAS", "input": "comtus"},
    4: {"name": "4-channel paths", "input": "paths"},          # T1R1, T1R2, T2R1, T2R2
    5: {"name": "CoMTUS F-DMAS", "input": "fdmas"},
    # Added 2026-12-10, before any test data existed: T1R1 often misses the vein (probe 1 sits on
    # the artery side; 39% of images show < 50% of the vein), so the fair single-probe baseline
    # for vein and thrombus is the probe over the vein (TRAINING_PLAN.md decision log).
    6: {"name": "T2R2 (single probe 2)", "input": "T2R2"},
    # Added 2026-12-12 (decision log item 11), before any test result was seen: calibration-error-
    # aware training. Same inputs as Exp 4 / Exp 3, but half the training draws come from images
    # beamformed with a random probe-2 pose error (conditions cal_a / cal_b in
    # dvt_dataset_cal.h5, Code/dataset/run_calib_train_data.sh). Exp 8 is the control: does the
    # augmentation alone make coherent CoMTUS robust, or does it need the separate paths?
    7: {"name": "4-channel paths, calibration-aware", "input": "paths",
        "train_conds": ["clean", "snr40", "cal_a", "cal_b"]},
    8: {"name": "CoMTUS DAS, calibration-aware", "input": "comtus",
        "train_conds": ["clean", "snr40", "cal_a", "cal_b"]},
}
CLASSES = ["background", "artery", "patent vein", "thrombus"]
# Mirroring the image left-right swaps the two probes' roles. For the 4-channel input
# the channels are swapped too: T1R1<->T2R2 and T1R2<->T2R1.
PATH_SWAP = [3, 2, 1, 0]
DB_FLOOR = 45.0                      # inputs are dB in [-45, 0], mapped to [0, 1]

# Augmentation strengths (fixed in advance, TRAINING_PLAN.md 3.1)
AUG = {"p_flip": 0.5, "gain_db": 3.0, "ramp_db": 3.0, "p_blur": 0.2, "blur_sigma": (0.5, 1.0)}


def n_channels(exp):
    return 4 if EXPERIMENTS[exp]["input"] == "paths" else 1


def read_meta(h5_path):
    with h5py.File(h5_path, "r") as f:
        m = {}
        for k, d in f["meta"].items():
            a = np.array(d)
            m[k] = a.astype(str) if a.dtype.kind == "S" else a
        m["conditions"] = [c.decode() if isinstance(c, bytes) else c for c in f.attrs["conditions"]]
        m["pixel_mm"] = tuple(float(v) for v in f.attrs["pixel_mm"])
    return m


class DVTDataset(Dataset):
    """One split of an HDF5 file made by build_dataset_h5.py, held in memory (float16).

    conds: imaging conditions to use (e.g. ["clean", "snr40"]).
      - augment=False: every (condition, sample) pair is one item, conditions in order.
      - augment=True:  one item per sample; each time it is drawn, one condition is
        picked at random, so an epoch sees each anatomy once, clean or noisy.
    Training augmentation (augment=True), applied in the dB domain:
      - left-right mirror (p = 0.5) for ALL experiments, with the probe channels swapped
        for Exp 4. The artery is always left of the vein in the phantoms; mirroring stops
        the network from labelling vessels by position (shortcut, L27 slides 4, 6).
      - gain offset, uniform +/-3 dB (TGC / overall gain differences).
      - depth-dependent gain ramp: a linear slope whose top-to-bottom change is
        uniform in +/-3 dB (TGC slope).
      - Gaussian blur, sigma 0.5-1.0 px, p = 0.2 (resolution variation).
    Electronic noise is NOT added here: the 40 dB condition adds it to the channel data
    before beamforming, which is the physically correct place.
    mirror=True flips every item (with labels and channel swap): a test-time shortcut check.
    """

    def __init__(self, h5_path, split, exp, conds=("clean",), augment=False, mirror=False, flip=True):
        self.exp, self.augment, self.mirror, self.flip = exp, augment, mirror, flip
        meta = read_meta(h5_path)
        sel = np.flatnonzero(meta["split"] == split)
        if sel.size == 0:
            raise ValueError(f"no '{split}' samples in {h5_path}")
        missing = [c for c in conds if c not in meta["conditions"]]
        if missing:
            raise ValueError(f"conditions {missing} not in {h5_path} (has {meta['conditions']})")
        self.conds = list(conds)
        key = EXPERIMENTS[exp]["input"]
        with h5py.File(h5_path, "r") as f:
            xs = []
            for c in self.conds:
                x = np.array(f[f"cond/{c}/{key}"][sel])               # float16
                xs.append(x if x.ndim == 4 else x[:, None])
            self.x = np.stack(xs)                                     # (n_cond, N, C, H, W)
            self.y = np.array(f["gt"][sel], dtype=np.int64)
        self.meta = {k: v[sel] for k, v in meta.items() if isinstance(v, np.ndarray)}
        self.sample_id, self.phantom_id = self.meta["sample_id"], self.meta["phantom_id"]
        self.clot_type = self.meta["clot_type"]
        self.pixel_mm = meta["pixel_mm"]
        self.n = len(sel)

    def __len__(self):
        return self.n if self.augment else self.n * len(self.conds)

    def item_index(self, i):
        """(condition index, sample index) of item i when augment=False."""
        return divmod(i, self.n)

    def __getitem__(self, i):
        if self.augment:
            c, s = np.random.randint(len(self.conds)), i
        else:
            c, s = self.item_index(i)
        x = self.x[c, s].astype(np.float32).clip(-DB_FLOOR, 0) / DB_FLOOR + 1.0
        y = self.y[s]
        if self.mirror or (self.augment and self.flip and np.random.rand() < AUG["p_flip"]):
            x, y = x[..., ::-1], y[..., ::-1]
            if EXPERIMENTS[self.exp]["input"] == "paths":
                x = x[PATH_SWAP]
        if self.augment:
            h = x.shape[-2]
            ramp = np.random.uniform(-1, 1) * AUG["ramp_db"] * (np.linspace(-0.5, 0.5, h)[:, None])
            x = x + (np.random.uniform(-1, 1) * AUG["gain_db"] + ramp) / DB_FLOOR
            if np.random.rand() < AUG["p_blur"]:
                sig = np.random.uniform(*AUG["blur_sigma"])
                x = np.stack([gaussian_filter(ch, sig) for ch in x])
            x = x.clip(0, 1)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), \
            torch.from_numpy(np.ascontiguousarray(y)[None])


def seed_worker(worker_id):
    """Give each DataLoader worker its own numpy stream, derived from the torch seed."""
    np.random.seed(torch.initial_seed() % 2**32)
