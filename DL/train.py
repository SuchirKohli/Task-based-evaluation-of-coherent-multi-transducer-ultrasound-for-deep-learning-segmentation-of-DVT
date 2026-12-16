"""Train one segmentation experiment.

    python train.py --exp 3 --seed 0 [--data ../dataset/dvt_dataset.h5] [--out runs]

Experiments (data.py): 1 T1R1, 2 incoherent, 3 CoMTUS DAS, 4 four-channel paths,
5 CoMTUS F-DMAS. Everything below is fixed in advance for all experiments, with no
hyperparameter search (TRAINING_PLAN.md section 3):
  MONAI UNet (32-512 channels, 2 residual units), class-weighted DiceCE loss
  (0.1, 1.0, 1.5, 2.5), AdamW 3e-4, weight decay 1e-4, cosine schedule, batch 16,
  80 epochs, early stop after 20 epochs without validation improvement.
Training draws each sample clean or with 40 dB noise at random (--conds). Validation
uses both conditions; the checkpoint with the best validation mean foreground Dice
is kept. Only the 'train' and 'val' splits are read: this script never sees test data.
Output, runs/expN/seedS/: best.pt (weights + config), log.csv, summary.json, config.json.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import time

import numpy as np
import monai
import torch
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.networks.nets import UNet
from torch.utils.data import DataLoader

from data import AUG, EXPERIMENTS, DVTDataset, n_channels, seed_worker

HERE = os.path.dirname(os.path.abspath(__file__))


def make_model(exp):
    return UNet(spatial_dims=2, in_channels=n_channels(exp), out_channels=4,
                channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2),
                num_res_units=2, norm="BATCH")


def file_md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def validate(model, loader, device):
    """Mean foreground Dice per class over all validation items (every condition).
    A class absent from both label and prediction is ignored (thrombus in healthy veins)."""
    model.eval()
    metric = DiceMetric(include_background=False, reduction="mean_batch", ignore_empty=True)
    oh = lambda t: torch.nn.functional.one_hot(t[:, 0], 4).permute(0, 3, 1, 2)
    for x, y in loader:
        pred = model(x.to(device)).argmax(1, keepdim=True)
        metric(oh(pred.cpu()), oh(y))
    per_class = metric.aggregate().numpy()          # artery, patent vein, thrombus
    return per_class, float(np.nanmean(per_class))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--data", default=os.path.join(HERE, "..", "dataset", "dvt_dataset.h5"))
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conds", nargs="+", default=None,
                    help="imaging conditions to train/validate on (default: the experiment's train_conds, "
                         "else clean snr40)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-flip", action="store_true", help="no left-right mirror augmentation")
    ap.add_argument("--max-batches", type=int, default=0, help="debug: limit batches per epoch")
    args = ap.parse_args()
    if args.conds is None:
        args.conds = EXPERIMENTS[args.exp].get("train_conds", ["clean", "snr40"])

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = os.path.join(args.out, f"exp{args.exp}", f"seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)

    train_ds = DVTDataset(args.data, "train", args.exp, conds=args.conds, augment=True, flip=not args.no_flip)
    val_ds = DVTDataset(args.data, "val", args.exp, conds=args.conds)
    leak = set(train_ds.phantom_id) & set(val_ds.phantom_id)
    if leak:
        raise SystemExit(f"phantoms in both train and val: {sorted(leak)}")
    g = torch.Generator().manual_seed(args.seed)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                          drop_last=True, worker_init_fn=seed_worker, generator=g)
    val_dl = DataLoader(val_ds, batch_size=args.batch, num_workers=args.workers)
    print(f"Exp {args.exp} ({EXPERIMENTS[args.exp]['name']}): {train_ds.n} train samples "
          f"({len(set(train_ds.phantom_id))} phantoms) / {val_ds.n} val samples "
          f"({len(set(val_ds.phantom_id))} phantoms), conditions {args.conds}, device {device}")

    config = {"args": vars(args), "experiment": EXPERIMENTS[args.exp],
              "augmentation": dict(AUG, p_flip=0.0 if args.no_flip else AUG["p_flip"]),
              "data_md5": file_md5(args.data), "n_train": train_ds.n, "n_val": val_ds.n,
              "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                           "monai": str(monai.__version__), "numpy": str(np.__version__)},
              "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
              "started": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(config, open(os.path.join(run_dir, "config.json"), "w"), indent=1)

    model = make_model(args.exp).to(device)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True,
                         weight=torch.tensor([0.1, 1.0, 1.5, 2.5], device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best, best_epoch, log = -1.0, -1, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for b, (x, y) in enumerate(train_dl):
            if args.max_batches and b >= args.max_batches:
                break
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()
        per_class, mean_dice = validate(model, val_dl, device)
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "val_mean_dice": mean_dice,
               "val_artery": per_class[0], "val_patent": per_class[1], "val_thrombus": per_class[2],
               "seconds": time.time() - t0}
        log.append(row)
        flag = ""
        if mean_dice > best:
            best, best_epoch, flag = mean_dice, epoch, "  *"
            torch.save({"model": model.state_dict(), "exp": args.exp, "epoch": epoch, "config": config},
                       os.path.join(run_dir, "best.pt"))
        print(f"epoch {epoch:3d}  loss {row['loss']:.4f}  val Dice {mean_dice:.3f} "
              f"(art {per_class[0]:.3f}, vein {per_class[1]:.3f}, clot {per_class[2]:.3f})  "
              f"{row['seconds']:.0f}s{flag}", flush=True)
        with open(os.path.join(run_dir, "log.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            w.writeheader()
            w.writerows(log)
        if epoch - best_epoch >= args.patience:
            print(f"early stop: no improvement for {args.patience} epochs")
            break
    json.dump({"exp": args.exp, "best_val_mean_dice": best, "best_epoch": best_epoch, "args": vars(args)},
              open(os.path.join(run_dir, "summary.json"), "w"), indent=1)
    print(f"best val mean Dice {best:.3f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
