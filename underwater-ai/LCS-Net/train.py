"""
Training script for Option B (physics branch + LCSNetLite detail branch +
gating fusion).

Usage:
    python train.py --data_root /path/to/data --epochs 200 --batch_size 16 \
        --out_dir ./checkpoints

Expected data layout (see dataset.py for details):
    data_root/input/*.png
    data_root/reference/*.png   (paired references; omit + pass
                                  --no_reference for reference-free data)

Trains on a single GPU if available, otherwise CPU (slow but functional --
useful for the smoke test / debugging on a laptop before moving to a real
GPU box).
"""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

from model import FusionModel, count_parameters
from losses import CombinedLoss
from dataset import PairedUnderwaterDataset
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--val_root", type=str, default=None,
                    help="Optional separate validation set, same layout as data_root.")
    p.add_argument("--out_dir", type=str, default="./checkpoints")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--base_ch", type=int, default=24)
    p.add_argument("--blocks_per_stage", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--no_reference", action="store_true",
                    help="Train on reference-free data using only the color-anchor loss.")
    p.add_argument("--no_perceptual", action="store_true",
                    help="Skip the VGG perceptual loss (e.g. if you can't download VGG19 weights).")
    p.add_argument("--w_mse", type=float, default=1.0)
    p.add_argument("--w_ssim", type=float, default=0.7)
    p.add_argument("--w_perceptual", type=float, default=0.1)
    p.add_argument("--w_anchor", type=float, default=0.4)
    p.add_argument("--save_every", type=int, default=10)
    p.add_argument("--resume", type=str, default=None,
                    help="Path to checkpoint to resume weights from.")
    p.add_argument("--start_epoch", type=int, default=None,
                    help="Epoch to start from when resuming (1-indexed). Inferred from filename if not specified.")
    p.add_argument("--device", type=str, default=None,
                    help="cuda / cpu. Auto-detected if not set.")
    return p.parse_args()


def run_epoch(model, loader, loss_fn, optimizer, device, train: bool):
    model.train(mode=train)
    totals = {}
    n_batches = 0

    desc = "train" if train else "val"
    pbar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True, mininterval=1.0)
    for batch in pbar:
        x = batch["input"].to(device)
        j_phys = batch["j_phys"].to(device)
        t_map = batch["t_map"].to(device)
        gt = batch["gt"].to(device) if "gt" in batch else None

        with torch.set_grad_enabled(train):
            j_fused, info = model(x, j_phys, t_map)
            total_loss, parts = loss_fn(j_fused, j_phys, gt)

            if train:
                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()

        for k, v in parts.items():
            totals[k] = totals.get(k, 0.0) + v.item()
        n_batches += 1
        pbar.set_postfix(loss=f"{total_loss.item():.4f}")

    return {k: v / max(n_batches, 1) for k, v in totals.items()}


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = PairedUnderwaterDataset(
        args.data_root, size=args.size, require_reference=not args.no_reference,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, drop_last=True)

    val_loader = None
    if args.val_root:
        val_ds = PairedUnderwaterDataset(
            args.val_root, size=args.size, require_reference=not args.no_reference,
            augment=False,
        )
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers)

    model = FusionModel(base_ch=args.base_ch, blocks_per_stage=args.blocks_per_stage).to(device)
    start_epoch = 1
    best_val_resumed = None
    if args.resume and Path(args.resume).exists():
        print(f"Resuming weights from {args.resume}")
        ckpt_data = torch.load(args.resume, map_location=device)
        if isinstance(ckpt_data, dict) and "state_dict" in ckpt_data:
            model.load_state_dict(ckpt_data["state_dict"])
            start_epoch = ckpt_data.get("epoch", 0) + 1
            best_val_resumed = ckpt_data.get("best_val", None)
            print(f"Loaded checkpoint package: start_epoch={start_epoch}, previous best_val={best_val_resumed}")
        else:
            model.load_state_dict(ckpt_data)
            if args.start_epoch is not None:
                start_epoch = args.start_epoch
            else:
                import re
                m = re.search(r"epoch_(\d+)\.pt", Path(args.resume).name)
                if m:
                    start_epoch = int(m.group(1)) + 1
                    print(f"Inferred start epoch {start_epoch} from checkpoint filename.")
    elif args.start_epoch is not None:
        start_epoch = args.start_epoch

    n_params = count_parameters(model.detail_branch) + count_parameters(model.gate)
    print(f"Learned parameters: {n_params:,} (detail branch + gating network; "
          f"physics branch is non-learned DCP)")

    loss_fn = CombinedLoss(
        w_mse=args.w_mse, w_ssim=args.w_ssim, w_perceptual=args.w_perceptual,
        w_anchor=args.w_anchor, use_perceptual=not args.no_perceptual,
    ).to(device)

    optimizer = torch.optim.Adam(
        list(model.detail_branch.parameters()) + list(model.gate.parameters()),
        lr=args.lr,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
    if start_epoch > 1:
        for _ in range(1, start_epoch):
            scheduler.step()
        print(f"Fast-forwarded learning rate scheduler to epoch {start_epoch} (lr = {optimizer.param_groups[0]['lr']:.2e})")

    best_val = float("inf")
    if val_loader is not None and start_epoch > 1:
        print("Evaluating baseline validation loss with resumed weights...")
        baseline_val = run_epoch(model, val_loader, loss_fn, optimizer, device, train=False)
        best_val = baseline_val["total"]
        if best_val_resumed is not None:
            best_val = min(best_val, best_val_resumed)
        print(f"Resumed baseline val_total = {baseline_val['total']:.4f} (tracking best_val = {best_val:.4f})")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_metrics = run_epoch(model, train_loader, loss_fn, optimizer, device, train=True)
        scheduler.step()

        msg = f"epoch {epoch:4d}/{args.epochs} | " + \
              " | ".join(f"{k}={v:.4f}" for k, v in train_metrics.items()) + \
              f" | lr={optimizer.param_groups[0]['lr']:.2e} | {time.time() - t0:.1f}s"

        if val_loader is not None:
            val_metrics = run_epoch(model, val_loader, loss_fn, optimizer, device, train=False)
            msg += " || val_total=" + f"{val_metrics['total']:.4f}"
            if val_metrics["total"] < best_val:
                best_val = val_metrics["total"]
                torch.save(model.state_dict(), out_dir / "best.pt")

        print(msg, flush=True)

        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save(model.state_dict(), out_dir / f"epoch_{epoch:04d}.pt")

        torch.save({
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "best_val": best_val,
        }, out_dir / "last.pt")

    print(f"Training complete. Checkpoints saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
