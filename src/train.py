"""
train.py — Train ISL keypoint Transformer

Usage:
    python src/train.py --data_root data/ISL_Keypoints

Full pipeline:
    1. python src/extract_keypoints.py        # run once, ~5 min
    2. python src/train.py --data_root data/ISL_Keypoints
    3. python src/inference.py

With keypoint inputs, each epoch on a GTX 1650 takes ~10-30 seconds.
Expect val accuracy to converge above 85-95% (vs 23% with raw pixels).
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset import get_loaders
from model import build_model
from utils import AverageMeter, accuracy, save_checkpoint, save_label_map


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data/ISL_Keypoints")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Epochs without meaningful val improvement before stopping",
    )
    p.add_argument("--save_dir", default="saved_models")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--num_frames", type=int, default=8)
    return p.parse_args()


def train_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    loss_m, acc_m = AverageMeter(), AverageMeter()

    for clips, labels in loader:
        clips, labels = clips.to(device), labels.to(device)

        optimizer.zero_grad()
        with torch.amp.autocast(
            device_type=device.type, enabled=(device.type == "cuda")
        ):
            logits = model(clips)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        bs = clips.size(0)
        loss_m.update(loss.item(), bs)
        acc_m.update(accuracy(logits.detach(), labels), bs)

    return loss_m.avg, acc_m.avg


@torch.no_grad()
def val_epoch(model, loader, criterion, device):
    model.eval()
    loss_m, acc_m = AverageMeter(), AverageMeter()

    for clips, labels in loader:
        clips, labels = clips.to(device), labels.to(device)
        with torch.amp.autocast(
            device_type=device.type, enabled=(device.type == "cuda")
        ):
            logits = model(clips)
            loss = criterion(logits, labels)
        bs = clips.size(0)
        loss_m.update(loss.item(), bs)
        acc_m.update(accuracy(logits, labels), bs)

    return loss_m.avg, acc_m.avg


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, cls2idx, idx2cls, classes = get_loaders(
        args.data_root,
        batch_size=args.batch_size,
        num_workers=args.workers,
        num_frames=args.num_frames,
    )
    num_classes = len(classes)
    print(f"Classes ({num_classes}): {classes}")

    total_train = len(train_loader.dataset.samples)
    total_val = len(val_loader.dataset.samples)
    print(f"Train samples: {total_train} | Val samples: {total_val}")

    save_label_map(idx2cls, f"{args.save_dir}/label_map.json")

    model = build_model(
        num_classes=num_classes,
        num_frames=args.num_frames,
        dropout=args.dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model params: {total_params:.2f}M\n")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    # ── Early stopping config ─────────────────────────────────────────────────
    #
    # MIN_DELTA: val_acc must improve by at least this much to count as real
    #   progress. Filters out noise like 0.8201 → 0.8203 resetting patience.
    #
    # OVERFIT_GAP: if (train_acc - val_acc) exceeds this threshold the model is
    #   memorising training data rather than learning general patterns.
    #   We stop immediately — continuing will only make live performance worse.
    #   Only enforced after epoch 5 because early epochs naturally have a gap
    #   while the model is still finding the decision boundaries.
    #
    MIN_DELTA = 0.002  # 0.2% minimum meaningful improvement
    OVERFIT_GAP = 0.20  # 20 point train/val gap = clear memorisation

    best_val_acc = 0.0
    patience_count = 0
    stop_reason = "max epochs reached"
    best_ckpt_path = Path(args.save_dir) / "best_model.pth"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        vl_loss, vl_acc = val_epoch(model, val_loader, criterion, device)
        scheduler.step()

        gap = tr_acc - vl_acc  # positive = train better than val
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:03d}/{args.epochs}  "
            f"train loss={tr_loss:.4f} acc={tr_acc:.4f}  "
            f"val loss={vl_loss:.4f} acc={vl_acc:.4f}  "
            f"gap={gap:+.3f}  "
            f"lr={scheduler.get_last_lr()[0]:.2e}  {elapsed:.1f}s"
        )

        # ── Save whenever val_acc improves meaningfully ───────────────────────
        if vl_acc > best_val_acc + MIN_DELTA:
            best_val_acc = vl_acc
            patience_count = 0
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_val_acc": best_val_acc,
                    "num_classes": num_classes,
                    "num_frames": args.num_frames,
                    "classes": classes,
                },
                str(best_ckpt_path),
            )
            print(f"  ✓ Saved best model (val_acc={best_val_acc:.4f})")
        else:
            patience_count += 1
            print(f"  · No meaningful improvement ({patience_count}/{args.patience})")

        # ── Stop condition 1: overfit gap too large ───────────────────────────
        if epoch > 5 and gap > OVERFIT_GAP:
            stop_reason = (
                f"overfit gap {gap:.3f} exceeded {OVERFIT_GAP} "
                f"(train={tr_acc:.3f} val={vl_acc:.3f})"
            )
            print(f"\n⚠  Early stop — {stop_reason}")
            break

        # ── Stop condition 2: val acc plateaued ──────────────────────────────
        if patience_count >= args.patience:
            stop_reason = f"no meaningful val improvement for {args.patience} epochs"
            print(f"\n⚠  Early stop — {stop_reason}")
            break

    print(f"\nTraining complete.")
    print(f"  Stop reason  : {stop_reason}")
    print(f"  Best val acc : {best_val_acc:.4f}")
    print(f"  Model saved  : {best_ckpt_path}")


if __name__ == "__main__":
    main()
