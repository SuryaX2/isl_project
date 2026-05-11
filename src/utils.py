import json
import os
from pathlib import Path
from typing import Dict, List

import torch
import numpy as np

# ── Checkpoint helpers ────────────────────────────────────────────────────────


def save_checkpoint(state: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str, model, optimizer=None, scheduler=None):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt.get("epoch", 0), ckpt.get("best_val_acc", 0.0)


# ── Label map persistence ─────────────────────────────────────────────────────


def save_label_map(idx2cls: Dict[int, str], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    serialisable = {str(k): v for k, v in idx2cls.items()}
    with open(path, "w") as f:
        json.dump(serialisable, f)


def load_label_map(path: str) -> Dict[int, str]:
    with open(path) as f:
        data = json.load(f)
    return {int(k): v for k, v in data.items()}


# ── Training metrics ──────────────────────────────────────────────────────────


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0.0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


# ── Temporal smoother for inference ──────────────────────────────────────────


class TemporalSmoother:
    """Keeps a rolling window of class probability vectors; returns argmax of mean."""

    def __init__(self, window: int = 10):
        self.window = window
        self.buffer: List[np.ndarray] = []

    def update(self, probs: np.ndarray) -> int:
        self.buffer.append(probs)
        if len(self.buffer) > self.window:
            self.buffer.pop(0)
        avg = np.mean(self.buffer, axis=0)
        return int(np.argmax(avg))

    def reset(self):
        self.buffer.clear()

    @property
    def confidence(self) -> float:
        if not self.buffer:
            return 0.0
        avg = np.mean(self.buffer, axis=0)
        return float(np.max(avg))
