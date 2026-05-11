import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

# ── Constants ─────────────────────────────────────────────────────────────────
LANDMARK_DIM = 152
NUM_FRAMES = 8
BACKGROUND_CLS = "Background"

# Per-frame noise std — simulates slight hand tremor / webcam jitter
# Small enough not to corrupt hand shape; large enough to prevent memorisation
TRAIN_NOISE_STD = 0.02
VAL_NOISE_STD = 0.0  # deterministic val


# ── Label map ─────────────────────────────────────────────────────────────────
def build_label_map(data_root: str) -> Tuple[dict, dict, List[str]]:
    entries = sorted(os.listdir(data_root))
    # Exclude the detection report JSON, keep only directories
    entries = [e for e in entries if (Path(data_root) / e).is_dir()]

    digits = sorted([c for c in entries if c.isdigit()])
    alpha = sorted([c for c in entries if len(c) == 1 and c.isalpha()])

    # NEW: Catch our new "Space" class (and any future words)
    words = sorted([c for c in entries if len(c) > 1 and c != BACKGROUND_CLS])

    ordered = digits + alpha + words + [BACKGROUND_CLS]

    idx2cls = {i: c for i, c in enumerate(ordered)}
    cls2idx = {c: i for i, c in idx2cls.items()}

    return cls2idx, idx2cls, ordered


# ── Clip builder ──────────────────────────────────────────────────────────────
def _make_clip(kp: np.ndarray, num_frames: int, noise_std: float) -> torch.Tensor:
    """
    Single (126,) keypoint vector → (T, 126) tensor.

    Each frame gets independent Gaussian noise to simulate temporal variation
    from a held static pose.  The noise is applied in normalised-coordinate
    space, so 0.02 ≈ 2% of hand span — perceptually invisible but sufficient
    to prevent the Transformer attending to identical tokens every frame.
    """
    base = torch.from_numpy(kp).float()  # (126,)
    frames = base.unsqueeze(0).expand(num_frames, -1).clone()  # (T, 126)

    if noise_std > 0:
        # Only add noise to non-zero entries (zero = hand not detected → leave as-is)
        mask = (frames != 0).float()
        noise = torch.randn_like(frames) * noise_std
        frames = frames + noise * mask

    return frames  # (T, 126)


# ── Dataset ───────────────────────────────────────────────────────────────────
class ISLKeypointDataset(Dataset):
    """
    Returns (clip, label) where:
      clip  : (T, 126) float32 — T frames of 126-dim keypoint vectors
      label : int
    """

    def __init__(
        self,
        samples: List[Tuple[str, int]],
        num_frames: int = NUM_FRAMES,
        noise_std: float = TRAIN_NOISE_STD,
    ):
        self.samples = samples
        self.num_frames = num_frames
        self.noise_std = noise_std

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        kp = np.load(path)  # (126,)
        clip = _make_clip(kp, self.num_frames, self.noise_std)
        return clip, label


# ── Train / val split ─────────────────────────────────────────────────────────
def get_loaders(
    data_root: str,
    batch_size: int = 64,  # lightweight input → large batch is fine
    num_workers: int = 2,
    val_ratio: float = 0.15,
    num_frames: int = NUM_FRAMES,
) -> Tuple[DataLoader, DataLoader, dict, dict, List[str]]:

    cls2idx, idx2cls, ordered = build_label_map(data_root)

    all_samples: List[Tuple[str, int]] = []
    for cls_name in ordered:
        cls_dir = Path(data_root) / cls_name
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.glob("*.npy")):
            all_samples.append((str(p), cls2idx[cls_name]))

    rng = np.random.default_rng(42)
    indices = rng.permutation(len(all_samples))
    split = int(len(all_samples) * (1 - val_ratio))

    train_samples = [all_samples[i] for i in indices[:split]]
    val_samples = [all_samples[i] for i in indices[split:]]

    train_ds = ISLKeypointDataset(train_samples, num_frames, TRAIN_NOISE_STD)
    val_ds = ISLKeypointDataset(val_samples, num_frames, VAL_NOISE_STD)

    # Weighted sampler — handles class imbalance (background vs real classes)
    labels = [lbl for _, lbl in train_ds.samples]
    counts = np.bincount(labels, minlength=len(ordered)).astype(float)
    w_cls = 1.0 / np.where(counts == 0, 1.0, counts)
    weights = torch.tensor([w_cls[l] for l in labels], dtype=torch.float)
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    return train_loader, val_loader, cls2idx, idx2cls, ordered
