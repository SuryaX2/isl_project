import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

FEATURE_DIM = 152  # 76 per hand × 2
BG_SAMPLE_COUNT = 500

# MediaPipe landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

MCPS = [THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]
TIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
PIPS = [THUMB_IP, INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP]


# ── Geometry helpers ──────────────────────────────────────────────────────────
def _angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    """Angle in radians between two 3D vectors."""
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.arccos(cos))


def _finger_curl_angle(xyz: np.ndarray, mcp: int, pip: int, tip: int) -> float:
    """
    Angle at the PIP joint = angle between (MCP→PIP) and (PIP→TIP) vectors.
    0 = fully extended, π = fully curled.
    This is what separates 2 from V — they have the same tip positions
    but differ in which other fingers are curled vs extended.
    """
    v1 = xyz[pip] - xyz[mcp]
    v2 = xyz[tip] - xyz[pip]
    return _angle_between(v1, v2)


def _extension_ratio(xyz_anchored: np.ndarray, mcp_idx: int, tip_idx: int) -> float:
    """
    Ratio of tip distance to MCP distance from wrist.
    > 1.0 = finger is extended beyond MCP
    < 1.0 = finger is curled back
    """
    mcp_dist = np.linalg.norm(xyz_anchored[mcp_idx]) + 1e-6
    tip_dist = np.linalg.norm(xyz_anchored[tip_idx])
    return float(tip_dist / mcp_dist)


def _palm_normal(xyz: np.ndarray) -> np.ndarray:
    """
    Unit normal vector of the palm plane, computed from three palm landmarks.
    Encodes palm orientation: facing camera, facing self, sideways.
    Returns (3,) float32.
    """
    v1 = xyz[INDEX_MCP] - xyz[WRIST]
    v2 = xyz[PINKY_MCP] - xyz[WRIST]
    normal = np.cross(v1, v2)
    norm = np.linalg.norm(normal) + 1e-6
    return (normal / norm).astype(np.float32)


# ── Per-hand feature extraction ───────────────────────────────────────────────
def hand_features(landmarks_xyz: np.ndarray) -> np.ndarray:
    """
    landmarks_xyz: (21, 3) raw MediaPipe coords

    Returns (76,) float32:
      [0:63]  normalised landmark coords
      [63:68] 5 extension ratios
      [68:73] 5 curl angles
      [73:76] palm normal vector (3D)
    """
    # ── Part 1: normalised coords (63) ────────────────────────────────────────
    anchored = landmarks_xyz - landmarks_xyz[WRIST]
    scale = np.linalg.norm(anchored[MIDDLE_MCP]) + 1e-6
    normed = (anchored / scale).astype(np.float32)  # (21, 3)
    coords = normed.flatten()  # (63,)

    # ── Part 2: extension ratios (5) ─────────────────────────────────────────
    # Uses anchored (wrist-centred) coordinates
    extensions = np.array(
        [
            _extension_ratio(anchored, THUMB_MCP, THUMB_TIP),
            _extension_ratio(anchored, INDEX_MCP, INDEX_TIP),
            _extension_ratio(anchored, MIDDLE_MCP, MIDDLE_TIP),
            _extension_ratio(anchored, RING_MCP, RING_TIP),
            _extension_ratio(anchored, PINKY_MCP, PINKY_TIP),
        ],
        dtype=np.float32,
    )  # (5,)

    # ── Part 3: curl angles at PIP joints (5) ────────────────────────────────
    # Uses raw (non-normalised) coords for accurate angle geometry
    curls = np.array(
        [
            _finger_curl_angle(landmarks_xyz, THUMB_CMC, THUMB_IP, THUMB_TIP),
            _finger_curl_angle(landmarks_xyz, INDEX_MCP, INDEX_PIP, INDEX_TIP),
            _finger_curl_angle(landmarks_xyz, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
            _finger_curl_angle(landmarks_xyz, RING_MCP, RING_PIP, RING_TIP),
            _finger_curl_angle(landmarks_xyz, PINKY_MCP, PINKY_PIP, PINKY_TIP),
        ],
        dtype=np.float32,
    )  # (5,)

    # ── Part 4: palm normal (3) ───────────────────────────────────────────────
    palm_n = _palm_normal(landmarks_xyz)  # (3,)

    return np.concatenate([coords, extensions, curls, palm_n])  # (76,)


# ── Full-frame extraction ─────────────────────────────────────────────────────
def extract_keypoints(image_bgr: np.ndarray, hands_model) -> np.ndarray:
    """
    BGR image → (152,) float32
      [0:76]   = right hand features (zeros if not detected)
      [76:152] = left  hand features (zeros if not detected)
    """
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    result = hands_model.process(rgb)

    right_feat = np.zeros(76, dtype=np.float32)
    left_feat = np.zeros(76, dtype=np.float32)

    if result.multi_hand_landmarks and result.multi_handedness:
        for hand_lm, handedness in zip(
            result.multi_hand_landmarks, result.multi_handedness
        ):
            label = handedness.classification[0].label
            xyz = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_lm.landmark],
                dtype=np.float32,
            )  # (21, 3)
            feat = hand_features(xyz)
            if label == "Right":
                right_feat = feat
            else:
                left_feat = feat

    return np.concatenate([right_feat, left_feat])  # (152,)


# ── Background synthesis ──────────────────────────────────────────────────────
def generate_background_samples(out_dir: Path, count: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        kp = np.zeros(FEATURE_DIM, dtype=np.float32)
        np.save(out_dir / f"bg_{i:04d}.npy", kp)


# ── Main ──────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data/ISL")
    p.add_argument("--out_root", default="data/ISL_Keypoints")
    return p.parse_args()


def main():
    args = parse_args()
    in_dir = Path(args.data_root)
    out_dir = Path(args.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Feature dim: {FEATURE_DIM} (76 per hand × 2)")
    print(f"  63  normalised landmark coords")
    print(f"   5  finger extension ratios")
    print(f"   5  PIP joint curl angles")
    print(f"   3  palm normal vector\n")

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.3,
    )

    classes = sorted([d.name for d in in_dir.iterdir() if d.is_dir()])
    print(f"Found {len(classes)} classes: {classes}\n")

    report = {}

    for cls_name in classes:
        cls_in = in_dir / cls_name
        cls_out = out_dir / cls_name
        cls_out.mkdir(exist_ok=True)

        images = sorted(
            list(cls_in.glob("*.jpg"))
            + list(cls_in.glob("*.jpeg"))
            + list(cls_in.glob("*.png"))
        )
        detected = 0

        for img_path in tqdm(images, desc=f"{cls_name:>12s}"):
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            kp = extract_keypoints(bgr, hands)
            if np.any(kp[:76] != 0) or np.any(kp[76:] != 0):
                detected += 1
            np.save(cls_out / f"{img_path.stem}.npy", kp)

        rate = detected / max(len(images), 1)
        report[cls_name] = {
            "images": len(images),
            "detected": detected,
            "rate": round(rate, 3),
        }
        print(f"  {cls_name}: {detected}/{len(images)} ({rate*100:.1f}%)")

    print("\nGenerating Background class...")
    generate_background_samples(out_dir / "Background", BG_SAMPLE_COUNT)
    report["Background"] = {
        "images": BG_SAMPLE_COUNT,
        "detected": BG_SAMPLE_COUNT,
        "rate": 1.0,
    }

    report_path = out_dir / "detection_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nDone. Report → {report_path}")

    low = [(c, v["rate"]) for c, v in report.items() if v["rate"] < 0.5]
    if low:
        print("\n⚠ Low detection (<50%) — check these classes:")
        for cls_name, rate in low:
            print(f"  {cls_name}: {rate*100:.1f}%")

    hands.close()


if __name__ == "__main__":
    main()
