import argparse
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F

from model import build_model
from utils import TemporalSmoother

# ── Config ────────────────────────────────────────────────────────────────────
LANDMARK_DIM = 152  # must match extract_keypoints.py FEATURE_DIM
CONF_THRESHOLD = 0.70
LOCK_FRAMES = 20
SAME_CHAR_DELAY = 1.5
BACKGROUND_CLS = "Background"

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (0, 220, 80)
RED = (0, 60, 220)
YELLOW = (0, 210, 255)
WHITE = (255, 255, 255)
DARK = (20, 20, 20)

# MediaPipe landmark indices (mirrors extract_keypoints.py)
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="saved_models/best_model.pth")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--smooth_win", type=int, default=8)
    return p.parse_args()


# ── Geometry helpers (identical to extract_keypoints.py) ──────────────────────
def _angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return float(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)))


def _finger_curl_angle(xyz, mcp, pip, tip):
    return _angle_between(xyz[pip] - xyz[mcp], xyz[tip] - xyz[pip])


def _extension_ratio(xyz_anchored, mcp_idx, tip_idx):
    return float(
        np.linalg.norm(xyz_anchored[tip_idx])
        / (np.linalg.norm(xyz_anchored[mcp_idx]) + 1e-6)
    )


def _palm_normal(xyz):
    v1 = xyz[INDEX_MCP] - xyz[WRIST]
    v2 = xyz[PINKY_MCP] - xyz[WRIST]
    n = np.cross(v1, v2)
    return (n / (np.linalg.norm(n) + 1e-6)).astype(np.float32)


def hand_features(landmarks_xyz: np.ndarray) -> np.ndarray:
    """(21,3) → (76,) — must be byte-for-byte identical to extract_keypoints.py"""
    anchored = landmarks_xyz - landmarks_xyz[WRIST]
    scale = np.linalg.norm(anchored[MIDDLE_MCP]) + 1e-6
    coords = (anchored / scale).astype(np.float32).flatten()  # (63,)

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

    palm_n = _palm_normal(landmarks_xyz)  # (3,)

    return np.concatenate([coords, extensions, curls, palm_n])  # (76,)


def extract_keypoints(mp_result) -> np.ndarray:
    """
    Live MediaPipe result → (152,) float32
      [0:76]   = right hand features
      [76:152] = left  hand features
    Zeros if hand not detected.
    """
    right_feat = np.zeros(76, dtype=np.float32)
    left_feat = np.zeros(76, dtype=np.float32)

    if mp_result.multi_hand_landmarks and mp_result.multi_handedness:
        for hand_lm, handedness in zip(
            mp_result.multi_hand_landmarks, mp_result.multi_handedness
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


# ── Bounding box for visualisation only ──────────────────────────────────────
def get_hand_bbox(mp_result, H, W, pad=0.15):
    if not mp_result.multi_hand_landmarks:
        return None
    xs = [lm.x * W for h in mp_result.multi_hand_landmarks for lm in h.landmark]
    ys = [lm.y * H for h in mp_result.multi_hand_landmarks for lm in h.landmark]
    bw, bh = max(xs) - min(xs), max(ys) - min(ys)
    x1 = max(0, int(min(xs) - pad * bw))
    y1 = max(0, int(min(ys) - pad * bh))
    x2 = min(W, int(max(xs) + pad * bw))
    y2 = min(H, int(max(ys) + pad * bh))
    return (x1, y1, x2, y2) if (x2 - x1 > 10 and y2 - y1 > 10) else None


# ── Overlay ───────────────────────────────────────────────────────────────────
def draw_overlay(frame, bbox, pred_char, confidence, sentence, stable_count, num_hands):
    H, W = frame.shape[:2]

    if bbox:
        x1, y1, x2, y2 = bbox
        color = GREEN if confidence >= CONF_THRESHOLD else RED
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        bar_w = int((stable_count / LOCK_FRAMES) * (x2 - x1))
        cv2.rectangle(frame, (x1, y2 + 4), (x1 + bar_w, y2 + 10), GREEN, -1)
        cv2.rectangle(frame, (x1, y2 + 4), (x2, y2 + 10), WHITE, 1)
        label = f"{pred_char}  {confidence*100:.0f}%"
        cv2.putText(frame, label, (x1, max(y1 - 10, 20)), FONT, 1.0, color, 2)
    else:
        cv2.putText(frame, "No hands detected", (10, 60), FONT, 0.7, RED, 2)

    cv2.rectangle(frame, (0, H - 50), (W, H), DARK, -1)
    cv2.putText(frame, sentence or "_", (10, H - 14), FONT, 0.9, WHITE, 2)
    cv2.putText(frame, f"Hands: {num_hands}", (10, 44), FONT, 0.55, YELLOW, 1)
    cv2.putText(
        frame,
        "[SPC] space  [ENTER] add  [BKSP] del  [C] clear  [Q] quit",
        (10, 20),
        FONT,
        0.40,
        (160, 160, 160),
        1,
    )


# ── Main ──────────────────────────────────────────────────────────────────────
def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ckpt = torch.load(args.model, map_location="cpu", weights_only=True)
    num_classes = ckpt["num_classes"]
    num_frames = ckpt.get("num_frames", 8)
    classes = ckpt["classes"]
    idx2cls = {i: c for i, c in enumerate(classes)}
    bg_idx = next((i for i, c in idx2cls.items() if c == BACKGROUND_CLS), None)

    model = build_model(num_classes=num_classes, num_frames=num_frames)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    print(
        f"Model loaded | classes={num_classes} | T={num_frames} | input={LANDMARK_DIM}"
    )

    mp_hands_mod = mp.solutions.hands
    hands = mp_hands_mod.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.4,
        min_tracking_confidence=0.4,
    )

    frame_buffer: deque = deque(
        [np.zeros(LANDMARK_DIM, dtype=np.float32)] * num_frames,
        maxlen=num_frames,
    )

    smoother = TemporalSmoother(window=args.smooth_win)
    sentence = ""
    stable_count = 0
    last_char = ""
    last_append = 0.0

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {args.camera}")

    prev_time = time.time()
    print("Camera open. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        H, W = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_result = hands.process(rgb)
        num_hands = (
            len(mp_result.multi_hand_landmarks) if mp_result.multi_hand_landmarks else 0
        )
        bbox = get_hand_bbox(mp_result, H, W)

        kp = extract_keypoints(mp_result)  # (152,)
        frame_buffer.append(kp)

        clip = (
            torch.from_numpy(np.stack(list(frame_buffer)))  # (T, 152)
            .float()
            .unsqueeze(0)
            .to(device)
        )  # (1, T, 152)

        with torch.no_grad():
            logits = model(clip)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        smooth_idx = smoother.update(probs)
        conf = smoother.confidence
        pred_char = idx2cls[smooth_idx]
        is_bg = smooth_idx == bg_idx

        now = time.time()
        if conf >= CONF_THRESHOLD and not is_bg:
            if pred_char == last_char:
                stable_count += 1
            else:
                stable_count = 0
                last_char = pred_char

            if stable_count >= LOCK_FRAMES and (
                pred_char != (sentence[-1] if sentence else "")
                or (now - last_append) > SAME_CHAR_DELAY
            ):
                if pred_char == "Space":
                    sentence += " "  # Add a literal space
                else:
                    sentence += pred_char  # Add the letter/number
                stable_count = 0
                last_append = now
        else:
            stable_count = 0

        curr_time = time.time()
        fps = 1.0 / max(curr_time - prev_time, 1e-6)
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps:.1f}", (W - 120, 20), FONT, 0.55, YELLOW, 1)

        draw_overlay(frame, bbox, pred_char, conf, sentence, stable_count, num_hands)
        cv2.imshow("ISL Inference", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            sentence += " "
            stable_count = 0
        elif key == 13:
            if conf >= CONF_THRESHOLD and not is_bg:
                sentence += pred_char
                stable_count = 0
                last_append = now
        elif key == 8:
            sentence = sentence[:-1]
        elif key == ord("c"):
            sentence = ""
            stable_count = 0
            smoother.reset()
            frame_buffer.clear()
            frame_buffer.extend([np.zeros(LANDMARK_DIM, dtype=np.float32)] * num_frames)

    hands.close()
    cap.release()
    cv2.destroyAllWindows()
    if sentence:
        print(f"\nFinal sentence: {sentence}")


if __name__ == "__main__":
    run(parse_args())
