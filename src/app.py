"""
app.py — FastAPI backend for ISL Web App

Run from project root:
    uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload
"""

import asyncio
import base64
import json
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
from pydantic import BaseModel

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent  # project root
sys.path.insert(0, str(ROOT / "src"))

from model import build_model
from utils import TemporalSmoother

# ── Constants (must match inference.py / extract_keypoints.py) ────────────────
LANDMARK_DIM = 152
CONF_THRESHOLD = 0.70
LOCK_FRAMES = 20
SAME_CHAR_DELAY = 1.5
BACKGROUND_CLS = "Background"
MODEL_PATH = str(ROOT / "saved_models" / "best_model.pth")
SMOOTH_WIN = 8

# PASTE YOUR GEMINI API KEY HERE
GEMINI_API_KEY = "AIzaSyBLk-MClvpmjPWpSj8jjScyxqiZGvGSLik"

# MediaPipe landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20


# ── App state (shared between threads) ───────────────────────────────────────
class AppState:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False  # camera active
        self.pred_char = ""
        self.confidence = 0.0
        self.sentence = ""
        self.stable_count = 0
        self.num_hands = 0
        self.fps = 0.0
        self.last_append = 0.0
        self.letter_times = []  # timestamps of each appended letter (SPM)
        self.flash = False  # triggers green border flash on frontend
        self.last_char = ""
        self.frame_jpg = None  # latest JPEG bytes for MJPEG stream


STATE = AppState()


# ── Geometry helpers ──────────────────────────────────────────────────────────
def _angle_between(v1, v2):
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


def hand_features(landmarks_xyz):
    anchored = landmarks_xyz - landmarks_xyz[WRIST]
    scale = np.linalg.norm(anchored[MIDDLE_MCP]) + 1e-6
    coords = (anchored / scale).astype(np.float32).flatten()
    extensions = np.array(
        [
            _extension_ratio(anchored, THUMB_MCP, THUMB_TIP),
            _extension_ratio(anchored, INDEX_MCP, INDEX_TIP),
            _extension_ratio(anchored, MIDDLE_MCP, MIDDLE_TIP),
            _extension_ratio(anchored, RING_MCP, RING_TIP),
            _extension_ratio(anchored, PINKY_MCP, PINKY_TIP),
        ],
        dtype=np.float32,
    )
    curls = np.array(
        [
            _finger_curl_angle(landmarks_xyz, THUMB_CMC, THUMB_IP, THUMB_TIP),
            _finger_curl_angle(landmarks_xyz, INDEX_MCP, INDEX_PIP, INDEX_TIP),
            _finger_curl_angle(landmarks_xyz, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
            _finger_curl_angle(landmarks_xyz, RING_MCP, RING_PIP, RING_TIP),
            _finger_curl_angle(landmarks_xyz, PINKY_MCP, PINKY_PIP, PINKY_TIP),
        ],
        dtype=np.float32,
    )
    palm_n = _palm_normal(landmarks_xyz)
    return np.concatenate([coords, extensions, curls, palm_n])


def extract_keypoints(mp_result):
    right_feat = np.zeros(76, dtype=np.float32)
    left_feat = np.zeros(76, dtype=np.float32)
    if mp_result.multi_hand_landmarks and mp_result.multi_handedness:
        for hand_lm, handedness in zip(
            mp_result.multi_hand_landmarks, mp_result.multi_handedness
        ):
            label = handedness.classification[0].label
            xyz = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_lm.landmark], dtype=np.float32
            )
            feat = hand_features(xyz)
            if label == "Right":
                right_feat = feat
            else:
                left_feat = feat
    return np.concatenate([right_feat, left_feat])


# ── Camera inference thread ───────────────────────────────────────────────────
def camera_thread():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    num_classes = ckpt["num_classes"]
    num_frames = ckpt.get("num_frames", 8)
    classes = ckpt["classes"]
    idx2cls = {i: c for i, c in enumerate(classes)}
    bg_idx = next((i for i, c in idx2cls.items() if c == BACKGROUND_CLS), None)

    model = build_model(num_classes=num_classes, num_frames=num_frames)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    mp_hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    mp_draw = mp.solutions.drawing_utils
    mp_style = mp.solutions.drawing_styles

    frame_buffer = deque(
        [np.zeros(LANDMARK_DIM, dtype=np.float32)] * num_frames, maxlen=num_frames
    )
    smoother = TemporalSmoother(window=SMOOTH_WIN)
    stable_count = 0
    last_char = ""
    prev_time = time.time()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    while STATE.running:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        H, W = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_result = mp_hands.process(rgb)
        num_hands = (
            len(mp_result.multi_hand_landmarks) if mp_result.multi_hand_landmarks else 0
        )

        if mp_result.multi_hand_landmarks:
            for hand_lm in mp_result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    hand_lm,
                    mp.solutions.hands.HAND_CONNECTIONS,
                    mp_style.get_default_hand_landmarks_style(),
                    mp_style.get_default_hand_connections_style(),
                )

        kp = extract_keypoints(mp_result)
        frame_buffer.append(kp)

        clip = (
            torch.from_numpy(np.stack(list(frame_buffer)))
            .float()
            .unsqueeze(0)
            .to(device)
        )

        with torch.no_grad():
            logits = model(clip)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        smooth_idx = smoother.update(probs)
        conf = smoother.confidence
        pred_char = idx2cls[smooth_idx]
        is_bg = smooth_idx == bg_idx

        now = time.time()
        flash = False

        with STATE.lock:
            sentence = STATE.sentence
            last_char = STATE.last_char

        if conf >= CONF_THRESHOLD and not is_bg:
            if pred_char == last_char:
                stable_count += 1
            else:
                stable_count = 0
                last_char = pred_char

            if stable_count >= LOCK_FRAMES and (
                pred_char != (sentence[-1] if sentence else "")
                or (now - STATE.last_append) > SAME_CHAR_DELAY
            ):
                new_char = " " if pred_char == "Space" else pred_char
                sentence += new_char
                stable_count = 0
                flash = True
                with STATE.lock:
                    STATE.sentence = sentence
                    STATE.last_append = now
                    STATE.letter_times.append(now)
                    STATE.letter_times = [
                        t for t in STATE.letter_times if now - t <= 60
                    ]
                    STATE.flash = True
        else:
            stable_count = 0

        curr_time = time.time()
        fps = 1.0 / max(curr_time - prev_time, 1e-6)
        prev_time = curr_time

        _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])

        with STATE.lock:
            STATE.pred_char = pred_char if not is_bg else ""
            STATE.confidence = float(conf)
            STATE.stable_count = stable_count
            STATE.num_hands = num_hands
            STATE.fps = round(fps, 1)
            STATE.last_char = last_char
            STATE.frame_jpg = jpg.tobytes()

    cap.release()
    mp_hands.close()


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI()

app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")
app.mount("/results", StaticFiles(directory=str(ROOT / "results")), name="results")
TEMPLATES_DIR = Path(__file__).parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/live", response_class=HTMLResponse)
async def live(request: Request):
    return templates.TemplateResponse(request=request, name="live.html")


@app.get("/about", response_class=HTMLResponse)
async def about(request: Request):
    return templates.TemplateResponse(request=request, name="about.html")


@app.get("/metrics", response_class=HTMLResponse)
async def metrics(request: Request):
    return templates.TemplateResponse(request=request, name="metrics.html")


@app.get("/video_feed")
async def video_feed():
    def generate():
        while True:
            with STATE.lock:
                jpg = STATE.frame_jpg
            if jpg:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
            time.sleep(0.033)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/start")
async def start_camera():
    if not STATE.running:
        STATE.running = True
        t = threading.Thread(target=camera_thread, daemon=True)
        t.start()
    return {"status": "started"}


@app.get("/api/stop")
async def stop_camera():
    STATE.running = False
    with STATE.lock:
        STATE.frame_jpg = None
    return {"status": "stopped"}


class ActionRequest(BaseModel):
    action: str


@app.post("/api/action")
async def handle_action(req: ActionRequest):
    with STATE.lock:
        if req.action == "backspace":
            STATE.sentence = STATE.sentence[:-1]
        elif req.action == "clear":
            STATE.sentence = ""
            STATE.letter_times = []
        elif req.action == "space":
            STATE.sentence += " "
    return {"sentence": STATE.sentence}


# ── Autocomplete cache: {partial_word → (suggestions, timestamp)} ─────────────
# Prevents hammering Gemini with the same partial word repeatedly.
# 60s TTL — long enough for a demo session, short enough to stay fresh.
_AUTOCOMPLETE_CACHE: dict = {}
_CACHE_TTL_SEC = 60
_LAST_API_CALL_TIME = 0.0
_MIN_CALL_INTERVAL = 3.0  # minimum seconds between any two Gemini calls


class AutocompleteRequest(BaseModel):
    partial: str


@app.post("/api/autocomplete")
async def autocomplete(req: AutocompleteRequest):
    global _LAST_API_CALL_TIME

    if not GEMINI_API_KEY or GEMINI_API_KEY == "PASTE_YOUR_ACTUAL_KEY_HERE":
        return {"suggestions": [], "message": "No API key configured"}

    words = req.partial.strip().split()
    partial = words[-1].upper() if words else ""

    if not partial or len(partial) < 3:
        return {"suggestions": [], "message": "Keep signing..."}

    # ── Cache hit ──────────────────────────────────────────────────────────
    now = time.time()
    if partial in _AUTOCOMPLETE_CACHE:
        cached_sugg, cached_time = _AUTOCOMPLETE_CACHE[partial]
        if now - cached_time < _CACHE_TTL_SEC:
            return {"suggestions": cached_sugg, "cached": True}

    # ── Rate limit guard ───────────────────────────────────────────────────
    # If another call just fired within the cooldown window, skip silently
    # rather than throwing an error that shows on screen.
    elapsed_since_last = now - _LAST_API_CALL_TIME
    if elapsed_since_last < _MIN_CALL_INTERVAL:
        # Return cached result if available (even if stale), else empty
        if partial in _AUTOCOMPLETE_CACHE:
            return {"suggestions": _AUTOCOMPLETE_CACHE[partial][0], "cached": True}
        return {"suggestions": [], "message": "Ready soon..."}

    _LAST_API_CALL_TIME = now

    try:
        from google import genai

        client = genai.Client(api_key=GEMINI_API_KEY)

        context = " ".join(words[:-1]) if len(words) > 1 else ""
        prompt = (
            f"Sign language user is spelling words letter by letter.\n"
            f'Sentence context: "{context}"\n'
            f'Current partial word: "{partial.lower()}"\n'
            f"Give exactly 3 likely English word completions. "
            f"Reply ONLY with a JSON array of 3 lowercase strings. "
            f'Example: ["hello","help","held"]'
        )

        response = await client.aio.models.generate_content(
            model="gemini-2.5-flash", contents=prompt
        )
        text = response.text.strip().replace("```json", "").replace("```", "").strip()
        suggestions = json.loads(text)[:3]

        # Store in cache
        _AUTOCOMPLETE_CACHE[partial] = (suggestions, time.time())
        # Evict entries older than TTL to prevent unbounded growth
        expired = [
            k
            for k, (_, t) in _AUTOCOMPLETE_CACHE.items()
            if time.time() - t > _CACHE_TTL_SEC
        ]
        for k in expired:
            del _AUTOCOMPLETE_CACHE[k]

        return {"suggestions": suggestions}

    except Exception as e:
        err = str(e)
        # Show a clean message instead of the raw API error string
        if "429" in err or "quota" in err.lower() or "exhausted" in err.lower():
            msg = "API limit reached — suggestions paused"
        elif "invalid" in err.lower() and "key" in err.lower():
            msg = "Invalid API key"
        else:
            msg = "Suggestions unavailable"
        return {"suggestions": [], "message": msg}


class SetSentenceRequest(BaseModel):
    sentence: str


@app.post("/api/set_sentence")
async def set_sentence(req: SetSentenceRequest):
    with STATE.lock:
        STATE.sentence = req.sentence
    return {"sentence": STATE.sentence}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            with STATE.lock:
                now = time.time()
                times = STATE.letter_times
                spm = round(len([t for t in times if now - t <= 60]), 1)
                flash = STATE.flash
                STATE.flash = False  # consume flash

                payload = {
                    "pred_char": STATE.pred_char,
                    "confidence": round(STATE.confidence * 100, 1),
                    "sentence": STATE.sentence,
                    "stable_count": STATE.stable_count,
                    "lock_frames": LOCK_FRAMES,
                    "num_hands": STATE.num_hands,
                    "fps": STATE.fps,
                    "spm": spm,
                    "flash": flash,
                    "running": STATE.running,
                }

            await websocket.send_json(payload)
            await asyncio.sleep(0.033)
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    uvicorn.run("src.app:app", host="0.0.0.0", port=8000, reload=False)
