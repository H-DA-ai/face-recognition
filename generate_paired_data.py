"""
generate_paired_data.py
-----------------------
Takes the `without_mask` images from the Kaggle dataset and:
  1. Detects face landmarks using MediaPipe FaceMesh (new Tasks API)
  2. Draws a realistic surgical mask over the nose/mouth region
  3. Saves paired files:
       data/unmasked/UM{id:04d}.png  <- original clean face
       data/masked/M{id:04d}.png     <- same image with synthetic mask

Usage:
    python generate_paired_data.py
"""

import os
import sys
import logging
from pathlib import Path

import cv2
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
DATASET_DIR  = Path(r"C:\Users\hirip\.cache\kagglehub\datasets\omkargurav\face-mask-dataset\versions\1\data\without_mask")
PROJECT_ROOT = Path(__file__).resolve().parent
MASKED_DIR   = PROJECT_ROOT / "data" / "masked"
UNMASKED_DIR = PROJECT_ROOT / "data" / "unmasked"

MASKED_DIR.mkdir(parents=True, exist_ok=True)
UNMASKED_DIR.mkdir(parents=True, exist_ok=True)

# ── MediaPipe setup (new Tasks API v0.10+) ────────────────────────────────────
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

# Download the face landmarker model if not cached
import urllib.request
MODEL_PATH = Path("face_landmarker.task")
if not MODEL_PATH.exists():
    logger.info("Downloading MediaPipe face_landmarker.task model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        MODEL_PATH,
    )
    logger.info("Model downloaded.")

options = FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.4,
    min_face_presence_confidence=0.4,
)
detector = FaceLandmarker.create_from_options(options)


def draw_mask(image_bgr: np.ndarray, landmarks) -> np.ndarray:
    """Draw a realistic surgical mask on the lower face region."""
    h, w = image_bgr.shape[:2]

    def pt(idx):
        lm = landmarks[idx]
        return int(lm.x * w), int(lm.y * h)

    # Key points
    nose_tip    = pt(4)
    left_cheek  = pt(234)
    right_cheek = pt(454)
    chin        = pt(152)

    top_y   = nose_tip[1] - 8
    left_x  = left_cheek[0]
    right_x = right_cheek[0]
    chin_y  = chin[1] + 12

    mask_pts = np.array([
        [left_x - 5,        top_y],
        [right_x + 5,       top_y],
        [right_x + 15,      (top_y + chin_y) // 2],
        [right_x + 5,       chin_y],
        [chin[0],            chin_y + 8],
        [left_x - 5,        chin_y],
        [left_x - 15,       (top_y + chin_y) // 2],
    ], dtype=np.int32)

    out = image_bgr.copy()
    overlay = out.copy()

    # Mask body (white surgical mask)
    cv2.fillPoly(overlay, [mask_pts], (235, 235, 235))
    cv2.addWeighted(overlay, 0.88, out, 0.12, 0, out)

    # Horizontal pleats
    for frac in [0.28, 0.52, 0.72]:
        y = int(top_y + (chin_y - top_y) * frac)
        cv2.line(out, (left_x - 10, y), (right_x + 10, y), (200, 200, 205), 1, cv2.LINE_AA)

    # Border outline
    cv2.polylines(out, [mask_pts], True, (185, 185, 190), 2, cv2.LINE_AA)

    # Ear loops
    left_ear  = pt(234)
    right_ear = pt(454)
    for corner in [(left_x - 5, top_y), (left_x - 5, chin_y)]:
        cv2.line(out, corner, left_ear, (160, 160, 160), 2, cv2.LINE_AA)
    for corner in [(right_x + 5, top_y), (right_x + 5, chin_y)]:
        cv2.line(out, corner, right_ear, (160, 160, 160), 2, cv2.LINE_AA)

    return out


def process_images():
    image_files = sorted([
        f for f in DATASET_DIR.iterdir()
        if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ])

    logger.info("Found %d source images", len(image_files))
    saved = skipped = 0

    for idx, img_path in enumerate(image_files, start=1):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            skipped += 1
            continue

        # Convert to RGB for MediaPipe
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

        result = detector.detect(mp_image)
        if not result.face_landmarks:
            skipped += 1
            continue

        landmarks = result.face_landmarks[0]
        masked_bgr = draw_mask(img_bgr, landmarks)

        # Resize both to 256x256
        clean_256  = cv2.resize(img_bgr,    (256, 256), interpolation=cv2.INTER_AREA)
        masked_256 = cv2.resize(masked_bgr, (256, 256), interpolation=cv2.INTER_AREA)

        uid = f"{idx:04d}"
        cv2.imwrite(str(UNMASKED_DIR / f"UM{uid}.png"), clean_256)
        cv2.imwrite(str(MASKED_DIR   / f"M{uid}.png"),  masked_256)

        saved += 1
        if saved % 200 == 0:
            logger.info("  %d/%d saved (skipped %d no-face)", saved, len(image_files), skipped)

    logger.info("Done! %d pairs saved to data/masked/ and data/unmasked/", saved)
    logger.info("Skipped %d images (no face detected)", skipped)
    return saved


if __name__ == "__main__":
    total = process_images()
    if total == 0:
        logger.error("No pairs generated!")
        sys.exit(1)
    print(f"\n✅ {total} training pairs ready in data/masked/ and data/unmasked/")
