from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


class HandTracker:
    MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

    def __init__(self, model_path: str = "models/hand_landmarker.task"):
        self.model_path = Path(model_path)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_model_exists()

        self.last_score: Optional[float] = None

        self.base_options = mp.tasks.BaseOptions(model_asset_path=str(self.model_path))
        self.options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=self.base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(self.options)

    def _ensure_model_exists(self) -> None:
        if self.model_path.exists():
            return

        try:
            import urllib.request

            print(f"Model hand_landmarker.task tidak ditemukan, mengunduh ke {self.model_path}...")
            urllib.request.urlretrieve(self.MODEL_URL, self.model_path)
        except Exception as exc:
            raise FileNotFoundError(
                f"Model MediaPipe tidak ditemukan di {self.model_path} dan gagal diunduh. "
                "Periksa koneksi internet atau unduh model manual dari URL resmi MediaPipe."
            ) from exc

    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.landmarker.detect(mp_image)
        if not result.hand_landmarks:
            self.last_score = None
            return None
        if result.handedness:
            self.last_score = float(result.handedness[0][0].score)
        else:
            self.last_score = None
        return result.hand_landmarks[0]

    def draw_landmarks(self, frame, landmarks) -> None:
        """Gambar titik & koneksi landmark tangan langsung ke frame (in-place)."""
        if landmarks is None:
            return

        h, w = frame.shape[:2]
        connections = HAND_CONNECTIONS

        pts = []
        for lm in landmarks:
            x, y = int(lm.x * w), int(lm.y * h)
            pts.append((x, y))

        for a, b in connections:
            cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)

        for x, y in pts:
            cv2.circle(frame, (x, y), 4, (255, 255, 255), -1)
