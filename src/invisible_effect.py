from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

STATE_NORMAL = "NORMAL"
STATE_INVISIBLE = "INVISIBLE"

BACKGROUND_CAPTURE_FRAMES = 20
SMOOTH_BETA = 0.7
MOTION_THRESHOLD = 0.04
BINARY_THRESHOLD = 0.2
MORPH_KERNEL = (5, 5)
MASK_BLUR_KERNEL = (7, 7)


class InvisibleEffect:
    MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/"
        "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
    )

    def __init__(
        self,
        segmentation_model_path: str = "models/selfie_segmenter.tflite",
    ):
        self.model_path = Path(segmentation_model_path)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_model_exists()

        self.base_options = mp.tasks.BaseOptions(model_asset_path=str(self.model_path))
        self.options = mp.tasks.vision.ImageSegmenterOptions(
            base_options=self.base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self.segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(self.options)

        self.background: Optional[np.ndarray] = None
        self._bg_buffer: list = []
        self._mask_smoothed: Optional[np.ndarray] = None
        self._cached_shape: Optional[tuple] = None

    def _ensure_model_exists(self) -> None:
        if self.model_path.exists():
            return

        import urllib.request

        try:
            print(f"Model {self.model_path.name} tidak ditemukan, mengunduh...")
            urllib.request.urlretrieve(self.MODEL_URL, self.model_path)
        except Exception as exc:
            raise FileNotFoundError(
                f"Model segmentasi MediaPipe tidak ditemukan di {self.model_path} "
                "dan gagal diunduh otomatis. Periksa koneksi internet atau unduh "
                "manual dari URL resmi MediaPipe."
            ) from exc

    def start_background_capture(self) -> None:
        self._bg_buffer = []

    def capture_background(self, frame) -> bool:
        """Kumpulkan beberapa frame lalu ambil median sebagai background stabil.

        Mengembalikan True jika background sudah siap (buffer penuh).
        """
        self._bg_buffer.append(frame.copy())
        if len(self._bg_buffer) >= BACKGROUND_CAPTURE_FRAMES:
            self.background = np.median(np.stack(self._bg_buffer), axis=0).astype(np.uint8)
            self._bg_buffer = []
            return True
        return False

    def _build_mask(self, frame) -> Optional[np.ndarray]:
        """Bangun soft mask tubuh (float 0..1).

        Pemrosesan SPATIAL per-frame dulu (open -> close -> blur), baru
        EMA temporal HANYA pada mask dengan alpha adaptif saat ada gerakan
        cepat. Tidak ada smoothing pada frame RGB sama sekali.
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.segmenter.segment(mp_image)

        if not result.confidence_masks:
            return None

        mask_small = result.confidence_masks[0].numpy_view()
        if self.background is None:
            return None

        h, w = self.background.shape[:2]
        if self._cached_shape != (w, h):
            self._cached_shape = (w, h)
            self._mask_smoothed = None

        mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        mask = np.clip(mask, 0.0, 1.0)

        # 1) Structural cleanup: opening (buang speckle) lalu closing (tutup lubang).
        #    Threshold rendah hanya untuk morfologi; gradasi alpha dipertahankan
        #    dengan mengalikan mask float asli kembali ke hasil biner.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_KERNEL)
        binary = (mask > BINARY_THRESHOLD).astype(np.uint8) * 255
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        mask = mask * (binary.astype(np.float32) / 255.0)

        # 2) Blur ringan untuk feathered edge (bukan tepi kertas).
        mask = cv2.GaussianBlur(mask, MASK_BLUR_KERNEL, 0)

        # 3) EMA temporal HANYA pada mask, dengan alpha adaptif.
        if self._mask_smoothed is None:
            self._mask_smoothed = mask.copy()
        else:
            motion = float(np.mean(np.abs(mask - self._mask_smoothed)))
            alpha = SMOOTH_BETA
            if motion > MOTION_THRESHOLD:
                alpha = 1.0  # gerakan cepat: pakai mask sekarang, tanpa jejak lama
            self._mask_smoothed = alpha * mask + (1.0 - alpha) * self._mask_smoothed

        return self._mask_smoothed

    def apply(self, frame, state, visibility: float = 1.0, hand_landmarks=None) -> np.ndarray:
        if state != STATE_INVISIBLE and (self._mask_smoothed is None or visibility <= 0.0):
            return frame.copy()

        mask = self._build_mask(frame)
        if mask is None:
            return frame.copy()

        if hand_landmarks is not None:
            mask = self._add_hand_to_mask(mask, hand_landmarks)

        if self.background is None:
            self.background = frame.copy()

        alpha = mask[..., np.newaxis] * visibility
        output = (
            frame.astype(np.float32) * (1.0 - alpha)
            + self.background.astype(np.float32) * alpha
        )
        return output.astype(np.uint8)

    def _add_hand_to_mask(self, mask, hand_landmarks) -> np.ndarray:
        """Gabungkan area tangan (float 1.0) ke mask agar tangan ikut hilang.

        Menggambar pada mask dari posisi tangan frame SEKARANG, tanpa memori
        temporal, sehingga tidak menimbulkan jejak saat tangan bergerak.
        """
        h, w = mask.shape[:2]
        radius = max(6, int(h * 0.05))
        overlay = np.zeros((h, w), dtype=np.uint8)
        for lm in hand_landmarks:
            x, y = int(lm.x * w), int(lm.y * h)
            cv2.circle(overlay, (x, y), radius, 255, -1)
        return np.maximum(mask, overlay.astype(np.float32) / 255.0)