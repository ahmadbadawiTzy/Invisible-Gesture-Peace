import time

import cv2


class Camera:
    def __init__(
        self,
        device_index: int = 0,
        width: int = 640,
        height: int = 480,
        log_interval: int = 30,
    ):
        self.cap = cv2.VideoCapture(device_index)
        if not self.cap.isOpened():
            raise RuntimeError("Webcam tidak dapat dibuka. Periksa perangkat kamera Anda.")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        self._frame_count = 0
        self._log_interval = log_interval
        self._last_log_time = time.monotonic()

    def read_frame(self):
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return None

        self._frame_count += 1
        if self._frame_count % self._log_interval == 0:
            now = time.monotonic()
            fps = self._log_interval / max(now - self._last_log_time, 1e-6)
            self._last_log_time = now
            print(
                f"[camera] frame #{self._frame_count} @ t={now:.3f}s, "
                f"approx FPS={fps:.1f}",
                flush=True,
            )
        return frame

    def release(self):
        if self.cap.isOpened():
            self.cap.release()