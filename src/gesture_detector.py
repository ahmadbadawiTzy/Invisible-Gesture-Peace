from __future__ import annotations

import math
from collections import deque

EXTENDED_ANGLE_DEG = 140.0
FOLDED_ANGLE_DEG = 110.0
MIN_FINGER_LEN_RATIO = 0.9
V_SPREAD_MIN = 0.3

FINGERS = [
    ("index", (5, 6, 8)),
    ("middle", (9, 10, 12)),
    ("ring", (13, 14, 16)),
    ("pinky", (17, 18, 20)),
]


class GestureDetector:
    def __init__(self, required_consecutive_frames: int = 3):
        self.window = required_consecutive_frames
        self.majority = (self.window + 1) // 2
        self._history: deque = deque(maxlen=self.window)

    def detect_peace(self, landmarks) -> bool:
        """Deteksi Peace mentah (per-frame, tanpa debounce)."""
        is_peace, _ = self._evaluate(landmarks)
        return is_peace

    def is_peace_gesture(self, landmarks) -> bool:
        """Deteksi Peace dengan debounce majority voting pada N frame terakhir.

        Peace dianggap valid jika mayoritas (bukan 100%) dari window frame
        terakhir melapor True — tidak butuh konsistensi sempurna.
        """
        detected = self.detect_peace(landmarks)
        self._history.append(int(detected))
        return self.debounced

    @property
    def debounced(self) -> bool:
        if len(self._history) < self.majority:
            return False
        return sum(self._history) >= self.majority

    @property
    def count(self) -> int:
        return sum(self._history)

    def explain(self, landmarks):
        """Kembalikan (is_peace, daftar baris alasan) untuk debug overlay."""
        return self._evaluate(landmarks)

    def _evaluate(self, landmarks):
        """Hitung status tiap jari + keputusan peace, lengkap dengan angka mentah."""
        lines = []
        if landmarks is None or len(landmarks) < 21:
            return False, ["no hand landmarks"]

        wrist = landmarks[0]
        hand_size = self._dist(landmarks[9], wrist)
        if hand_size < 1e-6:
            return False, ["hand_size ~ 0, skip"]

        states = {}
        for name, (mcp_i, pip_i, tip_i) in FINGERS:
            extended, folded, angle, ratio = self._finger_state(
                landmarks, mcp_i, pip_i, tip_i, wrist, hand_size
            )
            states[name] = (extended, folded)
            tag = "ext" if extended else ("fold" if folded else "neu")
            lines.append(f"{name}: {tag} (angle={angle:.0f}, r={ratio:.2f})")

        index_extended, _ = states["index"]
        middle_extended, _ = states["middle"]
        if not (index_extended and middle_extended):
            lines.append("index+middle NOT both extended -> peace=NO")
            return False, lines

        ring_extended, _ = states["ring"]
        pinky_extended, _ = states["pinky"]
        if ring_extended and pinky_extended:
            lines.append("ring+pinky both fully extended (open hand) -> peace=NO")
            return False, lines

        spread = self._dist(landmarks[8], landmarks[12]) / hand_size
        lines.append(f"V-spread={spread:.2f} (min {V_SPREAD_MIN})")
        if spread < V_SPREAD_MIN:
            lines.append("V-spread too narrow -> peace=NO")
            return False, lines

        lines.append("conditions ok -> peace=YES")
        return True, lines

    def _finger_state(self, landmarks, mcp_i, pip_i, tip_i, wrist, hand_size):
        """Return (extended, folded, angle_deg, dist_ratio).

        extended: sudut PIP dekat 180 deg (longgar, >= EXTENDED_ANGLE_DEG)
                  DAN tip lebih jauh dari wrist daripada pip dengan margin
                  toleransi MIN_FINGER_LEN_RATIO (bukan > 1.0 kaku).
        folded  : sudut kecil (<= FOLDED_ANGLE_DEG).
        """
        mcp = landmarks[mcp_i]
        pip = landmarks[pip_i]
        tip = landmarks[tip_i]

        angle = self._angle_deg(mcp, pip, tip)
        dist_ratio = self._dist(tip, wrist) / max(self._dist(pip, wrist), 1e-6)

        extended = angle >= EXTENDED_ANGLE_DEG and dist_ratio >= MIN_FINGER_LEN_RATIO
        folded = angle <= FOLDED_ANGLE_DEG

        return extended, folded, angle, dist_ratio

    def _angle_deg(self, mcp, pip, tip) -> float:
        # Sudut sendi di PIP: antara arah ke MCP dan arah ke TIP.
        # Jari lurus -> ~180 deg; jari terlipat -> kecil (<90 deg).
        v1 = (mcp.x - pip.x, mcp.y - pip.y)
        v2 = (tip.x - pip.x, tip.y - pip.y)
        d1 = math.hypot(*v1)
        d2 = math.hypot(*v2)
        if d1 < 1e-6 or d2 < 1e-6:
            return 0.0
        cos_angle = (v1[0] * v2[0] + v1[1] * v2[1]) / (d1 * d2)
        cos_angle = max(-1.0, min(1.0, cos_angle))
        return math.degrees(math.acos(cos_angle))

    def _dist(self, a, b) -> float:
        return math.hypot(a.x - b.x, a.y - b.y)

    def reset(self) -> None:
        self._history.clear()