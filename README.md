# Invisible Gesture Peace

Aplikasi desktop Python real-time yang memanfaatkan webcam untuk mendeteksi gesture tangan **Peace (✌️)**. Ketika gesture Peace dipertahankan, tubuh pengguna "menghilang" dari tampilan video dan digantikan oleh background statis yang sudah direkam. Ketika gesture dilepas, tampilan kembali normal.

## Cara Kerja

1. Frame webcam dibaca per-iterasi (loop tunggal 640x480).
2. **MediaPipe Hand Landmarker** mendeteksi 21 landmark tangan → `src/hand_tracker.py`.
3. **Rule-based gesture detection** (`src/gesture_detector.py`): telunjuk & jari tengah lurus, jari manis & kelingking terlipat = Peace. Ada debounce 3 frame agar tidak flicker.
4. Saat Peace lolos debounce → state `INVISIBLE`.
5. **MediaPipe Image Segmenter (Selfie Segmentation)** menghasilkan mask tubuh pengguna per frame → `src/invisible_effect.py`.
6. Area tubuh (mask) diganti piksel dari background yang sudah di-capture, dengan smoothing mask (moving average + Gaussian blur) dan cross-fade transisi agar halus.

## Setup

1. Buat virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependency:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi:
   ```bash
   python main.py
   ```

Pada run pertama, aplikasi otomatis mengunduh dua model MediaPipe ke folder `models/` jika belum ada:
- `hand_landmarker.task` (deteksi tangan)
- `selfie_segmenter.tflite` (segmentasi orang/background)

Model tidak di-commit ke Git (lihat `.gitignore`).

## Cara Pakai

- Saat aplikasi start, background di-capture otomatis (beberapa frame dirata-ratakan). **Jangan berada di depan kamera saat ini.**
- Buat gesture **Peace (✌️)** di depan kamera dan tahan → tubuh Anda menghilang.
- Lepas gesture → tampilan kembali normal.
- `b` → re-capture background manual (misal saat pencahayaan berubah).
- `q` → keluar aplikasi.

## Kontrol Keyboard

| Tombol | Fungsi |
|--------|--------|
| `b`    | Re-capture background |
| `d`    | Toggle debug overlay gesture (angka mentah tiap jari + confidence + alasan) |
| `q`    | Keluar aplikasi |

**Debug overlay gesture** (tekan `d`, atau start dengan `DEBUG_GESTURE=1 python main.py`):
Menampilkan untuk tiap jari status `ext/fold/neu` + sudut PIP (deg) + rasio jarak
ke wrist, confidence deteksi tangan MediaPipe, V-spread, dan alasan kenapa
peace True/False. Ini untuk mengkalibrasi threshold agar sesuai dengan tangan
Anda (lihat `src/gesture_detector.py`: `EXTENDED_ANGLE_DEG`, `FOLDED_ANGLE_DEG`,
`MIN_FINGER_LEN_RATIO`, `V_SPREAD_MIN`).

## Struktur Folder

```text
.
├── main.py                    # loop utama, state NORMAL/INVISIBLE, overlay UI
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── camera.py              # wrapper cv2.VideoCapture
│   ├── hand_tracker.py        # wrapper MediaPipe Hand Landmarker (auto-download model)
│   ├── gesture_detector.py    # logika rule-based gesture Peace + debounce
│   └── invisible_effect.py    # selfie segmentation, blending, cross-fade
├── models/                    # model .task/.tflite (auto-download, di-ignore)
├── assets/background/         # opsional, snapshot background ke disk
└── docs/
    └── plan(1).md
```

## Keterbatasan (Known Limitations)

- Background di-capture statis di awal sesi. Jika pencahayaan atau posisi kamera berubah drastis, tekan `b` untuk re-capture.
- Fokus pada satu pengguna utama di depan kamera.
- Hitungan performa target realistis 15–30 FPS di laptop tanpa GPU khusus.
- Gesture Peace berbasis aturan; variasi sudut tangan yang ekstrem bisa tidak terdeteksi.
