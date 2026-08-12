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

## Troubleshooting — Rekaman OBS terlihat Freeze padahal Window Normal

Gejala yang dilaporkan: window aplikasi update live di layar, tapi hasil
rekaman OBS (Window Capture / Display Capture) terlihat diam/statis.

**Mode diagnostic FPS** — bedakan bug aplikasi vs metode capture OBS:

```bash
python main.py --debug-fps
```

- Jika **overlay FPS di window TETAP normal** (mis. 10–30) tapi rekaman OBS
  tetap freeze → ini **murni masalah capture method OBS** (lihat poin A).
- Jika **FPS di overlay ikut drop ke ~0 saat OBS merekam** → ada konflik
  akses webcam (lihat poin B). Aplikasi juga mencetak `STALL` ke console
  jika jeda antar frame lebih dari 1 detik.

### A. Capture method OBS (kemungkinan paling umum)

- Di Window Capture, ganti metode capture dari **"Windows 10 (BitBlt)"**
  ke **"Windows 10 (Windows Graphics Capture)"**. BitBlt sering gagal
  membaca repaint window OpenCV sehingga merekam frame buffer lama.
- Alternatif: pakai **Display Capture** jika Window Capture tetap diam.

### B. Konflik akses webcam

- Jangan tambahkan source **"Video Capture Device"** di OBS untuk webcam
  yang sama dengan yang dipakai aplikasi. Banyak webcam hanya mengizinkan
  satu aplikasi mengakses stream secara eksklusif; yang lain mendapat
  frame basi/stuck.
- Hanya aplikasi Python yang boleh mengakses webcam langsung; di OBS
  gunakan Window/Display Capture, bukan merekam webcam mentah terpisah.

### Hal yang sudah dipastikan di sisi kode

- Loop utama memakai `cv2.waitKey(1)` (non-blocking), bukan `waitKey(0)`.
- Window dibuat SEKALI lewat `cv2.namedWindow(..., cv2.WINDOW_AUTOSIZE)` —
  bukan `WINDOW_OPENGL`, bukan dibikin ulang tiap loop.
- `camera.py` mencetak timestamp + FPS approx tiap 30 frame agar bisa
  dipastikan webcam benar-benar terus update saat OBS merekam.

## Testing Checklist

- [ ] Webcam terbuka dan menampilkan video real-time tanpa lag signifikan.
- [ ] `q` keluar dengan bersih (kamera ter-release, window tertutup).
- [ ] Landmark tangan terdeteksi saat tangan di frame.
- [ ] Peace terdeteksi konsisten; gesture lain (tangan terbuka, kepalan) tidak memicu invisible.
- [ ] Saat Peace ditahan → state `INVISIBLE` setelah delay debounce singkat.
- [ ] Saat mode `INVISIBLE`, tubuh tergantikan background dengan halus tanpa "lubang".
- [ ] Saat Peace dilepas → kembali `NORMAL` setelah delay singkat.
- [ ] Tidak ada flicker signifikan saat mode aktif / transisi.
- [ ] `b` berhasil re-capture background.
- [ ] Tidak crash saat tidak ada tangan terdeteksi.
- [ ] Pesan error jelas jika webcam tidak tersedia atau model gagal diunduh.
- [ ] Model MediaPipe terunduh otomatis saat pertama dijalankan.
- [ ] `pip install -r requirements.txt` lalu `python main.py` jalan tanpa langkah manual tambahan.

## Catatan Implementasi

- Kode modular: `camera.py`, `hand_tracker.py`, `gesture_detector.py`, `invisible_effect.py` masing-masing punya satu tanggung jawab.
- Mask segmentasi di-smooth dengan moving average (`SMOOTH_BETA=0.7`) + Gaussian blur untuk menghindari flicker tepi.
- Transisi NORMAL ↔ INVISIBLE memakai cross-fade (`FADE_STEP=0.08`) agar tidak "patah".