# ✌️ Peace Sign Blur Camera

Webcam real-time yang mendeteksi gesture **peace sign (✌️)** lewat MediaPipe, lalu
mem-blur seluruh frame secara bertahap. Angkat peace sign → frame nge-blur halus
sampai 100%; turunkan tangan → blur balik ke 0%. Mendukung hingga 2 tangan.

Transisi blur berbasis **waktu (delta-time)**, jadi kecepatannya konsisten apa pun FPS-nya.

## Fitur

- Deteksi peace sign 1–2 tangan via MediaPipe `HandLandmarker` (Tasks API)
- Gaussian blur bertahap (ramp up/down) — default **0.5 detik** ke blur penuh
- HUD: persentase blur, jumlah tangan, indikator "Peace!"
- Toggle overlay skeleton tangan, mirror view yang natural

## Requirements

- Python 3.10+ (diuji di 3.12)
- Webcam

## Instalasi

```bash
git clone <repo-url>
cd FotokitaBlur

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

## Menjalankan

```bash
python main.py
```

Saat pertama dijalankan, model `hand_landmarker.task` (~7.8 MB) otomatis ter-download.

## Kontrol

| Tombol | Aksi |
|--------|------|
| `L`    | Toggle overlay landmark/skeleton tangan |
| `Q`    | Keluar |

## Cara kerja singkat

```
kamera → flip (mirror) → HandLandmarker → cek peace sign
       → BlurController.update(peace)  (ramp berbasis waktu)
       → GaussianBlur sesuai level     → HUD → tampilkan
```

- **`hand_detector.py`** — `HandDetector`: wrap MediaPipe, fungsi murni `is_peace()`
  (index+middle terangkat, ring+pinky ditekuk).
- **`blur_controller.py`** — `BlurController`: state machine ramp up/down + Gaussian blur.
- **`main.py`** — loop kamera, HUD, keyboard.

Cek logika tanpa kamera:

```bash
python hand_detector.py      # self-check is_peace()
python blur_controller.py    # self-check ramp berbasis waktu
```

## Catatan

- `mediapipe` modern (0.10.35) sudah membuang legacy API `mp.solutions`; project ini
  pakai **Tasks API** (`HandLandmarker`). Landmark 21-titik tetap sama.
- Ubah kecepatan blur di `main.py`: `BlurController(0.5, 0.5, 51)` → `(ramp_up, ramp_down, max_kernel)`.
- Kamera default index `0`. Ganti `cv2.VideoCapture(0)` kalau pakai kamera lain.
