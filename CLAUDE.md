# CLAUDE.md — Peace Sign Blur Camera (FotokitaBlur)

> Project memory untuk Claude Code. Baca ini sebelum mulai bekerja di repo ini.
> Bahasa: Indonesia + istilah teknis English (ikuti gaya ini saat menulis dokumentasi/komentar baru).

---

## 1. Ringkasan Project

**Nama internal:** `peace_blur_cam`
**Lokasi root:** `D:\VS CODE\CLAUDE\BIG PROJECT 3\FotokitaBlur`
**Stack:** Python 3.10+, OpenCV (`opencv-python`), MediaPipe, NumPy

**Apa yang dilakukan aplikasi ini:**
Aplikasi webcam real-time yang mendeteksi gesture **peace sign (✌️)** lewat MediaPipe Hands, lalu mengaplikasikan **efek Gaussian blur bertahap (gradual)** ke seluruh frame:

- Peace sign terdeteksi → blur naik (ramp-up) dari 0% ke 100%.
- Peace sign hilang → blur turun (ramp-down) dari 100% ke 0%.
- Mendukung sampai **2 tangan** sekaligus.
- Transisi blur berbasis **waktu (delta-time)**, bukan frame count — jadi konsisten ~1.25 detik meski FPS berubah.

Ini bukan project AI/ML training. Tidak ada model yang dilatih — MediaPipe dipakai sebagai detektor jadi (pre-trained). Tugas kita murni computer-vision pipeline + logika kontrol blur.

---

## 2. Struktur File

```
FotokitaBlur/
├── CLAUDE.md            ← file ini (project memory)
├── main.py              ← entry point: loop kamera, HUD, keyboard handling
├── hand_detector.py     ← kelas HandDetector: deteksi peace sign via MediaPipe
├── blur_controller.py   ← kelas BlurController: state machine ramp up/down blur
├── requirements.txt     ← dependency pin
└── hand_landmarker.task ← model MediaPipe (~7.8MB, auto-download saat run pertama)
```

Catatan: file root project adalah `FotokitaBlur/` itu sendiri. Semua source file ditaruh **langsung di root**, bukan di subfolder `peace_blur_cam/`. (PRD asli menulis subfolder; kita flatten karena FotokitaBlur sudah jadi project root.) README di-skip karena CLAUDE.md sudah mendokumentasikan install/run.

---

## 3. Cara Install & Jalankan

```bash
# 1. (disarankan) buat virtual env
python -m venv .venv
.venv\Scripts\activate        # Windows PowerShell/CMD
# source .venv/bin/activate   # macOS/Linux

# 2. install dependency
pip install -r requirements.txt

# 3. jalankan
python main.py
```

**Kontrol keyboard saat aplikasi jalan:**
- `Q` → keluar (quit)
- `L` → toggle tampilan landmark tangan (overlay titik & garis)

Butuh webcam aktif di index `0`. Kalau punya >1 kamera dan salah, ubah `cv2.VideoCapture(0)` ke index lain.

---

## 4. Spesifikasi Modul (elaborated)

### 4.1 `hand_detector.py` — kelas `HandDetector`

> **PENTING (realita instalasi):** `mediapipe==0.10.35` di mesin ini **sudah membuang
> legacy API `mp.solutions`** — yang tersedia hanya **Tasks API** (`mp.tasks.vision.HandLandmarker`).
> Jadi kode pakai `HandLandmarker` + file model `hand_landmarker.task` (auto-download bila hilang),
> **bukan** `mp.solutions.hands`. Landmark ID 21-titik tetap sama persis, jadi `is_peace()` tidak berubah.
> Drawing landmark dilakukan manual via `cv2` (`_draw_hand`) karena `mp.solutions.drawing_utils` juga hilang.

Bungkus `mp.tasks.vision.HandLandmarker` (running mode VIDEO). Konfigurasi wajib:

| Param | Value | Alasan |
|---|---|---|
| `max_num_hands` | `2` | dukung dua tangan |
| `min_detection_confidence` | `0.7` | seimbang akurasi vs false positive |
| `min_tracking_confidence` | `0.6` | tracking lebih ringan dari deteksi |
| `model_complexity` | `0` | **wajib** untuk real-time (lihat AC4) |

**Landmark ID (MediaPipe 21-point hand model):**

```
THUMB_TIP=4   THUMB_IP=3
INDEX_TIP=8   INDEX_PIP=6
MIDDLE_TIP=12 MIDDLE_PIP=10
RING_TIP=16   RING_PIP=14
PINKY_TIP=20  PINKY_PIP=18
```

**Aturan peace sign valid (per tangan):**
1. Index **terangkat**: `lm[8].y < lm[6].y`
2. Middle **terangkat**: `lm[12].y < lm[10].y`
3. Ring **diturunkan**: `lm[16].y > lm[14].y`
4. Pinky **diturunkan**: `lm[20].y > lm[18].y`
5. Thumb **ditekuk** (opsional, direkomendasikan): jarak `lm[4]` ke `lm[3]` mengindikasikan thumb tidak ter-ekstensi penuh. Implementasi sederhana: thumb tidak dianggap "terangkat ke samping". Boleh dilonggarkan kalau bikin deteksi terlalu ketat.

**Signature:**
```python
def detect(self, frame, draw: bool = True) -> tuple[bool, np.ndarray, int]:
    # returns: (peace_detected, annotated_frame, hands_count)
```
- `peace_detected: bool` → `True` jika **minimal 1** tangan peace sign.
- `annotated_frame: np.ndarray` → frame dgn landmark digambar bila `draw=True`, kalau tidak return frame asli (copy aman). Gunakan `mp.solutions.drawing_utils`.
- `hands_count: int` → jumlah tangan terdeteksi (0/1/2), bukan jumlah yang peace.

**Gotcha koordinat MediaPipe (PENTING):**
- Landmark **normalized** `0.0–1.0`, **bukan pixel**. Jangan campur dengan ukuran frame kecuali memang konversi ke pixel.
- Sumbu Y: `0.0` = atas frame, `1.0` = bawah. Jadi **nilai y lebih kecil = posisi lebih tinggi**. "Jari terangkat" = `TIP.y < PIP.y`.
- MediaPipe butuh input **RGB**, sedangkan OpenCV pakai **BGR**. Konversi `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` sebelum `process()`, lalu gambar di frame BGR.

### 4.2 `blur_controller.py` — kelas `BlurController`

State machine ramp **berbasis waktu**.

**Konstruktor:**
```python
BlurController(ramp_up_duration=1.25, ramp_down_duration=1.25, max_kernel_size=51)
```
`max_kernel_size` harus ganjil.

**State internal:**
- `_blur_level: float` ∈ `[0.0, 1.0]` (mulai `0.0`)
- `_last_update: float` (timestamp `time.time()`)
- `_target: float` (1.0 saat peace, 0.0 saat tidak)

**`update(peace_detected: bool) -> None`:**
1. `delta = time.time() - _last_update`
2. Jika peace: `_blur_level += delta / ramp_up_duration`, lalu `min(1.0, ...)`
3. Jika tidak: `_blur_level -= delta / ramp_down_duration`, lalu `max(0.0, ...)`
4. `_last_update = time.time()`

**`apply(frame) -> np.ndarray`:**
1. Jika `_blur_level <= 0.001` → return frame apa adanya (hemat CPU, no-op).
2. `raw = _blur_level * max_kernel_size`
3. `kernel_size = int(raw) | 1` (paksa ganjil tanpa if)
4. `kernel_size = max(1, kernel_size)`; jika `< 3` → return frame (blur tak terlihat, skip).
5. return `cv2.GaussianBlur(frame, (kernel_size, kernel_size), 0)`

**`blur_percentage -> int` (property):** `int(_blur_level * 100)`

### 4.3 `main.py` — entry point

Tanggung jawab: buka kamera (640×480, 30 FPS target), loop baca frame, **mirror horizontal** (`cv2.flip(frame, 1)`), panggil detector → controller.update → controller.apply, gambar HUD, tampilkan window, handle keyboard.

Urutan kritis tiap frame:
```
read → flip → detect → update(peace) → apply(annotated) → draw_hud → imshow → waitKey
```

**`draw_hud(frame, blur_pct, hands_count, peace_detected)`** (pojok kiri atas, `FONT_HERSHEY_SIMPLEX`):
- `"Blur: XX%"` — hijau jika `>0`, putih jika `0`.
- `"Tangan: N/2"` — jumlah tangan terdeteksi.
- `"Peace!"` (atau `✌`) — hanya bila `peace_detected`, warna kuning.
- Footer kecil pojok kiri bawah: `"L: toggle landmark | Q: keluar"`.

> Catatan render: glyph emoji ✌️ tidak didukung `cv2.putText` (hanya ASCII Hershey). Pakai teks ASCII seperti `"Peace!"` atau `":)"`. Jangan andalkan emoji di overlay OpenCV.

---

## 5. Dependencies (`requirements.txt`)

```
opencv-python>=4.8.0
mediapipe>=0.10.0
numpy>=1.24.0
```

Catatan kompatibilitas: MediaPipe rewel soal versi Python & NumPy. Target Python **3.10–3.11** paling aman. MediaPipe lama kadang konflik dengan NumPy 2.x — kalau install gagal, pin NumPy `<2` dulu sebelum bongkar hal lain.

---

## 6. Acceptance Criteria (wajib)

- **AC1 — Response time:** peace pertama terdeteksi → blur 100% dalam **≤ 0.5 detik**. Verifikasi via log timestamp. (Durasi ramp di-set di `main.py`; default kelas `BlurController` tetap 1.25.)
- **AC2 — Dua tangan:** 1 tangan peace → blur ON. 2 tangan peace → tetap ON, **tidak double-speed**. 1 peace + 1 bukan peace → tetap ON. Ramp-down hanya saat **0 tangan** yang peace.
- **AC3 — Smooth ramp:** tidak ada jump/snap. Transisi **linear berbasis waktu**, bukan frame count.
- **AC4 — Performa:** loop utama **≥ 20 FPS** di hardware umum. `model_complexity=0` wajib.
- **AC5 — No crash** pada: tidak ada tangan, tangan masuk/keluar mendadak, frame drop / kamera lambat (`ret == False` harus ditangani, jangan langsung index frame None).

---

## 7. Keputusan Desain & Gotcha (baca sebelum mengubah logika)

1. **Time-based ramp, bukan frame-based.** `blur += konstanta/frame` akan melambat saat FPS drop dan cepat saat FPS tinggi. Delta-time menjamin ramp selalu sesuai durasi yang di-set (saat ini 0.5 dtk) apapun FPS-nya. **Jangan** ganti ke counter frame.
2. **Kernel Gaussian harus ganjil.** `cv2.GaussianBlur` mensyaratkan width & height ganjil. `int(raw) | 1` adalah cara aman tanpa branch. Jangan pakai kernel genap.
3. **Peace = minimal 1 tangan, bukan akumulasi.** AC2 melarang double-speed. `update()` hanya menerima boolean `peace_detected`, jadi 2 tangan tidak mempercepat ramp by design — jaga properti ini.
4. **MediaPipe coordinate system** (lihat 4.1) — sumber bug paling umum. y kecil = atas. Input RGB. Landmark normalized.
5. **Hemat CPU:** skip blur saat level ~0 dan saat kernel <3. Jangan hilangkan early-return ini.
6. **Mirror frame** untuk UX natural — tapi ingat ini hanya tampilan; logika deteksi tetap benar karena dilakukan setelah flip.

---

## 8. Konvensi Kerja di Repo Ini

- **Bahasa:** komentar & string UI boleh Indonesia; nama variabel/fungsi English.
- **Gaya:** ikuti pola modul yang sudah ada (kelas `HandDetector`, `BlurController`). Pisahkan deteksi / kontrol / presentasi — jangan gabungkan logika blur ke `main.py`.
- **Verifikasi sebelum klaim selesai:** jalankan `python main.py` (butuh webcam) atau minimal `python -c "import main, hand_detector, blur_controller"` untuk cek import bersih. Untuk AC1/AC3 yang sulit dites manual, tambahkan logging timestamp opsional.
- **Jangan** menambah dependency berat (PyTorch, TF, dll). Stack dikunci di OpenCV + MediaPipe + NumPy.
- Saat menambah fitur baru (mis. simpan video, gesture lain), **brainstorm dulu** arah desain sebelum coding — jangan langsung asal tambah.

---

## 9. Status

Implemented & smoke-tested (2026-06-22). Semua source file ada: `main.py`, `hand_detector.py`,
`blur_controller.py`, `requirements.txt`, plus model `hand_landmarker.task`. Self-check logika
(`python hand_detector.py`, `python blur_controller.py`) lulus. Pipeline kamera diuji headless:
~22 FPS termasuk warm-up (AC4 ok), tidak crash. Live GUI (`python main.py`) perlu diuji manual
dengan tangan di depan kamera — belum diverifikasi end-to-end secara visual.
