# Real-Time Face Blur

A Python desktop application that streams your webcam feed and automatically detects and blurs faces in real time.

---

## Features

- Live webcam feed rendered at up to ~67 FPS (15 ms update interval)
- Face detection via pre-trained **YuNet** DNN (robust to angled/turned faces),
  with automatic fallback to Haar Cascade if the model can't be downloaded
- Temporal smoothing/persistence to remove detection flicker
- Soft-edged **elliptical** blur (feathered, natural-looking)
- Adjustable Gaussian blur strength (kernel 5–99, odd values only)
- Toggle blur on/off without stopping the camera
- Optional green bounding-box overlay around detected faces
- Multi-camera support (Camera 0 / 1 / 2 selector)
- One-click screenshot capture with timestamped filename
- FPS counter and live face-count display
- Graceful shutdown: camera released cleanly on window close

---

## Requirements

- Python 3.8+
- A connected webcam

### Python packages

```
opencv-python
numpy
Pillow
```

---

## Installation

1. **Clone or download** this folder onto your machine.

2. **Create a virtual environment** (recommended):

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

> Tkinter ships with the standard library on most platforms. If it is missing (some Linux distros), install it with:
> `sudo apt install python3-tk`

---

## Running the App

```bash
python main.py
```

---

## Face detection model

On first run the app downloads a small (~227 KB) pre-trained YuNet model to
`models/face_detection_yunet_2023mar.onnx`. No training or datasets are needed.

If you are offline and the download fails, the app automatically falls back to
the built-in Haar Cascade detector (less accurate at angles) and the **Detector**
field in the status bar shows `Haar` instead of `YuNet`.

---

## Usage

| Control | Description |
|---|---|
| **Start Camera** | Opens the webcam selected in the dropdown |
| **Stop Camera** | Releases the webcam device |
| **Camera 0 / 1 / 2** | Select which camera index to open |
| **Face Blur: ON/OFF** | Toggle Gaussian blur over detected faces |
| **Show Face Boxes** | Draw green rectangles around detected faces |
| **Blur Strength slider** | Adjust kernel size (5–99); higher = stronger blur |
| **Capture Screenshot** | Save current processed frame to `screenshots/` folder |

Screenshots are saved as `screenshots/YYYY-MM-DD_HH-MM-SS.jpg`.

---

## Project Structure

```
face_blur_app/
├── main.py            # Entry point
├── camera.py          # CameraManager — threaded webcam capture
├── face_detector.py   # FaceDetector — detection, blur, box drawing
├── gui.py             # FaceBlurGUI — Tkinter UI and update loop
├── theme.py           # Light-theme colours, fonts, apply_theme()
├── requirements.txt
└── README.md
```

---

## Troubleshooting

**Webcam not found / "Could not open camera 0"**
- Make sure no other application (Zoom, Teams, etc.) is using the camera.
- Try Camera 1 or Camera 2 in the selector if you have multiple devices.
- On Linux, ensure your user is in the `video` group: `sudo usermod -aG video $USER` (then log out and back in).

**Low FPS / laggy video**
- Close other CPU-intensive applications.
- Reduce the Blur Strength slider (larger kernels are slower).
- Lower your system's webcam resolution if supported by your device.

**Face not detected**
- Improve lighting — Haar Cascades work best with even, frontal light.
- Move closer to or further from the camera.
- Ensure your face is roughly frontal (not in extreme profile).

**Black screen after pressing Start**
- Wait a moment; some cameras take 1–2 seconds to initialise.
- Stop and restart the camera.

**Tkinter not found (Linux)**
```bash
sudo apt install python3-tk
```

**Weird OpenCV / `cv2` errors, or the GUI build acting up**
- Do not install both `opencv-python` and `opencv-python-headless` — they overwrite
  each other's `cv2` module. Keep only the regular build:
  ```bash
  pip uninstall -y opencv-python-headless
  pip install "opencv-python>=4.8"
  ```

---

## Dependencies

| Package | Purpose |
|---|---|
| `opencv-python` | Webcam capture, Haar Cascade, image processing |
| `numpy` | Frame array manipulation |
| `Pillow` | BGR→RGB conversion and Tkinter-compatible image objects |

---

## Future Improvements

- Deep-learning face detector (DNN / MediaPipe) for higher accuracy
- Multiple blur styles: pixelate, solid fill, emoji overlay
- Recording mode: save processed video to a file
- Face-tracking smoothing to reduce flicker between frames
- Dark / light theme toggle
- System-tray icon with quick on/off toggle
- Support for RTSP / IP camera streams
- Configurable detection parameters (scale factor, min neighbours) via settings panel
