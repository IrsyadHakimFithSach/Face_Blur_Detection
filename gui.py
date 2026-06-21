"""
gui.py
------
FaceBlurGUI: Tkinter-based desktop UI for real-time face blurring.

Layout
------
┌─────────────────────────────────┐
│         Video Display           │  640 × 480
├─────────────────────────────────┤
│  Status Panel (4 info fields)   │
├─────────────────────────────────┤
│  Row 1 – Camera controls        │
│  Row 2 – Blur controls          │
│  Row 3 – Screenshot             │
└─────────────────────────────────┘
"""

import os
import time
import logging
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

import theme
from camera import CameraManager
from face_detector import FaceDetector
from tracker import FaceTracker

logger = logging.getLogger(__name__)

# Display dimensions (pixels)
DISPLAY_W = 640
DISPLAY_H = 480

# How often to refresh the video frame (milliseconds)
FRAME_INTERVAL_MS = 15


class FaceBlurGUI:
    """
    Main application window.

    Owns a :class:`CameraManager` (threaded capture) and a
    :class:`FaceDetector` (frame processing).  Video display and
    status updates are driven by a ``root.after`` loop — no extra
    threads touch Tkinter widgets.

    Parameters
    ----------
    root : tk.Tk
        The top-level Tkinter window to build the UI inside.
    """

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Real-Time Face Blur")
        self.root.resizable(False, False)

        # Apply the clean light theme before any widgets are built.
        theme.apply_theme(self.root)

        # Core components
        self.camera = CameraManager()
        self.detector = FaceDetector()
        self.tracker = FaceTracker()

        # Most recent stabilized face boxes (for screenshots / reuse).
        self._last_faces: list = []

        # Application state
        self._blur_enabled: bool = True
        self._show_boxes: bool = False
        self._blur_strength: int = 51

        # FPS tracking
        self._fps_frame_count: int = 0
        self._fps_start_time: float = time.time()
        self._fps_value: float = 0.0

        # Last detected face count (for status panel)
        self._face_count: int = 0

        # Holds a reference to the current PhotoImage so it isn't GC'd
        self._photo: Optional[ImageTk.PhotoImage] = None

        # Build widgets, then wire up the close handler and start loop
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(FRAME_INTERVAL_MS, self._update_frame)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        """Construct and grid all widgets."""
        # ── Header ─────────────────────────────────────────────────────
        header = ttk.Frame(self.root, padding=(12, 10, 12, 6))
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="Real-Time Face Blur", style="Heading.TLabel").pack(
            side="left"
        )
        ttk.Label(
            header, text="webcam face blurring", style="Subheading.TLabel"
        ).pack(side="left", padx=(10, 0), pady=(10, 0))

        ttk.Separator(self.root, orient="horizontal").grid(
            row=1, column=0, sticky="ew", padx=12
        )

        # ── Video display ──────────────────────────────────────────────
        # A black placeholder image fixes the label at exactly
        # DISPLAY_W × DISPLAY_H pixels. Without an image, a tk.Label sizes
        # itself in *text units* (characters/lines), which would make the
        # window thousands of pixels wide before the camera starts.
        self._placeholder = ImageTk.PhotoImage(
            Image.new("RGB", (DISPLAY_W, DISPLAY_H), color="black")
        )
        self._video_label = tk.Label(self.root, bg="black", bd=0)
        self._video_label.configure(image=self._placeholder)
        self._video_label.grid(row=2, column=0, padx=12, pady=(10, 6))

        # ── Status panel ───────────────────────────────────────────────
        status_frame = ttk.LabelFrame(self.root, text="Status", padding=10)
        status_frame.grid(row=3, column=0, sticky="ew", padx=12, pady=(2, 4))
        status_frame.columnconfigure((0, 1, 2, 3, 4), weight=1)

        self._var_camera_status = tk.StringVar(value="Stopped")
        self._var_blur_status = tk.StringVar(value="Enabled")
        self._var_fps = tk.StringVar(value="0")
        self._var_faces = tk.StringVar(value="0")

        # Keep references to the value labels so their colour can change.
        self._lbl_camera_status = self._make_status_item(
            status_frame, "Camera Status", self._var_camera_status, col=0
        )
        self._lbl_blur_status = self._make_status_item(
            status_frame, "Face Blur", self._var_blur_status, col=1
        )
        self._lbl_fps = self._make_status_item(
            status_frame, "FPS", self._var_fps, col=2
        )
        self._lbl_faces = self._make_status_item(
            status_frame, "Detected Faces", self._var_faces, col=3
        )

        self._var_detector = tk.StringVar(value=self.detector.backend)
        self._lbl_detector = self._make_status_item(
            status_frame, "Detector", self._var_detector, col=4
        )
        self._lbl_detector.configure(
            style="StatusInfo.TLabel"
            if self.detector.backend == "YuNet"
            else "StatusMuted.TLabel"
        )

        # ── Controls ───────────────────────────────────────────────────
        ctrl_frame = ttk.Frame(self.root, padding=(12, 6, 12, 12))
        ctrl_frame.grid(row=4, column=0, sticky="ew")

        self._build_camera_row(ctrl_frame)
        self._build_blur_row(ctrl_frame)
        self._build_extras_row(ctrl_frame)

    @staticmethod
    def _make_status_item(
        parent: ttk.LabelFrame,
        label: str,
        var: tk.StringVar,
        col: int,
    ) -> ttk.Label:
        """
        Place a caption + dynamic StringVar value in a status grid column.

        Returns the value :class:`ttk.Label` so the caller can restyle it
        (e.g. green when running, red when stopped).
        """
        pad = (0 if col == 0 else 16, 0)
        ttk.Label(parent, text=label, style="Status.TLabel").grid(
            row=0, column=col, sticky="w", padx=pad
        )
        value = ttk.Label(parent, textvariable=var, style="StatusInfo.TLabel")
        value.grid(row=1, column=col, sticky="w", padx=pad, pady=(2, 0))
        return value

    def _build_camera_row(self, parent: ttk.Frame) -> None:
        """Row 1 – Start / Stop camera and camera selector."""
        row = ttk.Frame(parent)
        row.grid(row=0, column=0, sticky="w", pady=(0, 4))

        ttk.Button(
            row,
            text="Start Camera",
            command=self._on_start_camera,
            style="Accent.TButton",
        ).pack(side="left", padx=(0, 6))
        ttk.Button(row, text="Stop Camera", command=self._on_stop_camera).pack(
            side="left", padx=(0, 16)
        )

        ttk.Label(row, text="Camera:").pack(side="left", padx=(0, 4))
        self._camera_var = tk.StringVar(value="Camera 0")
        cam_menu = ttk.Combobox(
            row,
            textvariable=self._camera_var,
            values=["Camera 0", "Camera 1", "Camera 2"],
            state="readonly",
            width=10,
        )
        cam_menu.pack(side="left")

    def _build_blur_row(self, parent: ttk.Frame) -> None:
        """Row 2 – Toggle blur, show boxes checkbox, blur strength slider."""
        row = ttk.Frame(parent)
        row.grid(row=1, column=0, sticky="w", pady=(0, 4))

        self._btn_blur_toggle = ttk.Button(
            row,
            text="Face Blur: ON",
            command=self._on_toggle_blur,
            width=14,
        )
        self._btn_blur_toggle.pack(side="left", padx=(0, 8))

        self._show_boxes_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            row,
            text="Show Face Boxes",
            variable=self._show_boxes_var,
            command=self._on_toggle_boxes,
        ).pack(side="left", padx=(0, 16))

        ttk.Label(row, text="Blur Strength:").pack(side="left", padx=(0, 6))
        self._blur_slider = ttk.Scale(
            row,
            from_=5,
            to=99,
            orient="horizontal",
            length=160,
            command=self._on_blur_strength_changed,
        )
        self._blur_slider.pack(side="left")

        # Create the value label BEFORE calling .set(): ttk.Scale.set()
        # fires the command callback, which updates this label.
        self._blur_strength_label = ttk.Label(
            row, text=str(self._blur_strength), width=3, style="StatusInfo.TLabel"
        )
        self._blur_strength_label.pack(side="left", padx=(6, 0))

        self._blur_slider.set(self._blur_strength)

    def _build_extras_row(self, parent: ttk.Frame) -> None:
        """Row 3 – Screenshot button."""
        row = ttk.Frame(parent)
        row.grid(row=2, column=0, sticky="w")

        ttk.Button(
            row,
            text="Capture Screenshot",
            command=self._on_screenshot,
        ).pack(side="left")

    # ------------------------------------------------------------------
    # Video Update Loop
    # ------------------------------------------------------------------

    def _update_frame(self) -> None:
        """
        Called repeatedly via ``root.after`` to pull the latest camera
        frame, process it, and push it to the video label.

        This is the only place where :class:`FaceDetector` methods are
        called, keeping all frame processing on the main thread and
        avoiding race conditions with the Tkinter canvas.
        """
        if self.camera.is_running():
            frame = self.camera.get_frame()

            if frame is not None:
                raw_rects = self.detector.detect_faces(frame)
                face_rects = self.tracker.update(raw_rects)
                self._last_faces = face_rects
                self._face_count = len(face_rects)

                # Apply blur if enabled
                if self._blur_enabled and face_rects:
                    frame = self.detector.blur_faces(
                        frame, face_rects, blur_strength=self._blur_strength
                    )

                # Optionally overlay bounding boxes
                if self._show_boxes and face_rects:
                    frame = self.detector.draw_boxes(frame, face_rects)

                self._display_frame(frame)
                self._tick_fps()

        # Refresh status panel every cycle
        self._refresh_status()

        # Schedule next update
        self.root.after(FRAME_INTERVAL_MS, self._update_frame)

    def _display_frame(self, frame: np.ndarray) -> None:
        """Convert a BGR NumPy frame to a Tkinter PhotoImage and display it."""
        # BGR → RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Resize to display dimensions
        rgb_resized = cv2.resize(rgb, (DISPLAY_W, DISPLAY_H))
        img = Image.fromarray(rgb_resized)
        self._photo = ImageTk.PhotoImage(image=img)
        self._video_label.configure(image=self._photo)

    # ------------------------------------------------------------------
    # FPS Tracking
    # ------------------------------------------------------------------

    def _tick_fps(self) -> None:
        """Increment frame counter; recalculate FPS every second."""
        self._fps_frame_count += 1
        elapsed = time.time() - self._fps_start_time

        if elapsed >= 1.0:
            self._fps_value = self._fps_frame_count / elapsed
            self._fps_frame_count = 0
            self._fps_start_time = time.time()

    # ------------------------------------------------------------------
    # Status Panel
    # ------------------------------------------------------------------

    def _refresh_status(self) -> None:
        """Update all status values and colour them to reflect state."""
        running = self.camera.is_running()

        self._var_camera_status.set("Running" if running else "Stopped")
        self._lbl_camera_status.configure(
            style="StatusOK.TLabel" if running else "StatusAlert.TLabel"
        )

        self._var_blur_status.set("Enabled" if self._blur_enabled else "Disabled")
        self._lbl_blur_status.configure(
            style="StatusOK.TLabel" if self._blur_enabled else "StatusMuted.TLabel"
        )

        self._var_fps.set(f"{self._fps_value:.1f}")
        self._lbl_fps.configure(style="StatusInfo.TLabel")

        self._var_faces.set(str(self._face_count) if running else "—")
        self._lbl_faces.configure(
            style="StatusInfo.TLabel" if running else "StatusMuted.TLabel"
        )

    # ------------------------------------------------------------------
    # Button / Widget Callbacks
    # ------------------------------------------------------------------

    def _on_start_camera(self) -> None:
        """Parse selected camera index and start capture."""
        index_str = self._camera_var.get()  # e.g. "Camera 1"
        try:
            index = int(index_str.split()[-1])
        except (ValueError, IndexError):
            index = 0

        success = self.camera.start(camera_index=index)
        if not success:
            messagebox.showerror(
                "Camera Error",
                f"Could not open camera {index}.\n"
                "Check that the camera is connected and not in use by another app.",
            )

    def _on_stop_camera(self) -> None:
        """Stop the camera and clear the video display."""
        self.camera.stop()
        self.tracker.reset()
        self._last_faces = []
        self._face_count = 0
        self._fps_value = 0.0
        self._fps_frame_count = 0
        # Restore the black placeholder (keeps the window sized correctly).
        self._video_label.configure(image=self._placeholder)
        self._photo = None

    def _on_toggle_blur(self) -> None:
        """Toggle the face-blur effect on/off."""
        self._blur_enabled = not self._blur_enabled
        label = "Face Blur: ON" if self._blur_enabled else "Face Blur: OFF"
        self._btn_blur_toggle.configure(text=label)

    def _on_toggle_boxes(self) -> None:
        """Sync the show-boxes flag from the checkbox."""
        self._show_boxes = self._show_boxes_var.get()

    def _on_blur_strength_changed(self, value: str) -> None:
        """
        Called by the blur-strength slider.

        Snap slider value to the nearest odd integer so the Gaussian
        kernel is always valid.
        """
        raw = int(float(value))
        # Ensure odd
        odd = raw if raw % 2 == 1 else raw - 1
        odd = max(5, odd)
        self._blur_strength = odd
        # Guard: the callback can fire (via .set()) before the label exists.
        if hasattr(self, "_blur_strength_label"):
            self._blur_strength_label.configure(text=str(odd))

    def _on_screenshot(self) -> None:
        """Capture the current processed frame and save it to screenshots/."""
        if not self.camera.is_running():
            messagebox.showwarning("Screenshot", "Camera is not running.")
            return

        frame = self.camera.get_frame()
        if frame is None:
            messagebox.showwarning("Screenshot", "No frame available yet.")
            return

        # Reuse the stabilized boxes shown live (no extra tracker advance).
        face_rects = self._last_faces
        if self._blur_enabled and face_rects:
            frame = self.detector.blur_faces(frame, face_rects, self._blur_strength)
        if self._show_boxes and face_rects:
            frame = self.detector.draw_boxes(frame, face_rects)

        # Save to screenshots/ with a timestamp filename
        os.makedirs("screenshots", exist_ok=True)
        filename = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ".jpg"
        filepath = os.path.join("screenshots", filename)

        success = cv2.imwrite(filepath, frame)
        if success:
            messagebox.showinfo("Screenshot Saved", f"Saved to:\n{os.path.abspath(filepath)}")
        else:
            messagebox.showerror("Screenshot Error", f"Failed to save image to:\n{filepath}")

    # ------------------------------------------------------------------
    # Window Close
    # ------------------------------------------------------------------

    def _on_close(self) -> None:
        """Cleanly stop the camera before destroying the window."""
        logger.info("Window close requested — stopping camera.")
        self.camera.stop()
        self.root.destroy()
