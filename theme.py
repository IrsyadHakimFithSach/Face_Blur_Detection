"""
theme.py
--------
Centralised look-and-feel for the Face Blur app.

Holds the colour palette and font choices as constants, and exposes
``apply_theme(root)`` which selects the ``clam`` ttk base theme and
configures the named ``ttk.Style`` entries used by ``gui.py``.

Keeping all visual configuration here keeps ``gui.py`` focused on
behaviour, and makes it easy to tweak the look in one place.
"""

import tkinter as tk
from tkinter import ttk
from tkinter import font as tkfont

# ── Colour palette ────────────────────────────────────────────────────
BACKGROUND = "#f5f6f8"   # window / frame background
SURFACE = "#ffffff"      # raised surfaces (label frames)
TEXT = "#222222"         # primary text
ACCENT = "#0077cc"       # accent / informational values
OK = "#2e7d32"           # green: running / enabled
ALERT = "#c62828"        # red: stopped
MUTED = "#888888"        # grey: disabled / inactive

# ── Font preferences (family falls back to Tk default if unavailable) ──
_PREFERRED_FAMILY = "Segoe UI"


def _pick_family(root: tk.Misc) -> str:
    """Return the preferred font family if installed, else the Tk default."""
    try:
        available = set(tkfont.families(root))
    except tk.TclError:
        return _PREFERRED_FAMILY
    if _PREFERRED_FAMILY in available:
        return _PREFERRED_FAMILY
    # Fall back to whatever the default named font uses.
    return tkfont.nametofont("TkDefaultFont").actual("family")


def apply_theme(root: tk.Tk) -> None:
    """
    Apply the clean light theme to *root* and configure all named styles.

    Call this once, before building widgets. Widgets then reference the
    named styles (e.g. ``style="Heading.TLabel"``) or the palette
    constants above where a direct colour is needed.
    """
    family = _pick_family(root)

    base_font = (family, 10)
    heading_font = (family, 16, "bold")
    subheading_font = (family, 9)
    status_caption_font = (family, 9, "bold")
    status_value_font = (family, 11, "bold")
    button_font = (family, 10)

    root.configure(bg=BACKGROUND)

    style = ttk.Style(root)
    # 'clam' ships with Tk on all platforms and is the most themable base.
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass  # extremely unlikely; fall back to current theme

    # Containers
    style.configure("TFrame", background=BACKGROUND)
    style.configure("Surface.TFrame", background=SURFACE)
    style.configure(
        "TLabelframe",
        background=BACKGROUND,
        bordercolor="#d9dce1",
        relief="solid",
        borderwidth=1,
    )
    style.configure(
        "TLabelframe.Label",
        background=BACKGROUND,
        foreground=TEXT,
        font=status_caption_font,
    )

    # Generic labels
    style.configure("TLabel", background=BACKGROUND, foreground=TEXT, font=base_font)
    style.configure("Heading.TLabel", background=BACKGROUND, foreground=TEXT, font=heading_font)
    style.configure("Subheading.TLabel", background=BACKGROUND, foreground=MUTED, font=subheading_font)

    # Status row: caption + value variants
    style.configure("Status.TLabel", background=BACKGROUND, foreground=TEXT, font=status_caption_font)
    style.configure("StatusOK.TLabel", background=BACKGROUND, foreground=OK, font=status_value_font)
    style.configure("StatusAlert.TLabel", background=BACKGROUND, foreground=ALERT, font=status_value_font)
    style.configure("StatusInfo.TLabel", background=BACKGROUND, foreground=ACCENT, font=status_value_font)
    style.configure("StatusMuted.TLabel", background=BACKGROUND, foreground=MUTED, font=status_value_font)

    # Buttons
    style.configure(
        "TButton",
        font=button_font,
        padding=(10, 6),
        background=SURFACE,
        foreground=TEXT,
        bordercolor="#c7ccd4",
        focuscolor=ACCENT,
    )
    style.map(
        "TButton",
        background=[("active", "#e9eef5"), ("pressed", "#dbe4ef")],
        foreground=[("disabled", MUTED)],
    )

    # Accent button (used for primary action: Start Camera)
    style.configure("Accent.TButton", foreground="#ffffff", background=ACCENT)
    style.map(
        "Accent.TButton",
        background=[("active", "#0a86dd"), ("pressed", "#005fa3"), ("disabled", "#9bbfd8")],
        foreground=[("disabled", "#eef4fa")],
    )

    # Checkbutton & Combobox
    style.configure("TCheckbutton", background=BACKGROUND, foreground=TEXT, font=base_font)
    style.map("TCheckbutton", background=[("active", BACKGROUND)])
    style.configure("TCombobox", padding=4)

    # Slider
    style.configure("TScale", background=BACKGROUND)

    # Separator
    style.configure("TSeparator", background="#d9dce1")
