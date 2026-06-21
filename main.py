"""
main.py
-------
Entry point for the Real-Time Face Blur desktop application.

Run with:
    python main.py
"""

import logging
import tkinter as tk

from gui import FaceBlurGUI


def main() -> None:
    """Initialise the Tkinter root and launch the application."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    root = tk.Tk()
    app = FaceBlurGUI(root)  # noqa: F841 — app keeps references alive
    root.mainloop()


if __name__ == "__main__":
    main()
