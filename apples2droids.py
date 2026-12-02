#!/usr/bin/env python3
"""
apples2droids

Converts Apple Live Photos into Android-compatible Google Motion Photos.
Run directly:
    chmod +x apples2droids.py
    ./apples2droids.py

Or with Python:
    python apples2droids.py

See README.md for full documentation.
"""

import tkinter as tk
from multiprocessing import freeze_support

from src.gui import Apples2DroidsApp

if __name__ == "__main__":
    freeze_support()
    root = tk.Tk()
    Apples2DroidsApp(root)
    root.mainloop()
