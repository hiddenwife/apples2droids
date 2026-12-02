"""Drive the Tk review window through the normal Start processing path."""

import shutil
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from tkinter import ttk
from unittest.mock import patch

from src.gui import Apples2DroidsApp


class TestReview(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Test requires a Tk display: {error}")
        self.addCleanup(self.root.destroy)
        self.app = Apples2DroidsApp(self.root)

    def wait_until(self, condition):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            self.root.update()
            value = condition()
            if value:
                return value
            time.sleep(0.02)
        self.fail(self.app.logbox.get("1.0", tk.END))

    @staticmethod
    def widgets(parent):
        for child in parent.winfo_children():
            yield child
            yield from TestReview.widgets(child)

    @unittest.skipUnless(all(shutil.which(name) for name in ("exiftool", "ffmpeg", "ffprobe")),
                         "The application checks for media tools before opening review")
    def test_choices_persist_across_pages_and_processing_waits_for_apply(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            source.mkdir()
            for index in range(6):
                for extension in ("heic", "mov"):
                    (source / f"IMG_{index}.{extension}").touch()
            self.app.source_dir.set(str(source))
            self.app.dest_dir.set(str(Path(directory) / "output"))
            with (patch.object(self.app, "_preview_pair", return_value=(None, None)),
                  patch("src.gui.process_live_pair", return_value=True) as merge,
                  patch("src.gui.copy_unchanged", return_value=True) as copy):
                self.app.btn_start.invoke()
                dialog = self.wait_until(
                    lambda: next((widget for widget in self.root.winfo_children()
                                  if isinstance(widget, tk.Toplevel)), None)
                )

                def button(text):
                    return next(widget for widget in self.widgets(dialog)
                                if isinstance(widget, ttk.Button) and widget.cget("text") == text)

                def first_checkbox():
                    return next(widget for widget in self.widgets(dialog)
                                if isinstance(widget, ttk.Checkbutton))

                self.assertTrue(first_checkbox().instate(["selected"]))
                first_checkbox().invoke()
                button("Next").invoke()
                button("Previous").invoke()
                self.assertTrue(first_checkbox().instate(["!selected"]))
                merge.assert_not_called()
                copy.assert_not_called()
                button("Apply choices").invoke()
                self.wait_until(lambda: not self.app.is_running)
                self.assertEqual(merge.call_count, 5)
                self.assertEqual({call.args[0].name for call in copy.call_args_list},
                                 {"IMG_0.heic", "IMG_0.mov"})
