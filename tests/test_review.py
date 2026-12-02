"""Drive the Tk review window through the normal Start processing path."""

import os
import shutil
import sys
import subprocess
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from tkinter import ttk
from unittest.mock import patch

from PIL import Image

from src.gui import Apples2DroidsApp
from src.processor import copy_unchanged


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
    def test_review_waits_for_all_scores_and_displays_video(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            source.mkdir()
            scores = [0.40, 0.70, 0.65, 0.45, 0.55, 0.60, 0.71, 0.39, None]
            clip = Path(directory) / "portrait.mov"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x160:rate=12",
                "-t", "1", "-c:v", "libx264", "-threads", "1", clip,
            ], check=True, capture_output=True)
            for index in range(len(scores)):
                Image.new("RGB", (96, 160), "orange").save(source / f"IMG_{index}.jpg")
                shutil.copy(clip, source / f"IMG_{index}.mov")
            (source / ".DS_Store").touch()
            shutil.copy(clip, source / "unpaired.mov")
            output = Path(directory) / "output"
            for index, name in enumerate(("IMG_7.jpg", "IMG_7.mov", "unpaired.mov")):
                timestamp = 1_400_000_000_000_000_000 + index * 1_000_000_000
                os.utime(source / name, ns=(timestamp, timestamp))
            self.app.source_dir.set(str(source))
            self.app.dest_dir.set(str(output))
            self.app.use_jpg.set(True)

            def candidates_score(still, *_):
                return scores[int(still.stem.split("_")[-1])]

            with (patch("src.gui.load_verifier_model", return_value=True),
                  patch("src.gui.verify_pair", side_effect=candidates_score) as score,
                  patch("src.gui.process_live_pair", return_value=True) as merge,
                  patch("src.gui.copy_unchanged", wraps=copy_unchanged) as copy):
                self.app.btn_start.invoke()
                dialog = self.wait_until(
                    lambda: next((widget for widget in self.root.winfo_children()
                                  if isinstance(widget, tk.Toplevel)), None)
                )
                self.assertEqual(score.call_count, len(scores))

                def button(text):
                    return next(widget for widget in self.widgets(dialog)
                                if isinstance(widget, ttk.Button) and widget.cget("text") == text)

                def first_checkbox():
                    return next(widget for widget in self.widgets(dialog)
                                if isinstance(widget, ttk.Checkbutton))

                def video_label():
                    return next((widget for widget in self.widgets(dialog)
                                 if isinstance(widget, ttk.Label) and widget.cget("image")
                                 and widget.winfo_reqwidth() >= 200), None)

                preview = self.wait_until(video_label)
                frame = preview.cget("image")
                self.wait_until(lambda: preview.cget("image") != frame)
                self.assertTrue(first_checkbox().instate(["selected"]))
                first_checkbox().invoke()
                button("Next").invoke()
                button("Previous").invoke()
                self.assertTrue(first_checkbox().instate(["!selected"]))
                merge.assert_not_called()
                copy.assert_not_called()
                button("Apply choices").invoke()
                self.wait_until(lambda: not self.app.is_running)
                self.assertEqual({call.args[0].stem for call in merge.call_args_list},
                                 {f"IMG_{index}" for index in range(1, 7)})
                copied = {"IMG_0.jpg", "IMG_0.mov", "IMG_7.jpg", "IMG_7.mov",
                          "IMG_8.jpg", "IMG_8.mov", "unpaired.mov"}
                self.assertEqual({path.name for path in output.iterdir()}, copied)
                for name in copied:
                    original, result = source / name, output / name
                    self.assertEqual(original.read_bytes(), result.read_bytes(), name)
                    self.assertEqual(original.stat().st_mtime_ns, result.stat().st_mtime_ns, name)
                    if sys.platform == "darwin":
                        self.assertEqual(original.stat().st_birthtime_ns, result.stat().st_birthtime_ns, name)

    @unittest.skipUnless(all(shutil.which(name) for name in ("exiftool", "ffmpeg", "ffprobe")),
                         "The application checks that media tools are available")
    def test_skipping_ambiguous_review_copies_those_pairs_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            source.mkdir()
            for extension in ("heic", "mov"):
                (source / f"pair.{extension}").touch()
            self.app.source_dir.set(str(source))
            self.app.dest_dir.set(str(Path(directory) / "output"))
            self.app.review_ambiguous.set(False)
            with (patch("src.gui.load_verifier_model", return_value=True),
                  patch("src.gui.verify_pair", return_value=0.66),
                  patch.object(self.app, "_review_pairs") as review,
                  patch("src.gui.process_live_pair", return_value=True) as merge,
                  patch("src.gui.copy_unchanged", return_value=True) as copy):
                self.app.btn_start.invoke()
                self.wait_until(lambda: not self.app.is_running)
                review.assert_not_called()
                merge.assert_not_called()
                self.assertEqual({call.args[0].name for call in copy.call_args_list},
                                 {"pair.heic", "pair.mov"})
