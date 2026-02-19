"""
GUI: Apples2DroidsApp
Tkinter front-end for browsing input/output folders, configuring options,
and driving the Live Photo conversion pipeline.
"""

import os
import queue
import subprocess
import tempfile
import threading
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import cpu_count
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

from PIL import Image, ImageOps, ImageTk

from src.models import load_model_tf, inference_worker
from src.processor import copy_unchanged, process_live_pair
from src.utils import get_available_memory_mb, safe_worker_count
from src.verifier import load_verifier_model


class Apples2DroidsApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Apples2Droids")
        self.root.geometry("900x750")

        self.source_dir = tk.StringVar()
        self.dest_dir = tk.StringVar()
        self.msg_queue = queue.Queue()
        self.is_running = False

        ttk.Label(root, text="Apples2Droids", font=("Helvetica", 16, "bold")).pack(pady=5)

        # Folder selection
        cfg = ttk.LabelFrame(root, text="Folders", padding=10)
        cfg.pack(fill="x", padx=10)
        ttk.Entry(cfg, textvariable=self.source_dir, width=60).grid(row=0, column=0)
        ttk.Button(cfg, text="Source", command=self.browse_source).grid(row=0, column=1)
        ttk.Entry(cfg, textvariable=self.dest_dir, width=60).grid(row=1, column=0)
        ttk.Button(cfg, text="Output", command=self.browse_dest).grid(row=1, column=1)

        # Format options
        fmt = ttk.LabelFrame(root, text="Formats", padding=10)
        fmt.pack(fill="x", padx=10, pady=5)

        self.use_heic = tk.BooleanVar(value=True)
        self.use_mov = tk.BooleanVar(value=True)
        self.use_jpg = tk.BooleanVar(value=False)
        self.use_mp4 = tk.BooleanVar(value=False)
        self.use_ai2 = tk.BooleanVar(value=False)
        self.ai2_auto_pass = tk.BooleanVar(value=True)
        self.misidentified = []

        ttk.Checkbutton(fmt, text=".heic (Standard)", variable=self.use_heic).grid(row=0, column=0, sticky="w")
        ttk.Checkbutton(fmt, text=".mov (Standard)", variable=self.use_mov).grid(row=0, column=1, sticky="w")

        lbl_warn = ttk.Label(
            fmt,
            text="Only enable below if iPhone settings used 'Most Compatible' or photos are pre-iOS 11",
            foreground="#d9534f"
        )
        lbl_warn.grid(row=1, column=0, columnspan=2, sticky="w", pady=(10, 0))

        ttk.Checkbutton(fmt, text=".jpg (Legacy)", variable=self.use_jpg).grid(row=2, column=0, sticky="w")
        ttk.Checkbutton(fmt, text=".mp4 (Legacy)", variable=self.use_mp4).grid(row=2, column=1, sticky="w")

        # AI options
        ai_frame = ttk.LabelFrame(root, text="AI Options", padding=10)
        ai_frame.pack(fill="x", padx=10, pady=(0, 5))

        ttk.Checkbutton(
            ai_frame,
            text="Use AI Algorithm 2 (verify image+video match)",
            variable=self.use_ai2,
            command=self._on_ai2_toggle
        ).grid(row=0, column=0, sticky="w")

        self._ai2_modes_frame = ttk.Frame(ai_frame)
        ttk.Radiobutton(
            self._ai2_modes_frame,
            text="Pass all flagged pairs unchanged (all pairs <70% confidence)",
            value=True,
            variable=self.ai2_auto_pass
        ).pack(anchor="w")
        ttk.Radiobutton(
            self._ai2_modes_frame,
            text="Individually verify ambiguous flagged pairs at end (pairs between 40-70% confidence)",
            value=False,
            variable=self.ai2_auto_pass
        ).pack(anchor="w")
        self._ai2_modes_frame.grid(row=1, column=0, sticky="w", pady=(6, 0))
        self._ai2_modes_frame.grid_remove()

        self.btn_start = ttk.Button(root, text="START PROCESSING", state="disabled", command=self.start_thread)
        self.btn_start.pack(pady=10)

        self.logbox = scrolledtext.ScrolledText(root, height=20, state="disabled")
        self.logbox.pack(fill="both", expand=True, padx=10, pady=10)

        self.progress = ttk.Progressbar(root, mode='indeterminate')
        self.progress.pack(fill="x", padx=10, pady=5)

        self.root.after(100, self.process_queue)

    # =========================================================
    # GUI helpers
    # =========================================================

    def _on_ai2_toggle(self):
        if self.use_ai2.get():
            self._ai2_modes_frame.grid()
        else:
            self._ai2_modes_frame.grid_remove()

    def browse_source(self):
        p = filedialog.askdirectory()
        if p:
            self.source_dir.set(p)
            self.check_ready()

    def browse_dest(self):
        p = filedialog.askdirectory()
        if p:
            self.dest_dir.set(p)
            self.check_ready()

    def check_ready(self):
        if self.source_dir.get() and self.dest_dir.get():
            self.btn_start["state"] = "normal"

    def log(self, msg):
        self.logbox.configure(state="normal")
        self.logbox.insert(tk.END, msg + "\n")
        self.logbox.see(tk.END)
        self.logbox.configure(state="disabled")

    def process_queue(self):
        try:
            while True:
                msg = self.msg_queue.get_nowait()
                self.log(msg)
        except queue.Empty:
            pass
        self.root.after(100, self.process_queue)

    def start_thread(self):
        if self.is_running:
            return
        self.is_running = True
        self.btn_start["state"] = "disabled"
        self.progress.start(10)
        threading.Thread(target=self.run).start()

    # =========================================================
    # Verification dialog (AI Algorithm 2 – manual mode)
    # =========================================================

    def _extract_video_frames_for_preview(self, vid_path: Path, num_frames=5):
        """Extract multiple frames from video for slideshow preview."""
        frames = []
        temp_files = []

        try:
            result = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(vid_path)],
                capture_output=True, text=True, check=True
            )
            try:
                duration = float(result.stdout.strip())
            except ValueError:
                duration = 2.0

            for i in range(num_frames):
                position = (i / (num_frames - 1)) * duration if num_frames > 1 else 0

                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                    tmp_path = tmp.name
                    temp_files.append(tmp_path)

                subprocess.run([
                    "ffmpeg", "-y", "-ss", f"{position}", "-i", str(vid_path),
                    "-vframes", "1", "-q:v", "2", tmp_path
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

                if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
                    try:
                        pil_img = Image.open(tmp_path)
                        pil_img.thumbnail((350, 350), Image.Resampling.LANCZOS)
                        frames.append(pil_img)
                    except Exception:
                        pass

        except Exception as e:
            print(f"Frame extraction error: {e}")
            return None, temp_files

        return frames, temp_files

    def _present_verify_dialog(self, img_path: Path, vid_path: Path):
        """Side-by-side verification dialog with video frame slideshow."""
        dialog = tk.Toplevel(self.root)
        dialog.title("Verify Live Photo Pair")
        dialog.geometry("1000x750")
        dialog.transient(self.root)
        dialog.grab_set()

        result = {"combine": False}
        temp_files = []

        ttk.Label(
            dialog,
            text="Possible mismatch detected (40-70% confidence)",
            font=("Helvetica", 12, "bold")
        ).pack(pady=10)

        ttk.Label(
            dialog,
            text=f"Image: {img_path.name}\nVideo: {vid_path.name}",
            font=("Helvetica", 10)
        ).pack(pady=5)

        preview_frame = ttk.Frame(dialog)
        preview_frame.pack(fill="both", expand=True, padx=10, pady=10)

        # Left: static image
        img_frame = ttk.LabelFrame(preview_frame, text="Static Image", padding=10)
        img_frame.pack(side="left", fill="both", expand=True, padx=5)
        img_label = ttk.Label(img_frame)
        img_label.pack()

        try:
            pil_img = Image.open(img_path)
            pil_img = ImageOps.exif_transpose(pil_img)
            pil_img.thumbnail((450, 450), Image.Resampling.LANCZOS)
            photo_img = ImageTk.PhotoImage(pil_img)
            img_label.config(image=photo_img)
            img_label.image = photo_img
        except Exception as e:
            img_label.config(text=f"Cannot preview image:\n{e}")

        # Right: video frames slideshow
        vid_frame = ttk.LabelFrame(preview_frame, text="Video Frames (auto-playing)", padding=10)
        vid_frame.pack(side="right", fill="both", expand=True, padx=5)
        vid_label = ttk.Label(vid_frame, text="Loading preview...")
        vid_label.pack()
        frame_index_label = ttk.Label(vid_frame, text="", font=("Helvetica", 8))
        frame_index_label.pack()

        dialog.update()

        video_frames, temp_files = self._extract_video_frames_for_preview(vid_path, num_frames=5)
        slideshow_state = {"index": 0, "running": True, "photo_refs": []}

        if video_frames:
            for frame in video_frames:
                photo = ImageTk.PhotoImage(frame)
                slideshow_state["photo_refs"].append(photo)

            def update_slideshow():
                if not slideshow_state["running"]:
                    return
                try:
                    if not dialog.winfo_exists():
                        slideshow_state["running"] = False
                        return
                    idx = slideshow_state["index"]
                    photo = slideshow_state["photo_refs"][idx]
                    vid_label.config(image=photo)
                    vid_label.image = photo
                    frame_index_label.config(text=f"Frame {idx + 1} of {len(video_frames)}")
                    slideshow_state["index"] = (idx + 1) % len(video_frames)
                    dialog.after(800, update_slideshow)
                except Exception:
                    slideshow_state["running"] = False

            update_slideshow()
        else:
            vid_label.config(text="Cannot preview video (ffmpeg failed or empty)")

        ttk.Label(
            dialog,
            text="Do these files belong together as a Live Photo?",
            font=("Helvetica", 11, "bold")
        ).pack(pady=15)

        btn_frame = ttk.Frame(dialog)
        btn_frame.pack(pady=10)

        def on_yes():
            result["combine"] = True
            slideshow_state["running"] = False
            dialog.destroy()

        def on_no():
            result["combine"] = False
            slideshow_state["running"] = False
            dialog.destroy()

        def on_close():
            slideshow_state["running"] = False
            result["combine"] = False
            dialog.destroy()

        dialog.protocol("WM_DELETE_WINDOW", on_close)

        ttk.Button(btn_frame, text="✓ YES - Combine them", command=on_yes, width=25).pack(side="left", padx=10)
        ttk.Button(btn_frame, text="✗ NO - Keep separate", command=on_no, width=25).pack(side="right", padx=10)

        dialog.wait_window()

        for temp_file in temp_files:
            try:
                if os.path.exists(temp_file):
                    os.unlink(temp_file)
            except Exception:
                pass

        return result["combine"]

    def _ask_user_sync(self, pair):
        """Run _present_verify_dialog on the main thread and block until the user decides."""
        evt = threading.Event()
        result_container = {}

        def _dialog():
            try:
                res = self._present_verify_dialog(pair[0], pair[1])
            except Exception:
                res = False
            result_container['res'] = res
            evt.set()

        self.root.after(10, _dialog)
        evt.wait()
        return bool(result_container.get('res', False))

    # =========================================================
    # Main processing run
    # =========================================================

    def run(self):
        src_root = Path(self.source_dir.get())
        dst_root = Path(self.dest_dir.get())

        load_model_tf(lambda m: self.msg_queue.put(m))
        load_verifier_model(lambda m: self.msg_queue.put(m))
        self.msg_queue.put(f"Scanning {src_root}...")

        img_exts = set()
        if self.use_heic.get():
            img_exts.update({'.heic', '.HEIC'})
        if self.use_jpg.get():
            img_exts.update({'.jpg', '.JPG', '.jpeg', '.JPEG'})

        vid_exts = set()
        if self.use_mov.get():
            vid_exts.update({'.mov', '.MOV'})
        if self.use_mp4.get():
            vid_exts.update({'.mp4', '.MP4'})

        pairs = {}
        singles = []
        all_files = list(src_root.rglob("*"))
        grouped = {}

        for f in all_files:
            if f.is_file():
                if f.stem not in grouped:
                    grouped[f.stem] = {"img": None, "vid": None, "others": []}
                if f.suffix in img_exts:
                    grouped[f.stem]["img"] = f
                elif f.suffix in vid_exts:
                    grouped[f.stem]["vid"] = f
                else:
                    grouped[f.stem]["others"].append(f)

        valid_pairs = []
        for stem, data in grouped.items():
            if data["img"] and data["vid"]:
                valid_pairs.append(data)
            else:
                if data["img"]:
                    singles.append(data["img"])
                if data["vid"]:
                    singles.append(data["vid"])
            for o in data["others"]:
                singles.append(o)

        self.msg_queue.put(f"Found {len(valid_pairs)} Live Photos.")
        self.msg_queue.put(f"Found {len(singles)} regular files to copy.")

        completed = 0
        total = len(valid_pairs)

        dst_root.mkdir(parents=True, exist_ok=True)
        if valid_pairs:
            max_hint = min(8, max(1, cpu_count() - 1))
            workers = safe_worker_count(max_hint)
            avail = get_available_memory_mb()
            self.msg_queue.put(
                f"Available RAM: {avail} MB; Processing {len(valid_pairs)} Live Photos with {workers} worker(s)..."
            )
            try:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    futures = []
                    for i, pair in enumerate(valid_pairs):
                        self.msg_queue.put(f"Queued Live Photo [{i+1}/{len(valid_pairs)}]: {pair['img'].stem}")
                        futures.append(ex.submit(
                            process_live_pair,
                            pair["img"], pair["vid"], dst_root,
                            lambda m: self.msg_queue.put(m),
                            self.use_ai2.get(), self.ai2_auto_pass.get(), self
                        ))

                    for fut in as_completed(futures):
                        fut.result()
                        completed += 1
                        self.msg_queue.put(f"Completed {completed} / {total} Live Photos")

            except (MemoryError, OSError) as e:
                self.msg_queue.put(
                    f"Low memory or resource error ({e}). Falling back to sequential processing."
                )
                for i, pair in enumerate(valid_pairs):
                    self.msg_queue.put(f"Sequential Live Photo [{i+1}/{len(valid_pairs)}]: {pair['img'].stem}")
                    try:
                        process_live_pair(
                            pair['img'], pair['vid'], dst_root,
                            lambda m: self.msg_queue.put(m),
                            self.use_ai2.get(), self.ai2_auto_pass.get(), self
                        )
                    except Exception as e2:
                        self.msg_queue.put(f"Sequential worker error: {e2}")

        # Manual verification pass for flagged uncertain pairs
        if self.use_ai2.get() and not self.ai2_auto_pass.get() and len(self.misidentified) > 0:
            self.msg_queue.put(f"{len(self.misidentified)} flagged pairs require manual verification...")
            for pair in list(self.misidentified):
                try:
                    combine = self._ask_user_sync(pair)
                    if combine:
                        self.msg_queue.put(f"User chose to combine: {pair[0].stem}")
                        try:
                            process_live_pair(
                                pair[0], pair[1], dst_root,
                                lambda m: self.msg_queue.put(m),
                                False, True, self
                            )
                        except Exception as e:
                            self.msg_queue.put(f"Error processing user-approved pair: {e}")
                    else:
                        timg = dst_root / pair[0].name
                        tv = dst_root / pair[1].name
                        if timg.exists():
                            timg = dst_root / f"{pair[0].stem}_{int(time.time())}{pair[0].suffix}"
                        if tv.exists():
                            tv = dst_root / f"{pair[1].stem}_{int(time.time())}{pair[1].suffix}"
                        copy_unchanged(pair[0], timg, lambda m: self.msg_queue.put(m))
                        copy_unchanged(pair[1], tv, lambda m: self.msg_queue.put(m))
                except Exception as e:
                    self.msg_queue.put(f"Manual verify error: {e}")

        # Stop inference worker now that all processing (including manual) is done
        try:
            # Re-import to get the current global reference
            import src.models as _models
            if _models.inference_worker is not None:
                _models.inference_worker.stop()
        except Exception:
            pass

        self.msg_queue.put("--- Copying other files ---")
        for f in singles:
            target = dst_root / f.name
            if target.exists():
                target = dst_root / f"{f.stem}_{int(time.time())}{f.suffix}"
            copy_unchanged(f, target, lambda m: self.msg_queue.put(m))

        self.msg_queue.put("Done! All tasks finished.")
        self.is_running = False
        self.progress.stop()
