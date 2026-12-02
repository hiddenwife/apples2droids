"""
GUI: Apples2DroidsApp
Tkinter front-end for browsing input/output folders, configuring options,
and driving the Live Photo conversion pipeline.
"""

import itertools
import os
import queue
import subprocess
import shutil
import threading
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

from PIL import Image, ImageOps, ImageTk

from src.processor import copy_unchanged, process_live_pair
from src.utils import safe_worker_count
from src.verifier import load_verifier_model, sample_video_frames, verify_pair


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
        self.review_all = tk.BooleanVar(value=True)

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
            command=self._update_review_options
        ).grid(row=0, column=0, sticky="w")

        self._ai2_modes_frame = ttk.Frame(ai_frame)
        ttk.Radiobutton(
            self._ai2_modes_frame,
            text="Keep flagged and unverified pairs separate",
            value=True,
            variable=self.ai2_auto_pass
        ).pack(anchor="w")
        ttk.Radiobutton(
            self._ai2_modes_frame,
            text="Review ambiguous and unverified pairs before merging",
            value=False,
            variable=self.ai2_auto_pass
        ).pack(anchor="w")
        self._ai2_modes_frame.grid(row=2, column=0, sticky="w", pady=(6, 0))
        ttk.Checkbutton(
            ai_frame,
            text="Review every candidate pair before merging",
            variable=self.review_all,
            command=self._update_review_options,
        ).grid(row=1, column=0, sticky="w")
        self._update_review_options()

        self.btn_start = ttk.Button(root, text="START PROCESSING", state="disabled", command=self.start_thread)
        self.btn_start.pack(pady=10)

        self.logbox = scrolledtext.ScrolledText(root, height=20, state="disabled")
        self.logbox.pack(fill="both", expand=True, padx=10, pady=10)

        self.progress = ttk.Progressbar(root, mode='indeterminate')
        self.progress.pack(fill="x", padx=10, pady=5)

        for variable in (self.source_dir, self.dest_dir):
            variable.trace_add("write", self.check_ready)
        self.root.after(80, self.process_queue)

    # =========================================================
    # GUI helpers
    # =========================================================

    def _update_review_options(self):
        if self.use_ai2.get() and not self.review_all.get():
            self._ai2_modes_frame.grid()
        else:
            self._ai2_modes_frame.grid_remove()

    def browse_source(self):
        p = filedialog.askdirectory()
        if p:
            self.source_dir.set(p)

    def browse_dest(self):
        p = filedialog.askdirectory()
        if p:
            self.dest_dir.set(p)

    def check_ready(self, *_):
        ready = self.source_dir.get().strip() and self.dest_dir.get().strip() and not self.is_running
        self.btn_start["state"] = "normal" if ready else "disabled"

    def log(self, msg):
        self.logbox.configure(state="normal")
        self.logbox.insert(tk.END, msg + "\n")
        self.logbox.see(tk.END)
        self.logbox.configure(state="disabled")

    def process_queue(self):
        messages = []
        for _ in range(200):
            try:
                item = self.msg_queue.get_nowait()
            except queue.Empty:
                break
            if callable(item):
                item()
            else:
                messages.append(item)
        if messages:
            self.log("\n".join(messages))
        self.root.after(80, self.process_queue)

    def start_thread(self):
        if self.is_running:
            return
        source = Path(self.source_dir.get().strip()).expanduser().resolve()
        destination = Path(self.dest_dir.get().strip()).expanduser().resolve()
        if not source.is_dir() or destination == source or source in destination.parents:
            messagebox.showerror("Check folders", "Choose an existing source and an output outside it.")
            return

        img_exts = ({".heic"} if self.use_heic.get() else set()) | (
            {".jpg", ".jpeg"} if self.use_jpg.get() else set())
        vid_exts = ({".mov"} if self.use_mov.get() else set()) | (
            {".mp4"} if self.use_mp4.get() else set())
        options = (self.use_ai2.get(), self.ai2_auto_pass.get(), self.review_all.get())
        self.is_running = True
        self.check_ready()
        self.progress.start(10)
        threading.Thread(
            target=self.run, args=(source, destination, img_exts, vid_exts, options), daemon=True
        ).start()

    @staticmethod
    def _preview_pair(pair):
        image_path, video_path = pair
        try:
            with Image.open(image_path) as source:
                still = ImageOps.exif_transpose(source).convert("RGB")
                still.thumbnail((160, 92))
        except (OSError, ValueError):
            still = None
        try:
            frames = sample_video_frames(video_path, (0.2, 0.5, 0.8), (112, 84), letterbox=True)
            strip = Image.new("RGB", (len(frames) * 112, 84))
            for index, frame in enumerate(frames):
                strip.paste(Image.fromarray(frame), (index * 112, 0))
        except (OSError, ValueError, subprocess.SubprocessError):
            strip = None
        return still, strip

    def _review_pairs(self, candidates, finish):
        """Present every candidate in one window with bounded, asynchronous previews."""
        dialog = tk.Toplevel(self.root)
        dialog.title("Review Live Photo pairs")
        dialog.transient(self.root)
        dialog.grab_set()
        page_size = 5
        page = 0
        selections = [tk.BooleanVar(dialog, value=True) for _ in candidates]
        preview_pool = ThreadPoolExecutor(max_workers=3)
        pending = []
        poll_id = None
        ttk.Label(dialog, text="Uncheck Merge to keep a pair as two separate files.").pack(pady=(10, 0))
        rows = ttk.Frame(dialog, padding=10)
        rows.pack(fill="both", expand=True)
        footer = ttk.Frame(dialog, padding=10)
        footer.pack(fill="x")

        def poll_previews():
            nonlocal poll_id
            for job in pending[:]:
                future, labels = job
                if not future.done():
                    continue
                pending.remove(job)
                images = future.result()
                for image, label in zip(images, labels, strict=True):
                    if image is None:
                        label.configure(text="Preview unavailable")
                    else:
                        label.image = ImageTk.PhotoImage(image, master=dialog)
                        label.configure(image=label.image, text="")
            poll_id = dialog.after(35, poll_previews) if pending else None

        def clear_previews():
            nonlocal poll_id
            if poll_id is not None:
                dialog.after_cancel(poll_id)
                poll_id = None
            for future, _ in pending:
                future.cancel()
            pending.clear()

        def show_page(change=0):
            nonlocal page
            clear_previews()
            page += change
            for child in rows.winfo_children():
                child.destroy()
            first = page * page_size
            stop = min(first + page_size, len(candidates))
            status.configure(text=f"Pairs {first + 1}–{stop} of {len(candidates)}")
            previous.configure(state="normal" if first else "disabled")
            next_page.configure(state="normal" if stop < len(candidates) else "disabled")

            for row, index in enumerate(range(first, stop)):
                pair, confidence = candidates[index]
                still = ttk.Label(rows, text="Loading still…", anchor="center", width=23)
                video = ttk.Label(rows, text="Loading video frames…", anchor="center", width=46)
                still.grid(row=2 * row, column=0, padx=5, sticky="nsew")
                video.grid(row=2 * row, column=1, padx=5, sticky="nsew")
                rows.rowconfigure(2 * row, minsize=94)
                ttk.Label(rows, text=pair[0].name, wraplength=165).grid(row=2 * row + 1, column=0)
                ttk.Label(rows, text=pair[1].name, wraplength=330).grid(row=2 * row + 1, column=1)
                ttk.Checkbutton(rows, text="Merge", variable=selections[index]).grid(
                    row=2 * row, column=2, padx=8)
                if confidence is not None:
                    ttk.Label(rows, text=f"AI match {confidence:.0%}").grid(row=2 * row + 1, column=2)
                pending.append((preview_pool.submit(self._preview_pair, pair), (still, video)))
            for row in range(stop - first, page_size):
                rows.rowconfigure(2 * row, minsize=0)
            poll_previews()

        def close(apply_choices):
            choices = [selection.get() for selection in selections] if apply_choices else [False] * len(candidates)
            clear_previews()
            preview_pool.shutdown(wait=False, cancel_futures=True)
            dialog.destroy()
            finish(choices)

        previous = ttk.Button(footer, text="Previous", command=lambda: show_page(-1))
        previous.pack(side="left")
        next_page = ttk.Button(footer, text="Next", command=lambda: show_page(1))
        next_page.pack(side="left")
        status = ttk.Label(footer)
        status.pack(side="left", padx=10)
        ttk.Button(footer, text="Apply choices", command=lambda: close(True)).pack(side="right")
        ttk.Button(footer, text="Keep reviewed pairs separate", command=lambda: close(False)).pack(
            side="right", padx=8)
        dialog.protocol("WM_DELETE_WINDOW", lambda: close(False))
        show_page()

    @staticmethod
    def _scan(source, img_exts, vid_exts):
        groups = {}
        singles = []
        for path in sorted(source.rglob("*")):
            if not path.is_file():
                continue
            extension = path.suffix.lower()
            if extension not in img_exts and extension not in vid_exts:
                singles.append(path)
                continue
            # An iCloud export can contain identical names in different folders.
            images, videos = groups.setdefault((path.parent, path.stem), ([], []))
            (images if extension in img_exts else videos).append(path)
        pairs = []
        for images, videos in groups.values():
            if len(images) == len(videos) == 1:
                pairs.append((images[0], videos[0]))
            else:
                singles.extend(images)
                singles.extend(videos)
        return pairs, singles

    def run(self, source, destination, img_exts, vid_exts, options):
        logger = self.msg_queue.put
        use_ai2, auto_pass, review_all = options
        try:
            logger(f"Scanning {source}…")
            pairs, singles = self._scan(source, img_exts, vid_exts)
            logger(f"Found {len(pairs)} candidate pairs and {len(singles)} individual files.")
            missing = [tool for tool in ("ffmpeg", "ffprobe", "exiftool") if not shutil.which(tool)]
            if pairs and missing:
                raise OSError("Install " + ", ".join(missing) + " and add them to PATH to merge pairs.")
            destination.mkdir(parents=True, exist_ok=True)
            workers = safe_worker_count(min(8, max(1, (os.cpu_count() or 1) - 1)))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                approved = []
                review = []
                if use_ai2 and pairs:
                    logger(f"Checking {len(pairs)} pairs with the AI verifier…")
                    load_verifier_model(logger)

                    def classify(pair):
                        return verify_pair(*pair, logger)

                    statuses = executor.map(classify, pairs)
                else:
                    statuses = itertools.repeat(("match", None), len(pairs))

                for pair, (status, confidence) in zip(pairs, statuses, strict=True):
                    unverified = status == "verifier_unavailable"
                    if review_all or (not auto_pass and (status == "uncertain" or unverified)):
                        review.append((pair, None if unverified else confidence))
                    elif status == "match":
                        approved.append(pair)
                    else:
                        singles.extend(pair)

                if review:
                    logger(f"Review {len(review)} pairs before processing starts.")
                    response = queue.Queue(maxsize=1)

                    def request_review():
                        try:
                            self._review_pairs(review, response.put)
                        except tk.TclError as error:
                            logger(f"Review window unavailable: {error}")
                            response.put([False] * len(review))

                    logger(request_review)
                    for (pair, _), merge in zip(review, response.get(), strict=True):
                        if merge:
                            approved.append(pair)
                        else:
                            singles.extend(pair)

                logger(f"Processing {len(approved)} approved pairs and {len(singles)} individual files.")

                def merge_pair(pair):
                    if process_live_pair(*pair, destination, logger):
                        return True, 0
                    logger(f"Keeping originals separate for {pair[0].name}.")
                    return False, sum(copy_file(path) for path in pair)

                def copy_file(path):
                    return copy_unchanged(path, destination / path.name, logger)

                merge_results = executor.map(merge_pair, approved)
                copy_results = executor.map(copy_file, singles)
                merged = fallback_files = 0
                for success, kept_separate in merge_results:
                    merged += success
                    fallback_files += kept_separate
                copied = sum(copy_results)
            logger(f"Finished. Merged {merged}/{len(approved)} pairs and copied "
                   f"{copied}/{len(singles)} individual files.")
            if merged != len(approved):
                logger(f"Copied {fallback_files}/{2 * (len(approved) - merged)} originals after failed merges.")
        except Exception as error:
            logger(f"Processing failed: {error}")
        finally:
            logger(self._finish_run)

    def _finish_run(self):
        self.is_running = False
        self.progress.stop()
        self.check_ready()
