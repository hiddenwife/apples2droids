"""
GUI: Apples2DroidsApp
Tkinter front-end for browsing input/output folders, configuring options,
and driving the Live Photo conversion pipeline.
"""

import os
import queue
import shutil
import subprocess
import threading
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

from PIL import Image, ImageOps, ImageTk

from src.processor import copy_unchanged, process_live_pair
from src.utils import safe_worker_count
from src.verifier import load_verifier_model, media_error, sample_video_frames, verify_pair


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
        self.review_ambiguous = tk.BooleanVar(value=True)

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

        review = ttk.LabelFrame(root, text="Pair verification", padding=10)
        review.pack(fill="x", padx=10, pady=(0, 5))
        ttk.Checkbutton(
            review, text="Review ambiguous pairs (40–70%)", variable=self.review_ambiguous,
        ).pack(anchor="w")

        self.btn_start = ttk.Button(root, text="START PROCESSING", state="disabled", command=self.start_thread)
        self.btn_start.pack(pady=10)

        self.logbox = scrolledtext.ScrolledText(root, height=20, state="disabled")
        self.logbox.pack(fill="both", expand=True, padx=10, pady=10)

        self.progress = ttk.Progressbar(root, mode='indeterminate')
        self.progress.pack(fill="x", padx=10, pady=5)

        for variable in (self.source_dir, self.dest_dir):
            variable.trace_add("write", self.check_ready)
        self.queue_poll = self.root.after(80, self.process_queue)
        self.root.bind("<Destroy>", self._cancel_queue_poll, add="+")

    # =========================================================
    # GUI helpers
    # =========================================================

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
        self.queue_poll = self.root.after(80, self.process_queue)

    def _cancel_queue_poll(self, event):
        if event.widget is self.root:
            self.root.after_cancel(self.queue_poll)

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
        review_ambiguous = self.review_ambiguous.get()
        self.is_running = True
        self.check_ready()
        self.progress.start(10)
        threading.Thread(
            target=self.run, args=(source, destination, img_exts, vid_exts, review_ambiguous), daemon=True
        ).start()

    def _preview_pair(self, pair):
        image_path, video_path = pair
        try:
            with Image.open(image_path) as source:
                still = ImageOps.exif_transpose(source).convert("RGB")
                still.thumbnail((190, 105))
        except (OSError, ValueError) as error:
            self.msg_queue.put(f"Could not preview {image_path.name}: {error}")
            still = None
        try:
            frames = sample_video_frames(video_path, 8, (200, 112), letterbox=True)
            return still, [Image.fromarray(frame) for frame in frames]
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.msg_queue.put(f"Could not preview {video_path.name}: {media_error(error)}")
            return still, []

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
        animation_id = None
        playing = {}
        ttk.Label(dialog, text="Uncheck Merge to keep a pair as two separate files.").pack(pady=(10, 0))
        rows = ttk.Frame(dialog, padding=10)
        rows.pack(fill="both", expand=True)
        rows.columnconfigure(0, minsize=200)
        rows.columnconfigure(1, minsize=210)
        footer = ttk.Frame(dialog, padding=10)
        footer.pack(fill="x")

        def poll_previews():
            nonlocal poll_id
            for job in pending[:]:
                future, labels = job
                if not future.done():
                    continue
                pending.remove(job)
                still, frames = future.result()
                still_label, video_label = labels
                if still is None:
                    still_label.configure(text="Image preview unavailable")
                else:
                    still_label.image = ImageTk.PhotoImage(still, master=dialog)
                    still_label.configure(image=still_label.image, text="")
                if frames:
                    images = [ImageTk.PhotoImage(frame, master=dialog) for frame in frames]
                    video_label.configure(image=images[0], text="")
                    playing[video_label] = (images, 0)
                else:
                    video_label.configure(text="Video preview unavailable")
            poll_id = dialog.after(35, poll_previews) if pending else None

        def animate():
            nonlocal animation_id
            for label, (images, place) in playing.items():
                place = (place + 1) % len(images)
                label.configure(image=images[place])
                playing[label] = (images, place)
            animation_id = dialog.after(280, animate)

        def clear_previews():
            nonlocal poll_id
            if poll_id is not None:
                dialog.after_cancel(poll_id)
                poll_id = None
            for future, _ in pending:
                future.cancel()
            pending.clear()
            playing.clear()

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
                still = ttk.Label(rows, text="Loading still…", anchor="center")
                video = ttk.Label(rows, text="Loading video…", anchor="center")
                still.grid(row=2 * row, column=0, padx=5, sticky="nsew")
                video.grid(row=2 * row, column=1, padx=5, sticky="nsew")
                rows.rowconfigure(2 * row, minsize=113)
                ttk.Label(rows, text=pair[0].name, wraplength=165).grid(row=2 * row + 1, column=0)
                ttk.Label(rows, text=pair[1].name, wraplength=330).grid(row=2 * row + 1, column=1)
                ttk.Checkbutton(rows, text="Merge", variable=selections[index]).grid(
                    row=2 * row, column=2, padx=8)
                ttk.Label(rows, text=f"AI match {confidence:.1%}").grid(row=2 * row + 1, column=2)
                pending.append((preview_pool.submit(self._preview_pair, pair), (still, video)))
            for row in range(stop - first, page_size):
                rows.rowconfigure(2 * row, minsize=0)
            poll_previews()

        def close(apply_choices):
            choices = [selection.get() for selection in selections] if apply_choices else [False] * len(candidates)
            clear_previews()
            dialog.after_cancel(animation_id)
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
        animate()

    @staticmethod
    def _scan(source, img_exts, vid_exts):
        groups = {}
        singles = []
        for path in sorted(source.rglob("*")):
            if path.name == ".DS_Store" or not path.is_file():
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

    def run(self, source, destination, img_exts, vid_exts, review_ambiguous):
        logger = self.msg_queue.put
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
                scores = {}
                if pairs:
                    logger(f"Scoring all {len(pairs)} pairs before review or merging…")
                    if not load_verifier_model(logger):
                        raise RuntimeError("Pair verifier could not start. No media was written.")

                    def score_pair(pair):
                        return verify_pair(*pair, logger)

                    for pair, score in zip(pairs, executor.map(score_pair, pairs), strict=True):
                        scores[pair] = score
                        if len(scores) % 50 == 0:
                            logger(f"Scored {len(scores)} of {len(pairs)} pairs.")

                approved = []
                review = []
                ambiguous = mismatched = unverified = 0
                for pair, score in scores.items():
                    if score is None:
                        unverified += 1
                        singles.extend(pair)
                    elif score < 0.40:
                        mismatched += 1
                        singles.extend(pair)
                        logger(f"Low match score ({score:.2%}). Queued both files for copying: "
                               f"{pair[0]} and {pair[1].name}.")
                    elif score > 0.70:
                        approved.append(pair)
                    else:
                        ambiguous += 1
                        if review_ambiguous:
                            review.append((pair, score))
                        else:
                            singles.extend(pair)
                if pairs:
                    logger(f"Scored {len(approved)} matches, {ambiguous} ambiguous, "
                           f"{mismatched} mismatched, and {unverified} unverified. "
                           "Both originals from each mismatched or unverified pair will be copied separately.")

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
