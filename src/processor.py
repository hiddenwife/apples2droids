"""
Core processing logic: converting, transcoding, merging, and orientation correction.
"""

import shutil
import subprocess
import time
from pathlib import Path

from PIL import Image

from src.utils import run_silent
from src.models import get_correction_rotation_class
from src.verifier import verify_pair


def convert_image(src: Path, dst: Path) -> bool:
    """Convert image (e.g. HEIC) to JPEG. Falls back to ffmpeg if heif-convert is unavailable."""
    if shutil.which("heif-convert"):
        if run_silent(["heif-convert", str(src), str(dst)]):
            return True
    return run_silent(["ffmpeg", "-y", "-i", str(src), str(dst)])


def probe_video_codec(path: Path):
    try:
        out = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path)
        ], stderr=subprocess.DEVNULL)
        codec = out.decode().strip().splitlines()[0] if out else None
        return codec
    except Exception:
        return None


def transcode_or_copy_video(src: Path, dst: Path, logger) -> bool:
    codec = probe_video_codec(src)
    if codec == "h264":
        logger(f"   Video codec h264 detected - remuxing (fast)")
        return run_silent(["ffmpeg", "-y", "-i", str(src), "-c:v", "copy", "-an", str(dst)])

    logger("   Transcoding video (may take a moment)")
    return run_silent([
        "ffmpeg", "-y", "-i", str(src),
        "-c:v", "libx264", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", "-an", "-threads", "1", str(dst)
    ])


def rotate_pixels_in_place(filepath, rotation_class, logger) -> bool:
    """
    Rotate image pixels in-place and reset EXIF orientation to 1.
    rotation_class: 1=90° CCW, 2=180°, 3=270° CCW
    """
    if rotation_class == 0:
        return True

    angle_map = {1: 90, 2: 180, 3: 270}
    angle = angle_map.get(rotation_class)
    if angle is None:
        return False

    try:
        with Image.open(filepath) as img:
            img = img.convert("RGB")
            img = img.rotate(angle, expand=True)
            img.save(filepath, "JPEG", quality=95, subsampling=0)

        # Force EXIF orientation to 1 (upright) after pixel rotation
        run_silent([
            "exiftool", "-overwrite_original",
            "-Orientation=1",
            "-IFD0:Orientation=1",
            "-EXIF:Orientation=1",
            filepath
        ])

        logger(f"   ✓ Pixels rotated {angle}° and Orientation reset to 1")
        return True
    except Exception as e:
        logger(f"   ⚠ Pixel rotation failed: {e}")
        return False


def copy_unchanged(src: Path, dst: Path, logger):
    try:
        shutil.copy2(src, dst)
        logger(f"Copied: {src.name}")
    except Exception as e:
        logger(f"Copy Fail: {src.name}")


def process_live_pair(
    img_path: Path,
    vid_path: Path,
    out_dir: Path,
    logger,
    ai2_enabled=False,
    ai2_auto_pass=True,
    app=None
):
    """
    Two-stage processing pipeline:
    1. Convert → transcode → merge → copy metadata (via exiftool)
    2. AI orientation check → fix pixels if mismatched
    """
    tmp_jpg = out_dir / (img_path.stem + ".tmp.jpg")
    tmp_mp4 = out_dir / (img_path.stem + ".tmp.mp4")
    final_path = out_dir / (img_path.stem + ".jpg")

    try:
        # ========== AI ALGORITHM 2: Pair Verification ==========
        if ai2_enabled:
            try:
                logger("   Verifying still/video match (AI-2)...")
                status, confidence = verify_pair(str(img_path), str(vid_path), logger)

                if status == "verifier_unavailable":
                    logger("   Verifier model not loaded — skipping AI-2 pre-check.")

                elif status == "mismatch":
                    logger(f"   ⚠ MISMATCH DETECTED (<40%): {img_path.name} + {vid_path.name}")
                    logger(f"   ⚠ NOT merging these files (strong semantic mismatch)")
                    tgt_img = out_dir / img_path.name
                    tgt_vid = out_dir / vid_path.name
                    if tgt_img.exists():
                        tgt_img = out_dir / f"{img_path.stem}_{int(time.time())}{img_path.suffix}"
                    if tgt_vid.exists():
                        tgt_vid = out_dir / f"{vid_path.stem}_{int(time.time())}{vid_path.suffix}"
                    try:
                        shutil.copy2(img_path, tgt_img)
                        shutil.copy2(vid_path, tgt_vid)
                        logger(f"   ✓ Files copied unchanged to output.")
                    except Exception as e:
                        logger(f"   Copy failed: {e}")
                    return

                elif status == "uncertain":
                    logger(f"   ⚠ UNCERTAIN (40-70%): {img_path.name} + {vid_path.name}")
                    if ai2_auto_pass:
                        logger(f"   ⚠ Auto-skip: not merging due to ambiguity")
                        tgt_img = out_dir / img_path.name
                        tgt_vid = out_dir / vid_path.name
                        if tgt_img.exists():
                            tgt_img = out_dir / f"{img_path.stem}_{int(time.time())}{img_path.suffix}"
                        if tgt_vid.exists():
                            tgt_vid = out_dir / f"{vid_path.stem}_{int(time.time())}{vid_path.suffix}"
                        try:
                            shutil.copy2(img_path, tgt_img)
                            shutil.copy2(vid_path, tgt_vid)
                            logger(f"   ✓ Files copied unchanged to output.")
                        except Exception as e:
                            logger(f"   Copy failed: {e}")
                        return
                    else:
                        if app is not None:
                            app.misidentified.append((img_path, vid_path))
                            logger(f"   ✓ Registered for manual verification (will prompt at end)")
                        else:
                            logger("   Manual verification requested but app context missing — skipping pair")
                        return

                else:
                    # Confident match (≥70%)
                    logger(f"   AI-2 match confidence: {confidence:.1%}")
                    logger(f"   ✓ CONFIDENT MATCH (≥70%): {img_path.name} + {vid_path.name} - proceeding.")

            except Exception as e:
                logger(f"   Verifier check failed: {e} — continuing")

        # ========== STAGE 1: Convert, Merge, Metadata ==========

        if not convert_image(img_path, tmp_jpg):
            logger(f"Conversion failed: {img_path.name}")
            return

        if not transcode_or_copy_video(vid_path, tmp_mp4, logger):
            logger(f"Video processing failed: {vid_path.name}")
            return

        # Merge image + video bytes into a .part file (atomic write)
        final_tmp = out_dir / (img_path.stem + ".jpg.part")
        with open(final_tmp, "wb") as f:
            with open(tmp_jpg, "rb") as j:
                shutil.copyfileobj(j, f)
            with open(tmp_mp4, "rb") as m:
                shutil.copyfileobj(m, f)

        # Copy metadata from original image via exiftool
        video_offset = final_tmp.stat().st_size - tmp_mp4.stat().st_size
        logger(f"   Copying metadata from original...")
        run_silent([
            "exiftool", "-overwrite_original",
            "-TagsFromFile", str(img_path),
            "-all:all",
            "--Orientation",
            "--Rotation",
            "--RotationMatrix",
            "--IFD0:Orientation",
            "--EXIF:Orientation",
            "-Orientation=1",
            f"-XMP-GCamera:MicroVideoOffset={video_offset}",
            str(final_tmp)
        ])

        # Atomic rename to final output path
        try:
            if final_path.exists():
                timestamp = int(time.time())
                final_path = out_dir / f"{img_path.stem}_{timestamp}.jpg"
            final_tmp.rename(final_path)
            logger(f"Saved (stage 1): {final_path.name}")
        except Exception as e:
            logger(f"Rename failed: {e}")
            return

        # ========== STAGE 2: AI Orientation Verification & Fix ==========

        time.sleep(0.1)  # Allow filesystem to flush

        logger(f"   AI checking orientation...")
        try:
            rotation_class = get_correction_rotation_class(str(img_path), str(final_path))
            logger(f"   AI detected rotation class: {rotation_class}")

            if rotation_class != 0:
                logger(f"   ⚠ Orientation mismatch detected - fixing (PIXELS)...")
                rotate_pixels_in_place(final_path, rotation_class, logger)
            else:
                logger(f"   ✓ Orientation correct")

        except Exception as e:
            logger(f"   AI verification failed: {e} - leaving as-is")

    except Exception as e:
        logger(f"Error {img_path.name}: {e}")
    finally:
        if tmp_jpg.exists():
            tmp_jpg.unlink()
        if tmp_mp4.exists():
            tmp_mp4.unlink()
