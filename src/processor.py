"""Convert media and publish completed outputs with the source dates."""

import ctypes
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from src.models import get_correction_rotation_class, load_model_tf


class _AttrList(ctypes.Structure):
    _fields_ = [
        ("bitmapcount", ctypes.c_uint16), ("reserved", ctypes.c_uint16),
        ("commonattr", ctypes.c_uint32), ("volattr", ctypes.c_uint32),
        ("dirattr", ctypes.c_uint32), ("fileattr", ctypes.c_uint32),
        ("forkattr", ctypes.c_uint32),
    ]


class _Timespec(ctypes.Structure):
    _fields_ = [("seconds", ctypes.c_long), ("nanoseconds", ctypes.c_long)]


if sys.platform == "darwin":
    _libc = ctypes.CDLL(None, use_errno=True)
    _setattrlist = _libc.setattrlist
    _setattrlist.argtypes = [
        ctypes.c_char_p, ctypes.POINTER(_AttrList), ctypes.POINTER(_Timespec),
        ctypes.c_size_t, ctypes.c_ulong,
    ]
    _rename_exclusive = _libc.renamex_np
    _rename_exclusive.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]


def _birthtime_ns(stat):
    # Python 3.12+ exposes the full precision of the native timestamp.
    birthtime = getattr(stat, "st_birthtime_ns", None)
    return birthtime if birthtime is not None else round(stat.st_birthtime * 1_000_000_000)


def _verify_birthtime(path, source):
    if _birthtime_ns(path.stat()) != _birthtime_ns(source):
        raise OSError(f"Destination did not retain Date Created for {path.name}")


def preserve_file_times(source, destination):
    """Restore filesystem times after all writes, including Finder Date Created."""
    os.utime(destination, ns=(source.st_atime_ns, source.st_mtime_ns))
    if sys.platform == "darwin":
        if _birthtime_ns(destination.stat()) == _birthtime_ns(source):
            return
        attributes = _AttrList(5, 0, 0x00000200)  # ATTR_CMN_CRTIME
        timestamp = _Timespec(*divmod(_birthtime_ns(source), 1_000_000_000))
        if _setattrlist(os.fsencode(destination), ctypes.byref(attributes),
                        ctypes.byref(timestamp), ctypes.sizeof(timestamp), 0):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), destination)
        _verify_birthtime(destination, source)


def publish_media(staged, target, source_stat):
    """Publish an already complete file without replacing a prior output."""
    index = 0
    while True:
        candidate = target if index == 0 else target.with_stem(f"{target.stem}_{index}")
        try:
            if sys.platform == "darwin":
                # RENAME_EXCL works on macOS volumes that lack hard links.
                if _rename_exclusive(os.fsencode(staged), os.fsencode(candidate), 0x00000004):
                    error = ctypes.get_errno()
                    raise OSError(error, os.strerror(error), candidate)
            elif sys.platform == "win32":
                staged.rename(candidate)  # Windows rename fails if the target exists.
            else:
                os.link(staged, candidate)
        except FileExistsError:
            index += 1
            continue
        if sys.platform == "darwin":
            try:
                _verify_birthtime(candidate, source_stat)
            except OSError:
                candidate.unlink()
                raise
        return candidate


def copy_unchanged(src: Path, dst: Path, logger):
    try:
        source_stat = src.stat()
        with TemporaryDirectory(dir=dst.parent) as directory:
            staged = Path(directory) / dst.name
            if sys.platform == "darwin":
                # Native cp preserves extended attributes and resource forks.
                subprocess.run(["/bin/cp", "-p", src, staged], check=True, capture_output=True, text=True)
            else:
                shutil.copy2(src, staged)
            preserve_file_times(source_stat, staged)
            final = publish_media(staged, dst, source_stat)
        logger(f"Copied: {final.name}")
        return True
    except (OSError, subprocess.CalledProcessError) as error:
        logger(f"Copy failed for {src.name}: {getattr(error, 'stderr', None) or error}")
        return False


def convert_image(src, dst, logger):
    """Use the image decoder's orientation and only infer it on fallback."""
    try:
        with Image.open(src) as image:
            photo = ImageOps.exif_transpose(image)
            save_as_jpeg(photo, dst)
        return
    except (OSError, ValueError):
        subprocess.run([
            "ffmpeg", "-nostdin", "-y", "-v", "error", "-threads", "1", "-i", src,
            "-frames:v", "1", "-threads", "1", dst,
        ], check=True, capture_output=True, text=True)

    # A fallback decoder can interpret the source orientation differently.
    load_model_tf(logger)
    try:
        rotation = get_correction_rotation_class(src, dst, logger)
    except (OSError, ValueError) as error:
        logger(f"Could not compare orientations for {src.name}: {error}")
        return
    if rotation:
        with Image.open(dst) as image:
            corrected = image.rotate(rotation * 90, expand=True)
        save_as_jpeg(corrected, dst)


def save_as_jpeg(image, destination):
    # Retain the source profile when it describes the encoded RGB pixels.
    profile = image.info.get("icc_profile") if image.mode == "RGB" else None
    image.convert("RGB").save(destination, "JPEG", quality=95, subsampling=0, icc_profile=profile)


def transcode_or_copy_video(src, dst):
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name",
        "-of", "json", src,
    ], check=True, capture_output=True)
    codecs = {}
    for stream in json.loads(probe.stdout)["streams"]:
        codecs.setdefault(stream.get("codec_type"), stream.get("codec_name"))
    video_args = ["-c:v", "copy"] if codecs.get("video") == "h264" else [
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-threads", "1",
    ]
    subprocess.run([
        "ffmpeg", "-nostdin", "-y", "-v", "error", "-threads", "1", "-i", src,
        "-map", "0:v:0", "-map", "0:a:0?", "-map_metadata", "0", *video_args,
        "-c:a", "copy" if codecs.get("audio") == "aac" else "aac",
        "-movflags", "+faststart+use_metadata_tags", dst,
    ], check=True, capture_output=True, text=True)


def write_motion_metadata(source, jpeg, video_length):
    # MicroVideoOffset is measured back from EOF. Both the legacy and current
    # Google tags refer to the same bytes, added after ExifTool exits.
    directory = (
        "[{Item={Mime=image/jpeg,Semantic=Primary,Length=0,Padding=0}},"
        f"{{Item={{Mime=video/mp4,Semantic=MotionPhoto,Length={video_length}}}}}]"
    )
    subprocess.run([
        "exiftool", "-overwrite_original", "-TagsFromFile", source, "-all:all",
        "--Orientation", "--Rotation", "--RotationMatrix", "--ICC_Profile",
        "--ExifImageWidth", "--ExifImageHeight", "--ThumbnailImage", "--PreviewImage",
        "--XMP-GCamera:all", "--XMP-GContainer:all",
        "-IFD0:Orientation#=1", "-XMP-GCamera:MicroVideo=1",
        "-XMP-GCamera:MicroVideoVersion=1", f"-XMP-GCamera:MicroVideoOffset={video_length}",
        "-XMP-GCamera:MicroVideoPresentationTimestampUs=-1",
        "-XMP-GCamera:MotionPhoto=1", "-XMP-GCamera:MotionPhotoVersion=1",
        "-XMP-GCamera:MotionPhotoPresentationTimestampUs=-1",
        f"-XMP-GContainer:ContainerDirectory={directory}", jpeg,
    ], check=True, capture_output=True, text=True)


def process_live_pair(img_path: Path, vid_path: Path, out_dir: Path, logger):
    try:
        source_stat = img_path.stat()
        with TemporaryDirectory(dir=out_dir) as directory:
            jpeg = Path(directory) / "motion.jpg"
            video = Path(directory) / "motion.mp4"
            convert_image(img_path, jpeg, logger)
            transcode_or_copy_video(vid_path, video)
            write_motion_metadata(img_path, jpeg, video.stat().st_size)
            with jpeg.open("ab") as output, video.open("rb") as clip:
                shutil.copyfileobj(clip, output, 1024 * 1024)

            preserve_file_times(source_stat, jpeg)
            final = publish_media(jpeg, out_dir / img_path.with_suffix(".jpg").name, source_stat)
        logger(f"Saved: {final.name}")
        return True
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        logger(f"Merge failed for {img_path.name}: {getattr(error, 'stderr', None) or error}")
        return False
