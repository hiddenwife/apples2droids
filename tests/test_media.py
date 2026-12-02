"""Regression checks for native file dates and Motion Photo metadata."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps

from src import models, verifier
from src.processor import copy_unchanged, preserve_file_times, process_live_pair


def command(*args):
    return subprocess.run(args, check=True, capture_output=True).stdout


@unittest.skipUnless(all(shutil.which(name) for name in ("exiftool", "ffmpeg", "ffprobe")),
                     "Media regression checks require ExifTool and FFmpeg")
class TestMedia(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.source = Path(workspace.name)
        self.output = self.source / "output"
        self.output.mkdir()
        self.still = self.source / "still.jpg"
        self.clip = self.source / "still.mov"
        Image.new("RGB", (160, 96), "orange").save(self.still)
        command(
            "exiftool", "-overwrite_original", "-IFD0:Orientation#=6",
            "-EXIF:DateTimeOriginal=2011:02:03 04:05:06", "-EXIF:OffsetTimeOriginal=-05:00",
            "-EXIF:SubSecTimeOriginal=123", "-EXIF:CreateDate=2011:02:03 04:05:07",
            "-XMP-xmp:CreateDate=2011:02:03 04:05:08-05:00", self.still,
        )
        command(
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x96:rate=12",
            "-f", "lavfi", "-i", "sine=frequency=660", "-t", "2", "-c:v", "libx264",
            "-threads", "1", "-c:a", "aac", "-metadata", "creation_time=2011-02-03T09:05:09Z", self.clip,
        )
        for index, path in enumerate((self.still, self.clip)):
            mtime = 1_420_000_000_123_456_789 + index * 1_000_000_000
            if sys.platform == "darwin":
                preserve_file_times(SimpleNamespace(
                    st_atime_ns=mtime, st_mtime_ns=mtime,
                    st_birthtime_ns=1_300_000_000_123_456_789 + index * 1_000_000_000,
                ), path)
                command("xattr", "-w", "com.apples2droids.test", "sample value", path)
            else:
                os.utime(path, ns=(mtime, mtime))
        self.logs = []

    def assert_dates(self, source, output):
        self.assertEqual(source.stat().st_mtime_ns, output.stat().st_mtime_ns)
        if sys.platform == "darwin":
            self.assertEqual(source.stat().st_birthtime_ns, output.stat().st_birthtime_ns)

    def test_unchanged_copy_retains_bytes_and_dates(self):
        for source in (self.still, self.clip):
            output = self.output / source.name
            self.assertTrue(copy_unchanged(source, output, self.logs.append), self.logs)
            self.assertEqual(source.read_bytes(), output.read_bytes())
            self.assert_dates(source, output)
            if sys.platform == "darwin":
                self.assertEqual(command("xattr", "-p", "com.apples2droids.test", output).strip(), b"sample value")

    def test_parallel_copies_keep_existing_file(self):
        destination = self.output / self.still.name
        destination.write_bytes(b"existing file")
        with ThreadPoolExecutor(max_workers=3) as executor:
            copies = [executor.submit(copy_unchanged, self.still, destination, self.logs.append) for _ in range(3)]
            self.assertTrue(all(copy.result() for copy in copies), self.logs)
        self.assertEqual(destination.read_bytes(), b"existing file")
        self.assertEqual(len(list(self.output.iterdir())), 4)

    def test_merge_retains_dates_and_playable_video_after_orientation_change(self):
        self.assertTrue(process_live_pair(self.still, self.clip, self.output, self.logs.append), self.logs)
        output = self.output / self.still.name
        self.assert_dates(self.still, output)
        embedded = json.loads(command(
            "exiftool", "-G1", "-n", "-j", "-DateTimeOriginal", "-CreateDate",
            "-OffsetTimeOriginal", "-SubSecTimeOriginal", "-Orientation", "-MotionPhoto",
            "-MicroVideoOffset", "-DirectoryItemLength", output,
        ))[0]
        self.assertEqual(embedded["ExifIFD:DateTimeOriginal"], "2011:02:03 04:05:06")
        self.assertEqual(embedded["ExifIFD:CreateDate"], "2011:02:03 04:05:07")
        self.assertEqual(embedded["ExifIFD:OffsetTimeOriginal"], "-05:00")
        self.assertEqual(embedded["ExifIFD:SubSecTimeOriginal"], 123)
        self.assertEqual(embedded["XMP-xmp:CreateDate"], "2011:02:03 04:05:08-05:00")
        self.assertEqual(embedded["IFD0:Orientation"], 1)
        self.assertEqual(embedded["XMP-GCamera:MotionPhoto"], 1)
        video_length = embedded["XMP-GCamera:MicroVideoOffset"]
        self.assertEqual(embedded["XMP-GContainer:DirectoryItemLength"], [0, video_length])
        with Image.open(output) as image:
            self.assertEqual(image.size, (96, 160))
        video = self.output / "embedded.mp4"
        video.write_bytes(output.read_bytes()[-video_length:])
        probe = json.loads(command("ffprobe", "-v", "error", "-show_streams", "-show_format",
                                   "-of", "json", video))
        self.assertEqual([stream["codec_name"] for stream in probe["streams"]], ["h264", "aac"])
        self.assertEqual(probe["format"]["tags"]["creation_time"], "2011-02-03T09:05:09.000000Z")

    def test_heic_capture_date_survives_conversion(self):
        heic = self.source / "still.heic"
        Image.new("RGB", (96, 160), "orange").save(heic)
        command("exiftool", "-overwrite_original", "-EXIF:DateTimeOriginal=2011:02:03 04:05:06", heic)
        self.assertTrue(process_live_pair(heic, self.clip, self.output, self.logs.append), self.logs)
        output = self.output / "still.jpg"
        self.assert_dates(heic, output)
        date = command("exiftool", "-s3", "-EXIF:DateTimeOriginal", output)
        self.assertEqual(date.strip(), b"2011:02:03 04:05:06")

    def test_failing_to_restore_dates_does_not_publish_output(self):
        with patch("src.processor.preserve_file_times", side_effect=OSError("timestamp rejected")):
            self.assertFalse(copy_unchanged(self.still, self.output / self.still.name, self.logs.append))
            self.assertFalse(process_live_pair(self.still, self.clip, self.output, self.logs.append))
        self.assertFalse(list(self.output.iterdir()))
        self.assertTrue(all("timestamp rejected" in message for message in self.logs))

    def test_real_models_and_memory_only_frame_sampler(self):
        models.load_model_tf(self.logs.append)
        verifier.load_verifier_model(self.logs.append)
        self.assertIsNotNone(models.inference_worker, self.logs)
        self.assertIsNotNone(verifier.verifier_worker, self.logs)
        array = np.zeros((160, 160, 3), dtype=np.float32)
        self.assertEqual(models.inference_worker.predict(array, array).shape, (4,))
        frames = verifier.sample_video_frames(self.clip, 7, (224, 224))
        self.assertEqual(frames.shape, (7, 224, 224, 3))
        self.assertEqual(frames.dtype, np.uint8)
        self.assertGreater(np.count_nonzero(frames[0] != frames[1]), 0)
        confidence = verifier.verify_pair(self.still, self.clip, self.logs.append)
        self.assertIsNotNone(confidence, self.logs)
        self.assertTrue(0 <= confidence <= 1)

    def test_verifier_scores_a_matching_still_and_portrait_clip(self):
        still = self.source / "matching still.jpg"
        clip = self.source / "portrait clip.mov"
        wrong = self.source / "different.jpg"
        with Image.open(models.MODEL_ROOT / "docs/logo.jpeg") as image:
            portrait = ImageOps.fit(image.convert("RGB"), (240, 320))
        portrait.save(still)
        ImageOps.invert(portrait).save(wrong)
        command("ffmpeg", "-v", "error", "-loop", "1", "-i", still, "-t", "1",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "1", clip)

        self.assertTrue(verifier.load_verifier_model(self.logs.append), self.logs)
        valid_score = verifier.verify_pair(still, clip, self.logs.append)
        mismatch_score = verifier.verify_pair(wrong, clip, self.logs.append)
        self.assertIsNotNone(valid_score, self.logs)
        self.assertIsNotNone(mismatch_score, self.logs)
        self.assertGreater(valid_score, 0.70, self.logs)
        self.assertGreater(valid_score, mismatch_score, self.logs)

        frames = verifier.sample_video_frames(clip, 8, (200, 112), letterbox=True)
        self.assertEqual(frames.shape, (8, 112, 200, 3))
        self.assertGreater(np.count_nonzero(frames[:, :, 85:115]), 0)
        self.assertFalse(np.any(frames[:, :, :25]))

    def test_numba_rotation_matches_numpy(self):
        rgb = np.random.default_rng(5).integers(0, 256, (16, 16, 3), dtype=np.uint8)
        original = models.normalize_pixels(rgb)
        self.assertEqual(original.dtype, np.float32)
        np.testing.assert_array_equal(original, rgb.astype(np.float32) / np.float32(255))
        for k in range(4):
            rotated = np.ascontiguousarray(np.rot90(original, k))
            self.assertEqual(models.pixel_rotation(rotated, original), k)
