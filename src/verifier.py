"""Sample clip frames in memory and verify pairs with the trained model."""

import math
import subprocess

import numpy as np
from PIL import Image

from ML_algorithm_2 import custom_layers  # Registers the serialized Keras layers.
from src.models import InferenceWorker, MODEL_ROOT, load_pixels, normalize_pixels, tf

VERIFIER_MODEL_PATH = MODEL_ROOT / "ML_algorithm_2/live_photo_verifier_model.keras"
VERIFIER_IMG_SIZE = (224, 224)
VERIFIER_SAMPLE_POSITIONS = (0.25, 0.5, 0.75)
verifier_worker = None
expected_frames = len(VERIFIER_SAMPLE_POSITIONS)


def sample_video_frames(path, positions, size, *, letterbox=False):
    """Decode a clip once and return uint8 RGB frames in display order."""
    duration = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path,
    ], stderr=subprocess.PIPE))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Video duration is unavailable")
    targets = [min(max(duration * position, 0.1), max(0, duration - 0.1))
               for position in positions]
    select = "+".join(
        f"gte(t,{time:.6f})*(isnan(prev_selected_t)+lt(prev_selected_t,{time:.6f}))"
        for time in targets
    )
    width, height = size
    scale = f"scale={width}:{height}:flags=neighbor"
    if letterbox:
        scale = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
        )
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", path,
        "-map", "0:v:0", "-filter_threads", "1", "-vf",
        f"setpts=PTS-STARTPTS,select='{select}',{scale},format=rgb24",
        "-frames:v", str(len(positions)), "-vsync", "0",
        "-threads", "1", "-f", "rawvideo", "pipe:1",
    ], stderr=subprocess.PIPE)
    if not raw:
        raise ValueError("No video frames could be sampled")
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)


def load_verifier_model(logger):
    global verifier_worker, expected_frames
    if verifier_worker is not None:
        return
    try:
        model = tf.keras.models.load_model(VERIFIER_MODEL_PATH, compile=False)
        expected_frames = int(model.inputs[1].shape[1])
        verifier_worker = InferenceWorker(model, max_batch=4)
        logger("Pair verifier ready.")
    except Exception as error:
        logger(f"Pair verifier unavailable: {error}")


def verify_pair(still_path, video_path, logger):
    if verifier_worker is None:
        return "verifier_unavailable", 0.0
    try:
        still = load_pixels(still_path, VERIFIER_IMG_SIZE, Image.Resampling.NEAREST)
        frames = sample_video_frames(video_path, VERIFIER_SAMPLE_POSITIONS, VERIFIER_IMG_SIZE)
        if len(frames) != expected_frames:
            # Preserve the trained verifier's runtime convention of cycling the samples.
            frames = frames[np.arange(expected_frames) % len(frames)]
        probability = float(verifier_worker.predict(still, normalize_pixels(frames)).item())
        if not math.isfinite(probability):
            raise ValueError("Invalid prediction")
        if probability >= 0.70:
            return "match", probability
        if probability < 0.40:
            return "mismatch", probability
        return "uncertain", probability
    except Exception as error:
        logger(f"Could not verify {still_path.name}: {error}")
        return "verifier_unavailable", 0.0
