"""Prepare clips the same way as the verifier's training data."""

import json
import math
import subprocess
from io import BytesIO

import numpy as np
from PIL import Image

from ML_algorithm_2 import custom_layers  # Registers the serialized Keras layers.
from src.models import InferenceWorker, MODEL_ROOT, normalize_pixels, tf

VERIFIER_MODEL_PATH = MODEL_ROOT / "ML_algorithm_2/live_photo_verifier_model.keras"
VERIFIER_IMG_SIZE = (224, 224)
verifier_worker = None
expected_frames = 7


def media_error(error):
    if isinstance(error, subprocess.CalledProcessError) and error.stderr:
        return error.stderr.decode(errors="replace").strip()
    return str(error)


def _sample_filter(path, count):
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=nb_frames,duration:format=duration", "-of", "json", path,
    ], stderr=subprocess.PIPE))
    if not probe.get("streams"):
        raise ValueError("No video stream found")
    stream = probe["streams"][0]
    frame_count = stream.get("nb_frames", "")
    if str(frame_count).isdigit() and int(frame_count) > 0:
        # Match training: evenly spaced frame indices, including first and last.
        indices = np.linspace(0, int(frame_count) - 1, count, dtype=np.int64)
        return "select='" + "+".join(f"eq(n,{index})" for index in np.unique(indices)) + "'"

    for value in (stream.get("duration"), probe.get("format", {}).get("duration")):
        try:
            duration = float(value)
        except (ValueError, TypeError):
            continue
        if math.isfinite(duration) and duration > 0:
            # Leave room for the final frame when only the container duration is available.
            end = max(0, duration - min(0.12, duration / count))
            targets = np.linspace(0, end, count)
            select = "+".join(
                f"gte(t,{time:.6f})*(isnan(prev_selected_t)+lt(prev_selected_t,{time:.6f}))"
                for time in targets
            )
            return f"setpts=PTS-STARTPTS,select='{select}'"

    # Clips without timing metadata still have decodable frames.
    return "null"


def sample_video_frames(path, count, size, *, letterbox=False):
    """Decode and sample real frames in one pass, without intermediate files."""
    width, height = size
    sample = _sample_filter(path, count)
    scale = f"scale={width}:{height}:flags=lanczos"
    if letterbox:
        # Pad packed RGB to avoid YUV chroma-alignment problems on portrait clips.
        scale += (f":force_original_aspect_ratio=decrease,setsar=1,format=rgb24,"
                  f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2")
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", path,
        "-map", "0:v:0", "-filter_threads", "1",
        "-vf", f"{sample},{scale},format=rgb24",
        "-frames:v", str(count), "-fps_mode", "passthrough",
        "-c:v", "rawvideo", "-threads:v", "1", "-f", "rawvideo", "pipe:1",
    ], stderr=subprocess.PIPE)
    if not raw:
        raise ValueError("No video frames could be sampled")
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)


def load_verifier_model(logger):
    global verifier_worker, expected_frames
    if verifier_worker is not None:
        return True
    try:
        model = tf.keras.models.load_model(VERIFIER_MODEL_PATH, compile=False)
        expected_frames = int(model.inputs[1].shape[1])
        verifier_worker = InferenceWorker(model, max_batch=4)
        logger("Pair verifier ready.")
        return True
    except Exception as error:
        logger(f"Pair verifier unavailable: {error}")
        return False


def _training_pixels(image):
    """Reproduce the quality-80 RGB thumbnails used to train the saved model."""
    with BytesIO() as thumbnail:
        image.save(thumbnail, "JPEG", quality=80)
        thumbnail.seek(0)
        with Image.open(thumbnail) as pixels:
            return np.asarray(pixels)


def verify_pair(still_path, video_path, logger):
    """Return the match probability, or None when the pair cannot be scored."""
    if verifier_worker is None:
        return None
    try:
        with Image.open(still_path) as image:
            still = image.convert("RGB").resize(VERIFIER_IMG_SIZE, Image.Resampling.LANCZOS)
        frames = sample_video_frames(video_path, expected_frames, VERIFIER_IMG_SIZE)
        inputs = np.stack([_training_pixels(Image.fromarray(frame)) for frame in frames])
        if len(inputs) < expected_frames:
            # Very short clips may have fewer actual frames than the model takes.
            inputs = inputs[np.linspace(0, len(inputs) - 1, expected_frames, dtype=np.int64)]
        probability = float(verifier_worker.predict(
            normalize_pixels(_training_pixels(still)), normalize_pixels(inputs)
        ).item())
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Invalid prediction")
        return probability
    except Exception as error:
        logger(f"Could not verify {still_path.name} + {video_path.name}: {media_error(error)}")
        return None
