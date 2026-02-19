"""
AI Algorithm 2: Live Photo pair verification model.
Confirms that an image + video pair are genuinely a matching Live Photo duo.
"""

import os
import subprocess
import tempfile

VERIFIER_MODEL_PATH = "ML_algorithm_2/live_photo_verifier_model.keras"
VERIFIER_IMG_SIZE = (224, 224)
VERIFIER_SAMPLE_POS = [0.25, 0.5, 0.75]

verifier_model = None

try:
    import numpy as np
    from tensorflow.keras.preprocessing.image import load_img, img_to_array
    HAS_TF_VERIFIER = True
except ImportError:
    HAS_TF_VERIFIER = False


def get_video_duration(path: str):
    try:
        out = subprocess.check_output([
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path)
        ], stderr=subprocess.DEVNULL)
        return float(out.decode().strip())
    except Exception:
        return None


def sample_video_frames(video_path: str, positions, needed_count: int):
    """Extract frames from video at relative positions (0.0–1.0). Returns list of file paths."""
    dur = get_video_duration(video_path)
    if dur is None:
        return []

    tmp_files = []
    for p in positions:
        t = max(0.1, min(dur - 0.1, dur * float(p)))
        tfp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        tfp.close()
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(t),
            "-i", str(video_path),
            "-frames:v", "1",
            "-q:v", "2",
            tfp.name
        ]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            tmp_files.append(tfp.name)
        except Exception:
            try:
                os.unlink(tfp.name)
            except Exception:
                pass

    # Pad to needed_count by duplicating nearest frames
    if tmp_files and len(tmp_files) < needed_count:
        i = 0
        while len(tmp_files) < needed_count:
            tmp_files.append(tmp_files[i % len(tmp_files)])
            i += 1

    return tmp_files


def load_verifier_model(logger):
    global verifier_model
    if verifier_model is not None:
        return
    try:
        if not HAS_TF_VERIFIER:
            logger("Verifier: TensorFlow not available, verifier skipped.")
            return
        if not os.path.exists(VERIFIER_MODEL_PATH):
            logger(f"Verifier model '{VERIFIER_MODEL_PATH}' not found. Skipping AI-algo-2.")
            return
        import tensorflow as tf
        logger("Loading verifier model (AI algorithm 2)...")
        verifier_model = tf.keras.models.load_model(VERIFIER_MODEL_PATH)
        logger("Verifier model ready.")
    except Exception as e:
        logger(f"Failed to load verifier model: {e}")


def verify_pair(still_path: str, video_path: str, logger, sample_positions=VERIFIER_SAMPLE_POS):
    """
    Return (status, confidence) tuple where:
    - status: "match" (prob >= 0.70), "uncertain" (0.40 <= prob < 0.70), or "mismatch" (prob < 0.40)
    - confidence: 0.0–1.0 probability
    """
    global verifier_model
    if verifier_model is None:
        return ("verifier_unavailable", 0.0)

    try:
        # Determine model's expected frame count
        try:
            frames_input_shape = verifier_model.input[1].shape
            expected_frames = int(frames_input_shape[1]) if frames_input_shape[1] is not None else len(sample_positions)
        except Exception:
            expected_frames = len(sample_positions)

        tmp_frames = sample_video_frames(video_path, sample_positions, expected_frames)
        if not tmp_frames:
            logger("Verifier: could not sample frames from video; assuming match.")
            return ("match", 1.0)

        # Load still image
        still = load_img(still_path, target_size=VERIFIER_IMG_SIZE)
        still = img_to_array(still) / 255.0
        still = np.expand_dims(still, axis=0)

        frame_imgs = []
        for f in tmp_frames[:expected_frames]:
            img = load_img(f, target_size=VERIFIER_IMG_SIZE)
            img = img_to_array(img) / 255.0
            frame_imgs.append(img)

        # Pad if needed
        while len(frame_imgs) < expected_frames:
            frame_imgs.append(frame_imgs[-1])

        frames_arr = np.expand_dims(np.stack(frame_imgs, axis=0), axis=0)

        preds = verifier_model.predict([still, frames_arr], verbose=0)
        prob = float(preds.reshape(-1)[0])

        # Cleanup temporary frame files
        for f in set(tmp_frames):
            try:
                os.unlink(f)
            except Exception:
                pass

        if prob >= 0.70:
            status = "match"
        elif prob < 0.40:
            status = "mismatch"
        else:
            status = "uncertain"

        return (status, prob)
    except Exception as e:
        logger(f"Verifier error: {e} — allowing pair by default")
        return ("match", 1.0)
