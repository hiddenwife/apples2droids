"""
AI Algorithm 1: orientation correction model.
Handles TensorFlow model loading and batched inference.
"""

import os
import queue
import threading
import time
from multiprocessing import cpu_count

from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    print("WARNING: 'pillow-heif' not installed. AI may fail on HEIC files.")
    print("Run: pip install pillow-heif")

try:
    import torch
    HAS_PT = True
except Exception:
    HAS_PT = False

model_pt = None

# ================= TENSORFLOW & GPU SETUP =================
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

HAS_TF = False
try:
    import tensorflow as tf
    import numpy as np
    from tensorflow.keras.layers import Layer
    from tensorflow.keras.utils import register_keras_serializable

    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"GPU Acceleration Enabled: {len(gpus)} device(s)")
        except RuntimeError as e:
            print(f"GPU Config Error: {e}. Continuing on CPU/Fallback.")
    else:
        print("No GPU detected. Running on CPU (this is fine).")

    HAS_TF = True
except ImportError:
    print("TensorFlow not found.")

# ================= CONSTANTS =================
MODEL_PATH_TF = "ML_algorithm_1/relative_rotation_alignment_model.keras"
IMG_SIZE = (160, 160)

from src.utils import get_available_memory_mb, MIN_MEM_FOR_MODEL


# ================= CUSTOM KERAS LAYERS =================

if HAS_TF:
    @register_keras_serializable()
    class RotateLayer(tf.keras.layers.Layer):
        def __init__(self, k=0, **kwargs):
            super().__init__(**kwargs)
            self.k = k

        def call(self, inputs):
            return tf.image.rot90(inputs, k=self.k)

        def get_config(self):
            cfg = super().get_config()
            cfg["k"] = self.k
            return cfg

    @register_keras_serializable()
    class AbsLayer(tf.keras.layers.Layer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)

        def call(self, inputs):
            return tf.abs(inputs)
else:
    RotateLayer = None
    AbsLayer = None


# ================= INFERENCE WORKER =================

model_tf = None
inference_worker = None


class InferenceWorker:
    def __init__(self, model, max_batch=8, timeout=0.04, confidence_thresh=0.90):
        self.model = model
        self.max_batch = max_batch
        self.timeout = timeout
        self.confidence_thresh = confidence_thresh
        try:
            mem = get_available_memory_mb()
            if mem is not None:
                if mem < 3000:
                    self.max_batch = min(self.max_batch, 2)
                elif mem < 6000:
                    self.max_batch = min(self.max_batch, 4)
        except Exception:
            pass

        self.tasks = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        while not self._stop.is_set():
            batch = []
            try:
                task = self.tasks.get(timeout=self.timeout)
                batch.append(task)
            except queue.Empty:
                continue

            while len(batch) < self.max_batch:
                try:
                    task = self.tasks.get_nowait()
                    batch.append(task)
                except queue.Empty:
                    break

            try:
                refs = np.concatenate([t.ref for t in batch], axis=0)
                checks = np.concatenate([t.check for t in batch], axis=0)
                preds = self.model.predict([refs, checks], verbose=0)
                for i, t in enumerate(batch):
                    probs = preds[i]
                    cls = int(np.argmax(probs))
                    max_prob = float(np.max(probs))

                    if max_prob < self.confidence_thresh:
                        try:
                            check_arr = np.squeeze(t.check)
                            ref_arr = np.squeeze(t.ref)
                            diffs = [np.mean(np.abs(ref_arr - np.rot90(check_arr, k=k))) for k in range(4)]
                            det_cls = int(np.argmin(diffs))
                            t.result = det_cls
                        except Exception:
                            t.result = cls
                    else:
                        t.result = cls

                    t.event.set()
            except Exception:
                for t in batch:
                    try:
                        check_arr = np.squeeze(t.check)
                        ref_arr = np.squeeze(t.ref)
                        diffs = [np.mean(np.abs(ref_arr - np.rot90(check_arr, k=k))) for k in range(4)]
                        t.result = int(np.argmin(diffs))
                    except Exception:
                        t.result = 0
                    t.event.set()

    def predict(self, ref, check):
        if self._stop.is_set():
            return 0
        task = type('T', (), {})()
        task.ref = ref
        task.check = check
        task.event = threading.Event()
        task.result = None
        self.tasks.put(task)
        task.event.wait()
        return int(task.result) if task.result is not None else 0

    def stop(self):
        self._stop.set()
        try:
            while not self.tasks.empty():
                self.tasks.get_nowait()
        except Exception:
            pass
        self._thread.join(timeout=1.0)


# ================= MODEL LOADING =================

def load_model_tf(logger):
    global model_tf, inference_worker
    if not HAS_TF:
        logger("TensorFlow not available. Attempting PyTorch fallback.")
        if HAS_PT:
            load_model_pt(logger)
        else:
            logger("Neither TensorFlow nor PyTorch available for AI inference.")
        return

    mem_avail = get_available_memory_mb()
    if mem_avail is not None and mem_avail < MIN_MEM_FOR_MODEL:
        logger(f"Warning: low available memory ({mem_avail} MB). Attempting to load the AI model nonetheless.")

    if not os.path.exists(MODEL_PATH_TF):
        logger(f"Model file '{MODEL_PATH_TF}' not found. AI skipped.")
        return

    try:
        logger("Loading AI Model...")
        try:
            intra = max(1, min(4, cpu_count() // 2))
            inter = 1
            tf.config.threading.set_intra_op_parallelism_threads(intra)
            tf.config.threading.set_inter_op_parallelism_threads(inter)
            logger(f"TF threads: intra={intra}, inter={inter}")
        except Exception:
            pass

        model_tf = tf.keras.models.load_model(
            MODEL_PATH_TF,
            custom_objects={"RotateLayer": RotateLayer, "AbsLayer": AbsLayer}
        )
        inference_worker = InferenceWorker(model_tf)
        logger("AI Model Ready.")
    except Exception as e:
        logger(f"Model Load Failed: {e}")
        if HAS_PT:
            try:
                load_model_pt(logger)
            except Exception as e2:
                logger(f"PyTorch fallback also failed: {e2}")


def load_model_pt(logger):
    global model_pt
    if not HAS_PT:
        logger("PyTorch not available on this system.")
        return
    path = "relative_rotation_alignment_model_pt.pth"
    if not os.path.exists(path):
        logger(f"PyTorch model file '{path}' not found.")
        return
    try:
        import train_pt as train_pt_module
        model = train_pt_module.RotationClassifier()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.load_state_dict(torch.load(path, map_location=device))
        model.to(device)
        model.eval()
        model_pt = model
        logger("PyTorch model ready.")
    except Exception as e:
        logger(f"Failed to load PyTorch model: {e}")


# ================= IMAGE LOADING & INFERENCE =================

def safe_load_image_with_exif(path):
    """Load image and apply EXIF orientation (for viewing correctness)."""
    for attempt in range(3):
        try:
            if not os.path.exists(path) or os.path.getsize(path) == 0:
                time.sleep(0.2)
                continue

            with Image.open(path) as pil_img:
                pil_img = ImageOps.exif_transpose(pil_img)
                pil_img = pil_img.convert('RGB')
                pil_img = pil_img.resize(IMG_SIZE, Image.BICUBIC)
                arr = (np.asarray(pil_img, dtype=np.float32) / 255.0)

            return np.expand_dims(arr, axis=0)
        except Exception:
            time.sleep(0.2)
    return None


def get_correction_rotation_class(ref_path, check_path):
    """
    Returns rotation class (0-3) where:
    - 0 = no change needed
    - 1 = rotate 90° CCW needed
    - 2 = rotate 180° needed
    - 3 = rotate 270° CCW needed
    """
    arr_ref = safe_load_image_with_exif(ref_path)
    if arr_ref is None:
        print(f"   [AI Fail] Could not read reference: {os.path.basename(ref_path)}")
        return 0

    arr_check = safe_load_image_with_exif(check_path)
    if arr_check is None:
        print(f"   [AI Fail] Could not read check file: {os.path.basename(check_path)}")
        return 0

    cls = None
    # Try TF inference first
    try:
        if model_tf is not None:
            if inference_worker is not None:
                cls = inference_worker.predict(arr_ref, arr_check)
            else:
                preds = model_tf.predict([arr_ref, arr_check], verbose=0)
                cls = int(np.argmax(preds))
    except Exception as e:
        print(f"   [AI Error] TF inference failed: {e}")

    # PyTorch fallback
    if cls is None and HAS_PT and model_pt is None:
        try:
            load_model_pt(lambda m: print(m))
        except Exception:
            pass

    if cls is None and model_pt is not None:
        try:
            ref = torch.from_numpy(np.transpose(arr_ref[0], (2, 0, 1))).unsqueeze(0).float()
            chk = torch.from_numpy(np.transpose(arr_check[0], (2, 0, 1))).unsqueeze(0).float()
            device = next(model_pt.parameters()).device
            ref = ref.to(device)
            chk = chk.to(device)
            model_pt.eval()
            with torch.no_grad():
                out = model_pt(ref, chk)
                cls = int(torch.argmax(out, dim=1).item())
        except Exception as e:
            print(f"   [AI Error] PT inference failed: {e}")

    # Deterministic fallback
    if cls is None:
        try:
            ref_arr = np.squeeze(arr_ref)
            check_arr = np.squeeze(arr_check)
            diffs = [np.mean(np.abs(ref_arr - np.rot90(check_arr, k=k))) for k in range(4)]
            cls = int(np.argmin(diffs))
        except Exception:
            cls = 0

    return int(cls) if cls is not None else 0
