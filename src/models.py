"""Batched inference for the existing Keras models."""

import os
from concurrent.futures import Future
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from time import monotonic

import numpy as np
from numba import njit
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from src.utils import get_available_memory_mb

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", str(max(1, min(4, (os.cpu_count() or 1) // 2))))
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import tensorflow as tf

register_heif_opener()
MODEL_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH_TF = MODEL_ROOT / "ML_algorithm_1/relative_rotation_alignment_model.keras"
IMG_SIZE = (160, 160)
inference_worker = None


@tf.keras.utils.register_keras_serializable()
class RotateLayer(tf.keras.layers.Layer):
    def __init__(self, k=0, **kwargs):
        super().__init__(**kwargs)
        self.k = k

    def call(self, inputs):
        return tf.image.rot90(inputs, k=self.k)

    def get_config(self):
        return {**super().get_config(), "k": self.k}


@tf.keras.utils.register_keras_serializable()
class AbsLayer(tf.keras.layers.Layer):
    def call(self, inputs):
        return tf.abs(inputs)


class InferenceWorker:
    """Coalesce requests from media workers while keeping one model in memory."""

    def __init__(self, model, max_batch):
        memory = get_available_memory_mb()
        self.max_batch = min(max_batch, 2) if memory is not None and memory < 3000 else max_batch
        self.tasks = Queue()
        self.infer = tf.function(
            lambda inputs: model(inputs, training=False),
            input_signature=[[tf.TensorSpec(item.shape, item.dtype) for item in model.inputs]],
        )
        Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            batch = [self.tasks.get()]
            deadline = monotonic() + 0.004
            while len(batch) < self.max_batch:
                try:
                    batch.append(self.tasks.get(timeout=max(0, deadline - monotonic())))
                except Empty:
                    break
            try:
                inputs = [np.stack(items) for items in zip(*(values for values, _ in batch))]
                predictions = self.infer(inputs).numpy()
                for (_, future), prediction in zip(batch, predictions, strict=True):
                    future.set_result(prediction)
            except Exception as error:
                for _, future in batch:
                    if not future.done():
                        future.set_exception(error)

    def predict(self, *inputs):
        future = Future()
        self.tasks.put((inputs, future))
        return future.result()


def load_model_tf(logger):
    global inference_worker
    if inference_worker is not None:
        return
    try:
        model = tf.keras.models.load_model(
            MODEL_PATH_TF, custom_objects={"RotateLayer": RotateLayer, "AbsLayer": AbsLayer},
            compile=False,
        )
        inference_worker = InferenceWorker(model, max_batch=8)
        logger("Orientation model ready.")
    except Exception as error:
        logger(f"Orientation model unavailable. Using pixel comparison. {error}")


@njit(nogil=True)
def normalize_pixels(pixels):
    """Normalize into one float32 allocation and release the GIL for other workers."""
    result = np.empty(pixels.shape, dtype=np.float32)
    source = pixels.ravel()
    target = result.ravel()
    for index in range(source.size):
        target[index] = np.float32(source[index]) / np.float32(255)
    return result


@njit(nogil=True)
def pixel_rotation(ref, check):
    """Compare all rotations of square RGB inputs without temporary arrays."""
    size, _, channels = ref.shape
    scores = np.zeros(4, dtype=np.float32)
    for y in range(size):
        for x in range(size):
            for channel in range(channels):
                expected = ref[y, x, channel]
                scores[0] += abs(expected - check[y, x, channel])
                scores[1] += abs(expected - check[x, size - 1 - y, channel])
                scores[2] += abs(expected - check[size - 1 - y, size - 1 - x, channel])
                scores[3] += abs(expected - check[size - 1 - x, y, channel])
    return np.argmin(scores)


def load_pixels(path, size, resample, *, orient=False):
    with Image.open(path) as image:
        if orient:
            image = ImageOps.exif_transpose(image)
        rgb = image.convert("RGB").resize(size, resample)
        return normalize_pixels(np.asarray(rgb))


def get_correction_rotation_class(ref_path, check_path, logger):
    ref = load_pixels(ref_path, IMG_SIZE, Image.Resampling.BICUBIC, orient=True)
    check = load_pixels(check_path, IMG_SIZE, Image.Resampling.BICUBIC)
    if inference_worker is not None:
        try:
            probabilities = inference_worker.predict(ref, check)
            if np.max(probabilities) >= 0.90:
                return int(np.argmax(probabilities))
        except Exception as error:
            logger(f"Orientation inference failed. Using pixel comparison. {error}")
    return int(pixel_rotation(ref, check))
