"""CNN back-ends used by the engine: Keras (dev machine) or TFLite (Raspberry Pi)."""

from __future__ import annotations

import os

import numpy as np


class Predictor:
    """predict(window[T, F, 2]) -> (spp[n_bands] in [0,1], cls[3] probabilities)."""

    def predict(self, window: np.ndarray):  # pragma: no cover - interface
        raise NotImplementedError


class KerasPredictor(Predictor):
    def __init__(self, path: str):
        import tensorflow as tf
        self.model = tf.keras.models.load_model(path, compile=False)
        # Calling the model directly is much faster than .predict() for batch size 1.
        self._fn = tf.function(lambda x: self.model(x, training=False))

    def predict(self, window):
        out = self._fn(window[None].astype(np.float32))
        if isinstance(out, dict):
            spp, cls = out["spp"], out["cls"]
        else:
            spp, cls = out
        return np.asarray(spp)[0], np.asarray(cls)[0]


class TFLitePredictor(Predictor):
    def __init__(self, path: str, n_bands: int = 20, threads: int = 2):
        try:  # lightweight runtime on the Pi
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
        self.it = Interpreter(model_path=path, num_threads=threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        outs = self.it.get_output_details()
        self.spp_idx = next(o["index"] for o in outs if o["shape"][-1] == n_bands)
        self.cls_idx = next(o["index"] for o in outs if o["shape"][-1] != n_bands)

    def predict(self, window):
        x = window[None].astype(np.float32)
        if self.inp["dtype"] != np.float32:  # fully-quantised input
            scale, zp = self.inp["quantization"]
            x = np.clip(np.round(x / scale + zp), np.iinfo(self.inp["dtype"]).min,
                        np.iinfo(self.inp["dtype"]).max).astype(self.inp["dtype"])
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        return self.it.get_tensor(self.spp_idx)[0].copy(), self.it.get_tensor(self.cls_idx)[0].copy()


def load_predictor(path: str | None, n_bands: int = 20, threads: int = 2):
    """None -> classical (no-ML) fallback inside the engine."""
    if not path:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if path.endswith(".tflite"):
        return TFLitePredictor(path, n_bands=n_bands, threads=threads)
    return KerasPredictor(path)
