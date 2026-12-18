"""Convert the trained Keras model to TFLite for the Raspberry Pi and verify it.

    python -m anc.export --model models/anc_cnn.keras --out models/anc_cnn.tflite --quant int8
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from .config import ANCConfig
from . import data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/anc_cnn.keras")
    p.add_argument("--out", default="models/anc_cnn.tflite")
    p.add_argument("--quant", choices=["none", "dynamic", "float16", "int8"], default="int8")
    p.add_argument("--rep-clips", type=int, default=40, help="clips used for int8 calibration")
    p.add_argument("--speech-dir")
    p.add_argument("--noise-dir")
    a = p.parse_args(argv)

    import tensorflow as tf
    from .predictor import KerasPredictor, TFLitePredictor

    cfg = ANCConfig()
    model = tf.keras.models.load_model(a.model, compile=False)
    speech = data.find_audio(a.speech_dir) if a.speech_dir else None
    noise = data.find_noise_by_class(a.noise_dir) if a.noise_dir else None
    rep = data.build_dataset(cfg, a.rep_clips, 10, np.random.default_rng(777), 3.0, speech, noise, verbose=False)["X"]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if a.quant != "none":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    if a.quant == "float16":
        conv.target_spec.supported_types = [tf.float16]
    if a.quant == "int8":
        def rep_ds():
            for w in rep[:300]:
                yield [w[None].astype(np.float32)]
        conv.representative_dataset = rep_ds
    with open(a.out, "wb") as f:
        f.write(conv.convert())
    print(f"wrote {a.out}")

    # ---- parity + latency check on held-out windows ----
    test = data.build_dataset(cfg, 10, 10, np.random.default_rng(4242), 3.0, speech, noise, verbose=False)["X"].astype(np.float32)
    kp, tp = KerasPredictor(a.model), TFLitePredictor(a.out, cfg.n_bands)
    d_spp, agree = [], []
    for w in test:
        s1, c1 = kp.predict(w)
        s2, c2 = tp.predict(w)
        d_spp.append(np.abs(s1 - s2).mean())
        agree.append(int(np.argmax(c1) == np.argmax(c2)))
    t0 = time.perf_counter()
    for w in test[:50]:
        tp.predict(w)
    ms = 1000 * (time.perf_counter() - t0) / 50
    print(f"keras vs tflite: mean|spp diff|={np.mean(d_spp):.4f}  class agreement={np.mean(agree):.1%}")
    print(f"tflite inference on this machine: {ms:.2f} ms/frame (hop budget: {cfg.hop_ms:.1f} ms) "
          f"-> re-measure on the Pi; use --infer-every 2 if it exceeds the hop")


if __name__ == "__main__":
    main()
