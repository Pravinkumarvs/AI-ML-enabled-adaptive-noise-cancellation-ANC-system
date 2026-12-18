"""Train the CNN.

    python -m anc.train --out models/anc_cnn.keras                       # synthetic bootstrap
    python -m anc.train --speech-dir data/speech --noise-dir data/noise  # real data (recommended)
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .config import ANCConfig
from . import data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="models/anc_cnn.keras")
    p.add_argument("--speech-dir", help="folder of clean speech wav/flac (LibriSpeech, VCTK...)")
    p.add_argument("--noise-dir", help="noise folder; sub-folders stationary/ non_stationary/ impulsive/ give class labels")
    p.add_argument("--clips", type=int, default=600, help="training clips (3 s each)")
    p.add_argument("--val-clips", type=int, default=80)
    p.add_argument("--windows-per-clip", type=int, default=40)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--width", type=float, default=1.0, help="channel multiplier for a smaller/larger CNN")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    import tensorflow as tf
    from .model import build_model

    tf.keras.utils.set_random_seed(a.seed)
    cfg = ANCConfig()
    speech = data.find_audio(a.speech_dir) if a.speech_dir else None
    noise = data.find_noise_by_class(a.noise_dir) if a.noise_dir else None
    print(f"speech files: {len(speech) if speech else 'synthetic'} | "
          f"noise: {({k: len(v) for k, v in noise.items()}) if noise else 'synthetic'}")

    print("building training set ...")
    tr = data.build_dataset(cfg, a.clips, a.windows_per_clip, np.random.default_rng(a.seed), 3.0, speech, noise)
    print("building validation set ...")
    va = data.build_dataset(cfg, a.val_clips, a.windows_per_clip, np.random.default_rng(a.seed + 10_000), 3.0,
                            speech, noise, verbose=False)

    def ds(d, shuffle):
        t = tf.data.Dataset.from_tensor_slices((d["X"], {"spp": d["spp"], "cls": d["cls"]},
                                                {"spp": np.ones_like(d["w_cls"]), "cls": d["w_cls"]}))
        if shuffle:
            t = t.shuffle(20_000, seed=a.seed)
        t = t.batch(a.batch).map(lambda x, y, w: (tf.cast(x, tf.float32), y, w), num_parallel_calls=tf.data.AUTOTUNE)
        return t.prefetch(tf.data.AUTOTUNE)

    model = build_model(cfg, a.width)
    model.summary()
    model.compile(optimizer=tf.keras.optimizers.Adam(a.lr),
                  loss={"spp": "binary_crossentropy", "cls": "sparse_categorical_crossentropy"},
                  loss_weights={"spp": 1.0, "cls": 0.3},
                  metrics={"spp": [tf.keras.metrics.MeanAbsoluteError(name="mae")],
                           "cls": [tf.keras.metrics.SparseCategoricalAccuracy(name="acc")]})
    cbs = [tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-5),
           tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)]
    hist = model.fit(ds(tr, True), validation_data=ds(va, False), epochs=a.epochs, callbacks=cbs, verbose=2)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    model.save(a.out)
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump({"config": json.loads(cfg.to_json()),
                   "data": "real" if (speech or noise) else "synthetic",
                   "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()}}, f, indent=2)
    print("saved", a.out)


if __name__ == "__main__":
    main()
