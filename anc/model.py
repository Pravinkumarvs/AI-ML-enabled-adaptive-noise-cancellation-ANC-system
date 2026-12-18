"""Lightweight CNN (~75k params): spectrogram window -> speech presence per subband + noise class.

Input  : (context=16 frames, 129 bins, 2 channels = primary log-power, reference log-power)
Outputs: spp (n_bands, sigmoid)  - speech-dominance probability per mel subband (current frame)
         cls (3, softmax)        - stationary / non-stationary / impulsive
"""

from __future__ import annotations

from .config import ANCConfig


def build_model(cfg: ANCConfig | None = None, width: float = 1.0):
    import tensorflow as tf
    from tensorflow.keras import Model, layers

    c = cfg or ANCConfig()

    def ch(v):
        return max(8, int(round(v * width)))

    def cbr(x):
        return layers.ReLU()(layers.BatchNormalization()(x))

    inp = layers.Input((c.context, c.n_bins, 2), name="feats")
    x = cbr(layers.Conv2D(ch(16), 3, padding="same", use_bias=False)(inp))
    x = cbr(layers.SeparableConv2D(ch(24), 3, strides=(1, 2), padding="same", use_bias=False)(x))
    x = cbr(layers.SeparableConv2D(ch(32), 3, strides=(2, 2), padding="same", use_bias=False)(x))
    x = cbr(layers.SeparableConv2D(ch(32), 3, strides=(2, 2), padding="same", use_bias=False)(x))
    x = cbr(layers.Conv2D(ch(48), (x.shape[1], 1), padding="valid", use_bias=False)(x))   # collapse time
    x = layers.Reshape((x.shape[2], x.shape[3]))(x)
    x = cbr(layers.Conv1D(ch(48), 3, padding="same", use_bias=False)(x))
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.1)(x)
    spp = layers.Dense(c.n_bands, activation="sigmoid", name="spp")(x)
    cls = layers.Dense(len(("a", "b", "c")), activation="softmax", name="cls")(x)
    return Model(inp, {"spp": spp, "cls": cls}, name="uppermoons_anc_cnn")
