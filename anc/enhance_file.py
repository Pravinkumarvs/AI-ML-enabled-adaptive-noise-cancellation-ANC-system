"""Enhance a wav file.  Stereo input = [speech mic, noise-reference mic]; mono = single mic.

    python -m anc.enhance_file in.wav out.wav --model models/anc_cnn.tflite
"""

from __future__ import annotations

import argparse

import numpy as np
import soundfile as sf
from scipy import signal

from .config import ANCConfig
from .engine import enhance
from .predictor import load_predictor


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--model")
    p.add_argument("--no-ref", action="store_true", help="ignore channel 2 even if present")
    a = p.parse_args(argv)

    cfg = ANCConfig()
    x, fs = sf.read(a.input, dtype="float64", always_2d=True)
    if fs != cfg.sr:
        g = np.gcd(int(fs), cfg.sr)
        x = signal.resample_poly(x, cfg.sr // g, int(fs) // g, axis=0)
    primary = x[:, 0]
    ref = x[:, 1] if (x.shape[1] > 1 and not a.no_ref) else None
    y = enhance(primary, ref, cfg, load_predictor(a.model, cfg.n_bands), use_ref=ref is not None)
    sf.write(a.output, y.astype(np.float32), cfg.sr)
    print(f"wrote {a.output} ({'dual' if ref is not None else 'single'}-mic, "
          f"{'CNN' if a.model else 'classical'} mode)")


if __name__ == "__main__":
    main()
