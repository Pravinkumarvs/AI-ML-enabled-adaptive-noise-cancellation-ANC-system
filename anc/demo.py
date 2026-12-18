"""Make a demo: synthetic speech + helicopter + gunshots -> noisy / enhanced wavs + metrics.

    python -m anc.demo --out demo_out --model models/anc_cnn.keras
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import soundfile as sf

from . import data, dsp
from .config import ANCConfig
from .engine import enhance
from .predictor import load_predictor


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="demo_out")
    p.add_argument("--model")
    p.add_argument("--snr", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args(argv)

    cfg = ANCConfig()
    os.makedirs(a.out, exist_ok=True)
    ex = data.make_example(cfg, 6.0, np.random.default_rng(a.seed), category="impulsive", snr_db=a.snr, gain_db=-6.0)
    pred = load_predictor(a.model, cfg.n_bands)
    y = enhance(ex.primary, ex.ref, cfg, pred)
    sf.write(f"{a.out}/clean.wav", ex.speech.astype(np.float32), cfg.sr)
    sf.write(f"{a.out}/noisy_stereo.wav", np.stack([ex.primary, ex.ref], 1).astype(np.float32), cfg.sr)
    sf.write(f"{a.out}/enhanced.wav", y.astype(np.float32), cfg.sr)
    print(f"SI-SDR noisy {dsp.si_sdr(ex.primary, ex.speech):.1f} dB -> enhanced {dsp.si_sdr(y, ex.speech):.1f} dB")
    print(f"wrote {a.out}/clean.wav, noisy_stereo.wav, enhanced.wav")


if __name__ == "__main__":
    main()
