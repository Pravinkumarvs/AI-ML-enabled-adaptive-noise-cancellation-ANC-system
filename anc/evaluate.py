"""Benchmark: noisy vs NLMS vs classical TSDD vs ML-guided TSDD (with / without reference mic).

    python -m anc.evaluate --model models/anc_cnn.keras --n 4
    python -m anc.evaluate --model models/anc_cnn.tflite --speech-dir data/speech --noise-dir data/noise

Reports SNR, SI-SDR, segmental SNR (and STOI if `pystoi` is installed) per noise category x input SNR,
plus real-time factor. Results are written to results/eval.csv.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from collections import defaultdict

import numpy as np

from . import data, dsp
from .config import ANCConfig
from .engine import enhance
from .predictor import load_predictor


def run(model_path=None, n_per_cell=4, snrs=(-5, 0, 5, 10), seconds=3.0, seed=2024,
        speech_dir=None, noise_dir=None, out_csv="results/eval.csv", systems_filter=None):
    cfg = ANCConfig()
    pred = load_predictor(model_path, cfg.n_bands) if model_path else None
    speech = data.find_audio(speech_dir) if speech_dir else None
    noise = data.find_noise_by_class(noise_dir) if noise_dir else None
    rng = np.random.default_rng(seed)

    systems = {
        "noisy": lambda ex: ex.primary,
        "nlms": lambda ex: dsp.nlms_cancel(ex.primary, ex.ref),
        "tsdd": lambda ex: enhance(ex.primary, None, cfg, None, use_ref=False),
        "tsdd+ref": lambda ex: enhance(ex.primary, ex.ref, cfg, None),
    }
    if pred is not None:
        systems["cnn-tsdd"] = lambda ex: enhance(ex.primary, None, cfg, pred, use_ref=False)
        systems["cnn-tsdd+ref"] = lambda ex: enhance(ex.primary, ex.ref, cfg, pred)
    if systems_filter:
        systems = {k: v for k, v in systems.items() if k in systems_filter}

    rows = []
    for cat in ("stationary", "non_stationary", "impulsive"):
        for snr in snrs:
            acc = defaultdict(list)
            for _ in range(n_per_cell):
                ex = data.make_example(cfg, seconds, rng, speech, noise if cat == "impulsive" and False else None,
                                       category=cat, snr_db=float(snr), gain_db=-6.0)
                for name, fn in systems.items():
                    y = fn(ex)
                    acc[name].append((dsp.snr_db(y, ex.speech), dsp.si_sdr(y, ex.speech),
                                      dsp.seg_snr(y, ex.speech), dsp.stoi_score(ex.speech, y, cfg.sr)))
            for name, vals in acc.items():
                m = np.nanmean(np.array(vals), axis=0)
                rows.append(dict(category=cat, snr_in=snr, system=name, snr=m[0], si_sdr=m[1], seg_snr=m[2], stoi=m[3]))

    # ---- print table (mean over input SNRs per category) ----
    print(f"\n{'category':<15}{'system':<14}{'SNR dB':>8}{'SI-SDR':>8}{'segSNR':>8}{'STOI':>7}")
    for cat in ("stationary", "non_stationary", "impulsive"):
        for name in systems:
            r = [x for x in rows if x["category"] == cat and x["system"] == name]
            print(f"{cat:<15}{name:<14}{np.mean([x['snr'] for x in r]):>8.2f}{np.mean([x['si_sdr'] for x in r]):>8.2f}"
                  f"{np.nanmean([x['seg_snr'] for x in r]):>8.2f}{np.nanmean([x['stoi'] for x in r]):>7.3f}")
        print()

    # ---- real-time factor of the engine (+CNN) ----
    ex = data.make_example(cfg, 3.0, np.random.default_rng(1), category="non_stationary", snr_db=5.0)
    for name, p, ur in (("tsdd+ref", None, True), ("cnn-tsdd+ref", pred, True)):
        if name.startswith("cnn") and pred is None:
            continue
        t0 = time.perf_counter()
        enhance(ex.primary, ex.ref, cfg, p, use_ref=ur)
        dt = time.perf_counter() - t0
        print(f"RTF {name}: {dt / 3.0:.3f}  ({1000 * dt / (3.0 * cfg.sr / cfg.hop):.2f} ms/hop vs {cfg.hop_ms:.1f} ms budget)")

    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("wrote", out_csv)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help=".keras or .tflite; omit to benchmark the classical pipeline only")
    p.add_argument("--n", type=int, default=4, help="examples per (category, SNR) cell")
    p.add_argument("--snrs", type=float, nargs="+", default=[-5, 0, 5, 10])
    p.add_argument("--speech-dir")
    p.add_argument("--noise-dir")
    p.add_argument("--out", default="results/eval.csv")
    a = p.parse_args(argv)
    run(a.model, a.n, tuple(a.snrs), speech_dir=a.speech_dir, noise_dir=a.noise_dir, out_csv=a.out)


if __name__ == "__main__":
    main()
