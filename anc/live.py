"""Real-time mode for the Raspberry Pi 4.

Live (USB audio interface: input ch1 = speech mic, ch2 = noise-reference mic; output -> headset):
    python -m anc.live --model models/anc_cnn.tflite
    python -m anc.live --list-devices

Offline streaming simulation + timing (no audio hardware needed):
    python -m anc.live --file noisy_stereo.wav --out clean.wav --model models/anc_cnn.tflite

Tips: set the CPU governor to 'performance', use a heatsink/fan, and if the CNN does not fit
the 8 ms hop budget pass --infer-every 2 (the CNN then runs every other hop).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from .config import ANCConfig
from .engine import StreamEnhancer
from .predictor import load_predictor


def run_file(a, cfg, pred):
    import soundfile as sf
    x, fs = sf.read(a.file, dtype="float32", always_2d=True)
    assert fs == cfg.sr, f"expected {cfg.sr} Hz, got {fs}"
    se = StreamEnhancer(cfg, pred, use_ref=(x.shape[1] > 1 and not a.no_ref))
    h = cfg.hop
    n = (len(x) // h) * h
    out = np.zeros(n + h, dtype=np.float32)
    times = []
    for i in range(0, n, h):
        t0 = time.perf_counter()
        out[i:i + h] = se.process(x[i:i + h, 0], x[i:i + h, 1] if x.shape[1] > 1 else None)
        times.append(time.perf_counter() - t0)
    out[n:n + h] = se.process(np.zeros(h), np.zeros(h) if x.shape[1] > 1 else None)
    out = out[h:h + n]  # remove the 1-hop pipeline delay
    ms = 1000 * np.array(times)
    print(f"per-hop processing: mean {ms.mean():.2f} ms, p99 {np.percentile(ms, 99):.2f} ms, max {ms.max():.2f} ms "
          f"(budget {cfg.hop_ms:.1f} ms)  RTF={ms.mean() / cfg.hop_ms:.2f}")
    if a.out:
        sf.write(a.out, out, cfg.sr)
        print("wrote", a.out)


def run_live(a, cfg, pred):
    import sounddevice as sd
    se = StreamEnhancer(cfg, pred, use_ref=not a.no_ref)
    h = cfg.hop
    block = h * a.block_hops
    in_ch = 1 if a.no_ref else 2
    state = {"over": 0}

    def cb(indata, outdata, frames, tinfo, status):
        if status:
            state["over"] += 1
        for i in range(0, frames, h):
            seg = indata[i:i + h]
            outdata[i:i + h, 0] = se.process(seg[:, 0], None if a.no_ref else seg[:, 1])

    with sd.Stream(samplerate=cfg.sr, blocksize=block, device=a.device, channels=(in_ch, 1),
                   dtype="float32", latency="low", callback=cb):
        print(f"running: {cfg.sr} Hz, hop {cfg.hop_ms:.0f} ms, block {block} samples. Ctrl+C to stop.")
        try:
            while True:
                time.sleep(2.0)
                if state["over"]:
                    print(f"  audio under/overruns so far: {state['over']} (raise --block-hops or --infer-every)")
        except KeyboardInterrupt:
            pass


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help=".tflite (Pi) or .keras; omit for the classical pipeline")
    p.add_argument("--file", help="process this 16 kHz wav as a stream instead of using the sound card")
    p.add_argument("--out")
    p.add_argument("--device", default=None)
    p.add_argument("--list-devices", action="store_true")
    p.add_argument("--no-ref", action="store_true", help="single-mic operation")
    p.add_argument("--block-hops", type=int, default=2, help="hops per audio callback (bigger = safer, more latency)")
    p.add_argument("--infer-every", type=int, default=1)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args(argv)

    if a.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return
    cfg = ANCConfig(infer_every=a.infer_every)
    pred = load_predictor(a.model, cfg.n_bands, a.threads)
    (run_file if a.file else run_live)(a, cfg, pred)


if __name__ == "__main__":
    main()
