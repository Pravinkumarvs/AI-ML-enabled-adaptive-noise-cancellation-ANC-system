"""Training / evaluation data.

Two sources, mixable:
  * REAL  : folders of clean-speech wavs (LibriSpeech, VCTK, ...) and noise wavs
            (NOISEX-92, your own recordings). Noise sub-folders named after the classes
            (stationary/, non_stationary/, impulsive/) give the CNN its noise-class labels.
  * SYNTH : speech-like source + synthetic defence noises (engine, helicopter, siren,
            vehicle pass, babble, gunshots, explosions). Needs no downloads, so the repo
            trains and the tests run anywhere. Use it to bootstrap, NOT as the final dataset.

Every example is a dual-microphone pair: `primary` (speech + noise) and `ref`
(noise through a different acoustic path + tiny speech leakage).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from scipy import signal

from . import dsp
from .config import ANCConfig, NOISE_CLASSES

STATIONARY_KINDS = ("white", "pink", "engine", "wind")
NONSTATIONARY_KINDS = ("helicopter", "siren", "vehicle_pass", "babble")
IMPULSIVE_KINDS = ("gunshot", "explosion")


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


# ------------------------------------------------------------------ speech
def _syllable(n, sr, rng):
    f0a = rng.uniform(90, 250)
    f0 = np.linspace(f0a, f0a * rng.uniform(0.85, 1.2), n)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    src = np.zeros(n)
    for h in range(1, 60):
        m = h * f0 < 5000
        if not m.any():
            break
        src += np.where(m, np.sin(h * phase + rng.uniform(0, 6.28)) / h, 0.0)
    forms = [(rng.uniform(300, 800), 90.0, 1.0), (rng.uniform(900, 2400), 130.0, 0.6),
             (rng.uniform(2300, 3000), 170.0, 0.3)]
    y = np.zeros(n)
    for fc, bw, g in forms:
        b, a = signal.iirpeak(fc / (sr / 2), fc / bw)
        y += g * signal.lfilter(b, a, src)
    env = np.hanning(n) ** 0.5
    y *= env
    if rng.random() < 0.3:  # fricative onset
        b, a = signal.butter(2, [3000 / (sr / 2), 7000 / (sr / 2)], btype="band")
        fr = signal.lfilter(b, a, rng.standard_normal(n)) * np.exp(-np.arange(n) / (0.04 * sr))
        y += 0.5 * fr / (_rms(fr) + 1e-9) * _rms(y)
    return y


def synth_speech(n, sr, rng):
    out = np.zeros(n)
    t = 0
    while t < n:
        t += int(rng.uniform(0.05, 0.35) * sr)
        if t >= n:
            break
        d = min(int(rng.uniform(0.12, 0.45) * sr), n - t)
        out[t:t + d] += _syllable(d, sr, rng)
        t += d
    return _norm_speech(out)


def _norm_speech(x, target=0.1):
    m = np.abs(x) > 0.01 * (np.abs(x).max() + 1e-12)
    return x * (target / _rms(x[m] if m.any() else x))


def load_audio_segment(files, n, sr, rng):
    import soundfile as sf
    f = files[rng.integers(len(files))]
    x, fs = sf.read(f, dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    if fs != sr:
        g = np.gcd(int(fs), int(sr))
        x = signal.resample_poly(x, sr // g, int(fs) // g)
    if len(x) < n:
        x = np.tile(x, int(np.ceil(n / max(len(x), 1))))
    s = rng.integers(0, len(x) - n + 1)
    return x[s:s + n]


# ------------------------------------------------------------------- noise
def _colored(n, rng, beta):
    X = rng.standard_normal(n // 2 + 1) + 1j * rng.standard_normal(n // 2 + 1)
    f = np.arange(n // 2 + 1, dtype=float)
    f[0] = 1.0
    x = np.fft.irfft(X / f ** (beta / 2.0), n)
    return x / _rms(x)


def _lowpass(x, fc, sr, order=4):
    b, a = signal.butter(order, fc / (sr / 2))
    return signal.lfilter(b, a, x)


def _engine_tone(n, sr, rng, f0=None, sweep=None):
    t = np.arange(n) / sr
    f0 = f0 or rng.uniform(25, 90)
    f = f0 * (1 + (sweep if sweep is not None else 0.0) * np.linspace(-1, 1, n))
    ph = 2 * np.pi * np.cumsum(f) / sr
    x = sum(np.sin(h * ph + rng.uniform(0, 6.28)) / h for h in range(1, int(1500 / f0) + 1))
    return x


def noise_stationary(kind, n, sr, rng):
    if kind == "white":
        x = rng.standard_normal(n)
    elif kind == "pink":
        x = _colored(n, rng, 1.0)
    elif kind == "wind":
        x = _lowpass(_colored(n, rng, 2.0), 1500, sr)
    else:  # engine
        x = 0.7 * _engine_tone(n, sr, rng) / 3 + 0.5 * _lowpass(_colored(n, rng, 1.5), 2500, sr)
    return x / _rms(x)


def noise_nonstationary(kind, n, sr, rng):
    t = np.arange(n) / sr
    if kind == "helicopter":
        fb = rng.uniform(14, 22)
        am = (0.5 + 0.5 * np.cos(2 * np.pi * fb * t)) ** 3 + 0.15
        x = am * _lowpass(_colored(n, rng, 1.0), 2200, sr)
        x += 0.5 * _engine_tone(n, sr, rng, f0=fb, sweep=0.0)
        x += 0.15 * np.sin(2 * np.pi * rng.uniform(2000, 3000) * t)  # turbine whine
    elif kind == "siren":
        period = rng.uniform(2, 4)
        f = rng.uniform(650, 900) + rng.uniform(300, 600) * (0.5 + 0.5 * np.sin(2 * np.pi * t / period))
        ph = 2 * np.pi * np.cumsum(f) / sr
        x = np.sin(ph) + 0.4 * np.sin(2 * ph) + 0.2 * np.sin(3 * ph)
        x += 0.1 * _colored(n, rng, 1.0)
    elif kind == "vehicle_pass":
        env = np.sin(np.pi * np.linspace(0, 1, n)) ** 1.5 + 0.05
        x = env * (_engine_tone(n, sr, rng, sweep=rng.uniform(0.1, 0.35)) / 3
                   + 0.4 * _lowpass(_colored(n, rng, 1.5), 3000, sr))
    else:  # babble
        x = sum(synth_speech(n, sr, rng) for _ in range(4))
    return x / _rms(x)


def noise_impulsive(kind, n, sr, rng):
    out = np.zeros(n)

    def add(pos, amp):
        L = min(int(0.6 * sr), n - pos)
        if L <= 0:
            return
        t = np.arange(L) / sr
        burst = rng.standard_normal(L) * np.exp(-t / rng.uniform(0.003, 0.008))
        boom = _lowpass(rng.standard_normal(L), 400, sr) * np.exp(-t / rng.uniform(0.08, 0.2)) * 3
        ev = amp * (burst + 0.6 * boom)
        out[pos:pos + L] += ev
        d = int(rng.uniform(0.1, 0.3) * sr)  # reverberant echo
        if pos + d < n:
            Le = min(L, n - pos - d)
            out[pos + d:pos + d + Le] += 0.3 * ev[:Le]

    if kind == "explosion":
        for _ in range(rng.integers(1, 3)):
            pos = rng.integers(0, max(1, n - int(0.5 * sr)))
            L = min(int(1.2 * sr), n - pos)
            t = np.arange(L) / sr
            x = _lowpass(rng.standard_normal(L), rng.uniform(150, 350), sr) * np.exp(-t / rng.uniform(0.3, 0.8))
            x[: int(0.005 * sr)] += rng.standard_normal(int(0.005 * sr)) * 2
            out[pos:pos + L] += x * 4
    else:  # gunshot / burst fire
        pos = int(rng.uniform(0, 0.4) * sr)
        while pos < n:
            for k in range(rng.integers(1, 5)):
                add(pos + int(k * rng.uniform(0.07, 0.12) * sr), rng.uniform(0.5, 1.0))
            pos += int(rng.uniform(0.6, 1.6) * sr)
    return out / _rms(out)


@dataclass
class NoiseSpec:
    noise: np.ndarray           # total noise (unit RMS)
    base: np.ndarray            # non-impulsive part
    impulse: np.ndarray | None  # impulsive part (same scale as in `noise`)
    base_class: int             # 0 stationary / 1 non-stationary
    category: str


def make_noise(n, sr, rng, category=None, kind=None):
    """category in {None (random), 'stationary', 'non_stationary', 'impulsive'}."""
    if category is None:
        category = rng.choice(["stationary", "non_stationary", "impulsive"], p=[0.35, 0.35, 0.30])
    if category == "impulsive":
        base_cls = int(rng.integers(0, 2))
    else:
        base_cls = 0 if category == "stationary" else 1
    if base_cls == 0:
        k = kind if kind in STATIONARY_KINDS else rng.choice(STATIONARY_KINDS)
        base = noise_stationary(k, n, sr, rng)
    else:
        k = kind if kind in NONSTATIONARY_KINDS else rng.choice(NONSTATIONARY_KINDS)
        base = noise_nonstationary(k, n, sr, rng)
    imp = None
    if category == "impulsive":
        ik = kind if kind in IMPULSIVE_KINDS else rng.choice(IMPULSIVE_KINDS, p=[0.7, 0.3])
        imp = noise_impulsive(ik, n, sr, rng) * 10.0 ** (rng.uniform(-3, 6) / 20.0)
    total = base + (imp if imp is not None else 0.0)
    s = 1.0 / _rms(total)
    return NoiseSpec(total * s, base * s, None if imp is None else imp * s, base_cls, category)


def real_noise_spec(files_by_class, n, sr, rng):
    cls = rng.choice(list(files_by_class))
    x = load_audio_segment(files_by_class[cls], n, sr, rng)
    x = x / _rms(x)
    idx = NOISE_CLASSES.index(cls) if cls in NOISE_CLASSES else -1
    # base_class: 0 stationary, 1 non-stationary (impulsive clips are labelled via `category`)
    return NoiseSpec(x, x, None, 1 if idx in (1, 2) else 0, cls if idx >= 0 else "unlabelled")


# ---------------------------------------------------------- dual-mic mixing
@dataclass
class Example:
    primary: np.ndarray
    ref: np.ndarray
    speech: np.ndarray          # clean speech as seen at the primary mic
    noise_p: np.ndarray         # noise as seen at the primary mic
    imp_p: np.ndarray | None
    base_class: int
    category: str
    snr_db: float


def mix_dual_mic(speech, spec: NoiseSpec, snr_db, sr, rng, gain_db=0.0):
    n = len(speech)
    g = 0.1 / 10.0 ** (snr_db / 20.0)
    hp = np.concatenate([[1.0], rng.uniform(-0.3, 0.3, 3)])
    hr = np.concatenate([np.zeros(rng.integers(0, 4)), rng.uniform(0.4, 1.0, 1), rng.uniform(-0.3, 0.3, 5) * 0.5])
    hr = hr * np.exp(-np.arange(len(hr)) / 3.0)
    ref_gain = 10.0 ** (rng.uniform(-3, 6) / 20.0)
    noise_p = g * signal.lfilter(hp, 1, spec.noise)
    imp_p = None if spec.impulse is None else g * signal.lfilter(hp, 1, spec.impulse)
    leak = 10.0 ** (rng.uniform(-30, -18) / 20.0)
    ref = ref_gain * g * signal.lfilter(hr, 1, spec.noise) + leak * speech
    primary = speech + noise_p + 1e-3 * rng.standard_normal(n)
    ref = ref + 1e-3 * rng.standard_normal(n)
    lvl = 10.0 ** (gain_db / 20.0)
    peak = max(np.abs(primary).max(), np.abs(ref).max()) * lvl
    if peak > 0.99:
        lvl *= 0.99 / peak
    return Example(primary * lvl, ref * lvl, speech * lvl, noise_p * lvl,
                   None if imp_p is None else imp_p * lvl, spec.base_class, spec.category, snr_db)


def make_example(cfg: ANCConfig, seconds, rng, speech_files=None, noise_files=None,
                 category=None, kind=None, snr_db=None, gain_db=None):
    n = int(seconds * cfg.sr)
    if speech_files:
        speech = _norm_speech(load_audio_segment(speech_files, n, cfg.sr, rng))
    else:
        speech = synth_speech(n, cfg.sr, rng)
    if noise_files and category is None and rng.random() < 0.7:
        spec = real_noise_spec(noise_files, n, cfg.sr, rng)
    else:
        spec = make_noise(n, cfg.sr, rng, category=category, kind=kind)
    snr = float(rng.uniform(-5, 15)) if snr_db is None else snr_db
    gain = float(rng.uniform(-25, 5)) if gain_db is None else gain_db
    return mix_dual_mic(speech, spec, snr, cfg.sr, rng, gain)


def find_audio(root):
    ex = (".wav", ".flac", ".ogg")
    out = []
    for d, _, fs in os.walk(root):
        out += [os.path.join(d, f) for f in fs if f.lower().endswith(ex)]
    return sorted(out)


def find_noise_by_class(root):
    """root/{stationary,non_stationary,impulsive}/*.wav  (flat folder => 'unlabelled')."""
    sub = {c: find_audio(os.path.join(root, c)) for c in NOISE_CLASSES if os.path.isdir(os.path.join(root, c))}
    sub = {k: v for k, v in sub.items() if v}
    if sub:
        return sub
    flat = find_audio(root)
    return {"unlabelled": flat} if flat else {}


# --------------------------------------------------------- label generation
def labels_for(ex: Example, cfg: ANCConfig):
    """Per-frame, per-band speech-dominance soft label and per-frame noise class."""
    edges = cfg.band_edges()
    S = dsp.stft(ex.speech, cfg.n_fft, cfg.hop)
    N = dsp.stft(ex.noise_p, cfg.n_fft, cfg.hop)
    Sb = dsp.band_mean(np.abs(S) ** 2, edges)
    Nb = dsp.band_mean(np.abs(N) ** 2, edges)
    snr_b = 10.0 * np.log10((Sb + 1e-10) / (Nb + 1e-10))
    spp = 1.0 / (1.0 + np.exp(-snr_b / 3.0))
    cls = np.full(len(S), min(ex.base_class, 1), dtype=np.int64)
    if ex.imp_p is not None:
        I = dsp.stft(ex.imp_p, cfg.n_fft, cfg.hop)
        ei = (np.abs(I) ** 2).sum(axis=1)
        en = (np.abs(N) ** 2).sum(axis=1)
        cls[ei > 0.5 * en] = 2
    elif ex.category == "impulsive":
        cls[:] = 2
    return spp.astype(np.float32), cls


def build_dataset(cfg: ANCConfig, n_clips, windows_per_clip, rng, clip_seconds=3.0,
                  speech_files=None, noise_files=None, ref_dropout=0.2, verbose=True):
    """Returns dict(X[N,T,F,2] float16, spp[N,n_bands], cls[N], w_cls[N])."""
    T = cfg.context
    X, S, C, W = [], [], [], []
    floor = dsp.silent_feat(cfg)
    for i in range(n_clips):
        ex = make_example(cfg, clip_seconds, rng, speech_files, noise_files)
        Y = dsp.stft(ex.primary, cfg.n_fft, cfg.hop)
        R = dsp.stft(ex.ref, cfg.n_fft, cfg.hop)
        fy, fr = dsp.norm_feat(Y, cfg), dsp.norm_feat(R, cfg)
        spp, cls = labels_for(ex, cfg)
        feats = np.stack([fy, fr], axis=-1)
        ends = rng.integers(T - 1, len(feats), size=windows_per_clip)
        for e in ends:
            w = feats[e - T + 1:e + 1].copy()
            if rng.random() < ref_dropout:
                w[..., 1] = floor
            X.append(w.astype(np.float16))
            S.append(spp[e])
            C.append(cls[e])
            W.append(0.0 if ex.category == "unlabelled" else 1.0)
        if verbose and (i + 1) % max(1, n_clips // 10) == 0:
            print(f"  generated {i + 1}/{n_clips} clips", flush=True)
    return {"X": np.stack(X), "spp": np.stack(S).astype(np.float32), "cls": np.array(C, dtype=np.int64),
            "w_cls": np.array(W, dtype=np.float32)}
