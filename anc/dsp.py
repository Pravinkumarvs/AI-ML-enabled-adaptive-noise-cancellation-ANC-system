"""Low-level DSP helpers: STFT/ISTFT, feature extraction, NLMS baseline, metrics."""

from __future__ import annotations

import numpy as np

from .config import ANCConfig

EPS = 1e-12


def sqrt_hann(n: int) -> np.ndarray:
    """Periodic sqrt-Hann: analysis*synthesis gives perfect reconstruction at 50% overlap."""
    return np.sqrt(0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n))


def stft(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Returns (frames, bins). Zero-padded so istft() reconstructs the whole signal."""
    w = sqrt_hann(n_fft)
    xp = np.concatenate([np.zeros(n_fft - hop), np.asarray(x, dtype=np.float64), np.zeros(n_fft)])
    n_frames = 1 + (len(xp) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    return np.fft.rfft(xp[idx] * w, axis=1)


def istft(X: np.ndarray, n_fft: int, hop: int, length: int) -> np.ndarray:
    w = sqrt_hann(n_fft)
    frames = np.fft.irfft(X, n=n_fft, axis=1) * w
    out = np.zeros(hop * (len(frames) - 1) + n_fft)
    for i, f in enumerate(frames):
        out[i * hop:i * hop + n_fft] += f
    pad = n_fft - hop
    return out[pad:pad + length]


# ---------------------------------------------------------------- features
def log_power(X: np.ndarray) -> np.ndarray:
    return np.log10(X.real ** 2 + X.imag ** 2 + 1e-10)


def norm_feat(X: np.ndarray, cfg: ANCConfig) -> np.ndarray:
    """log10 power spectrum scaled to roughly [-2, 2]. Works on (bins,) or (frames, bins)."""
    return ((log_power(X) + cfg.feat_offset) / cfg.feat_scale).astype(np.float32)


def silent_feat(cfg: ANCConfig) -> float:
    """Feature value used for 'no reference mic' / pre-roll (digital silence)."""
    return float((-10.0 + cfg.feat_offset) / cfg.feat_scale)


def band_mean(P: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean of P over each band; P is (..., bins)."""
    sums = np.add.reduceat(P, edges[:-1], axis=-1)
    return sums / np.diff(edges)


# ---------------------------------------------------------- NLMS baseline
def nlms_cancel(primary: np.ndarray, ref: np.ndarray, taps: int = 64,
                mu: float = 0.2, eps: float = 1e-6, delay: int = 16) -> np.ndarray:
    """Classic time-domain NLMS adaptive noise canceller (reference baseline).

    The primary signal is delayed by `delay` samples so the filter can model non-causal
    primary<-reference paths (standard practice), then the output is re-aligned.
    """
    n = len(primary)
    prim = np.concatenate([np.zeros(delay), primary])[:n]
    w = np.zeros(taps)
    buf = np.zeros(taps)
    out = np.empty(n)
    for i in range(n):
        buf[1:] = buf[:-1]
        buf[0] = ref[i]
        e = prim[i] - w @ buf
        w += (mu * e / (buf @ buf + eps)) * buf
        out[i] = e
    return np.concatenate([out[delay:], np.zeros(delay)])


# ------------------------------------------------------------------ metrics
def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    est = est - est.mean()
    ref = ref - ref.mean()
    alpha = (est @ ref) / (ref @ ref + EPS)
    target = alpha * ref
    noise = est - target
    return float(10.0 * np.log10((target @ target + EPS) / (noise @ noise + EPS)))


def snr_db(est: np.ndarray, clean: np.ndarray) -> float:
    """Plain (non scale-invariant) SNR of est against the clean reference."""
    err = est - clean
    return float(10.0 * np.log10((clean @ clean + EPS) / (err @ err + EPS)))


def seg_snr(est: np.ndarray, clean: np.ndarray, frame: int = 512, lo: float = -10.0, hi: float = 35.0) -> float:
    n = (min(len(est), len(clean)) // frame) * frame
    e = est[:n].reshape(-1, frame)
    c = clean[:n].reshape(-1, frame)
    act = (c ** 2).mean(axis=1) > 1e-6  # speech-active frames only
    if not act.any():
        return float("nan")
    num = (c[act] ** 2).sum(axis=1)
    den = ((e[act] - c[act]) ** 2).sum(axis=1)
    return float(np.clip(10.0 * np.log10((num + EPS) / (den + EPS)), lo, hi).mean())


def stoi_score(clean: np.ndarray, est: np.ndarray, sr: int) -> float:
    """STOI if `pystoi` is installed, else NaN."""
    try:
        from pystoi import stoi
    except ImportError:
        return float("nan")
    n = min(len(clean), len(est))
    return float(stoi(clean[:n], est[:n], sr, extended=False))
