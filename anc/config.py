"""Single source of truth for every tunable in the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json

import numpy as np

# Frame-level noise classes predicted by the CNN (matches the PS: stationary,
# non-stationary and impulsive defence noises).
NOISE_CLASSES = ("stationary", "non_stationary", "impulsive")


def _mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=float) / 700.0)


def _imel(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=float) / 2595.0) - 1.0)


@dataclass
class ANCConfig:
    # ---- signal / framing -------------------------------------------------
    sr: int = 16000
    n_fft: int = 256          # 16 ms window -> ~16 ms algorithmic latency
    hop: int = 128            # 8 ms hop (50% overlap, sqrt-Hann => perfect reconstruction)
    n_bands: int = 20         # mel-spaced subbands used by the CNN + adaptive weighting

    # ---- CNN input --------------------------------------------------------
    context: int = 16         # past frames (incl. current) fed to the CNN
    infer_every: int = 1      # run the CNN every N hops (raise to 2 on a slow Pi)
    feat_offset: float = 5.0  # log10-power feature normalisation: (x + offset) / scale
    feat_scale: float = 3.0

    ml_blend: float = 0.5         # weight of the CNN speech-presence vs the classical estimate

    # ---- noise tracking ---------------------------------------------------
    noise_alpha: float = 0.92     # smoothing of the noise PSD when speech is absent
    noise_fast_alpha: float = 0.60  # used when the noise level drops sharply
    ref_weight: float = 0.5       # weight of the reference-mic noise estimate
    ref_weight_impulse: float = 0.95
    h2_rate: float = 0.10         # adaptation of the primary/reference band ratio

    # ---- two-step decision-directed (TSDD) --------------------------------
    alpha_max: float = 0.98       # adaptive weighting factor range
    alpha_min: float = 0.80
    xi_min_db: float = -25.0

    # ---- perceptual gain factor -------------------------------------------
    floor_noise_db: float = -25.0   # gain floor where speech is absent
    floor_speech_db: float = -12.0  # gain floor in speech-critical bands with speech
    gain_compress: float = 0.30     # exponent relief (<1 => gentler) on speech bands
    gain_attack: float = 0.30       # smoothing weight when gain rises (speech onset)
    gain_release: float = 0.60      # smoothing weight when gain falls

    # ---- impulsive-noise handling (gunfire / explosions) -------------------
    impulse_jump_db: float = 10.0   # level rise within ONE hop (bangs rise instantly, speech doesn't)
    impulse_band_db: float = 10.0   # a band "exceeds" noise by this many dB
    impulse_band_frac: float = 0.70  # fraction of bands that must exceed
    impulse_ml_prob: float = 0.90
    impulse_hold: int = 6           # frames the impulse state is held

    @property
    def n_bins(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def frame_ms(self) -> float:
        return 1000.0 * self.n_fft / self.sr

    @property
    def hop_ms(self) -> float:
        return 1000.0 * self.hop / self.sr

    # ---- subband layout ---------------------------------------------------
    def band_edges(self) -> np.ndarray:
        """Mel-spaced bin edges, length n_bands + 1, every band >= 1 bin wide."""
        nb, nbands = self.n_bins, self.n_bands
        hz = _imel(np.linspace(0.0, _mel(self.sr / 2.0), nbands + 1))
        edges = np.round(hz / (self.sr / self.n_fft)).astype(int)
        edges[0], edges[-1] = 0, nb
        for i in range(1, nbands + 1):
            edges[i] = max(edges[i], edges[i - 1] + 1)
        for i in range(nbands - 1, -1, -1):
            edges[i] = min(edges[i], edges[i + 1] - 1)
        return edges

    def band_of_bin(self) -> np.ndarray:
        edges = self.band_edges()
        out = np.zeros(self.n_bins, dtype=int)
        for b in range(self.n_bands):
            out[edges[b]:edges[b + 1]] = b
        return out

    def band_centers_hz(self) -> np.ndarray:
        e = self.band_edges()
        return 0.5 * (e[:-1] + e[1:]) * (self.sr / self.n_fft)

    def band_importance(self) -> np.ndarray:
        """Speech-importance weight per band in [0.1, 1] (SII-like: peak ~0.3-4 kHz)."""
        fc = np.maximum(self.band_centers_hz(), 50.0)
        w = 1.0 - np.abs(np.log2(fc / 1500.0)) / 3.0
        return np.clip(w, 0.1, 1.0)

    # ---- (de)serialisation ------------------------------------------------
    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, s: str) -> "ANCConfig":
        return cls(**json.loads(s))
