"""Real-time enhancement core.

Subband Two-Step Decision-Directed (TSDD) noise suppression with
  * an adaptive weighting factor (alpha per subband, driven by transients + speech presence),
  * a perceptual gain factor (speech-importance-weighted gain floor / compression),
  * CNN-supplied speech-presence probability + noise class (optional; classical fallback otherwise),
  * a dual-microphone reference path (noise PSD from the reference mic) and
  * an impulsive-noise (gunfire / explosion) state machine.

`ANCEngine.process_frame` is the single implementation used by the offline
`enhance()` helper and by the block-streaming `StreamEnhancer` (Raspberry Pi live mode).
"""

from __future__ import annotations

import numpy as np

from . import dsp
from .config import ANCConfig

EPS = 1e-12


class ANCEngine:
    def __init__(self, cfg: ANCConfig | None = None, predictor=None, use_ref: bool = True):
        self.cfg = cfg or ANCConfig()
        self.predictor = predictor
        self.use_ref = use_ref
        c = self.cfg
        self.edges = c.band_edges()
        self.widths = np.diff(self.edges)
        self.bob = c.band_of_bin()
        self.w_b = c.band_importance()
        self.xi_min = 10.0 ** (c.xi_min_db / 10.0)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        c = self.cfg
        nb = c.n_bins
        self.t = 0
        self.lam = None            # stationary noise PSD tracker (primary)
        self.lam_r = None          # noise PSD tracker (reference mic)
        self.Ps = None             # smoothed primary periodogram
        self.Pr_s = None           # smoothed reference periodogram
        self.H2 = np.ones(c.n_bands)   # primary/reference noise power ratio per band
        self.prev_clean = np.zeros(nb)
        self.G_prev = np.ones(nb)
        self.g_db_prev = None
        self.lvl_prev = None
        self.imp_hold = 0
        self.feat_buf = np.full((c.context, nb, 2), dsp.silent_feat(c), np.float32)
        self.spp_b = np.full(c.n_bands, 0.5)
        self.cls_p = np.array([1.0, 0.0, 0.0])

    # ---------------------------------------------------------------- helpers
    def _bmean(self, x):
        return np.add.reduceat(x, self.edges[:-1]) / self.widths

    @staticmethod
    def _level_db(P, n_fft):
        return 10.0 * np.log10(P.mean() / (n_fft / 2.0) + EPS)

    # ------------------------------------------------------------------- core
    def process_frame(self, Y: np.ndarray, R: np.ndarray | None = None):
        """Y, R: complex rfft frames (n_bins,). Returns (enhanced spectrum, info dict)."""
        c = self.cfg
        P = Y.real ** 2 + Y.imag ** 2 + EPS
        have_ref = self.use_ref and R is not None
        Pr = (R.real ** 2 + R.imag ** 2 + EPS) if have_ref else None

        # ---- initialisation on the first frame ----
        if self.lam is None:
            self.lam = P.copy()
            self.Ps = P.copy()
            self.lvl_prev = self._level_db(P, c.n_fft)
        if have_ref and self.lam_r is None:
            self.lam_r = Pr.copy()
            self.Pr_s = Pr.copy()
        self.Ps = 0.6 * self.Ps + 0.4 * P
        if have_ref:
            self.Pr_s = 0.5 * self.Pr_s + 0.5 * Pr

        # ---- CNN features (ring buffer) ----
        self.feat_buf = np.roll(self.feat_buf, -1, axis=0)
        self.feat_buf[-1, :, 0] = dsp.norm_feat(Y, c)
        self.feat_buf[-1, :, 1] = dsp.norm_feat(R, c) if have_ref else dsp.silent_feat(c)

        # ---- speech presence per subband (CNN, or classical fallback) ----
        bandP = self._bmean(P)
        band_lam = self._bmean(self.lam)
        ml_imp = False
        snr_b = 10.0 * np.log10(bandP / (band_lam + EPS) + EPS)
        spp_b = 1.0 / (1.0 + np.exp(-(snr_b - 4.0) / 2.5))       # classical per-band speech presence
        if self.predictor is not None:
            if self.t % max(1, c.infer_every) == 0:
                ml_spp, cls_p = self.predictor.predict(self.feat_buf)
                self.spp_b = np.asarray(ml_spp, dtype=float)
                self.cls_p = np.asarray(cls_p, dtype=float)
            # CNN decides, the classical estimate keeps it honest (fused in the probability domain)
            spp_b = c.ml_blend * self.spp_b + (1.0 - c.ml_blend) * spp_b
            ml_imp = self.cls_p[2] > c.impulse_ml_prob

        # ---- impulsive-noise detection ----
        lvl = self._level_db(P, c.n_fft)
        jump = lvl - self.lvl_prev       # frame-to-frame rise: a bang rises in one hop, speech does not
        self.lvl_prev = lvl
        exceed_p = np.mean(10.0 * np.log10(bandP / (band_lam + EPS) + EPS) > c.impulse_band_db)
        # the CNN's "impulsive" vote only lowers the thresholds; it never triggers on its own
        k = 0.5 if ml_imp else 1.0
        trig = (jump > k * c.impulse_jump_db) and (exceed_p >= k * c.impulse_band_frac)
        if trig and have_ref:  # a gunshot must also hit the reference mic; speech does not
            exceed_r = np.mean(10.0 * np.log10(self._bmean(Pr) / (self._bmean(self.lam_r) + EPS) + EPS)
                               > c.impulse_band_db)
            trig = exceed_r >= 0.5
        if trig:
            self.imp_hold = c.impulse_hold
        else:
            self.imp_hold = max(0, self.imp_hold - 1)
        impulsive = self.imp_hold > 0
        if impulsive:
            spp_b = spp_b * 0.3
        spp = spp_b[self.bob]

        # ---- noise PSD tracking (update rate scaled by noise presence) ----
        if not impulsive:
            u = 1.0 - spp
            a = 1.0 - (1.0 - c.noise_alpha) * u
            drop = self.Ps < 0.25 * self.lam            # noise level fell sharply
            a = np.where(drop, 1.0 - (1.0 - c.noise_fast_alpha) * np.maximum(u, 0.5), a)
            self.lam = a * self.lam + (1.0 - a) * P
            if have_ref:
                self.lam_r = c.noise_alpha * self.lam_r + (1.0 - c.noise_alpha) * Pr

        lam_eff = self.lam
        if have_ref:
            gate = spp_b < 0.3                          # learn primary/ref ratio on noise-only bands
            if gate.any():
                ratio = (self._bmean(self.Ps) + EPS) / (self._bmean(self.Pr_s) + EPS)
                self.H2[gate] = (1 - c.h2_rate) * self.H2[gate] + c.h2_rate * np.clip(ratio[gate], 1e-3, 1e3)
            lam_ref = np.minimum(self.H2[self.bob] * self.Pr_s, 1.5 * P)
            wr = c.ref_weight_impulse if impulsive else c.ref_weight
            lam_eff = (1.0 - wr) * self.lam + wr * lam_ref
        if impulsive:
            lam_eff = np.maximum(lam_eff, 0.8 * (1.0 - spp) * P)
        lam_eff = np.maximum(lam_eff, EPS)

        # ---- two-step decision-directed a-priori SNR ----
        gamma = np.minimum(P / lam_eff, 1e3)
        g_db = 10.0 * np.log10(self._bmean(gamma) + EPS)
        trans = np.zeros(c.n_bands) if self.g_db_prev is None else np.clip(np.abs(g_db - self.g_db_prev) / 6.0, 0, 1)
        self.g_db_prev = g_db
        alpha_b = c.alpha_max - (c.alpha_max - c.alpha_min) * np.clip(0.7 * trans + 0.3 * spp_b, 0.0, 1.0)
        alpha = alpha_b[self.bob]

        xi1 = alpha * self.prev_clean / lam_eff + (1.0 - alpha) * np.maximum(gamma - 1.0, 0.0)
        xi1 = np.maximum(xi1, self.xi_min)
        G1 = xi1 / (1.0 + xi1)
        xi2 = np.maximum(G1 ** 2 * gamma, self.xi_min)     # |G1*Y|^2 / lambda
        G2 = xi2 / (1.0 + xi2)
        G2 = np.convolve(np.pad(G2, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")

        # ---- perceptual gain factor ----
        imp_b = self.w_b * spp_b
        floor_db = c.floor_noise_db + (c.floor_speech_db - c.floor_noise_db) * imp_b
        floor = (10.0 ** (floor_db / 20.0))[self.bob]
        rho = (1.0 - c.gain_compress * imp_b)[self.bob]
        G = np.maximum(G2 ** rho, floor)

        # ---- temporal gain smoothing (fast attack, slower release; instant drop on impulses) ----
        up = G > self.G_prev
        if impulsive:
            a_g = np.where(up, 0.9, 0.0)
        else:
            a_g = np.where(up, c.gain_attack, c.gain_release)
        G = a_g * self.G_prev + (1.0 - a_g) * G

        self.prev_clean = (G ** 2) * P
        self.G_prev = G
        self.t += 1
        info = {"impulsive": impulsive, "spp_mean": float(spp_b.mean()),
                "cls": self.cls_p.copy(), "gain_mean": float(G.mean())}
        return G * Y, info


# ------------------------------------------------------------------ offline
def enhance(x, ref=None, cfg: ANCConfig | None = None, predictor=None, use_ref: bool = True,
            return_info: bool = False):
    """Enhance a whole signal. x: primary (speech) mic, ref: optional noise-reference mic."""
    cfg = cfg or ANCConfig()
    x = np.asarray(x, dtype=np.float64)
    Y = dsp.stft(x, cfg.n_fft, cfg.hop)
    R = dsp.stft(np.asarray(ref, dtype=np.float64), cfg.n_fft, cfg.hop) if ref is not None else None
    eng = ANCEngine(cfg, predictor=predictor, use_ref=use_ref)
    out = np.empty_like(Y)
    infos = []
    for i in range(len(Y)):
        out[i], info = eng.process_frame(Y[i], None if R is None else R[i])
        infos.append(info)
    y = dsp.istft(out, cfg.n_fft, cfg.hop, len(x))
    return (y, infos) if return_info else y


# ---------------------------------------------------------------- streaming
class StreamEnhancer:
    """Hop-by-hop streaming wrapper. process() takes `hop` samples, returns `hop` samples.

    Output block t corresponds to input block t-1, i.e. algorithmic latency = n_fft samples
    (16 ms at the defaults) before CNN inference time.
    """

    def __init__(self, cfg: ANCConfig | None = None, predictor=None, use_ref: bool = True):
        self.cfg = cfg or ANCConfig()
        self.engine = ANCEngine(self.cfg, predictor=predictor, use_ref=use_ref)
        self.win = dsp.sqrt_hann(self.cfg.n_fft)
        self.reset()

    def reset(self):
        c = self.cfg
        self.engine.reset()
        self.in_buf = np.zeros(c.n_fft)
        self.ref_buf = np.zeros(c.n_fft)
        self.out_acc = np.zeros(c.n_fft)

    def process(self, block, ref_block=None):
        c = self.cfg
        h = c.hop
        assert len(block) == h, f"expected {h} samples, got {len(block)}"
        self.in_buf[:-h] = self.in_buf[h:]
        self.in_buf[-h:] = block
        Y = np.fft.rfft(self.in_buf * self.win)
        R = None
        if ref_block is not None and self.engine.use_ref:
            self.ref_buf[:-h] = self.ref_buf[h:]
            self.ref_buf[-h:] = ref_block
            R = np.fft.rfft(self.ref_buf * self.win)
        Yo, _ = self.engine.process_frame(Y, R)
        self.out_acc += np.fft.irfft(Yo, n=c.n_fft) * self.win
        out = self.out_acc[:h].copy()
        self.out_acc[:-h] = self.out_acc[h:]
        self.out_acc[-h:] = 0.0
        return out
