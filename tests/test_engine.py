import numpy as np
import pytest

from anc import ANCConfig, StreamEnhancer, data, dsp, enhance

CFG = ANCConfig()


def _ex(cat, snr=5.0, seed=0, secs=3.0):
    return data.make_example(CFG, secs, np.random.default_rng(seed), category=cat, snr_db=snr, gain_db=-6.0)


def test_stft_perfect_reconstruction():
    x = np.random.default_rng(0).standard_normal(5000)
    y = dsp.istft(dsp.stft(x, CFG.n_fft, CFG.hop), CFG.n_fft, CFG.hop, len(x))
    assert np.allclose(x, y, atol=1e-9)


def test_band_layout():
    e = CFG.band_edges()
    assert len(e) == CFG.n_bands + 1 and e[0] == 0 and e[-1] == CFG.n_bins
    assert np.all(np.diff(e) >= 1)


@pytest.mark.parametrize("cat", ["stationary", "non_stationary", "impulsive"])
def test_snr_improves_with_reference(cat):
    gains = []
    for s in range(3):
        ex = _ex(cat, seed=s)
        y = enhance(ex.primary, ex.ref, CFG)
        gains.append(dsp.snr_db(y, ex.speech) - dsp.snr_db(ex.primary, ex.speech))
    assert np.mean(gains) > 2.0, gains


def test_single_mic_improves_stationary():
    ex = _ex("stationary", snr=5.0)
    y = enhance(ex.primary, None, CFG, use_ref=False)
    assert dsp.snr_db(y, ex.speech) > dsp.snr_db(ex.primary, ex.speech) + 2.0


def test_clean_speech_is_preserved():
    sp = data.synth_speech(3 * CFG.sr, CFG.sr, np.random.default_rng(3)) * 0.5
    sensor = 1e-3 * np.random.default_rng(4).standard_normal(len(sp))
    y = enhance(sp + sensor, None, CFG, use_ref=False)
    assert dsp.snr_db(y, sp) > 8.0


def test_impulse_is_suppressed():
    ex = _ex("impulsive", snr=0.0, seed=2)
    y = enhance(ex.primary, ex.ref, CFG)
    err_in = np.mean((ex.primary - ex.speech) ** 2)
    err_out = np.mean((y - ex.speech) ** 2)
    assert err_out < 0.5 * err_in


def test_streaming_matches_offline():
    ex = _ex("non_stationary", seed=1, secs=1.0)
    off = enhance(ex.primary, ex.ref, CFG)
    h = CFG.hop
    n = (len(ex.primary) // h) * h
    se = StreamEnhancer(CFG)
    out = [se.process(ex.primary[i:i + h], ex.ref[i:i + h]) for i in range(0, n, h)]
    out.append(se.process(np.zeros(h), np.zeros(h)))
    st = np.concatenate(out)[h:h + n]
    assert np.allclose(st, off[:n], atol=1e-6)
