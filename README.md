# UpperMoons - ML-Enabled Adaptive Noise Cancellation (SIH26052)

Smart India Hackathon 2026 - PS **SIH26052** (Hardware, Miscellaneous) - Team **Uppermoons** (ID 158421).

Real-time speech enhancement for defence communication: suppresses **stationary** (engines, wind),
**non-stationary** (helicopter, siren, vehicle pass, babble) and **impulsive** (gunfire, explosions) noise
while preserving speech, on a Raspberry Pi 4. Runs fully offline.

```
dual MEMS mics --> STFT (16 ms / 8 ms hop) --> CNN: speech presence per subband + noise class
                                                    |
reference-mic noise PSD + impulse detector ---------+--> Subband Two-Step Decision-Directed gain
                                                         (adaptive weighting factor +
                                                          perceptual gain factor)
                                                    --> overlap-add --> headset
```

| Slide idea | Where in the code |
|---|---|
| Subband Two-Step Decision-Directed approach | `anc/engine.py` (`xi1` DD step, `xi2 = |G1 Y|^2/lambda` second step, mel subbands from `config.py`) |
| Adaptive weighting factor | `alpha_b` in `engine.py` (per subband, driven by transients + speech presence) |
| Perceptual gain factor | speech-importance-weighted gain floor / compression in `engine.py` (`band_importance` in `config.py`) |
| Lightweight CNN on spectrograms | `anc/model.py` (~75k params), `anc/train.py` |
| Dual microphones (speech + ambient) | `ref` channel: reference-mic noise PSD in `engine.py`, simulated in `data.py` |
| Gunfire / explosion handling | impulse detector + instant gain drop in `engine.py` |
| Model quantization for low latency | `anc/export.py` (int8 / float16 / dynamic TFLite) |
| Pi 4 real-time | `anc/live.py` (sound card streaming, timing) |

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                                   # 11 tests
python -m anc.train --out models/anc_cnn.keras        # synthetic bootstrap, ~4 min on a laptop CPU
python -m anc.export --model models/anc_cnn.keras --out models/anc_cnn.tflite --quant int8
python -m anc.evaluate --model models/anc_cnn.tflite  # noisy vs NLMS vs TSDD vs CNN-TSDD (+/- ref mic)
python -m anc.demo --out demo_out --model models/anc_cnn.tflite
python -m anc.enhance_file in.wav out.wav --model models/anc_cnn.tflite   # stereo: [speech mic, noise ref mic]
```

`models/` already contains a CNN trained on the **synthetic** generator so the repo works out of the box.
Retrain on real data before drawing any conclusion (below).

## Train on real data (recommended before any claim)

```
data/speech/*.wav|flac            clean speech (LibriSpeech, VCTK, Common Voice ...)
data/noise/stationary/*.wav       e.g. NOISEX-92: white, pink, volvo, destroyerengine, f16 ...
data/noise/non_stationary/*.wav   e.g. NOISEX-92: babble, factory1, leopard ... + your own recordings
data/noise/impulsive/*.wav        e.g. NOISEX-92: machinegun, m109 + gunshot / blast recordings
```
```bash
python -m anc.train --speech-dir data/speech --noise-dir data/noise --clips 3000 --epochs 30
python -m anc.export --model models/anc_cnn.keras --out models/anc_cnn.tflite --speech-dir data/speech --noise-dir data/noise
python -m anc.evaluate --model models/anc_cnn.tflite --speech-dir data/speech --noise-dir data/noise
```
Sub-folder names give the CNN its noise-class labels. A flat noise folder still trains the speech-presence
head (class loss is masked). The reference-mic signal is simulated from the noise (different acoustic path,
small speech leakage); if you can record real two-mic data from your prototype, plug it in by replacing
`data.mix_dual_mic`.

## Raspberry Pi 4 deployment

```bash
pip install -r requirements-pi.txt          # tflite-runtime, sounddevice, numpy, scipy, soundfile
python -m anc.live --list-devices
python -m anc.live --model models/anc_cnn.tflite --device <id>     # input ch1 = speech mic, ch2 = noise ref mic
python -m anc.live --file noisy_stereo.wav --out clean.wav --model models/anc_cnn.tflite   # timing check
```
Budget is 8 ms per hop. Measured on a desktop CPU: 0.34 ms per hop (engine + int8 CNN). **Re-measure on the Pi**
with `--file`. If a hop misses the budget use `--infer-every 2`, `--threads`, a larger `--block-hops`, the
`performance` CPU governor and a heatsink/fan. Algorithmic latency is `n_fft` = 16 ms plus inference time.

## Results (synthetic data - indicative only)

SNR gain over the noisy input (dB), mean over input SNRs -5/0/5/10 dB, 6 clips per cell, `python -m anc.evaluate`:

| noise | NLMS (ref mic) | TSDD, no ML | CNN-TSDD | TSDD + ref | **CNN-TSDD + ref** |
|---|---|---|---|---|---|
| stationary | +2.1 | +6.3 | +7.3 | +9.2 | **+9.3** |
| non-stationary | +1.3 | +3.0 | +5.9 | +8.1 | **+8.8** |
| impulsive | -0.3 | +3.1 | +5.2 | +7.8 | **+7.8** |

Takeaways: the CNN adds roughly 1-3 dB over the classical estimator for a single mic; the reference mic adds
the most; on impulsive noise the CNN and classical paths tie once the reference mic is used.

## Read this before quoting numbers

* **These are synthetic-noise results.** Speech and defence noises are generated; the reference mic is a
  filtered copy of the noise. That is an optimistic coherence assumption - real helmet mics see correlated but
  not identical noise, and speech leaks into the reference mic. Expect lower gains on real recordings.
* **STOI/PESQ are not reported** in the table (install `pystoi` to get STOI from `anc.evaluate`).
  Speech intelligibility claims need real listening or STOI/PESQ on real data.
* **"ANC" here means noise suppression on the microphone path** (the TSDD algorithm in your slides), not
  acoustic anti-noise at the ear. True active cancellation needs sub-millisecond latency (DSP/FPGA), which a
  Python pipeline on a Pi cannot give. The slide wording "generates anti-noise" should be adjusted accordingly.
* Impulse handling can suppress speech that overlaps a gunshot; that is the intended trade-off.
* The heuristic thresholds in `config.py` (impulse detector, gain floors, smoothing) were tuned on the
  synthetic set - retune them on your real recordings.

## Layout

```
anc/config.py     all tunables + subband layout          anc/model.py      CNN (Keras)
anc/dsp.py        STFT, features, NLMS baseline, metrics anc/train.py      training
anc/engine.py     TSDD core, offline + streaming         anc/export.py     TFLite conversion + parity check
anc/data.py       synthetic + real data, labels          anc/evaluate.py   benchmark
anc/predictor.py  Keras / TFLite back-ends               anc/live.py       Pi real-time / timing
tests/            pytest suite                            anc/demo.py, anc/enhance_file.py
```
