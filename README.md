# AI-ML Enabled Adaptive Noise Cancellation (ANC) System

An AI/ML-based adaptive noise cancellation system for real-time speech enhancement in high-noise environments, designed to run on embedded edge hardware.

## Overview

Traditional adaptive ANC methods, such as FxLMS and LMS, work well on stationary, low-frequency noise but struggle with non-stationary and impulsive sounds such as gunshots, artillery, helicopter rotors, and armoured vehicles. This project combines adaptive filtering with a deep learning model to suppress these noises while preserving speech intelligibility.

## Performance Targets

| Metric | Target |
|--------|--------|
| SNR improvement | > 15 dB |
| STOI | > 0.85 |
| PESQ | > 2.5 |

## Approach

- **Adaptive baseline:** 2-mic LMS adaptive filter for early real-time prototyping
- **Learned model:** Hybrid Conv-TasNet / DCCRN architecture for speech enhancement
- **Training:** PyTorch on a laptop/PC
- **Deployment:** TensorRT-optimised inference on an NVIDIA Jetson
- **Audio capture:** 3-microphone array using IM72D128V digital PDM MEMS microphones
- **Output:** 32 Ω headset driver

## Hardware

- NVIDIA Jetson Nano 2GB Developer Kit (the Jetson Orin Nano Super is a modern alternative)
- Raspberry Pi (accessed over SSH) for microphone and audio prototyping
- 3× IM72D128V PDM MEMS microphones
- 32 Ω dynamic headset

## Software Stack

- Python
- PyTorch (model training)
- TensorRT (inference and deployment)
- `sounddevice` (audio I/O)

## Datasets

- [LibriSpeech](https://www.openslr.org/12): clean speech
- [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html): urban environmental noise
- [ESC-50](https://github.com/karoldvl/ESC-50): environmental sounds
- Military Audio Dataset (MAD)
- Zenodo gunshot dataset
- Military Vehicle Acoustic Dataset

## Project Status

**Stage:** Prototype (partially built)

- [x] Basic 2-mic LMS adaptive filter prototype
- [x] Raspberry Pi setup (in progress)
- [ ] Microphone driver setup and testing
- [ ] Full AI model integration (Conv-TasNet / DCCRN)
- [ ] Model training in PyTorch
- [ ] TensorRT optimisation and deployment on Jetson
- [ ] 3-mic array integration and headset output

## Getting Started

```bash
git clone https://github.com/Pravinkumarvs/AI-ML-enabled-adaptive-noise-cancellation-ANC-system.git
cd AI-ML-enabled-adaptive-noise-cancellation-ANC-system
pip install -r requirements.txt
```

### Running the LMS prototype

```bash
python lms_prototype.py
```

> Update the file name and add any required arguments or audio device setup.

## Project Structure

```
.
├── lms_prototype.py   # 2-mic LMS adaptive filter (sounddevice)
├── models/            # Conv-TasNet / DCCRN model definitions
├── train/             # PyTorch training scripts
├── deploy/            # TensorRT export and inference
└── README.md
```

> Adjust this tree to match the repository's actual layout.

## Roadmap

- Integrate the learned model with the adaptive baseline
- Train on the datasets above and evaluate against the performance targets
- Deploy and optimise on Jetson hardware
- Add the 3-mic array and headset output to the full pipeline

## Team

Team UpperMoons
