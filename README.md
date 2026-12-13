
# Calibration-Efficient Generalisation of a Hybrid CNN-Transformer for Channel Estimation in MIMO-OFDM Systems

## Overview

This project investigates a hybrid Convolutional Neural Network (CNN) and Transformer model for channel estimation in a 2×2 MIMO-OFDM communication system.

The primary focus is to study the model's ability to generalise to unseen Signal-to-Noise Ratio (SNR) conditions and adapt using a limited number of calibration samples.

The project also aims to evaluate generalisation across different multipath channel profiles and validate the proposed estimator using NMSE and Bit Error Rate (BER).

**Project Type:** Simulation-based research  
**Programming Language:** Python  
**Deep Learning Framework:** PyTorch  
**System Configuration:** 2×2 MIMO, 64 OFDM subcarriers

---

## Research Problem

Accurate channel estimation is essential for reliable wireless communication. In MIMO-OFDM systems, transmitted signals experience multipath fading and noise, making accurate channel estimation challenging.

Conventional methods such as Least Squares (LS) and Minimum Mean Square Error (MMSE) have limitations under changing channel conditions.

Deep-learning-based approaches can learn channel characteristics from simulated data. However, their performance may decrease when they encounter SNR or channel conditions not represented in their training data.

This project investigates whether a hybrid CNN-Transformer model can improve channel-estimation generalisation and whether few-shot adaptation using a small calibration dataset can improve performance under unseen conditions.

---

## Research Objectives

1. Develop a hybrid CNN-Transformer architecture for MIMO-OFDM channel estimation.
2. Compare CNN, Transformer and hybrid CNN-Transformer architectures.
3. Evaluate model performance under unseen SNR conditions.
4. Investigate few-shot adaptation using different calibration dataset sizes.
5. Study generalisation across different multipath channel profiles.
6. Integrate the neural channel estimator into a complete MIMO-OFDM communication system.
7. Compare performance using NMSE and BER.

---

## System Configuration

| Parameter | Configuration |
|---|---|
| Transmit antennas | 2 |
| Receive antennas | 2 |
| OFDM subcarriers | 64 |
| Channel taps | 8 |
| Input representation | Real and imaginary components |
| Input channels | 8 |
| Channel model | Multipath fading |
| Noise model | Complex AWGN |
| Planned modulation | QPSK |

The initial dataset uses an exponential power-delay profile to represent multipath channel characteristics.

---

## Proposed Model Architecture

The hybrid model combines CNN-based feature extraction with Transformer-based attention.

### CNN Feature Extraction

- Conv1D: 8 → 32 channels
- ReLU activation
- Conv1D: 32 → 64 channels
- ReLU activation

The CNN extracts local channel features from neighbouring subcarriers.

### Transformer Encoder

| Parameter | Value |
|---|---:|
| Embedding dimension | 64 |
| Attention heads | 4 |
| Encoder layers | 2 |
| Feedforward dimension | 128 |
| Dropout | 0.1 |
| Activation | GELU |

The Transformer learns relationships between subcarriers using self-attention.

### Output Layer

A linear layer maps the Transformer features back to eight output channels representing the real and imaginary components of the estimated channel.

- Input shape: `(batch_size, 8, 64)`
- Output shape: `(batch_size, 8, 64)`

---

## Current Implementation

The initial research prototype uses simulated channel data and the simplified observation model:

Y = H + N

Where:

- Y represents the noisy channel observation.
- H represents the actual channel.
- N represents complex additive Gaussian noise.

The model learns to estimate H from the noisy observation Y.

**Note:** This is the initial channel-estimation prototype. The complete pilot-based MIMO-OFDM transmitter-receiver system is planned for the next implementation stage.

---

## Experimental Results

### 1. Architecture Comparison

| Model | Test NMSE | NMSE (dB) | Parameters |
|---|---:|---:|---:|
| CNN | 0.053197 | -12.741 | 13,960 |
| Transformer | 0.113331 | -9.457 | 72,136 |
| CNN-Transformer | 0.049328 | -13.069 | 78,568 |

**Observation:** The hybrid CNN-Transformer achieved the lowest test NMSE in this experiment. However, its improvement over CNN was modest compared with its additional parameter count.

### 2. Unseen-SNR Evaluation

The model was trained using SNR values from 0 dB to 12 dB and evaluated at unseen SNR values.

| SNR | NMSE | NMSE (dB) |
|---:|---:|---:|
| 14 dB | 0.017994 | -17.449 |
| 16 dB | 0.015130 | -18.201 |
| 18 dB | 0.013372 | -18.738 |
| 20 dB | 0.012397 | -19.067 |

The results demonstrate that the model can estimate channels at SNR values not included in its training dataset.

### 3. Few-Shot Adaptation

An initial adaptation experiment was conducted using 100 calibration samples at 14 dB.

- 80 samples for adaptation.
- 20 samples for validation.
- 30 fine-tuning epochs.
- Learning rate: 0.00001.
- Optimiser: Adam.

| Method | NMSE | NMSE (dB) |
|---|---:|---:|
| Noisy observation baseline | 0.041225 | -13.848 |
| Original model | 0.017994 | -17.449 |
| Adapted model | 0.016284 | -17.882 |

The adapted model achieved an improvement of approximately 0.434 dB at 14 dB SNR.

---

## Proposed Research Extensions

### 1. Calibration-Efficient Adaptation

Investigate the effect of calibration dataset size on adaptation performance.

Planned sample sizes:

- 10 samples
- 25 samples
- 50 samples
- 100 samples
- 200 samples

Evaluate NMSE, BER and adaptation time.

### 2. Channel-Profile Generalisation

Investigate generalisation across different multipath channel profiles.

Initial plan:

- Training: Exponential power-delay profile.
- Testing: Uniform power-delay profile.
- Compare performance with and without few-shot adaptation.

### 3. Complete MIMO-OFDM Communication System

Develop the complete communication chain:

1. Random bit generation.
2. QPSK modulation.
3. OFDM modulation and pilot insertion.
4. 2×2 MIMO multipath channel.
5. AWGN addition.
6. OFDM receiver.
7. Pilot-based LS/MMSE and CNN-Transformer channel estimation.
8. MIMO equalisation.
9. QPSK demodulation.
10. BER evaluation.

---

## Project Structure

```text
FINAL YEAR PROJ/
│
├── 02_dataset/
│   ├── generate_dataset.py
│   ├── generate_unseen_dataset.py
│   ├── generate_calibration_data.py
│   ├── unseen_snr_data/
│   └── calibration_data/
│
├── 03_models/
│   ├── cnn_model.py
│   ├── transformer_model.py
│   └── hybrid_model.py
│
├── 04_training/
│   ├── train.py
│   ├── compare_architectures.py
│   ├── train_unseen_snr.py
│   ├── evaluate_unseen_snr.py
│   ├── unseen_baseline.py
│   ├── few_shot_finetuning.py
│   └── evaluate_adaptation_all_snr.py
│
├── 05_results/
│   ├── best_hybrid_model.pth
│   ├── unseen_snr/
│   └── few_shot/
│
├── .gitignore
└── README.md
```

The project structure will be expanded as the communication system and additional experiments are implemented.

---

## Installation and Setup

### Prerequisites

- Python 3.12
- PyTorch
- NumPy
- Matplotlib

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd <REPOSITORY_NAME>
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install torch numpy matplotlib
```

### 5. Run the initial experiments

Generate the dataset:

```bash
python 02_dataset/generate_dataset.py
```

Train the hybrid model:

```bash
python 04_training/train.py
```

Compare architectures:

```bash
python 04_training/compare_architectures.py
```

Generate unseen-SNR data:

```bash
python 02_dataset/generate_unseen_dataset.py
```

Train and evaluate the unseen-SNR model:

```bash
python 04_training/train_unseen_snr.py
python 04_training/evaluate_unseen_snr.py
```

Generate calibration data and perform adaptation:

```bash
python 02_dataset/generate_calibration_data.py
python 04_training/few_shot_finetuning.py
python 04_training/evaluate_adaptation_all_snr.py
```

Run commands from the repository root. Generate the required datasets and checkpoints before running dependent scripts.

---

## Evaluation Metrics

### Normalised Mean Square Error (NMSE)

NMSE measures the difference between the estimated and actual channel.

NMSE = E[||H_estimated - H||²] / E[||H||²]

A lower NMSE indicates better channel-estimation accuracy.

### Bit Error Rate (BER)

BER = Incorrectly received bits / Total transmitted bits

A lower BER indicates more reliable communication.

---

## Expected Outcomes

- Hybrid CNN-Transformer channel-estimation framework.
- Generalisation evaluation under unseen SNR conditions.
- Analysis of few-shot calibration data requirements.
- Evaluation across different multipath channel profiles.
- Comparison with conventional LS and MMSE estimators.
- BER-based validation in a complete MIMO-OFDM system.

---

## Limitations and Future Work

The current prototype uses a simplified noisy-channel observation model. It does not yet represent the complete pilot-based MIMO-OFDM receiver.

The following are planned extensions:

- Complete MIMO-OFDM transmitter-receiver implementation.
- Pilot-based neural channel-estimator integration.
- Calibration-efficiency experiments.
- Channel-profile generalisation.
- BER-based performance validation.
- Future investigation of Doppler effects and time-varying channels.

---

## Research Focus

**How effectively can a hybrid CNN-Transformer channel estimator generalise to unseen SNR and multipath channel conditions, and how much labelled calibration data is required to improve its performance?**

---

## Technologies

Python | PyTorch | NumPy | Matplotlib | Deep Learning | MIMO-OFDM | Wireless Communication
