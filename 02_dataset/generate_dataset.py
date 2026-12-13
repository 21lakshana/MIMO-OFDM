
import numpy as np
from pathlib import Path

# ============================================================
# 1. SYSTEM CONFIGURATION
# ============================================================

NUM_SAMPLES = 3000

NUM_TX = 2
NUM_RX = 2
NUM_SUBCARRIERS = 64

NUM_CHANNEL_TAPS = 8

SNR_MIN_DB = 0
SNR_MAX_DB = 20

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

# Save datasets inside 02_dataset/data
OUTPUT_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. GENERATE A FREQUENCY-SELECTIVE MIMO CHANNEL
# ============================================================

def generate_channel():

    # Complex channel impulse responses:
    # (receive antennas, transmit antennas, channel taps)

    taps = (
        rng.standard_normal(
            (NUM_RX, NUM_TX, NUM_CHANNEL_TAPS)
        )
        + 1j * rng.standard_normal(
            (NUM_RX, NUM_TX, NUM_CHANNEL_TAPS)
        )
    ) / np.sqrt(2)

    # Exponentially decreasing power delay profile
    power_profile = np.exp(
        -np.arange(NUM_CHANNEL_TAPS) / 2.0
    )

    power_profile /= np.sum(power_profile)

    taps *= np.sqrt(power_profile)[None, None, :]

    # Convert channel impulse response into frequency response
    channel = np.fft.fft(
        taps,
        n=NUM_SUBCARRIERS,
        axis=-1
    )

    return channel


# ============================================================
# 3. CONVERT COMPLEX CHANNEL INTO REAL-VALUED FEATURES
# ============================================================

def convert_to_real_channels(channel):

    features = []

    for rx in range(NUM_RX):
        for tx in range(NUM_TX):

            features.append(
                channel[rx, tx, :].real
            )

            features.append(
                channel[rx, tx, :].imag
            )

    return np.asarray(features, dtype=np.float32)


# ============================================================
# 4. GENERATE INPUT AND TARGET DATA
# ============================================================

def generate_dataset():

    X = []
    Y = []
    snr_values = []

    print("Generating MIMO-OFDM channel dataset...")

    for sample in range(NUM_SAMPLES):

        # Generate true channel
        H = generate_channel()

        # Random SNR for each sample
        snr_db = rng.uniform(SNR_MIN_DB, SNR_MAX_DB)

        # Average channel power is normalized to 1
        noise_variance = 10 ** (-snr_db / 10)

        # Complex AWGN
        noise = np.sqrt(noise_variance / 2) * (
            rng.standard_normal(H.shape)
            + 1j * rng.standard_normal(H.shape)
        )

        # Noisy pilot-based channel observations
        H_observed = H + noise

        # Input: noisy observations
        X.append(convert_to_real_channels(H_observed))

        # Target: actual channel
        Y.append(convert_to_real_channels(H))

        snr_values.append(snr_db)

        if (sample + 1) % 500 == 0:
            print(f"Generated {sample + 1}/{NUM_SAMPLES} samples")

    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    snr_values = np.asarray(snr_values, dtype=np.float32)

    return X, Y, snr_values


# ============================================================
# 5. SPLIT INTO TRAINING, VALIDATION AND TEST DATA
# ============================================================

def split_dataset(X, Y, snr_values):

    indices = rng.permutation(len(X))

    train_end = int(TRAIN_RATIO * len(X))
    val_end = int((TRAIN_RATIO + VAL_RATIO) * len(X))

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    datasets = {
        "train": (X[train_idx], Y[train_idx], snr_values[train_idx]),
        "validation": (X[val_idx], Y[val_idx], snr_values[val_idx]),
        "test": (X[test_idx], Y[test_idx], snr_values[test_idx])
    }

    return datasets


# ============================================================
# 6. SAVE DATASETS
# ============================================================

def save_datasets(datasets):

    for name, (X, Y, snr) in datasets.items():

        file_path = OUTPUT_DIR / f"{name}_data.npz"

        np.savez_compressed(
            file_path,
            X=X,
            Y=Y,
            snr_db=snr
        )

        print(f"\nSaved: {file_path}")
        print("Input shape :", X.shape)
        print("Target shape:", Y.shape)


# ============================================================
# 7. MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    X, Y, snr_values = generate_dataset()

    datasets = split_dataset(X, Y, snr_values)

    save_datasets(datasets)

    print("\n===================================")
    print("DATASET GENERATION COMPLETED")
    print("===================================")
    print("Total samples:", len(X))
    print("Input shape:", X.shape)
    print("Target shape:", Y.shape)
    print("Dataset folder:", OUTPUT_DIR)
