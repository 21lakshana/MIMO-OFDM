
import numpy as np
from pathlib import Path

# ============================================================
# 1. SYSTEM CONFIGURATION
# ============================================================

NUM_TRAIN_SAMPLES = 2100
NUM_VAL_SAMPLES = 450
NUM_TEST_SAMPLES = 450

NUM_TX = 2
NUM_RX = 2
NUM_SUBCARRIERS = 64
NUM_CHANNEL_TAPS = 8

# Training and validation SNR values
TRAIN_SNR_VALUES = np.array(
    [0, 2, 4, 6, 8, 10, 12],
    dtype=np.float32
)

# Completely excluded from training and validation
TEST_SNR_VALUES = np.array(
    [14, 16, 18, 20],
    dtype=np.float32
)

RANDOM_SEED = 123

rng = np.random.default_rng(RANDOM_SEED)

# Separate output folder to protect original dataset
OUTPUT_DIR = Path(__file__).resolve().parent / "unseen_snr_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CHANNEL GENERATION
# ============================================================

def generate_channel():

    taps = (
        rng.standard_normal(
            (NUM_RX, NUM_TX, NUM_CHANNEL_TAPS)
        )
        + 1j * rng.standard_normal(
            (NUM_RX, NUM_TX, NUM_CHANNEL_TAPS)
        )
    ) / np.sqrt(2)

    power_profile = np.exp(
        -np.arange(NUM_CHANNEL_TAPS) / 2.0
    )

    power_profile /= np.sum(power_profile)

    taps *= np.sqrt(power_profile)[None, None, :]

    channel = np.fft.fft(
        taps,
        n=NUM_SUBCARRIERS,
        axis=-1
    )

    return channel


# ============================================================
# 3. COMPLEX TO REAL-VALUED FEATURES
# ============================================================

def convert_to_real_channels(channel):

    features = []

    for rx in range(NUM_RX):

        for tx in range(NUM_TX):

            features.append(channel[rx, tx, :].real)
            features.append(channel[rx, tx, :].imag)

    return np.asarray(features, dtype=np.float32)


# ============================================================
# 4. GENERATE SAMPLES FOR SPECIFIED SNR VALUES
# ============================================================

def generate_samples(num_samples, allowed_snr_values, name):

    X = []
    Y = []
    snr_values = []

    print(f"\nGenerating {name} dataset...")

    for sample in range(num_samples):

        # Independent channel realization
        H = generate_channel()

        # Choose only from permitted SNR values
        snr_db = rng.choice(allowed_snr_values)

        noise_variance = 10 ** (-snr_db / 10)

        noise = np.sqrt(noise_variance / 2) * (
            rng.standard_normal(H.shape)
            + 1j * rng.standard_normal(H.shape)
        )

        H_observed = H + noise

        X.append(convert_to_real_channels(H_observed))
        Y.append(convert_to_real_channels(H))
        snr_values.append(snr_db)

        if (sample + 1) % 500 == 0:
            print(f"{sample + 1}/{num_samples} samples generated")

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(Y, dtype=np.float32),
        np.asarray(snr_values, dtype=np.float32)
    )


# ============================================================
# 5. SAVE DATASET
# ============================================================

def save_dataset(name, X, Y, snr_values):

    file_path = OUTPUT_DIR / f"{name}_data.npz"

    np.savez_compressed(
        file_path,
        X=X,
        Y=Y,
        snr_db=snr_values
    )

    print(f"\nSaved: {file_path}")
    print("Input shape :", X.shape)
    print("Target shape:", Y.shape)
    print("SNR values  :", np.unique(snr_values))


# ============================================================
# 6. MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    # Training dataset: only 0-12 dB
    X_train, Y_train, SNR_train = generate_samples(
        NUM_TRAIN_SAMPLES,
        TRAIN_SNR_VALUES,
        "Training"
    )

    # Validation dataset: only 0-12 dB
    X_val, Y_val, SNR_val = generate_samples(
        NUM_VAL_SAMPLES,
        TRAIN_SNR_VALUES,
        "Validation"
    )

    # Test dataset: only 14-20 dB
    X_test, Y_test, SNR_test = generate_samples(
        NUM_TEST_SAMPLES,
        TEST_SNR_VALUES,
        "Unseen test"
    )

    save_dataset("train", X_train, Y_train, SNR_train)
    save_dataset("validation", X_val, Y_val, SNR_val)
    save_dataset("test", X_test, Y_test, SNR_test)

    print("\n====================================")
    print("UNSEEN-SNR DATASET COMPLETED")
    print("====================================")

    print("Training samples  :", len(X_train))
    print("Validation samples:", len(X_val))
    print("Test samples      :", len(X_test))

    print("\nTraining SNR:", np.unique(SNR_train))
    print("Validation SNR:", np.unique(SNR_val))
    print("Unseen test SNR:", np.unique(SNR_test))

    print("\nDataset folder:", OUTPUT_DIR)
