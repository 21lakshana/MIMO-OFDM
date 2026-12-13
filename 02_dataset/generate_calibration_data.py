import numpy as np
from pathlib import Path

# ============================================================
# 1. CONFIGURATION
# ============================================================

NUM_SAMPLES = 100

NUM_TX = 2
NUM_RX = 2
NUM_SUBCARRIERS = 64
NUM_CHANNEL_TAPS = 8

CALIBRATION_SNR = 14.0

# Different from the original unseen-SNR dataset seed (123)
RANDOM_SEED = 456

rng = np.random.default_rng(RANDOM_SEED)

OUTPUT_DIR = Path(__file__).resolve().parent / "calibration_data"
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
# 3. COMPLEX CHANNEL TO REAL CHANNELS
# ============================================================

def convert_to_real_channels(channel):

    features = []

    for rx in range(NUM_RX):

        for tx in range(NUM_TX):

            features.append(channel[rx, tx, :].real)
            features.append(channel[rx, tx, :].imag)

    return np.asarray(features, dtype=np.float32)


# ============================================================
# 4. GENERATE CALIBRATION SAMPLES
# ============================================================

def generate_samples():

    X = []
    Y = []

    print("Generating 100 independent samples at 14 dB...")

    for sample in range(NUM_SAMPLES):

        H = generate_channel()

        noise_variance = 10 ** (-CALIBRATION_SNR / 10)

        noise = np.sqrt(noise_variance / 2) * (
            rng.standard_normal(H.shape)
            + 1j * rng.standard_normal(H.shape)
        )

        H_observed = H + noise

        X.append(convert_to_real_channels(H_observed))
        Y.append(convert_to_real_channels(H))

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(Y, dtype=np.float32)
    )


# ============================================================
# 5. SPLIT INTO ADAPTATION AND VALIDATION SETS
# ============================================================

if __name__ == "__main__":

    X, Y = generate_samples()

    # Shuffle independently before splitting
    indices = rng.permutation(NUM_SAMPLES)

    adaptation_indices = indices[:80]
    validation_indices = indices[80:]

    X_adapt = X[adaptation_indices]
    Y_adapt = Y[adaptation_indices]

    X_val = X[validation_indices]
    Y_val = Y[validation_indices]

    output_file = OUTPUT_DIR / "calibration_data.npz"

    np.savez_compressed(
        output_file,
        X_adapt=X_adapt,
        Y_adapt=Y_adapt,
        X_val=X_val,
        Y_val=Y_val
    )

    print("\n====================================")
    print("CALIBRATION DATASET COMPLETED")
    print("====================================")

    print("Adaptation samples:", X_adapt.shape)
    print("Validation samples:", X_val.shape)
    print("SNR:", CALIBRATION_SNR, "dB")

    print("\nSaved:", output_file)