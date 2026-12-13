
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "02_dataset" / "unseen_snr_data"
RESULTS_DIR = PROJECT_DIR / "05_results" / "unseen_snr"

# Load test dataset
data = np.load(DATA_DIR / "test_data.npz")

X_test = data["X"]
Y_test = data["Y"]
snr_test = data["snr_db"]

print("====================================")
print("UNSEEN-SNR BASELINE EVALUATION")
print("====================================")

results = []

for snr in np.unique(snr_test):

    indices = np.where(snr_test == snr)[0]

    noisy_input = X_test[indices]
    true_channel = Y_test[indices]

    error = np.sum((noisy_input - true_channel) ** 2)
    power = np.sum(true_channel ** 2)

    nmse = error / power
    nmse_db = 10 * np.log10(nmse)

    results.append((snr, nmse, nmse_db))

    print(
        f"SNR: {snr:4.0f} dB | "
        f"Baseline NMSE: {nmse:.6f} | "
        f"NMSE (dB): {nmse_db:.3f}"
    )

print("\nOVERALL BASELINE")

total_error = np.sum((X_test - Y_test) ** 2)
total_power = np.sum(Y_test ** 2)

overall_nmse = total_error / total_power

print("Overall NMSE:", overall_nmse)
print("Overall NMSE (dB):", 10 * np.log10(overall_nmse))

print("\nBaseline evaluation completed!")
