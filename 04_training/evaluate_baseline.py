
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "02_dataset" / "data"

# Load test dataset
data = np.load(DATA_DIR / "test_data.npz")

X_test = data["X"]
Y_test = data["Y"]

# Raw noisy observation baseline
squared_error = np.sum((X_test - Y_test) ** 2)
channel_power = np.sum(Y_test ** 2)

baseline_nmse = squared_error / channel_power
baseline_nmse_db = 10 * np.log10(baseline_nmse)

print("NOISY INPUT BASELINE")
print("-----------------------------")
print("Test samples:", len(X_test))
print("Baseline NMSE:", baseline_nmse)
print("Baseline NMSE (dB):", baseline_nmse_db)

print("\nTRAINED MODEL")
print("-----------------------------")
print("Model NMSE: 0.050245")
print("Model NMSE (dB): -12.989")

print("\nCOMPARISON")
print("-----------------------------")

print(
    "NMSE improvement:",
    baseline_nmse - 0.050245
)

print(
    "Improvement in dB:",
    baseline_nmse_db - (-12.989)
)
