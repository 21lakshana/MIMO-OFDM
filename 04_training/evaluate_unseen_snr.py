
import numpy as np
import torch
import matplotlib.pyplot as plt

from pathlib import Path
import sys

# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "02_dataset" / "unseen_snr_data"
RESULTS_DIR = PROJECT_DIR / "05_results" / "unseen_snr"

DEVICE = torch.device("cpu")

sys.path.insert(0, str(PROJECT_DIR / "03_models"))

from hybrid_model import HybridCNNTransformer

# ============================================================
# 2. LOAD TEST DATA
# ============================================================

data = np.load(DATA_DIR / "test_data.npz")

X_test = torch.tensor(data["X"], dtype=torch.float32)
Y_test = torch.tensor(data["Y"], dtype=torch.float32)

snr_test = data["snr_db"]

print("Test input shape:", X_test.shape)
print("Test target shape:", Y_test.shape)

# ============================================================
# 3. LOAD TRAINED MODEL
# ============================================================

model = HybridCNNTransformer().to(DEVICE)

model_path = RESULTS_DIR / "best_unseen_snr_model.pth"

model.load_state_dict(
    torch.load(model_path, map_location=DEVICE)
)

model.eval()

print("\nSaved model loaded successfully!")

# ============================================================
# 4. GENERATE PREDICTIONS
# ============================================================

with torch.no_grad():

    predictions = model(X_test.to(DEVICE))

# Keep both predictions and targets as NumPy arrays
predictions = predictions.cpu().numpy()
true_channels = Y_test.numpy()

# ============================================================
# 5. CALCULATE NMSE FOR EACH SNR
# ============================================================

snr_results = []

print("\n====================================")
print("UNSEEN-SNR EVALUATION")
print("====================================")

for snr_value in np.unique(snr_test):

    indices = np.where(snr_test == snr_value)[0]

    actual = true_channels[indices]
    estimated = predictions[indices]

    error = np.sum((estimated - actual) ** 2)
    power = np.sum(actual ** 2)

    nmse = error / power
    nmse_db = 10 * np.log10(nmse)

    snr_results.append((snr_value, nmse, nmse_db))

    print(
        f"SNR: {snr_value:4.0f} dB | "
        f"NMSE: {nmse:.6f} | "
        f"NMSE (dB): {nmse_db:.3f}"
    )

# ============================================================
# 6. SAVE RESULTS
# ============================================================

np.savetxt(
    RESULTS_DIR / "unseen_snr_results.csv",
    np.array(snr_results),
    delimiter=",",
    header="SNR_dB,NMSE,NMSE_dB",
    comments=""
)

# ============================================================
# 7. PLOT RESULTS
# ============================================================

snr_values = [row[0] for row in snr_results]
nmse_values = [row[2] for row in snr_results]

plt.figure(figsize=(8, 5))

plt.plot(
    snr_values,
    nmse_values,
    marker="o",
    linewidth=2,
    label="CNN-Transformer"
)

plt.xlabel("Unseen SNR (dB)")
plt.ylabel("NMSE (dB)")

plt.title("Generalisation to Unseen SNR Conditions")

plt.xticks(snr_values)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "unseen_snr_nmse.png",
    dpi=300
)

plt.show()

print("\nPer-SNR evaluation completed successfully!")
