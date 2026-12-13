import sys
import csv
import numpy as np
import torch
from pathlib import Path

# ============================================================
# 1. CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "02_dataset" / "unseen_snr_data"

ORIGINAL_MODEL_PATH = (
    PROJECT_DIR / "05_results" / "unseen_snr"
    / "best_unseen_snr_model.pth"
)

ADAPTED_MODEL_PATH = (
    PROJECT_DIR / "05_results" / "few_shot"
    / "best_few_shot_model.pth"
)

RESULTS_DIR = PROJECT_DIR / "05_results" / "few_shot"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_DIR / "03_models"))

from hybrid_model import HybridCNNTransformer


# ============================================================
# 2. LOAD TEST DATA
# ============================================================

print("Loading unseen-SNR test dataset...")

data = np.load(DATA_DIR / "test_data.npz")

X = torch.tensor(data["X"], dtype=torch.float32)
Y = torch.tensor(data["Y"], dtype=torch.float32)

snr_values = data["snr_db"]

print("Test input shape:", X.shape)
print("Test target shape:", Y.shape)


# ============================================================
# 3. LOAD BOTH MODELS
# ============================================================

original_model = HybridCNNTransformer().to(DEVICE)

original_model.load_state_dict(
    torch.load(ORIGINAL_MODEL_PATH, map_location=DEVICE)
)

adapted_model = HybridCNNTransformer().to(DEVICE)

adapted_model.load_state_dict(
    torch.load(ADAPTED_MODEL_PATH, map_location=DEVICE)
)

original_model.eval()
adapted_model.eval()

print("\nBoth models loaded successfully!")


# ============================================================
# 4. EVALUATION FUNCTION
# ============================================================

def calculate_nmse(prediction, target):

    error = np.sum((prediction - target) ** 2)
    power = np.sum(target ** 2)

    nmse = error / power
    nmse_db = 10 * np.log10(nmse)

    return nmse, nmse_db


# ============================================================
# 5. GENERATE PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

with torch.no_grad():

    original_predictions = original_model(X).cpu().numpy()

    adapted_predictions = adapted_model(X).cpu().numpy()

X_np = X.numpy()
Y_np = Y.numpy()


# ============================================================
# 6. EVALUATE EACH SNR
# ============================================================

results = []

print("\n==============================================")
print("ORIGINAL VS FEW-SHOT ADAPTED MODEL")
print("==============================================")

print(
    f"{'SNR':>6} | "
    f"{'Baseline':>10} | "
    f"{'Original':>10} | "
    f"{'Adapted':>10} | "
    f"{'Improvement':>11}"
)

for snr in np.unique(snr_values):

    indices = np.where(snr_values == snr)[0]

    true_channel = Y_np[indices]
    noisy_input = X_np[indices]

    original_output = original_predictions[indices]
    adapted_output = adapted_predictions[indices]

    _, baseline_db = calculate_nmse(
        noisy_input, true_channel
    )

    _, original_db = calculate_nmse(
        original_output, true_channel
    )

    _, adapted_db = calculate_nmse(
        adapted_output, true_channel
    )

    improvement = original_db - adapted_db

    results.append([
        snr,
        baseline_db,
        original_db,
        adapted_db,
        improvement
    ])

    print(
        f"{snr:6.0f} | "
        f"{baseline_db:10.3f} | "
        f"{original_db:10.3f} | "
        f"{adapted_db:10.3f} | "
        f"{improvement:11.3f}"
    )


# ============================================================
# 7. SAVE RESULTS
# ============================================================

output_file = RESULTS_DIR / "adaptation_all_snr_results.csv"

with open(output_file, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "SNR (dB)",
        "Baseline NMSE (dB)",
        "Original Model NMSE (dB)",
        "Adapted Model NMSE (dB)",
        "Improvement (dB)"
    ])

    writer.writerows(results)


print("\n==============================================")
print("EVALUATION COMPLETED")
print("==============================================")

print("Results saved to:", output_file)