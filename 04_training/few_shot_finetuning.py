import sys
import csv
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

# ============================================================
# 1. CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.00001

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "02_dataset"
CALIBRATION_DIR = DATA_DIR / "calibration_data"
TEST_DIR = DATA_DIR / "unseen_snr_data"

RESULTS_DIR = PROJECT_DIR / "05_results" / "few_shot"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ORIGINAL_MODEL_PATH = (
    PROJECT_DIR / "05_results" / "unseen_snr"
    / "best_unseen_snr_model.pth"
)

ADAPTED_MODEL_PATH = (
    RESULTS_DIR / "best_few_shot_model.pth"
)

torch.manual_seed(42)
np.random.seed(42)

print("Device:", DEVICE)


# ============================================================
# 2. IMPORT MODEL
# ============================================================

sys.path.insert(0, str(PROJECT_DIR / "03_models"))

from hybrid_model import HybridCNNTransformer


# ============================================================
# 3. LOAD CALIBRATION DATA
# ============================================================

print("\nLoading calibration data...")

calibration_data = np.load(
    CALIBRATION_DIR / "calibration_data.npz"
)

X_adapt = torch.tensor(
    calibration_data["X_adapt"],
    dtype=torch.float32
)

Y_adapt = torch.tensor(
    calibration_data["Y_adapt"],
    dtype=torch.float32
)

X_val = torch.tensor(
    calibration_data["X_val"],
    dtype=torch.float32
)

Y_val = torch.tensor(
    calibration_data["Y_val"],
    dtype=torch.float32
)

print("Adaptation input:", X_adapt.shape)
print("Adaptation target:", Y_adapt.shape)
print("Validation input:", X_val.shape)
print("Validation target:", Y_val.shape)


# ============================================================
# 4. LOAD UNTOUCHED 14 dB TEST DATA
# ============================================================

print("\nLoading independent test data...")

test_data = np.load(
    TEST_DIR / "test_data.npz"
)

X_test_all = test_data["X"]
Y_test_all = test_data["Y"]
snr_test = test_data["snr_db"]

test_indices = np.where(snr_test == 14)[0]

X_test = torch.tensor(
    X_test_all[test_indices],
    dtype=torch.float32
)

Y_test = torch.tensor(
    Y_test_all[test_indices],
    dtype=torch.float32
)

print("14 dB test samples:", len(X_test))


# ============================================================
# 5. LOAD ORIGINAL TRAINED MODEL
# ============================================================

model = HybridCNNTransformer().to(DEVICE)

model.load_state_dict(
    torch.load(
        ORIGINAL_MODEL_PATH,
        map_location=DEVICE
    )
)

print("\nOriginal pretrained model loaded successfully!")


# ============================================================
# 6. EVALUATION FUNCTION
# ============================================================

def calculate_nmse(model, inputs, targets):

    model.eval()

    with torch.no_grad():

        predictions = model(inputs.to(DEVICE))

        error = torch.sum(
            (predictions - targets.to(DEVICE)) ** 2
        ).item()

        power = torch.sum(
            targets.to(DEVICE) ** 2
        ).item()

    nmse = error / power
    nmse_db = 10 * np.log10(nmse)

    return nmse, nmse_db


# ============================================================
# 7. EVALUATE ORIGINAL MODEL BEFORE ADAPTATION
# ============================================================

original_nmse, original_nmse_db = calculate_nmse(
    model,
    X_test,
    Y_test
)

# Noisy-input baseline on the same test samples
baseline_error = torch.sum(
    (X_test - Y_test) ** 2
).item()

baseline_power = torch.sum(
    Y_test ** 2
).item()

baseline_nmse = baseline_error / baseline_power
baseline_nmse_db = 10 * np.log10(baseline_nmse)

print("\n====================================")
print("14 dB BEFORE FINE-TUNING")
print("====================================")

print(f"Noisy baseline NMSE: {baseline_nmse:.6f}")
print(f"Noisy baseline dB  : {baseline_nmse_db:.3f}")

print(f"Original model NMSE: {original_nmse:.6f}")
print(f"Original model dB  : {original_nmse_db:.3f}")


# ============================================================
# 8. CREATE DATA LOADERS
# ============================================================

adapt_loader = DataLoader(
    TensorDataset(X_adapt, Y_adapt),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    TensorDataset(X_val, Y_val),
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# 9. CONFIGURE FINE-TUNING
# ============================================================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_loss = float("inf")

print("\nStarting few-shot fine-tuning...")
print("Adaptation samples: 80")
print("Validation samples: 20")
print("Learning rate:", LEARNING_RATE)


# ============================================================
# 10. FINE-TUNING LOOP
# ============================================================

for epoch in range(EPOCHS):

    model.train()

    train_loss_sum = 0.0

    for inputs, targets in adapt_loader:

        inputs = inputs.to(DEVICE)
        targets = targets.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, targets)

        loss.backward()

        optimizer.step()

        train_loss_sum += loss.item() * inputs.size(0)

    train_loss = train_loss_sum / len(X_adapt)

    # Validation
    model.eval()

    val_loss_sum = 0.0

    with torch.no_grad():

        for inputs, targets in val_loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            outputs = model(inputs)

            loss = criterion(outputs, targets)

            val_loss_sum += loss.item() * inputs.size(0)

    val_loss = val_loss_sum / len(X_val)

    # Save best adapted model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            ADAPTED_MODEL_PATH
        )

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.6f} "
        f"Val Loss: {val_loss:.6f}"
    )


# ============================================================
# 11. LOAD BEST ADAPTED MODEL
# ============================================================

model.load_state_dict(
    torch.load(
        ADAPTED_MODEL_PATH,
        map_location=DEVICE
    )
)

print("\nBest adapted model loaded successfully!")


# ============================================================
# 12. FINAL EVALUATION ON UNTOUCHED TEST DATA
# ============================================================

adapted_nmse, adapted_nmse_db = calculate_nmse(
    model,
    X_test,
    Y_test
)

improvement_db = original_nmse_db - adapted_nmse_db

print("\n====================================")
print("FEW-SHOT CALIBRATION RESULTS")
print("====================================")

print(f"Baseline NMSE: {baseline_nmse:.6f}")
print(f"Baseline dB  : {baseline_nmse_db:.3f}")

print(f"\nOriginal model NMSE: {original_nmse:.6f}")
print(f"Original model dB  : {original_nmse_db:.3f}")

print(f"\nAdapted model NMSE: {adapted_nmse:.6f}")
print(f"Adapted model dB  : {adapted_nmse_db:.3f}")

print(f"\nImprovement after adaptation: {improvement_db:.3f} dB")


# ============================================================
# 13. SAVE RESULTS
# ============================================================

results_file = RESULTS_DIR / "few_shot_results.csv"

with open(results_file, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Method",
        "NMSE",
        "NMSE (dB)"
    ])

    writer.writerow([
        "Noisy input baseline",
        baseline_nmse,
        baseline_nmse_db
    ])

    writer.writerow([
        "Original CNN-Transformer",
        original_nmse,
        original_nmse_db
    ])

    writer.writerow([
        "Few-shot adapted CNN-Transformer",
        adapted_nmse,
        adapted_nmse_db
    ])

print("\nSaved results:", results_file)
print("Saved adapted model:", ADAPTED_MODEL_PATH)

print("\n====================================")
print("FEW-SHOT EXPERIMENT COMPLETED")
print("====================================")