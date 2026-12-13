
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
import sys
import csv

# ============================================================
# 1. CONFIGURATION
# ============================================================

BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "02_dataset" / "unseen_snr_data"
RESULTS_DIR = PROJECT_DIR / "05_results" / "unseen_snr"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)

print("Device:", DEVICE)


# ============================================================
# 2. IMPORT HYBRID MODEL
# ============================================================

sys.path.insert(0, str(PROJECT_DIR / "03_models"))

from hybrid_model import HybridCNNTransformer


# ============================================================
# 3. LOAD DATASETS
# ============================================================

def load_dataset(filename):

    data = np.load(DATA_DIR / filename)

    X = torch.tensor(data["X"], dtype=torch.float32)
    Y = torch.tensor(data["Y"], dtype=torch.float32)

    snr = data["snr_db"]

    return X, Y, snr


print("\nLoading unseen-SNR datasets...")

X_train, Y_train, snr_train = load_dataset("train_data.npz")
X_val, Y_val, snr_val = load_dataset("validation_data.npz")
X_test, Y_test, snr_test = load_dataset("test_data.npz")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("Training SNR:", np.unique(snr_train))
print("Testing SNR:", np.unique(snr_test))


# ============================================================
# 4. DATA LOADERS
# ============================================================

train_loader = DataLoader(
    TensorDataset(X_train, Y_train),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    TensorDataset(X_val, Y_val),
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    TensorDataset(X_test, Y_test),
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# 5. INITIALIZE A FRESH MODEL
# ============================================================

model = HybridCNNTransformer().to(DEVICE)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_loss = float("inf")

train_losses = []
val_losses = []

model_path = RESULTS_DIR / "best_unseen_snr_model.pth"

print("\nStarting training on seen SNR conditions...")


# ============================================================
# 6. TRAINING
# ============================================================

for epoch in range(EPOCHS):

    model.train()

    train_loss_sum = 0.0

    for inputs, targets in train_loader:

        inputs = inputs.to(DEVICE)
        targets = targets.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, targets)

        loss.backward()

        optimizer.step()

        train_loss_sum += loss.item() * inputs.size(0)

    epoch_train_loss = train_loss_sum / len(X_train)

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

    epoch_val_loss = val_loss_sum / len(X_val)

    train_losses.append(epoch_train_loss)
    val_losses.append(epoch_val_loss)

    # Save best validation model
    if epoch_val_loss < best_val_loss:

        best_val_loss = epoch_val_loss

        torch.save(
            model.state_dict(),
            model_path
        )

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {epoch_train_loss:.6f} "
        f"Val Loss: {epoch_val_loss:.6f}"
    )


# ============================================================
# 7. LOAD BEST MODEL
# ============================================================

model.load_state_dict(
    torch.load(model_path, map_location=DEVICE)
)

model.eval()


# ============================================================
# 8. EVALUATE ON UNSEEN TEST DATA
# ============================================================

total_error = 0.0
total_power = 0.0

predictions_list = []

with torch.no_grad():

    for inputs, targets in test_loader:

        inputs = inputs.to(DEVICE)
        targets = targets.to(DEVICE)

        predictions = model(inputs)

        total_error += torch.sum(
            (predictions - targets) ** 2
        ).item()

        total_power += torch.sum(
            targets ** 2
        ).item()

        predictions_list.append(
            predictions.cpu().numpy()
        )


predictions = np.concatenate(predictions_list, axis=0)

test_nmse = total_error / total_power
test_nmse_db = 10 * np.log10(test_nmse)

print("\n====================================")
print("UNSEEN-SNR OVERALL EVALUATION")
print("====================================")

print("Test MSE:", total_error / (len(X_test) * 8 * 64))
print("Test NMSE:", test_nmse)
print("Test NMSE (dB):", test_nmse_db)


# ============================================================
# 9. NMSE FOR EACH UNSEEN SNR
# ============================================================

snr_results = []

for snr_value in np.unique(snr_test):

    indices = np.where(snr_test == snr_value)[0]

    true_channels = Y_test[indices]
    estimated_channels = predictions[indices]

    error = np.sum(
        (estimated_channels - true_channels) ** 2
    )

    power = np.sum(true_channels ** 2)

    nmse = error / power
    nmse_db = 10 * np.log10(nmse)

    snr_results.append((snr_value, nmse, nmse_db))

    print(
        f"SNR: {snr_value:4.0f} dB | "
        f"NMSE: {nmse:.6f} | "
        f"NMSE (dB): {nmse_db:.3f}"
    )


# ============================================================
# 10. SAVE PER-SNR RESULTS
# ============================================================

with open(
    RESULTS_DIR / "unseen_snr_results.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "SNR (dB)",
        "NMSE",
        "NMSE (dB)"
    ])

    writer.writerows(snr_results)


# ============================================================
# 11. PLOT TRAINING LOSS
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Training on Seen SNR Conditions")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "unseen_snr_training_loss.png",
    dpi=300
)

plt.close()


# ============================================================
# 12. PLOT UNSEEN-SNR PERFORMANCE
# ============================================================

snr_values = [item[0] for item in snr_results]
nmse_values = [item[2] for item in snr_results]

plt.figure(figsize=(8, 5))

plt.plot(
    snr_values,
    nmse_values,
    marker="o",
    label="CNN-Transformer"
)

plt.xlabel("Unseen SNR (dB)")
plt.ylabel("NMSE (dB)")
plt.title("Generalisation to Unseen SNR Conditions")

plt.xticks(snr_values)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "unseen_snr_nmse.png",
    dpi=300
)

plt.show()

print("\n====================================")
print("UNSEEN-SNR EXPERIMENT COMPLETED")
print("====================================")

print("Saved model:", model_path)
print("Results folder:", RESULTS_DIR)
