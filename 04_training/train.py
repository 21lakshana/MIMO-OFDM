
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
import sys

# ============================================================
# 1. CONFIGURATION
# ============================================================

BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "02_dataset" / "data"
RESULTS_DIR = PROJECT_DIR / "05_results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)

print("Training device:", DEVICE)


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

    return X, Y


print("\nLoading datasets...")

X_train, Y_train = load_dataset("train_data.npz")
X_val, Y_val = load_dataset("validation_data.npz")
X_test, Y_test = load_dataset("test_data.npz")

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Testing data:", X_test.shape)


# ============================================================
# 4. CREATE DATA LOADERS
# ============================================================

train_dataset = TensorDataset(X_train, Y_train)
val_dataset = TensorDataset(X_val, Y_val)
test_dataset = TensorDataset(X_test, Y_test)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# 5. INITIALIZE MODEL
# ============================================================

model = HybridCNNTransformer().to(DEVICE)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nModel initialized successfully!")


# ============================================================
# 6. TRAINING AND VALIDATION
# ============================================================

train_losses = []
val_losses = []

best_val_loss = float("inf")

model_path = RESULTS_DIR / "best_hybrid_model.pth"

print("\nStarting model training...\n")

for epoch in range(EPOCHS):

    # Training
    model.train()

    running_train_loss = 0.0

    for inputs, targets in train_loader:

        inputs = inputs.to(DEVICE)
        targets = targets.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, targets)

        loss.backward()

        optimizer.step()

        running_train_loss += loss.item() * inputs.size(0)

    epoch_train_loss = (
        running_train_loss / len(train_dataset)
    )

    # Validation
    model.eval()

    running_val_loss = 0.0

    with torch.no_grad():

        for inputs, targets in val_loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            outputs = model(inputs)

            loss = criterion(outputs, targets)

            running_val_loss += loss.item() * inputs.size(0)

    epoch_val_loss = (
        running_val_loss / len(val_dataset)
    )

    train_losses.append(epoch_train_loss)
    val_losses.append(epoch_val_loss)

    # Save best model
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
# 8. TEST MODEL AND CALCULATE NMSE
# ============================================================

total_squared_error = 0.0
total_channel_power = 0.0

with torch.no_grad():

    for inputs, targets in test_loader:

        inputs = inputs.to(DEVICE)
        targets = targets.to(DEVICE)

        predictions = model(inputs)

        total_squared_error += torch.sum(
            (predictions - targets) ** 2
        ).item()

        total_channel_power += torch.sum(
            targets ** 2
        ).item()


test_mse = total_squared_error / (
    len(test_dataset) * 8 * 64
)

test_nmse = (
    total_squared_error / total_channel_power
)

test_nmse_db = 10 * np.log10(test_nmse)

print("\n====================================")
print("MODEL EVALUATION")
print("====================================")

print(f"Test MSE: {test_mse:.6f}")
print(f"Test NMSE: {test_nmse:.6f}")
print(f"Test NMSE (dB): {test_nmse_db:.3f} dB")


# ============================================================
# 9. PLOT TRAINING AND VALIDATION LOSS
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")

plt.title("CNN-Transformer Training Performance")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "training_loss.png",
    dpi=300
)

plt.show()


# ============================================================
# 10. SAVE TRAINING HISTORY
# ============================================================

np.savez(
    RESULTS_DIR / "training_history.npz",
    train_loss=np.array(train_losses),
    val_loss=np.array(val_losses)
)

print("\n====================================")
print("TRAINING COMPLETED SUCCESSFULLY")
print("====================================")

print("Best model:", model_path)
print("Results folder:", RESULTS_DIR)
