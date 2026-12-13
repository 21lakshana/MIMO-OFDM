
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd
import sys
import time

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

# ============================================================
# 1. CONFIGURATION
# ============================================================

BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "02_dataset" / "data"
MODEL_DIR = PROJECT_DIR / "03_models"
RESULTS_DIR = PROJECT_DIR / "05_results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)

sys.path.insert(0, str(MODEL_DIR))

from cnn_model import CNNChannelEstimator
from transformer_model import TransformerChannelEstimator
from hybrid_model import HybridCNNTransformer


# ============================================================
# 2. LOAD DATASETS
# ============================================================

def load_data(filename):

    data = np.load(DATA_DIR / filename)

    X = torch.tensor(data["X"], dtype=torch.float32)
    Y = torch.tensor(data["Y"], dtype=torch.float32)

    return X, Y


X_train, Y_train = load_data("train_data.npz")
X_val, Y_val = load_data("validation_data.npz")
X_test, Y_test = load_data("test_data.npz")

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
# 3. MODEL DEFINITIONS
# ============================================================

models = {
    "CNN": CNNChannelEstimator(),
    "Transformer": TransformerChannelEstimator(),
    "CNN-Transformer": HybridCNNTransformer()
}


# ============================================================
# 4. TRAIN AND EVALUATE EACH MODEL
# ============================================================

results = []

for model_name, model in models.items():

    print("\n====================================")
    print("TRAINING:", model_name)
    print("====================================")

    model = model.to(DEVICE)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")
    best_weights = None

    train_start = time.time()

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0

        for inputs, targets in train_loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)

        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0

        with torch.no_grad():

            for inputs, targets in val_loader:

                inputs = inputs.to(DEVICE)
                targets = targets.to(DEVICE)

                outputs = model(inputs)

                loss = criterion(outputs, targets)

                val_loss += loss.item() * inputs.size(0)

        val_loss /= len(val_loader.dataset)

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_weights = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        print(
            f"{model_name} | "
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )

    training_time = time.time() - train_start

    # Restore best validation checkpoint
    model.load_state_dict(best_weights)
    model.eval()

    # Save model weights
    model_filename = (
        model_name.lower().replace("-", "_") + "_comparison.pth"
    )

    torch.save(
        model.state_dict(),
        RESULTS_DIR / model_filename
    )

    # Test evaluation
    total_error = 0.0
    total_power = 0.0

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

    test_mse = total_error / (
        len(test_loader.dataset) * 8 * 64
    )

    test_nmse = total_error / total_power

    test_nmse_db = 10 * np.log10(test_nmse)

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    results.append({
        "Model": model_name,
        "Test MSE": test_mse,
        "Test NMSE": test_nmse,
        "Test NMSE (dB)": test_nmse_db,
        "Parameters": parameters,
        "Training Time (seconds)": training_time
    })

    print("\nEvaluation:", model_name)
    print("Test MSE:", test_mse)
    print("Test NMSE:", test_nmse)
    print("Test NMSE (dB):", test_nmse_db)
    print("Parameters:", parameters)
    print("Training time:", round(training_time, 2), "seconds")


# ============================================================
# 5. SAVE COMPARISON TABLE
# ============================================================

df = pd.DataFrame(results)

df.to_csv(
    RESULTS_DIR / "architecture_comparison.csv",
    index=False
)

print("\n====================================")
print("ARCHITECTURE COMPARISON")
print("====================================")

print(df.to_string(index=False))


# ============================================================
# 6. PLOT NMSE COMPARISON
# ============================================================

plt.figure(figsize=(9, 5))

plt.bar(
    df["Model"],
    df["Test NMSE (dB)"]
)

plt.ylabel("Test NMSE (dB)")
plt.xlabel("Model")
plt.title("Channel Estimation: Architecture Comparison")

plt.grid(axis="y")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "architecture_comparison.png",
    dpi=300
)

plt.show()

print("\nComparison completed successfully!")
print("Results saved in:", RESULTS_DIR)
