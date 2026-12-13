
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# PARAMETERS
# -----------------------------
N = 64
NUM_TRIALS = 500
NUM_TX = 2
NUM_RX = 2

SNR_DB_VALUES = np.arange(0, 21, 2)

# -----------------------------
# ORTHOGONAL PILOTS
# -----------------------------
# Each column represents one pilot time slot.
# The two transmit antennas use different
# pilot patterns to separate their channels.

P = np.array([
    [1, 1],
    [1, -1]
], dtype=complex)

ls_nmse_values = []
mmse_nmse_values = []

# -----------------------------
# SIMULATION
# -----------------------------
for snr_db in SNR_DB_VALUES:

    snr_linear = 10 ** (snr_db / 10)

    noise_power = 1 / snr_linear

    total_ls_nmse = 0
    total_mmse_nmse = 0

    for trial in range(NUM_TRIALS):

        # Generate 2x2 Rayleigh channel
        # Shape: subcarrier, receive antenna, transmit antenna

        H = (
            np.random.randn(N, NUM_RX, NUM_TX)
            + 1j * np.random.randn(N, NUM_RX, NUM_TX)
        ) / np.sqrt(2)

        # -----------------------------
        # TRANSMIT PILOTS
        # -----------------------------
        # Received pilot signal:
        # Y = H P + noise

        Y = np.matmul(H, P)

        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(*Y.shape)
            + 1j * np.random.randn(*Y.shape)
        )

        Y = Y + noise

        # -----------------------------
        # LS CHANNEL ESTIMATION
        # -----------------------------
        # P is orthogonal and P P^H = 2I

        H_ls = (
            np.matmul(Y, P.conj().T) / 2
        )

        # -----------------------------
        # MMSE CHANNEL ESTIMATION
        # -----------------------------
        # Assumptions:
        # Channel variance = 1
        # Noise variance is known
        #
        # LS estimate noise variance = noise_power / 2

        ls_noise_variance = noise_power / 2

        H_mmse = H_ls / (
            1 + ls_noise_variance
        )

        # -----------------------------
        # LS NMSE
        # -----------------------------
        ls_error = np.mean(
            np.abs(H - H_ls) ** 2
        )

        channel_power = np.mean(
            np.abs(H) ** 2
        )

        ls_nmse = ls_error / channel_power

        # -----------------------------
        # MMSE NMSE
        # -----------------------------
        mmse_error = np.mean(
            np.abs(H - H_mmse) ** 2
        )

        mmse_nmse = mmse_error / channel_power

        total_ls_nmse += ls_nmse
        total_mmse_nmse += mmse_nmse

    # Average results
    ls_average = total_ls_nmse / NUM_TRIALS
    mmse_average = total_mmse_nmse / NUM_TRIALS

    ls_nmse_values.append(ls_average)
    mmse_nmse_values.append(mmse_average)

    print(
        f"SNR = {snr_db:2d} dB | "
        f"LS NMSE = {ls_average:.6f} | "
        f"MMSE NMSE = {mmse_average:.6f}"
    )

# -----------------------------
# CONVERT TO dB
# -----------------------------
ls_nmse_db = 10 * np.log10(ls_nmse_values)
mmse_nmse_db = 10 * np.log10(mmse_nmse_values)

# -----------------------------
# PLOT
# -----------------------------
plt.figure(figsize=(8, 5))

plt.plot(
    SNR_DB_VALUES,
    ls_nmse_db,
    marker="o",
    label="LS"
)

plt.plot(
    SNR_DB_VALUES,
    mmse_nmse_db,
    marker="s",
    label="MMSE"
)

plt.xlabel("SNR (dB)")
plt.ylabel("NMSE (dB)")
plt.title("2x2 MIMO: LS vs MMSE Channel Estimation")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "mimo_ls_mmse_nmse.png",
    dpi=300
)

plt.show()
