
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# PARAMETERS
# -----------------------------
N = 64
SNR_DB_VALUES = np.arange(0, 21, 2)
NUM_TRIALS = 500

# Known pilot symbols
pilot_symbols = np.ones(N, dtype=complex)

ls_nmse_values = []
mmse_nmse_values = []

# -----------------------------
# LS AND MMSE ESTIMATION
# -----------------------------
for snr_db in SNR_DB_VALUES:

    snr_linear = 10 ** (snr_db / 10)

    # Noise variance for unit-power pilots
    noise_power = 1 / snr_linear

    total_ls_nmse = 0
    total_mmse_nmse = 0

    for trial in range(NUM_TRIALS):

        # Generate Rayleigh fading channel
        h = (
            np.random.randn(N)
            + 1j * np.random.randn(N)
        ) / np.sqrt(2)

        # Transmit pilots through channel
        received_pilots = h * pilot_symbols

        # Generate complex AWGN
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(N)
            + 1j * np.random.randn(N)
        )

        received_pilots += noise

        # -----------------------------
        # LS CHANNEL ESTIMATION
        # -----------------------------
        h_ls = received_pilots / pilot_symbols

        # -----------------------------
        # MMSE CHANNEL ESTIMATION
        # -----------------------------
        # Assumption: channel variance = 1
        # and noise variance is known

        h_mmse = h_ls / (1 + noise_power)

        # -----------------------------
        # LS NMSE
        # -----------------------------
        ls_error = np.mean(
            np.abs(h - h_ls) ** 2
        )

        channel_power = np.mean(
            np.abs(h) ** 2
        )

        ls_nmse = ls_error / channel_power

        # -----------------------------
        # MMSE NMSE
        # -----------------------------
        mmse_error = np.mean(
            np.abs(h - h_mmse) ** 2
        )

        mmse_nmse = mmse_error / channel_power

        total_ls_nmse += ls_nmse
        total_mmse_nmse += mmse_nmse

    # Average over trials
    average_ls_nmse = total_ls_nmse / NUM_TRIALS
    average_mmse_nmse = total_mmse_nmse / NUM_TRIALS

    ls_nmse_values.append(average_ls_nmse)
    mmse_nmse_values.append(average_mmse_nmse)

    print(
        f"SNR = {snr_db:2d} dB | "
        f"LS NMSE = {average_ls_nmse:.6f} | "
        f"MMSE NMSE = {average_mmse_nmse:.6f}"
    )

# -----------------------------
# CONVERT NMSE TO dB
# -----------------------------
ls_nmse_db = 10 * np.log10(ls_nmse_values)
mmse_nmse_db = 10 * np.log10(mmse_nmse_values)

# -----------------------------
# PLOT COMPARISON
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
plt.title("LS vs MMSE Channel Estimation")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("nmse_ls_mmse_comparison.png", dpi=300)
plt.show()
