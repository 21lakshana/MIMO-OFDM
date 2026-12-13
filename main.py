
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------
# PARAMETERS
# --------------------------------
N = 64
NUM_OFDM_SYMBOLS = 500
NUM_TX = 2
NUM_RX = 2

NUM_PILOT_SYMBOLS = 2
NUM_DATA_SYMBOLS = NUM_OFDM_SYMBOLS - NUM_PILOT_SYMBOLS

SNR_DB_VALUES = np.arange(0, 21, 2)


# --------------------------------
# QPSK MODULATION
# --------------------------------
def qpsk_modulate(bits):
    bits = bits.reshape(-1, 2)

    real = 1 - 2 * bits[:, 0]
    imag = 1 - 2 * bits[:, 1]

    return (real + 1j * imag) / np.sqrt(2)


# --------------------------------
# QPSK DEMODULATION
# --------------------------------
def qpsk_demodulate(symbols):
    bits_real = (symbols.real < 0).astype(int)
    bits_imag = (symbols.imag < 0).astype(int)

    return np.column_stack(
        (bits_real, bits_imag)
    ).reshape(-1)


# --------------------------------
# MAIN SIMULATION
# --------------------------------
def main():

    # Generate random bits for data
    total_bits = NUM_DATA_SYMBOLS * N * NUM_TX * 2

    bits = np.random.randint(0, 2, total_bits)

    # QPSK modulation
    tx_symbols = qpsk_modulate(bits)

    # Arrange data:
    # OFDM symbol, subcarrier, transmit antenna
    tx_symbols = tx_symbols.reshape(
        NUM_DATA_SYMBOLS, N, NUM_TX
    )

    print("Data symbols:", tx_symbols.shape)

    # Store results
    ber_ls_values = []
    ber_ideal_values = []
    nmse_values = []

    # --------------------------------
    # ORTHOGONAL PILOT SIGNALS
    # --------------------------------
    # Pilot symbol 1: Tx antenna 1 sends 1
    # Pilot symbol 2: Tx antenna 2 sends 1

    pilot_matrix = np.eye(NUM_TX, dtype=complex)

    # --------------------------------
    # SNR LOOP
    # --------------------------------
    for snr_db in SNR_DB_VALUES:

        # --------------------------------
        # GENERATE RAYLEIGH CHANNEL
        # --------------------------------
        # Channel remains constant during
        # pilot and data transmission.

        H = (
            np.random.randn(N, NUM_RX, NUM_TX)
            + 1j * np.random.randn(N, NUM_RX, NUM_TX)
        ) / np.sqrt(2)

        # --------------------------------
        # TRANSMIT PILOTS
        # --------------------------------
        # H shape: (subcarrier, Rx, Tx)
        # Pilot matrix shape: (pilot, Tx)

        rx_pilots_clean = np.einsum(
            "nrt,pt->npr",
            H,
            pilot_matrix
        )

        # --------------------------------
        # CALCULATE NOISE POWER
        # --------------------------------
        # Use received data signal power
        # to set noise level.

        rx_data_clean = np.einsum(
            "nrt,dnt->dnr",
            H,
            tx_symbols
        )

        snr_linear = 10 ** (snr_db / 10)

        signal_power = np.mean(
            np.abs(rx_data_clean) ** 2
        )

        noise_power = signal_power / snr_linear

        # --------------------------------
        # ADD NOISE TO PILOTS
        # --------------------------------
        pilot_noise = np.sqrt(noise_power / 2) * (
            np.random.randn(*rx_pilots_clean.shape)
            + 1j * np.random.randn(*rx_pilots_clean.shape)
        )

        rx_pilots = rx_pilots_clean + pilot_noise

        # --------------------------------
        # LS CHANNEL ESTIMATION
        # --------------------------------
        # Since pilot matrix is identity:
        # H_est = received pilot matrix

        H_est = rx_pilots.transpose(0, 2, 1)

        # --------------------------------
        # NMSE CALCULATION
        # --------------------------------
        nmse = (
            np.mean(np.abs(H - H_est) ** 2)
            / np.mean(np.abs(H) ** 2)
        )

        nmse_db = 10 * np.log10(nmse)

        nmse_values.append(nmse_db)

        # --------------------------------
        # TRANSMIT DATA THROUGH CHANNEL
        # --------------------------------
        rx_data_clean = np.einsum(
            "nrt,dnt->dnr",
            H,
            tx_symbols
        )

        # Add AWGN to data
        data_noise = np.sqrt(noise_power / 2) * (
            np.random.randn(*rx_data_clean.shape)
            + 1j * np.random.randn(*rx_data_clean.shape)
        )

        rx_data = rx_data_clean + data_noise

        # --------------------------------
        # ZF USING LS ESTIMATED CHANNEL
        # --------------------------------
        rx_ls_symbols = np.linalg.solve(
            H_est[np.newaxis, :, :, :],
            rx_data[..., np.newaxis]
        ).squeeze(-1)

        # --------------------------------
        # ZF USING ACTUAL CHANNEL
        # --------------------------------
        # Ideal reference for comparison

        rx_ideal_symbols = np.linalg.solve(
            H[np.newaxis, :, :, :],
            rx_data[..., np.newaxis]
        ).squeeze(-1)

        # --------------------------------
        # DEMODULATION
        # --------------------------------
        rx_ls_bits = qpsk_demodulate(
            rx_ls_symbols.reshape(-1)
        )

        rx_ideal_bits = qpsk_demodulate(
            rx_ideal_symbols.reshape(-1)
        )

        # --------------------------------
        # BER CALCULATION
        # --------------------------------
        errors_ls = np.sum(bits != rx_ls_bits)

        errors_ideal = np.sum(bits != rx_ideal_bits)

        ber_ls = errors_ls / total_bits
        ber_ideal = errors_ideal / total_bits

        ber_ls_values.append(ber_ls)
        ber_ideal_values.append(ber_ideal)

        print(
            f"SNR = {snr_db:2d} dB | "
            f"LS BER = {ber_ls:.6f} | "
            f"Ideal BER = {ber_ideal:.6f} | "
            f"NMSE = {nmse_db:.2f} dB"
        )

    # --------------------------------
    # BER VS SNR
    # --------------------------------
    plt.figure(figsize=(8, 5))

    # Avoid zero values on logarithmic graph
    ber_ls_plot = np.maximum(
        ber_ls_values, 0.5 / total_bits
    )

    ber_ideal_plot = np.maximum(
        ber_ideal_values, 0.5 / total_bits
    )

    plt.semilogy(
        SNR_DB_VALUES,
        ber_ls_plot,
        marker="o",
        label="ZF with LS channel estimate"
    )

    plt.semilogy(
        SNR_DB_VALUES,
        ber_ideal_plot,
        marker="s",
        label="ZF with actual channel"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate (BER)")
    plt.title("2x2 MIMO: LS Channel Estimation")

    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    plt.savefig("ber_ls_mimo.png", dpi=300)
    plt.show()

    # --------------------------------
    # NMSE VS SNR
    # --------------------------------
    plt.figure(figsize=(8, 5))

    plt.plot(
        SNR_DB_VALUES,
        nmse_values,
        marker="o"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("NMSE (dB)")
    plt.title("LS Channel Estimation: NMSE vs SNR")

    plt.grid(True)
    plt.tight_layout()

    plt.savefig("nmse_ls_mimo.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
