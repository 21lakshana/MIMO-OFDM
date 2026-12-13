
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------
# PARAMETERS
# --------------------------------
N = 64
NUM_TX = 2
NUM_RX = 2

NUM_DATA_SYMBOLS = 500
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

    total_bits = (
        NUM_DATA_SYMBOLS * N * NUM_TX * 2
    )

    # Generate random bits
    bits = np.random.randint(0, 2, total_bits)

    # QPSK modulation
    tx_symbols = qpsk_modulate(bits)

    tx_symbols = tx_symbols.reshape(
        NUM_DATA_SYMBOLS, N, NUM_TX
    )

    # Store BER values
    ber_ls_values = []
    ber_mmse_values = []
    ber_ideal_values = []

    # --------------------------------
    # SNR LOOP
    # --------------------------------
    for snr_db in SNR_DB_VALUES:

        snr_linear = 10 ** (snr_db / 10)

        noise_power = 1 / snr_linear

        # --------------------------------
        # RAYLEIGH MIMO CHANNEL
        # --------------------------------
        H = (
            np.random.randn(N, NUM_RX, NUM_TX)
            + 1j * np.random.randn(N, NUM_RX, NUM_TX)
        ) / np.sqrt(2)

        # --------------------------------
        # PILOT TRANSMISSION
        # --------------------------------
        # Orthogonal pilots
        P = np.array([
            [1, 1],
            [1, -1]
        ], dtype=complex)

        # Received pilots: H @ P
        Y_pilot = np.matmul(H, P)

        pilot_noise = np.sqrt(noise_power / 2) * (
            np.random.randn(*Y_pilot.shape)
            + 1j * np.random.randn(*Y_pilot.shape)
        )

        Y_pilot += pilot_noise

        # --------------------------------
        # LS CHANNEL ESTIMATION
        # --------------------------------
        H_ls = np.matmul(
            Y_pilot, P.conj().T
        ) / 2

        # --------------------------------
        # MMSE CHANNEL ESTIMATION
        # --------------------------------
        H_mmse = H_ls / (
            1 + noise_power / 2
        )

        # --------------------------------
        # DATA TRANSMISSION
        # --------------------------------
        Y_data = np.matmul(
            H,
            tx_symbols[..., np.newaxis]
        ).squeeze(-1)

        data_noise = np.sqrt(noise_power / 2) * (
            np.random.randn(*Y_data.shape)
            + 1j * np.random.randn(*Y_data.shape)
        )

        Y_data += data_noise

        # --------------------------------
        # ZF EQUALIZATION WITH LS
        # --------------------------------
        X_ls = np.linalg.solve(
            H_ls[np.newaxis, :, :, :],
            Y_data[..., np.newaxis]
        ).squeeze(-1)

        # --------------------------------
        # ZF EQUALIZATION WITH MMSE
        # --------------------------------
        X_mmse = np.linalg.solve(
            H_mmse[np.newaxis, :, :, :],
            Y_data[..., np.newaxis]
        ).squeeze(-1)

        # --------------------------------
        # IDEAL CHANNEL REFERENCE
        # --------------------------------
        X_ideal = np.linalg.solve(
            H[np.newaxis, :, :, :],
            Y_data[..., np.newaxis]
        ).squeeze(-1)

        # --------------------------------
        # DEMODULATION
        # --------------------------------
        bits_ls = qpsk_demodulate(X_ls.reshape(-1))
        bits_mmse = qpsk_demodulate(X_mmse.reshape(-1))
        bits_ideal = qpsk_demodulate(X_ideal.reshape(-1))

        # --------------------------------
        # BER
        # --------------------------------
        ber_ls = np.mean(bits != bits_ls)
        ber_mmse = np.mean(bits != bits_mmse)
        ber_ideal = np.mean(bits != bits_ideal)

        ber_ls_values.append(ber_ls)
        ber_mmse_values.append(ber_mmse)
        ber_ideal_values.append(ber_ideal)

        print(
            f"SNR = {snr_db:2d} dB | "
            f"LS BER = {ber_ls:.6f} | "
            f"MMSE BER = {ber_mmse:.6f} | "
            f"Ideal BER = {ber_ideal:.6f}"
        )

    # --------------------------------
    # BER GRAPH
    # --------------------------------
    # Avoid zero values on logarithmic graph
    floor_value = 0.5 / total_bits

    ber_ls_plot = np.maximum(
        ber_ls_values, floor_value
    )

    ber_mmse_plot = np.maximum(
        ber_mmse_values, floor_value
    )

    ber_ideal_plot = np.maximum(
        ber_ideal_values, floor_value
    )

    plt.figure(figsize=(8, 5))

    plt.semilogy(
        SNR_DB_VALUES,
        ber_ls_plot,
        marker="o",
        label="ZF with LS estimate"
    )

    plt.semilogy(
        SNR_DB_VALUES,
        ber_mmse_plot,
        marker="s",
        label="ZF with MMSE estimate"
    )

    plt.semilogy(
        SNR_DB_VALUES,
        ber_ideal_plot,
        marker="^",
        label="ZF with actual channel"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate (BER)")
    plt.title("2x2 MIMO: BER Comparison")

    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()

    plt.savefig(
        "ber_ls_mmse_mimo.png",
        dpi=300
    )

    plt.show()


if __name__ == "__main__":
    main()
