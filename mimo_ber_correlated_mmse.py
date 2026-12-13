
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# PARAMETERS
# ==========================================
N = 64
NUM_TX = 2
NUM_RX = 2

NUM_DATA_SYMBOLS = 500
SNR_DB_VALUES = np.arange(0, 21, 2)

# Multipath channel
NUM_TAPS = 8

# ==========================================
# QPSK MODULATION
# ==========================================
def qpsk_modulate(bits):
    bits = bits.reshape(-1, 2)

    real = 1 - 2 * bits[:, 0]
    imag = 1 - 2 * bits[:, 1]

    return (real + 1j * imag) / np.sqrt(2)


# ==========================================
# QPSK DEMODULATION
# ==========================================
def qpsk_demodulate(symbols):
    bits_real = (symbols.real < 0).astype(int)
    bits_imag = (symbols.imag < 0).astype(int)

    return np.column_stack(
        (bits_real, bits_imag)
    ).reshape(-1)


# ==========================================
# FREQUENCY CORRELATION MATRIX
# ==========================================
def create_channel_covariance():

    # Exponential power delay profile
    tap_power = np.exp(-np.arange(NUM_TAPS))

    # Normalize total channel power to 1
    tap_power = tap_power / np.sum(tap_power)

    # Frequency correlation matrix
    k = np.arange(N)

    R = np.zeros((N, N), dtype=complex)

    for delay in range(NUM_TAPS):

        phase = np.exp(
            -1j * 2 * np.pi * delay * k / N
        )

        R += tap_power[delay] * np.outer(
            phase, phase.conj()
        )

    return R


# ==========================================
# GENERATE FREQUENCY-SELECTIVE MIMO CHANNEL
# ==========================================
def generate_mimo_channel():

    tap_power = np.exp(-np.arange(NUM_TAPS))
    tap_power = tap_power / np.sum(tap_power)

    # Complex Rayleigh channel taps
    taps = (
        np.random.randn(
            NUM_TAPS, NUM_RX, NUM_TX
        )
        + 1j * np.random.randn(
            NUM_TAPS, NUM_RX, NUM_TX
        )
    ) / np.sqrt(2)

    taps *= np.sqrt(
        tap_power[:, np.newaxis, np.newaxis]
    )

    # Convert channel impulse response to frequency response
    H = np.fft.fft(taps, n=N, axis=0)

    return H


# ==========================================
# MAIN SIMULATION
# ==========================================
def main():

    total_bits = (
        NUM_DATA_SYMBOLS * N * NUM_TX * 2
    )

    bits = np.random.randint(
        0, 2, total_bits
    )

    tx_symbols = qpsk_modulate(bits)

    tx_symbols = tx_symbols.reshape(
        NUM_DATA_SYMBOLS, N, NUM_TX
    )

    # Orthogonal pilots
    P = np.array([
        [1, 1],
        [1, -1]
    ], dtype=complex)

    # Channel frequency covariance
    R = create_channel_covariance()

    # Store BER
    ber_ls_values = []
    ber_mmse_values = []
    ber_ideal_values = []

    # ==========================================
    # SNR LOOP
    # ==========================================
    for snr_db in SNR_DB_VALUES:

        snr_linear = 10 ** (snr_db / 10)

        noise_power = 1 / snr_linear

        # ======================================
        # CHANNEL
        # ======================================
        H = generate_mimo_channel()

        # ======================================
        # PILOT TRANSMISSION
        # ======================================
        Y_pilot = np.matmul(H, P)

        pilot_noise = np.sqrt(
            noise_power / 2
        ) * (
            np.random.randn(*Y_pilot.shape)
            + 1j * np.random.randn(
                *Y_pilot.shape
            )
        )

        Y_pilot += pilot_noise

        # ======================================
        # LS CHANNEL ESTIMATION
        # ======================================
        H_ls = np.matmul(
            Y_pilot, P.conj().T
        ) / 2

        # ======================================
        # CORRELATION-BASED MMSE ESTIMATION
        # ======================================
        # LS estimation noise variance
        ls_noise_variance = noise_power / 2

        A = R + ls_noise_variance * np.eye(N)

        # Arrange each Rx-Tx channel as a column
        H_ls_matrix = H_ls.reshape(N, -1)

        # MMSE filtering across subcarriers
        H_mmse_matrix = R @ np.linalg.solve(
            A, H_ls_matrix
        )

        H_mmse = H_mmse_matrix.reshape(
            N, NUM_RX, NUM_TX
        )

        # ======================================
        # DATA TRANSMISSION
        # ======================================
        Y_data = np.matmul(
            H,
            tx_symbols[..., np.newaxis]
        ).squeeze(-1)

        data_noise = np.sqrt(
            noise_power / 2
        ) * (
            np.random.randn(*Y_data.shape)
            + 1j * np.random.randn(
                *Y_data.shape
            )
        )

        Y_data += data_noise

        # ======================================
        # ZF WITH LS ESTIMATE
        # ======================================
        X_ls = np.linalg.solve(
            H_ls[np.newaxis, :, :, :],
            Y_data[..., np.newaxis]
        ).squeeze(-1)

        # ======================================
        # ZF WITH MMSE ESTIMATE
        # ======================================
        X_mmse = np.linalg.solve(
            H_mmse[np.newaxis, :, :, :],
            Y_data[..., np.newaxis]
        ).squeeze(-1)

        # ======================================
        # PERFECT CHANNEL REFERENCE
        # ======================================
        X_ideal = np.linalg.solve(
            H[np.newaxis, :, :, :],
            Y_data[..., np.newaxis]
        ).squeeze(-1)

        # ======================================
        # DEMODULATION
        # ======================================
        bits_ls = qpsk_demodulate(
            X_ls.reshape(-1)
        )

        bits_mmse = qpsk_demodulate(
            X_mmse.reshape(-1)
        )

        bits_ideal = qpsk_demodulate(
            X_ideal.reshape(-1)
        )

        # ======================================
        # BER
        # ======================================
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

    # ==========================================
    # PLOT BER
    # ==========================================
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
        label="ZF with Correlation-MMSE"
    )

    plt.semilogy(
        SNR_DB_VALUES,
        ber_ideal_plot,
        marker="^",
        label="ZF with actual channel"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate (BER)")

    plt.title(
        "2x2 MIMO: LS vs Correlation-MMSE"
    )

    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()

    plt.savefig(
        "ber_correlated_mmse_mimo.png",
        dpi=300
    )

    plt.show()


if __name__ == "__main__":
    main()
