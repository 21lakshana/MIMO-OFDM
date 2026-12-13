
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------
# PARAMETERS
# --------------------------------
N = 64                       # OFDM subcarriers
NUM_OFDM_SYMBOLS = 500
NUM_TX = 2
NUM_RX = 2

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
# MAIN MIMO SIMULATION
# --------------------------------
def main():

    total_bits = (
        NUM_OFDM_SYMBOLS * N * NUM_TX * 2
    )

    # Generate bits for both transmit antennas
    bits = np.random.randint(0, 2, total_bits)

    # Modulate bits into QPSK symbols
    tx_symbols = qpsk_modulate(bits)

    # Arrange data:
    # OFDM symbol, subcarrier, transmit antenna
    tx_symbols = tx_symbols.reshape(
        NUM_OFDM_SYMBOLS, N, NUM_TX
    )

    print("Transmitted signal shape:", tx_symbols.shape)

    ber_values = []

    for snr_db in SNR_DB_VALUES:

        # --------------------------------
        # GENERATE 2x2 RAYLEIGH CHANNEL
        # --------------------------------
        H = (
            np.random.randn(
                NUM_OFDM_SYMBOLS, N, NUM_RX, NUM_TX
            )
            + 1j * np.random.randn(
                NUM_OFDM_SYMBOLS, N, NUM_RX, NUM_TX
            )
        ) / np.sqrt(2)

        # --------------------------------
        # MIMO CHANNEL
        # Y = H X
        # --------------------------------
        rx_signal = np.matmul(
            H, tx_symbols[..., np.newaxis]
        ).squeeze(-1)

        # --------------------------------
        # ADD AWGN
        # --------------------------------
        snr_linear = 10 ** (snr_db / 10)

        signal_power = np.mean(
            np.abs(rx_signal) ** 2
        )

        noise_power = signal_power / snr_linear

        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(*rx_signal.shape)
            + 1j * np.random.randn(*rx_signal.shape)
        )

        rx_signal = rx_signal + noise

        # --------------------------------
        # ZERO-FORCING (ZF) EQUALIZATION
        # --------------------------------
        # For this first test, assume the receiver
        # knows the actual channel H.

        rx_symbols = np.linalg.solve(
            H, rx_signal[..., np.newaxis]
        ).squeeze(-1)

        # --------------------------------
        # DEMODULATION
        # --------------------------------
        rx_bits = qpsk_demodulate(
            rx_symbols.reshape(-1)
        )

        # --------------------------------
        # BER CALCULATION
        # --------------------------------
        errors = np.sum(bits != rx_bits)

        ber = errors / total_bits
        ber_values.append(ber)

        print(
            f"SNR = {snr_db:2d} dB | "
            f"Errors = {errors:5d} | "
            f"BER = {ber:.6f}"
        )

    # --------------------------------
    # BER PLOT
    # --------------------------------
    plt.figure(figsize=(8, 5))

    plt.semilogy(
        SNR_DB_VALUES,
        ber_values,
        marker="o"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate (BER)")
    plt.title("2x2 MIMO System with ZF Equalization")

    plt.grid(True, which="both")
    plt.tight_layout()

    plt.savefig("ber_mimo_2x2.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
