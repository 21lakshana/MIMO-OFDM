
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# OFDM SYSTEM PARAMETERS
# -------------------------------
N = 64       
CP_LEN = 16          # Number of OFDM subcarriers
NUM_OFDM_SYMBOLS = 500
SNR_DB_VALUES = np.arange(0, 21, 2)

# -------------------------------
# QPSK MODULATION
# -------------------------------
def qpsk_modulate(bits):
    bits = bits.reshape(-1, 2)

    real = 1 - 2 * bits[:, 0]
    imag = 1 - 2 * bits[:, 1]

    symbols = (real + 1j * imag) / np.sqrt(2)
    return symbols


# -------------------------------
# QPSK DEMODULATION
# -------------------------------
def qpsk_demodulate(symbols):
    bits_real = (symbols.real < 0).astype(int)
    bits_imag = (symbols.imag < 0).astype(int)

    bits = np.column_stack((bits_real, bits_imag))
    return bits.reshape(-1)


# -------------------------------
# OFDM TRANSMITTER
# -------------------------------

def ofdm_transmitter(symbols):
    symbols = symbols.reshape(NUM_OFDM_SYMBOLS, N)

    # Convert frequency-domain symbols to time domain
    time_signal = np.fft.ifft(symbols, axis=1) * np.sqrt(N)

    # Take the last 16 samples as cyclic prefix
    cyclic_prefix = time_signal[:, -CP_LEN:]

    # Add cyclic prefix to the beginning
    transmitted_signal = np.concatenate(
        (cyclic_prefix, time_signal),
        axis=1
    )

    return transmitted_signal


# -------------------------------
# RAYLEIGH FADING CHANNEL
# -------------------------------
def rayleigh_fading(signal):

    # One complex fading coefficient per OFDM symbol
    num_symbols = signal.shape[0]

    h = (
        np.random.randn(num_symbols, 1)
        + 1j * np.random.randn(num_symbols, 1)
    ) / np.sqrt(2)

    # Apply the fading coefficient to each OFDM symbol
    faded_signal = signal * h

    return faded_signal, h


# -------------------------------
# AWGN CHANNEL
# -------------------------------
def add_awgn(signal, snr_db):
    snr_linear = 10 ** (snr_db / 10)

    # Average power of the transmitted signal
    signal_power = np.mean(np.abs(signal) ** 2)

    noise_power = signal_power / snr_linear

    noise = np.sqrt(noise_power / 2) * (
        np.random.randn(*signal.shape)
        + 1j * np.random.randn(*signal.shape)
    )

    received = signal + noise
    return received


# -------------------------------
# OFDM RECEIVER
# -------------------------------

def ofdm_receiver(received_signal):

    # Remove cyclic prefix
    received_without_cp = received_signal[:, CP_LEN:]

    # Convert time-domain signal back to frequency domain
    received_symbols = (
        np.fft.fft(received_without_cp, axis=1) / np.sqrt(N)
    )

    return received_symbols.reshape(-1)


# -------------------------------
# MAIN SIMULATION
# -------------------------------
def main():
    total_bits = NUM_OFDM_SYMBOLS * N * 2

    # Generate random information bits
    bits = np.random.randint(0, 2, total_bits)

    # Modulate bits into QPSK symbols
    symbols = qpsk_modulate(bits)

    # OFDM transmitter
    tx_signal = ofdm_transmitter(symbols)
    print("Transmitted OFDM symbol length:", tx_signal.shape , flush=True)
    ber_values = []

    for snr_db in SNR_DB_VALUES:

       
        # Rayleigh fading channel
        faded_signal, channel_coefficients = rayleigh_fading(tx_signal)

        # Add AWGN noise after fading
        rx_signal = add_awgn(faded_signal, snr_db)


        
        # OFDM receiver
        rx_symbols = ofdm_receiver(rx_signal)

        # Reshape symbols into OFDM structure
        rx_symbols = rx_symbols.reshape(NUM_OFDM_SYMBOLS, N)

        # Temporary perfect channel equalization
        rx_symbols = rx_symbols / channel_coefficients

        # Flatten for QPSK demodulation
        rx_symbols = rx_symbols.reshape(-1)

        # Demodulation
        rx_bits = qpsk_demodulate(rx_symbols)


        # Calculate bit errors
        errors = np.sum(bits != rx_bits)

        ber = errors / total_bits
        ber_values.append(ber)

        print(
            f"SNR = {snr_db:2d} dB | "
            f"Errors = {errors:5d} | "
            f"BER = {ber:.6f}"
        )

    # Plot BER vs SNR
    plt.figure(figsize=(8, 5))

    plt.semilogy(
        SNR_DB_VALUES,
        ber_values,
        marker="o"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate (BER)")
    plt.title("QPSK-OFDM over Rayleigh Fading + AWGN")
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.savefig("ber_rayleigh.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
