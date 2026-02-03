# FIR low-pass (order 600) example for vibration monitoring @ Fs = 200*4 kHz = 800 kHz
# - Windowed-sinc design (Hamming window)
# - Cutoff picked as 20 kHz (you can change fc below)
# - Shows magnitude response in dB

import numpy as np
import matplotlib.pyplot as plt

# Parameters (edit these if you need a different scenario)
Fs = 200*4*1000.0      # 800 kHz
fc = 20_000.0          # 20 kHz passband edge (example)
order = 600            # given by you
num_taps = order + 1

# Windowed-sinc FIR (Hamming)
n = np.arange(num_taps)
M = order / 2.0
# Ideal low-pass impulse response (normalized by Fs)
h_ideal = 2*fc/Fs * np.sinc(2*fc/Fs*(n - M))
hamming = 0.54 - 0.46*np.cos(2*np.pi*n/(num_taps-1))
h = h_ideal * hamming

# Normalize DC gain to 0 dB
h = h / np.sum(h)

# Frequency response
Nfft = 2**19  # high-res FFT grid
H = np.fft.rfft(h, Nfft)
f = np.linspace(0, Fs/2, H.size)
mag_db = 20*np.log10(np.maximum(np.abs(H), 1e-12))

# Plot: magnitude response in dB
plt.figure(figsize=(8,4.5))
plt.plot(f/1000.0, mag_db)
plt.title("Order 600 FIR Low-Pass @ Fs = 800 kHz (Hamming, fc = 20 kHz)")
plt.xlabel("Frequency (kHz)")
plt.ylabel("Magnitude (dB)")
plt.grid(True, which='both')
plt.tight_layout()
plt.show()

# Also print a few sanity metrics
transition_norm = 3.3/(num_taps)  # ~Hamming rule-of-thumb
transition_bw_hz = transition_norm * Fs
df_1sec = Fs / (1*Fs)  # 1-s record gives 1 Hz bins
df_0p1sec = Fs / (0.1*Fs)  # 0.1-s record
transition_bw_hz, df_1sec, df_0p1sec
