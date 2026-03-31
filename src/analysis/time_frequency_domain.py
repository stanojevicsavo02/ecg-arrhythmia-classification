import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft
import pywt

# 3 classes are chosen to be worked with:
# 1) normal heartbeats - 0
# 2) supraventricular arrhythmia - 1
# 3) ventricular arrhythmia - 2

LABEL_MAP = {
    'N': 0,
    '.': 0,
    'L': 0,
    'R': 0,
    'e': 0,
    'j': 0,
    'A': 1,
    'S': 1,
    'a': 1,
    'J': 1,
    'V': 2,
    'E': 2
}


def plot_beats_stft_by_class(beats, labels):

    beats_filtered = []
    labels_filtered = []

    fs = 360

    for i, label in enumerate(labels):
        if label in LABEL_MAP:
            beats_filtered.append(beats[i])
            labels_filtered.append(LABEL_MAP[labels[i]])

    selected_beats = {}

    np.random.seed(42)

    for cls in [0, 1, 2]:
        idx = np.where(np.array(labels_filtered) == cls)[0]
        chosen_idx = np.random.choice(idx, 1, replace=False)[0]

        selected_beats[cls] = beats_filtered[chosen_idx]

    class_names = {0: "Normal heartbeat", 1: "Supraventricular arrhythmia", 2: "Ventricular arrhythmia"}


    # STFT parameters:

    N_per_seg = 64  # window length
    N_overlap = 32  # overlapping length
    N_fft = 256  #


    for i, beat in enumerate(selected_beats.values()):

        beat = beat - np.mean(beat)  # removing the DC component

        f, t, spectrum = stft(
            beat, fs=fs, window="hann",
            nperseg=N_per_seg, noverlap=N_overlap, nfft=N_fft,
            boundary=None, padded=False
        )

        magnitude = np.abs(spectrum)
        magnitude_db = 20 * np.log10(magnitude)

        plt.figure(figsize=(8, 6))
        plt.pcolormesh(t * 1000, f, magnitude_db, shading="auto")  # time in ms
        plt.title(f"STFT spectrogram of a beat - {class_names[i]}")
        plt.xlabel("Time [ms]")
        plt.ylabel("Frequency [Hz]")
        plt.ylim(0, 80)
        plt.colorbar(label="Magnitude [dB]")
        plt.show()


def plot_beats_wavelet_by_class(beats, labels):

    beats_filtered = []
    labels_filtered = []

    fs = 360

    for i, label in enumerate(labels):
        if label in LABEL_MAP:
            beats_filtered.append(beats[i])
            labels_filtered.append(LABEL_MAP[labels[i]])

    selected_beats = {}

    np.random.seed(42)

    for cls in [0, 1, 2]:
        idx = np.where(np.array(labels_filtered) == cls)[0]
        chosen_idx = np.random.choice(idx, 1, replace=False)[0]

        selected_beats[cls] = beats_filtered[chosen_idx]

    class_names = {0: "Normal heartbeat", 1: "Supraventricular arrhythmia", 2: "Ventricular arrhythmia"}

    # wavelet parameters:

    scales = np.arange(1, 128)

    for i, beat in enumerate(selected_beats.values()):

        beat = beat - np.mean(beat)  # removing the DC component

        coeffs, freqs = pywt.cwt(
            beat,
            scales=scales,
            wavelet="morl",
            sampling_period=1/fs
        )

        plt.figure(figsize=(8, 6))
        plt.imshow(
            np.abs(coeffs),
            extent=(0, len(beat)/fs*1000, freqs[-1], freqs[0]),
            cmap="viridis",
            aspect="auto"
        )
        plt.title(f"Wavelet scalogram of a beat - {class_names[i]}")
        plt.xlabel("Time [ms]")
        plt.ylabel("Wavelet scale")
        plt.colorbar(label="Magnitude")
        plt.show()