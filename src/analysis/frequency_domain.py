import numpy as np
import matplotlib.pyplot as plt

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


def plot_beats_spectrum_by_class(beats, labels):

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

    for i, beat in enumerate(selected_beats.values()):

        beat = beat - np.mean(beat)  # removing the DC component

        N = len(beat)
        spectrum = np.fft.fft(beat)
        freq_axis = np.fft.fftfreq(N, d=1/fs)

        idx = freq_axis > 0
        freq_axis = freq_axis[idx]

        spectrum = spectrum[idx]
        magnitude = np.abs(spectrum) / N


        plt.figure(figsize=(8, 6))
        plt.plot(freq_axis, magnitude, c='black')
        plt.title(f"Magnitude spectrum of a beat - {class_names[i]}")
        plt.xlabel("Frequency [Hz]")
        plt.ylabel("Magnitude")
        plt.grid(True, alpha=0.3)
        plt.show()