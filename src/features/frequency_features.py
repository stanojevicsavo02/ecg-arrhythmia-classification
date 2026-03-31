import numpy as np

def extract_frequency_features(beat):
    fs = 360

    beat = beat - np.mean(beat)

    N = len(beat)
    spectrum = np.fft.fft(beat)
    freq_axis = np.fft.fftfreq(N, d=1/fs)

    idx = freq_axis > 0
    freq_axis = freq_axis[idx]

    spectrum = spectrum[idx]
    magnitude = np.abs(spectrum) / N
    power = magnitude ** 2

    total_energy = np.sum(power)
    dominant_freq = freq_axis[np.argmax(power)]
    spectral_centroid = np.sum(freq_axis * magnitude) / np.sum(magnitude)

    spectral_bandwidth = np.sqrt(np.sum(((freq_axis - spectral_centroid) ** 2) * magnitude) / np.sum(magnitude))

    def band_energy(f_low, f_high):
        idx = (freq_axis >= f_low) & (freq_axis < f_high)
        return np.sum(power[idx])

    # computing the energy throughout various bands

    e_0_5 = band_energy(0, 5)
    e_5_15 = band_energy(5, 15)
    e_15_40 = band_energy(15, 40)

    # compute relative energy throughout said bands

    e_0_5 /= total_energy
    e_5_15 /= total_energy
    e_15_40 /= total_energy

    features = np.array([
        total_energy,
        dominant_freq,
        spectral_centroid,
        spectral_bandwidth,
        e_0_5,
        e_5_15,
        e_15_40
    ])

    return features