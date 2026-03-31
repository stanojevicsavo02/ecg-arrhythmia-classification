import numpy as np

from src.features.time_features import extract_time_features, extract_rr_features
from src.features.frequency_features import extract_frequency_features
from src.features.wavelet_features import extract_wavelet_features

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

def build_feature_matrix(beats, labels, beat_indices, r_peaks, fs=360):

    X = []  # feature matrix
    y = []  # label vector

    rr_all = np.diff(r_peaks) / fs

    for beat, label, bi in zip(beats, labels, beat_indices):

        if label not in LABEL_MAP:
            continue

        label = LABEL_MAP[label]

        time_features = extract_time_features(beat)
        rr_features = extract_rr_features(r_peaks, bi, fs, rr_all, W=20)

        if rr_features is None:
            continue

        frequency_features = extract_frequency_features(beat)
        wavelet_features = extract_wavelet_features(beat)

        feature_vector = np.concatenate([time_features, rr_features, frequency_features, wavelet_features])

        X.append(feature_vector)
        y.append(label)

    return np.array(X), np.array(y)