import numpy as np
import pywt

def extract_wavelet_features(beat, level=4):

    coeffs = pywt.wavedec(beat, "db4", level=level)

    # coeffs = [A4, D4, D3, D2, D1], for level = 4
    # D1 - extremely fast change, D4 - slow change, A4 - baseline (extremely slow change)
    # skip A4 because it doesn't give much information

    # for each level we define 2 features - total energy and standard deviation

    features = []

    for detail in coeffs[1:]:
        energy = np.sum(detail ** 2)
        std = np.std(detail)

        features.append(energy)
        features.append(std)

    return np.array(features)
