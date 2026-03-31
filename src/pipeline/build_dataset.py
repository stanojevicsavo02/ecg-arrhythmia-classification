from src.data.load_data import load_record
from src.preprocessing.segmentation import segment_beats
from src.features.build_feature_matrix import build_feature_matrix
import numpy as np

def build_dataset(record_list):

    X_all = []
    y_all = []
    record_ids = []

    for record in record_list:
        signal, fs, r_peaks, labels = load_record(record)
        beats, y, beat_indices = segment_beats(signal, fs, r_peaks, labels, 200, 400)

        X, y = build_feature_matrix(beats, y, beat_indices, r_peaks, fs)

        X_all.append(X)
        y_all.append(y)
        record_ids.extend([record] * len(y))

    return np.vstack(X_all), np.concatenate(y_all), np.array(record_ids)