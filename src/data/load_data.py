import wfdb

def load_record(record_name, database="mitdb"):

    record = wfdb.rdrecord(record_name, pn_dir=database)
    signal = record.p_signal[:, 0]  # ECG signal (first channel)
    fs = int(record.fs)  # sampling frequency

    annotation = wfdb.rdann(record_name, 'atr', pn_dir=database)

    r_peaks = annotation.sample  # R-peak indexes
    labels = annotation.symbol  # R-peak label (corresponding class)

    return signal, fs, r_peaks, labels