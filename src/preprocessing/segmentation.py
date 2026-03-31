def segment_beats(signal, fs, r_peaks, labels, pre_ms, post_ms):

    N_pre = int(pre_ms / 1000 * fs)  # number of samples before the R-peak
    N_post = int(post_ms / 1000 * fs)  # number of samples after the R-peak

    # beats are centered around the R-peak
    # (pre_ms miliseconds before and post_ms miliseconds after the R-peak)

    beats = []  # segmented heartbeats
    y = []  # labels for segmented heartbeats
    beat_indices = []

    N = len(signal)

    for i in range(1, len(r_peaks) - 1):
        r_i = int(r_peaks[i])
        if r_i - N_pre < 0 or r_i + N_post >= N:
            continue

        beats.append(signal[r_i - N_pre:r_i + N_post])
        y.append(labels[i])
        beat_indices.append(i)

    return beats, y, beat_indices