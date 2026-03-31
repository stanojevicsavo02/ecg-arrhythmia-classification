import numpy as np
from scipy.stats import skew
from scipy.stats import kurtosis

def extract_rr_features(r_peaks, i, fs, rr_all, W=20):

    rr_prev = rr_all[i - 1]
    rr_next = rr_all[i]

    start = i - W
    end = i

    if start < 0:
        return None

    rr_win = rr_all[start:end]

    rr_mean = float(np.mean(rr_win))
    rr_std = float(np.std(rr_win))
    rr_cv = rr_std / (rr_mean + 1e-8)

    rr_median = float(np.median(rr_win))
    q75, q25 = np.percentile(rr_win, [75, 25])
    rr_iqr = float(q75 - q25)

    d = np.diff(rr_win)
    rmssd = float(np.sqrt(np.mean(d**2))) if len(d) > 0 else 0.0
    nn50 = int(np.sum(np.abs(d) > 0.05))
    pnn50 = float(nn50 / (len(d) + 1e-8)) if len(d) > 0 else 0.0

    rr_ratio = rr_prev / (rr_next + 1e-8)
    prematurity = rr_mean - rr_prev
    comp_pause = rr_next - rr_mean

    prematurity_rel = rr_prev / (rr_mean + 1e-8)
    next_rel = rr_next / (rr_mean + 1e-8)
    pause_sum_rel = (rr_prev + rr_next) / (2.0 * rr_mean + 1e-8)

    rr_prev_z = (rr_prev - rr_mean) / (rr_std + 1e-8)
    rr_next_z = (rr_next - rr_mean) / (rr_std + 1e-8)

    t = np.arange(W)

    rr_slope = float(np.cov(t, rr_win, bias=True)[0, 1] / (np.var(t) + 1e-8))
    rr_last_minus_first = float(rr_win[-1] - rr_win[0])

    feats = np.array([
        rr_prev, rr_next, rr_ratio,
        rr_mean, rr_std, rr_cv, rr_median, rr_iqr,
        rmssd, nn50, pnn50,
        prematurity, comp_pause,
        prematurity_rel, next_rel, pause_sum_rel,
        rr_prev_z, rr_next_z,
        rr_slope, rr_last_minus_first
    ], dtype=float)

    return feats


def extract_time_features(beat):
    mean_val = np.mean(beat)
    std_val = np.std(beat)
    max_val = np.max(beat)
    min_val = np.min(beat)
    rms_val = np.sqrt(np.mean(beat ** 2))
    energy_val = np.sum(beat ** 2)
    skew_val = skew(beat)
    kurtosis_val = kurtosis(beat)

    features = np.array([
        mean_val,
        std_val,
        max_val,
        min_val,
        rms_val,
        energy_val,
        skew_val,
        kurtosis_val,
    ])

    return features