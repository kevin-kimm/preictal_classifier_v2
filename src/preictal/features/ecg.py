"""Heart-rate features from SeizeIT2's chest ECG (docs/evaluation_methods.md v1.34, Section 11.15).

v3 Phase A experiment 3. Heart rate often rises in the minutes before and at the start of focal
seizures, so the wearable's ECG may add information the behind-the-ear EEG lacks.

Everything is causal: a window's features use only ECG up to that window's end, as a live
device would.

R-peak detection (a simplified Pan-Tompkins detector):
    1. causal band-pass 5-20 Hz (3rd-order Butterworth), which keeps the QRS complex and removes
       baseline wander, T waves and most muscle noise;
    2. squared first difference, then a causal 150 ms moving average (the "energy");
    3. a beat is a local maximum of the energy that is at least 0.27 s after the previous beat
       (at most 222 bpm) and above 30% of a causal reference level: the median of the maxima of
       the 8 preceding one-second blocks.
Squaring makes the detector independent of the ECG's polarity, and the filters' delay shifts
every beat by the same amount, so RR intervals are unaffected.

RR cleaning: an interval is kept if it is 0.27-2.0 s long and within 25% of the median of the
previous 9 kept intervals (missed beats, extra beats and artifacts are dropped).

Features for each window end e (FEATURES_ECG):
    hr_30s      mean heart rate (bpm) from the intervals ending in the 30 s window (e - 30, e]
    hr_5min     mean heart rate (bpm) from the intervals ending in (e - 300, e]
    sdnn_5min   standard deviation of those intervals (ms)
    rmssd_5min  root mean square of successive differences of those intervals (ms)
    lfhf_5min   log10 of low- (0.04-0.15 Hz) over high-frequency (0.15-0.4 Hz) power of the
                interval series, resampled at 4 Hz
A feature is missing (NaN) when the kept intervals cover less than half of its look-back
(30 s for hr_30s), or less than 80% of the 5 minutes for the 5-minute features; the model
handles missing values natively. `coverage` (the share of the 5 minutes covered by kept
intervals) is saved for the coverage report but is not a feature.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, sosfilt, welch

FEATURES_ECG = ["hr_30s", "hr_5min", "sdnn_5min", "rmssd_5min", "lfhf_5min"]
ECG_VERSION = "ecg-v1"

BAND_HZ = (5.0, 20.0)
ENERGY_S = 0.15
MIN_RR_S, MAX_RR_S = 0.27, 2.0
REF_BLOCKS, REF_FRACTION = 8, 0.30
RR_MEDIAN_N, RR_TOLERANCE = 9, 0.25
SHORT_S, LONG_S = 30.0, 300.0
MIN_COVER_SHORT, MIN_COVER_LONG = 0.5, 0.8
LF_BAND, HF_BAND = (0.04, 0.15), (0.15, 0.40)
RR_FS = 4.0
LEAD_S = LONG_S + 60.0          # ECG to read before the first window end (look-back + filter warm-up)
DETECT_LAG_S = 0.3              # a beat is only confirmed once the 0.27 s after it has been seen


def detect_r_peaks(x: np.ndarray, fs: float) -> np.ndarray:
    """Sample indices of detected beats in one ECG channel (causal; NaN samples are treated as 0)."""
    x = np.asarray(x, dtype=float)
    if x.size < int(2 * fs) or not np.isfinite(x).any():
        return np.array([], dtype=int)
    x = np.where(np.isfinite(x), x, 0.0)
    x = x - x[: int(fs)].mean()
    sos = butter(3, BAND_HZ, btype="bandpass", fs=fs, output="sos")
    b = sosfilt(sos, x)
    e = np.diff(b, prepend=b[0]) ** 2
    k = max(1, int(round(ENERGY_S * fs)))
    c = np.concatenate([[0.0], np.cumsum(e)])
    idx = np.arange(1, len(e) + 1)
    energy = (c[idx] - c[np.maximum(idx - k, 0)]) / k
    # causal reference level: median of the maxima of the REF_BLOCKS preceding one-second blocks
    blk = int(round(fs))
    n_blk = len(energy) // blk
    if n_blk < 2:
        return np.array([], dtype=int)
    maxima = energy[: n_blk * blk].reshape(n_blk, blk).max(axis=1)
    ref = np.full(n_blk + 1, np.inf)                     # ref[j]: level for samples in block j
    for j in range(1, n_blk + 1):
        ref[j] = np.median(maxima[max(0, j - REF_BLOCKS):j])
    level = ref[np.minimum(np.arange(len(energy)) // blk, n_blk)]
    peaks, _ = find_peaks(energy, distance=max(1, int(round(MIN_RR_S * fs))))
    peaks = peaks[energy[peaks] >= REF_FRACTION * level[peaks]]
    return peaks[energy[peaks] > 0]


def clean_rr(beat_times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kept RR intervals (s) and the times their second beat occurred (causal median rule)."""
    beat_times = np.asarray(beat_times, dtype=float)
    if len(beat_times) < 2:
        return np.array([]), np.array([])
    rr, ends = np.diff(beat_times), beat_times[1:]
    keep_rr, keep_t, recent = [], [], []
    pending = None                  # a rejected interval that may start a new rhythm level
    for r, t in zip(rr, ends):
        if not (MIN_RR_S <= r <= MAX_RR_S):
            pending = None
            continue
        if len(recent) >= 3:
            med = float(np.median(recent[-RR_MEDIAN_N:]))
            if abs(r - med) > RR_TOLERANCE * med:
                # the rhythm may really have changed (e.g. a sudden rise in heart rate): accept the new
                # level once two intervals in a row agree with each other
                if pending is not None and abs(r - pending) <= RR_TOLERANCE * pending:
                    recent = [pending, r]
                    keep_rr.append(r)
                    keep_t.append(t)
                    pending = None
                else:
                    pending = r
                continue
        pending = None
        recent.append(r)
        keep_rr.append(r)
        keep_t.append(t)
    return np.array(keep_rr), np.array(keep_t)


def _lfhf(rr: np.ndarray, t: np.ndarray, start: float, stop: float) -> float:
    """log10 LF/HF of the interval series between start and stop (s), resampled at RR_FS."""
    if len(rr) < 20:
        return float("nan")
    grid = np.arange(start, stop, 1.0 / RR_FS)
    if len(grid) < 64:
        return float("nan")
    series = np.interp(grid, t, rr)
    series = series - series.mean()
    f, p = welch(series, fs=RR_FS, nperseg=min(256, len(series)))
    lf = p[(f >= LF_BAND[0]) & (f < LF_BAND[1])].sum()
    hf = p[(f >= HF_BAND[0]) & (f < HF_BAND[1])].sum()
    if lf <= 0 or hf <= 0:
        return float("nan")
    return float(np.log10(lf / hf))


def ecg_window_features(x: np.ndarray, fs: float, t0: float, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Features (len(ends) x 5) and 5-minute coverage for ECG x starting at time t0 (s).

    Only ECG up to each window end is used for that window.
    """
    ends = np.asarray(ends, dtype=float)
    out = np.full((len(ends), len(FEATURES_ECG)), np.nan, dtype=np.float32)
    cover = np.zeros(len(ends), dtype=np.float32)
    peaks = detect_r_peaks(x, fs)
    rr, rr_t = clean_rr(t0 + peaks / fs)
    if len(rr) == 0:
        return out, cover
    first = rr_t - rr                                     # time of each interval's first beat
    for j, e in enumerate(ends):
        lo5 = np.searchsorted(rr_t, e - LONG_S, side="right")
        hi = np.searchsorted(rr_t, e - DETECT_LAG_S, side="right")     # beats confirmed by the window's end
        if hi <= lo5:
            continue
        r5, t5, f5 = rr[lo5:hi], rr_t[lo5:hi], first[lo5:hi]
        covered = float(np.minimum(t5, e).sum() - np.maximum(f5, e - LONG_S).sum())
        cover[j] = max(0.0, min(1.0, covered / LONG_S))
        lo30 = np.searchsorted(rr_t, e - SHORT_S, side="right")
        r30 = rr[lo30:hi]
        if r30.sum() >= MIN_COVER_SHORT * SHORT_S:
            out[j, 0] = 60.0 / r30.mean()
        if cover[j] >= MIN_COVER_LONG:
            out[j, 1] = 60.0 / r5.mean()
            out[j, 2] = 1000.0 * r5.std()
            out[j, 3] = 1000.0 * np.sqrt(np.mean(np.diff(r5) ** 2)) if len(r5) > 1 else np.nan
            out[j, 4] = _lfhf(r5, t5, e - LONG_S, e)
    return out, cover
