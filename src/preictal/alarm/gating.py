"""Movement gating of alarms (docs/evaluation_methods.md v1.34, Section 11.16).

v3 Phase A experiment 4. F3-02 found the learning device's false alarms twice as likely in the
wearer's most active 10% of time, judged by the wearable's accelerometer. The gate stops an alarm
from being raised while the wearer is moving a lot, and the experiment measures what that costs
in warned seizures.

Movement index (the F3-02 definition, so the experiment tests the effect F3-02 found): for each
window end e, log10 of the standard deviation of the acceleration magnitude over the 5 minutes
ending at e (causal). At least 60 s of accelerometer data are needed, otherwise it is missing.

Gate: a window is "moving" when its index is above the wearer's 90th percentile, computed from
the windows the device already knows to be normal EEG at that step. While a window is moving, no
alarm can be raised there, and the persistence count starts over (the threshold is +infinity
there). Missing movement data never gates.
"""

from __future__ import annotations

import numpy as np

from .alarm import alarm_times
from ..data.labels import EXCLUDED, INTERICTAL

MOVE_LOOKBACK_S = 300.0
MOVE_MIN_S = 60.0
GATE_PERCENTILE = 90.0
GATE_MIN_REF_WINDOWS = 720          # 1 h of reference windows at a 5 s step
MOVE_VERSION = "move-v1"


def movement_index(acc: np.ndarray, fs: float, t0: float, ends: np.ndarray) -> np.ndarray:
    """log10 SD of the acceleration magnitude over the 5 min ending at each window end.

    acc: 3 x n accelerometer samples starting at time t0 (s). NaN samples are left out.
    """
    acc = np.asarray(acc, dtype=float)
    ends = np.asarray(ends, dtype=float)
    out = np.full(len(ends), np.nan, dtype=np.float32)
    if acc.ndim != 2 or acc.shape[1] == 0:
        return out
    mag = np.sqrt(np.sum(acc ** 2, axis=0))
    ok = np.isfinite(mag)
    m0 = np.where(ok, mag, 0.0)
    c1 = np.concatenate([[0.0], np.cumsum(m0)])
    c2 = np.concatenate([[0.0], np.cumsum(m0 ** 2)])
    cn = np.concatenate([[0], np.cumsum(ok)])
    for j, e in enumerate(ends):
        hi = int(np.floor((e - t0) * fs + 1e-9))
        lo = int(np.ceil((e - MOVE_LOOKBACK_S - t0) * fs - 1e-9))
        lo, hi = max(lo, 0), min(hi, len(mag))
        if hi <= lo:
            continue
        n = cn[hi] - cn[lo]
        if n < MOVE_MIN_S * fs:
            continue
        mean = (c1[hi] - c1[lo]) / n
        var = max((c2[hi] - c2[lo]) / n - mean ** 2, 0.0)
        out[j] = np.log10(np.sqrt(var) + 1e-9)
    return out


def gate_level(index_ref: np.ndarray, percentile: float = GATE_PERCENTILE,
               min_windows: int = GATE_MIN_REF_WINDOWS) -> float:
    """The wearer's gate level from reference windows (NaN = too little movement data: no gate)."""
    v = np.asarray(index_ref, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < min_windows:
        return float("nan")
    return float(np.percentile(v, percentile))


def moving(index: np.ndarray, level: float) -> np.ndarray:
    """True where the index is above the gate level; missing index or level never gates."""
    index = np.asarray(index, dtype=float)
    if not np.isfinite(level):
        return np.zeros(len(index), dtype=bool)
    with np.errstate(invalid="ignore"):
        return np.isfinite(index) & (index > level)


class GateLookup:
    """Whether the wearer is moving, by window end time, for one patient's single timeline."""

    def __init__(self, times: np.ndarray, gated: np.ndarray):
        order = np.argsort(times)
        self.t = np.asarray(times, dtype=float)[order]
        self.g = np.asarray(gated, dtype=bool)[order]

    def __call__(self, tt) -> np.ndarray:
        tt = np.asarray(tt, dtype=float)
        pos = np.clip(np.searchsorted(self.t, tt), 0, max(len(self.t) - 1, 0))
        if len(self.t) == 0:
            return np.zeros(len(tt), dtype=bool)
        hit = np.isclose(self.t[pos], tt, atol=1e-3)
        return hit & self.g[pos]


def gated(threshold_at, gate: GateLookup):
    """A threshold function that is +infinity wherever the wearer is moving."""
    return lambda tt: np.where(gate(tt), np.inf, np.asarray(threshold_at(tt), dtype=float))


def choose_threshold_bisect_gated(seqs, gate: GateLookup, far_target_per_24h: float, step_s: float,
                                  n_candidates: int = 1000, **kw) -> tuple[float, float]:
    """choose_threshold_bisect with the gate applied: the lowest candidate whose gated false-alarm
    rate on these sequences is at most the target. Same grid and search as the ungated version."""
    masks = [gate(s.times) for s in seqs]

    def far(thr):
        return _far_varying([(s, np.where(m, np.inf, thr)) for s, m in zip(seqs, masks)], step_s, **kw)

    grid = np.linspace(0.0, 1.0, n_candidates)
    lo, hi = 0, n_candidates - 1
    if not far(grid[hi]) <= far_target_per_24h:
        return 1.0, float(far(1.0))
    while lo < hi:
        mid = (lo + hi) // 2
        if far(grid[mid]) <= far_target_per_24h:
            hi = mid
        else:
            lo = mid + 1
    return float(grid[lo]), float(far(grid[lo]))


def _far_varying(seq_thresholds, step_s, **kw) -> float:
    """False alarms per 24 h with a per-window threshold array for each sequence (same counting as
    evaluation.metrics.false_alarm_rate)."""
    sph_s, horizon_s = kw.get("sph_s", 5.0), kw.get("horizon_s", 1800.0)
    refractory_s, smoothing, persistence = kw.get("refractory_s", 1800.0), kw.get("smoothing", 1), kw.get("persistence", 1)
    n_false, hours = 0, 0.0
    for s, thr in seq_thresholds:
        alarms = alarm_times(s.times, s.scores, thr, refractory_s, smoothing, persistence)
        if len(alarms) and len(s.onsets):
            lead = s.onsets[None, :] - alarms[:, None]
            n_false += int((~((lead >= sph_s) & (lead <= horizon_s)).any(axis=1)).sum())
        else:
            n_false += len(alarms)
        hours += np.isin(s.labels, (INTERICTAL, EXCLUDED)).sum() * step_s / 3600
    return 24 * n_false / hours if hours > 0 else float("nan")


__all__ = ["movement_index", "gate_level", "moving", "GateLookup", "gated", "choose_threshold_bisect_gated",
           "MOVE_VERSION"]
