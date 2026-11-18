"""v3 Phase A experiments 3 and 4 (evaluation methods v1.34): ECG heart-rate features and movement gating."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import write_edf
from preictal.alarm.gating import (
    GATE_MIN_REF_WINDOWS, GateLookup, choose_threshold_bisect_gated, gate_level, gated, movement_index, moving,
)
from preictal.data.labels import INTERICTAL, PREICTAL
from preictal.data.seizeit2_extra import acc_channels, ecg_channel, load_extra, sibling
from preictal.evaluation.metrics import Sequence, choose_threshold_bisect, evaluate_all_varying
from preictal.features.ecg import FEATURES_ECG, clean_rr, detect_r_peaks, ecg_window_features

FS = 256.0
REPO = Path(__file__).resolve().parents[1]


def synth_ecg(dur_s, hr_at, polarity=1.0, jitter=0.03, noise=30.0, wander=200.0, seed=0):
    """A synthetic ECG (µV): narrow R waves, broad T waves, baseline wander and noise; and the true beat times."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur_s * FS)) / FS
    x = np.zeros_like(t)
    beats, tb = [], 0.5
    while tb < dur_s:
        beats.append(tb)
        tb += 60.0 / hr_at(tb) * (1 + jitter * rng.standard_normal())
    for b in beats:
        i = int(b * FS)
        w = np.arange(-int(0.05 * FS), int(0.05 * FS))
        ok = (i + w >= 0) & (i + w < len(x))
        x[i + w[ok]] += 1000 * np.exp(-(w[ok] / FS) ** 2 / (2 * 0.008 ** 2))
        w2 = np.arange(int(0.15 * FS), int(0.4 * FS))
        ok = i + w2 < len(x)
        x[i + w2[ok]] += 250 * np.sin(np.pi * (w2[ok] - w2[0]) / len(w2))
    x += wander * np.sin(2 * np.pi * 0.2 * t) + noise * rng.standard_normal(len(t))
    return polarity * x, np.array(beats)


# ------------------------------------------------------------------ ECG features

def test_detects_almost_every_beat():
    x, beats = synth_ecg(600, lambda t: 72)
    assert abs(len(detect_r_peaks(x, FS)) - len(beats)) <= 2


def test_heart_rate_matches_and_is_polarity_free():
    ends = np.array([330.0, 450.0, 590.0])
    for pol in (1.0, -1.0):
        x, _ = synth_ecg(600, lambda t: 72, polarity=pol)
        f, cover = ecg_window_features(x, FS, 0.0, ends)
        assert np.all(np.abs(f[:, 0] - 72) < 2.5) and np.all(np.abs(f[:, 1] - 72) < 1.5)
        assert np.all(cover > 0.95)


def test_follows_a_sudden_rise_in_heart_rate():
    x, _ = synth_ecg(900, lambda t: 70 if t < 600 else 110)
    f, _ = ecg_window_features(x, FS, 0.0, np.array([590.0, 660.0, 690.0]))
    assert abs(f[0, 0] - 70) < 3
    assert abs(f[1, 0] - 110) < 4 and abs(f[2, 0] - 110) < 4      # the new level is accepted, not rejected as artifact


def test_regular_rhythm_has_low_variability():
    x, _ = synth_ecg(400, lambda t: 60, jitter=0.0, noise=5.0)
    f, _ = ecg_window_features(x, FS, 0.0, np.array([390.0]))
    assert f[0, FEATURES_ECG.index("rmssd_5min")] < 10 and f[0, FEATURES_ECG.index("sdnn_5min")] < 10


def test_ecg_features_are_causal():
    x, _ = synth_ecg(900, lambda t: 72)
    cut = 600.0
    y = x.copy()
    y[int(cut * FS):] = np.random.default_rng(1).standard_normal(len(y) - int(cut * FS)) * 3000
    ends = np.arange(330.0, cut + 1, 30.0)
    fa, ca = ecg_window_features(x, FS, 0.0, ends)
    fb, cb = ecg_window_features(y, FS, 0.0, ends)
    np.testing.assert_array_equal(fa, fb)
    np.testing.assert_array_equal(ca, cb)


def test_missing_or_flat_ecg_gives_missing_features():
    ends = np.array([350.0])
    for x in (np.full(int(400 * FS), np.nan), np.zeros(int(400 * FS))):
        f, cover = ecg_window_features(x, FS, 0.0, ends)
        assert np.all(np.isnan(f)) and cover[0] == 0


def test_too_little_clean_ecg_leaves_five_minute_features_missing():
    x, _ = synth_ecg(400, lambda t: 72)
    x[int(150 * FS):int(330 * FS)] = 0.0                          # 3 of the last 5 minutes lost
    f, cover = ecg_window_features(x, FS, 0.0, np.array([395.0]))
    assert cover[0] < 0.8 and np.all(np.isnan(f[0, 1:]))
    assert abs(f[0, 0] - 72) < 3                                  # the last 30 s are still clean


def test_rr_cleaning_drops_an_extra_beat():
    beats = np.arange(0, 20, 1.0)
    beats = np.sort(np.append(beats, 10.4))                       # a spurious beat splits one interval
    rr, _ = clean_rr(beats)
    assert np.all(np.abs(rr - 1.0) < 0.01)


# ------------------------------------------------------------------ movement index and gate

def test_movement_index_is_higher_when_moving_and_causal():
    fs = 25.0
    rng = np.random.default_rng(0)
    n = int(900 * fs)
    acc = np.vstack([rng.standard_normal(n) * 0.01, rng.standard_normal(n) * 0.01, 1 + rng.standard_normal(n) * 0.01])
    t = np.arange(n) / fs
    acc[:, t >= 600] += 0.5 * np.sin(2 * np.pi * 1.5 * t[t >= 600])           # moving from 600 s
    idx = movement_index(acc, fs, 0.0, np.array([590.0, 890.0]))
    assert idx[1] > idx[0] + 1.0
    idx_cut = movement_index(acc[:, : int(595 * fs)], fs, 0.0, np.array([590.0]))
    assert idx_cut[0] == idx[0]
    assert np.isnan(movement_index(acc, fs, 0.0, np.array([30.0]))[0])         # less than 60 s of data


def test_gate_level_needs_an_hour_and_missing_never_gates():
    assert np.isnan(gate_level(np.ones(GATE_MIN_REF_WINDOWS - 1)))
    ref = np.arange(1000, dtype=float)
    level = gate_level(ref)
    assert level == pytest.approx(np.percentile(ref, 90))
    g = moving(np.array([level + 1, level - 1, np.nan]), level)
    assert g.tolist() == [True, False, False]
    assert not moving(np.array([5.0]), float("nan")).any()


def _seq(times, scores, labels):
    return Sequence("p", np.asarray(times, float), np.asarray(scores, float), np.asarray(labels), np.array([]), np.array([]))


def test_gate_blocks_alarms_only_while_moving():
    times = np.arange(5.0, 3 * 3600, 5.0)
    scores = np.full(len(times), 0.1)
    scores[(times > 3600) & (times < 3700)] = 0.9                  # a burst during movement
    scores[(times > 7200) & (times < 7300)] = 0.9                  # a burst while still
    seq = _seq(times, scores, np.full(len(times), INTERICTAL))
    gate = GateLookup(times, (times > 3500) & (times < 3800))
    kw = dict(sph_s=5.0, horizon_s=1800.0, refractory_s=1800.0, smoothing=1, persistence=1)
    plain = evaluate_all_varying([seq], lambda tt: np.full(len(tt), 0.5), 5.0, **kw)
    gated_res = evaluate_all_varying([seq], gated(lambda tt: np.full(len(tt), 0.5), gate), 5.0, **kw)
    assert plain.n_false == 2 and gated_res.n_false == 1


def test_gated_threshold_search_is_never_stricter():
    rng = np.random.default_rng(0)
    times = np.arange(5.0, 24 * 3600, 5.0)
    scores = np.clip(0.2 + 0.05 * rng.standard_normal(len(times)), 0, 1)
    bursts = rng.choice(len(times) - 100, 30, replace=False)
    for b in bursts:
        scores[b:b + 60] = 0.8
    seq = _seq(times, scores, np.full(len(times), INTERICTAL))
    is_moving = np.zeros(len(times), bool)
    for b in bursts[:20]:
        is_moving[b - 10:b + 70] = True                            # most bursts happen while moving
    gate = GateLookup(times, is_moving)
    kw = dict(sph_s=5.0, horizon_s=1800.0, refractory_s=1800.0, smoothing=1, persistence=1)
    thr_plain, far_plain = choose_threshold_bisect([seq], 5.0, 5.0, 1000, **kw)
    thr_gate, far_gate = choose_threshold_bisect_gated([seq], gate, 5.0, 5.0, 1000, **kw)
    assert thr_gate <= thr_plain and far_gate <= 5.0 and far_plain <= 5.0
    # with no movement at all, the gated search gives exactly the plain one
    nothing = GateLookup(times, np.zeros(len(times), bool))
    assert choose_threshold_bisect_gated([seq], nothing, 5.0, 5.0, 1000, **kw)[0] == thr_plain


# ------------------------------------------------------------------ files and alignment

def test_sibling_paths_and_channel_choice():
    eeg = Path("x/sub-001/ses-01/eeg/sub-001_ses-01_task-szMonitoring_run-01_eeg.edf")
    assert sibling(eeg, "ecg") == Path("x/sub-001/ses-01/ecg/sub-001_ses-01_task-szMonitoring_run-01_ecg.edf")
    assert sibling(eeg, "mov").name.endswith("_mov.edf")
    assert ecg_channel(["EDF Annotations", "ECG SD"]) == 1
    assert acc_channels(["GYR X", "ACC X", "ACC Y", "ACC Z", "ACC X2"]) == [1, 2, 3]


def _write_extra(path, starts, ecg, mov):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, starts=starts, ecg=ecg, ecg_coverage=np.ones(len(starts), np.float32), movement=mov)


def test_load_extra_lines_up_windows_and_refuses_mismatches(tmp_path):
    feat = tmp_path / "features_seizeit2"
    starts = np.arange(0.0, 50.0, 5.0)
    ecg = np.arange(len(starts) * 5, dtype=np.float32).reshape(-1, 5)
    mov = np.arange(len(starts), dtype=np.float32)
    _write_extra(tmp_path / "features_seizeit2_extra" / "seizeit2" / "r1.npz", starts, ecg, mov)
    pick = np.array([7, 2, 4])
    W = SimpleNamespace(y=np.zeros(3), recordings=["r1"], recording=np.zeros(3, int), starts=starts[pick],
                        subjects=["seizeit2:sub-001"], subject=np.zeros(3, int))
    ex = load_extra(W, feat)
    np.testing.assert_array_equal(ex["ecg"], ecg[pick])
    np.testing.assert_array_equal(ex["movement"], mov[pick])
    W.starts = W.starts + 1.0
    with pytest.raises(ValueError):
        load_extra(W, feat)
    W.recordings = ["missing"]
    with pytest.raises(FileNotFoundError):
        load_extra(W, feat)


def test_load_extra_skips_recordings_of_other_patients(tmp_path):
    """The feature folder also holds lockbox patients' EEG features, which have no extra files."""
    feat = tmp_path / "features_seizeit2"
    starts = np.arange(0.0, 20.0, 5.0)
    _write_extra(tmp_path / "features_seizeit2_extra" / "seizeit2" / "dev.npz", starts,
                 np.ones((4, 5), np.float32), np.ones(4, np.float32))
    W = SimpleNamespace(y=np.zeros(8), recordings=["dev", "lockbox"], recording=np.repeat([0, 1], 4),
                        starts=np.tile(starts, 2), subjects=["seizeit2:sub-001", "seizeit2:sub-003"],
                        subject=np.repeat([0, 1], 4))
    with pytest.raises(FileNotFoundError):
        load_extra(W, feat)                                       # asking for everyone still needs every file
    ex = load_extra(W, feat, subjects={"seizeit2:sub-001"})
    assert np.all(ex["ecg"][:4] == 1) and np.isnan(ex["ecg"][4:]).all() and np.isnan(ex["movement"][4:]).all()


def test_extraction_script_end_to_end(tmp_path):
    """EEG, ECG and movement files of one run, as SeizeIT2 lays them out, through the extraction worker."""
    spec = importlib.util.spec_from_file_location("extract_extra", REPO / "scripts" / "extract_seizeit2_extra.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    dur = 900
    run = tmp_path / "seizeit2_v1.1.0" / "sub-001" / "ses-01"
    eeg = write_edf(run / "eeg" / "sub-001_ses-01_task-szMonitoring_run-01_eeg.edf",
                    ["BTEleft SD"], [np.zeros(dur * 256, int)], 256)
    x, _ = synth_ecg(dur, lambda t: 80)
    write_edf(sibling(eeg, "ecg"), ["ECG SD"], [np.round(x).astype(int)], 256)
    rng = np.random.default_rng(0)
    acc = [np.round(rng.standard_normal(dur * 25) * 50).astype(int) for _ in range(3)]
    gyr = [np.zeros(dur * 25, int) for _ in range(3)]
    write_edf(sibling(eeg, "mov"), ["ACC X", "ACC Y", "ACC Z", "GYR X", "GYR Y", "GYR Z"], acc + gyr, 25)
    starts = np.arange(300.0, dur - 30, 5.0)
    feat = tmp_path / "feat.npz"
    np.savez(feat, starts=starts, recording=np.array("seizeit2_v1.1.0/sub-001/ses-01/eeg/x_eeg.edf"),
             subject=np.array("seizeit2:sub-001"))
    out = tmp_path / "out.npz"
    name, n = mod.work((str(eeg), str(feat), out, 30.0))
    z = np.load(out)
    assert n == len(starts) and z["ecg"].shape == (len(starts), 5)
    assert abs(np.nanmedian(z["ecg"][:, 0]) - 80) < 2.5
    assert np.isfinite(z["movement"]).all()
    assert bool(z["ecg_file"]) and bool(z["mov_file"]) and str(z["notes"]) == ""
    # a run without ECG or movement files still gets a file, with missing values and a note
    (sibling(eeg, "ecg")).unlink()
    out2 = tmp_path / "out2.npz"
    mod.work((str(eeg), str(feat), out2, 30.0))
    z2 = np.load(out2)
    assert np.isnan(z2["ecg"]).all() and "no ECG file" in str(z2["notes"])
