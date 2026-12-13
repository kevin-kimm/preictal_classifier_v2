"""Replay interface data layer (REQ-U1, VT-21): alarms identical to the reported evaluation, EEG placement."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import write_edf
from preictal.config import REPO, load_config
from preictal.data.labels import EXCLUDED, INTERICTAL, PREICTAL, LabelRules
from preictal.ui import replay_data as rd

sys.path.insert(0, str(REPO / "scripts"))
import d2_plus_alarms as offline  # noqa: E402


def _offline(z):
    cfg = load_config()
    rules = LabelRules.from_config(cfg)
    sm, pe = offline.FROZEN_SETTINGS
    return offline.fold_results(z, rules, cfg["windows"]["step_s"], cfg["alarm"]["refractory_min"] * 60, sm, pe,
                                rules.preictal_start_s, cfg["alarm"]["threshold_candidates"])


def _assert_same(z, replay_by_target):
    for r in _offline(z):
        f = {x.fold: x for x in replay_by_target[r["target"]].folds}[r["fold"]]
        assert f.threshold == pytest.approx(r["threshold"], abs=0)
        assert (f.warned, f.true_alarms, f.false_alarms) == (r["warned"], r["true_alarms"], r["false_alarms"])
        assert f.hours == pytest.approx(r["hours"])
        assert (np.isnan(f.warning_min) and np.isnan(r["warning_min"])) or f.warning_min == pytest.approx(
            r["warning_min"])


def _synthetic_scores(tmp_path, seed=0):
    """A saved-scores file with the structure run_d2_plus.py writes: 3 folds on one timeline."""
    rng = np.random.default_rng(seed)
    step = 5.0
    cols = {k: [] for k in ("fold", "onset", "t", "tl", "label", "score", "in_test", "in_pre")}
    cal = {k: [] for k in ("cal_fold", "cal_k", "cal_t", "cal_tl", "cal_label", "cal_score")}
    onsets = [30000.0, 80000.0, 140000.0]
    for i, on in enumerate(onsets):
        t_pre = np.arange(on - 3900, on - 5 + 1e-9, step)
        rise = np.clip((t_pre - (on - 2400)) / 1800, 0, 1) * (0.6 if i != 1 else 0.1)
        s_pre = np.clip(0.15 + rise + rng.normal(0, 0.08, len(t_pre)), 0, 1)
        lab_pre = np.where(t_pre >= on - 1800, PREICTAL, EXCLUDED)
        t_int = np.arange(on + 20000, on + 20000 + 6 * 3600, step)
        s_int = np.clip(0.15 + rng.normal(0, 0.08, len(t_int)), 0, 1)
        s_int[300:420] += 0.6                      # one bump: a false alarm at most targets
        for k, (t, s, lab, pre, test) in enumerate(((t_pre, s_pre, lab_pre, True, False),
                                                    (t_int, s_int, np.full(len(t_int), INTERICTAL), False, True))):
            n = len(t)
            cols["fold"].append(np.full(n, i, np.int16))
            cols["onset"].append(np.full(n, on))
            cols["t"].append(t)
            cols["tl"].append(np.zeros(n, np.int32))
            cols["label"].append(lab.astype(np.int8))
            cols["score"].append(s.astype(np.float32))
            cols["in_test"].append(np.full(n, test))
            cols["in_pre"].append(np.full(n, pre))
        for k in range(2):
            t = np.arange(200000 + k * 50000, 200000 + k * 50000 + 8 * 3600, step)
            s = np.clip(0.2 + rng.normal(0, 0.1, len(t)), 0, 1)
            s[1000:1100] += 0.5
            cal["cal_fold"].append(np.full(len(t), i, np.int16))
            cal["cal_k"].append(np.full(len(t), k, np.int8))
            cal["cal_t"].append(t)
            cal["cal_tl"].append(np.zeros(len(t), np.int32))
            cal["cal_label"].append(np.full(len(t), INTERICTAL, np.int8))
            cal["cal_score"].append(s.astype(np.float32))
    arrays = {k: np.concatenate(v) for k, v in {**cols, **cal}.items()}
    d = tmp_path / "results" / "d2_plus" / "seizeit2" / "scores"
    d.mkdir(parents=True)
    f = d / "frozen_seizeit2_sub-900_seed0_alarms.npz"
    np.savez_compressed(f, subject=np.array("seizeit2:sub-900"), seizures=np.array(3),
                        timelines=np.array(["seizeit2|sub-900"]), **arrays)
    return f


def test_synthetic_scores_match_the_evaluation(tmp_path):
    f = _synthetic_scores(tmp_path)
    z = dict(np.load(f, allow_pickle=False))
    label = "SeizeIT2 (development)"
    assert rd.list_patients(label, repo=tmp_path) == ["sub-900"]
    rep = {tg: rd.load_patient(label, "sub-900", tg, repo=tmp_path) for tg in rd.TARGETS}
    _assert_same(z, rep)
    r = rep[5.0]
    assert r.n_scored == 3 and r.timelines == ["seizeit2|sub-900"]
    for a in r.alarms:                 # every true alarm falls 5 s to 30 min before its seizure
        if a.kind == "true":
            assert 5.0 <= a.lead_s <= 1800.0
        assert a.time in np.concatenate([s.t for s in r.stretches])
    # the drawn 3 min average crosses the threshold where each alarm's condition holds
    for a in r.alarms:
        st = next(s for s in r.stretches if s.fold == a.fold and s.t[0] <= a.time <= s.t[-1])
        i = int(np.searchsorted(st.t, a.time))
        assert st.smoothed[i] >= a.threshold


@pytest.mark.parametrize("label,patient", [("Siena", "PN01"), ("CHB-MIT", "chb05"),
                                           ("SeizeIT2 (development)", "sub-001")])
def test_saved_scores_match_the_evaluation(label, patient):
    f = rd.scores_dir(rd.DATASETS[label]) / f"frozen_{rd.SUBJECT_PREFIX[label]}{patient}_seed0_alarms.npz"
    if not f.exists():
        pytest.skip("saved frozen scores not on this computer")
    z = dict(np.load(f, allow_pickle=False))
    _assert_same(z, {tg: rd.load_patient(label, patient, tg) for tg in rd.TARGETS})


def test_clock_text():
    assert rd.format_clock(4877) == "1:21:17"
    assert rd.format_clock(106821, "day") == "day 2 05:40:21"
    assert rd.format_clock(106821, "day", short=True) == "d2 05:40"
    assert rd.clock_mode("seizeit2|sub-034") == "elapsed" and rd.clock_mode("chbmit|chb05") == "day"


CHB = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4",
       "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2", "FZ-CZ", "CZ-PZ"]


def test_eeg_source_chbmit_placement(tmp_path):
    fs = 256
    t = np.arange(600 * fs) / fs
    ramp = np.round(100 * np.sin(2 * np.pi * 1.0 * t)).astype(int)
    d = tmp_path / "chbmit_v1.0.0" / "chb77"
    write_edf(d / "chb77_01.edf", CHB, [np.zeros(600 * fs, int)] * len(CHB), fs, start_time="23.50.00")
    write_edf(d / "chb77_02.edf", CHB, [ramp] * len(CHB), fs, start_time="00.10.00")
    (d / "chb77-summary.txt").write_text("File Name: chb77_01.edf\n\nFile Name: chb77_02.edf\n")
    src = rd.EEGSource("chbmit_siena", "chbmit|chb77", tmp_path)
    assert src.available, src.error
    assert [p.start for p in src.placed] == [85800.0, 87000.0]        # 23:50 day 1, 00:10 day 2
    times, data, name = src.read(87000 + 100, 87000 + 130)
    assert name.endswith("chb77_02.edf") and data.shape == (18, 30 * fs)
    assert times[0] == pytest.approx(87100.0)
    np.testing.assert_allclose(data[0], ramp[100 * fs:130 * fs], atol=1.0)    # µV, no shift
    times, data, _ = src.read(86500, 86530)                                    # between the files
    assert data.shape[1] == 0


def test_eeg_source_seizeit2_resamples(tmp_path):
    fs = 250
    d = tmp_path / "seizeit2_v1.1.0" / "sub-901" / "ses-01" / "eeg"
    t = np.arange(120 * fs) / fs
    sine = np.round(80 * np.sin(2 * np.pi * 2.0 * t)).astype(int)
    names = ["BTEleft SD", "BTEright SD", "CROSStop SD"]
    for run in (1, 2):
        write_edf(d / f"sub-901_ses-01_task-szMonitoring_run-0{run}_eeg.edf", names, [sine] * 3, fs)
    src = rd.EEGSource("seizeit2", "seizeit2|sub-901", tmp_path)
    assert src.available, src.error
    assert [p.start for p in src.placed] == [0.0, 120.0]                       # back to back
    times, data, name = src.read(150, 160)
    assert "run-02" in name and data.shape == (3, 10 * 256)
    expect = 80 * np.sin(2 * np.pi * 2.0 * (times - 120))
    np.testing.assert_allclose(data[0][256:-256], expect[256:-256], atol=3.0)


def test_eeg_source_without_data(tmp_path):
    src = rd.EEGSource("seizeit2", "seizeit2|sub-034", tmp_path)
    assert not src.available and "not found" in src.error


def test_interface_opens_offscreen(tmp_path):
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    if not rd.list_patients("Siena"):
        pytest.skip("saved frozen scores not on this computer")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from preictal.ui import app
    assert app.parse_time("day 2 05:40:00") == 106800 and app.parse_time("1:21:00") == 4860
    shot = tmp_path / "shot.png"
    assert app.main(["--dataset", "siena", "--patient", "PN01", "--data-root", str(tmp_path),
                     "--screenshot", str(shot)]) == 0
    assert shot.exists() and shot.stat().st_size > 10000
