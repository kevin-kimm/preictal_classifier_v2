"""Streaming engine (REQ-R1 to REQ-R4): causal, chunk-size independent, and equal to the offline code."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest

from conftest import write_edf
from preictal.alarm.alarm import alarm_times
from preictal.data.edf import read_header
from preictal.data.harmonize import DERIVATIONS, harmonize
from preictal.features.transforms import context_features
from preictal.live import engine as E

CHB = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4",
       "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2", "FZ-CZ", "CZ-PZ"]


class ThetaClf:
    """Stand-in classifier: risk rises with the pooled mean relative theta power (column 24)."""
    classes_ = np.array([0, 1, 2])

    def predict_proba(self, X):
        z = np.nan_to_num(np.asarray(X)[:, 24])
        p = 1 / (1 + np.exp(-(z / 3 - 2.5)))
        return np.column_stack([p, np.zeros_like(p), 1 - p])


def _model():
    return E.StreamModel("scalp", list(DERIVATIONS), {"all": ThetaClf()}, {}, {"all": {5.0: 0.5, 1.0: 0.7}}, 264)


def _recording(tmp_path, minutes=8, theta_from=200, onset=400, fs=256, seed=0):
    rng = np.random.default_rng(seed)
    n = minutes * 60 * fs
    t = np.arange(n) / fs
    sig = []
    for _ in CHB:
        x = np.cumsum(rng.normal(0, 1, n))
        x -= np.convolve(x, np.ones(fs) / fs, "same")
        x = 20 * x / x.std() + 10 * np.sin(2 * np.pi * 10 * t)
        x += 50 * np.clip((t - theta_from) / 120, 0, 1) * (t < onset) * np.sin(2 * np.pi * 6 * t)
        sig.append(np.round(x).astype(int))
    p = tmp_path / "chbmit_v1.0.0" / "chb77" / "chb77_01.edf"
    write_edf(p, CHB, sig, fs)
    (p.parent / "chb77-summary.txt").write_text(f"File Name: chb77_01.edf\nSeizure Start Time: {onset} seconds\n"
                                                 f"Seizure End Time: {onset + 30} seconds\n")
    return p


def test_context_matches_offline():
    rng = np.random.default_rng(0)
    t = np.arange(30, 30 + 5 * 300, 5.0)
    X = rng.normal(size=(len(t), 5))
    X[40:60, 2] = np.nan
    ref = context_features(X, np.zeros(len(t), int), t, 600)
    c = E.Context()
    got = np.vstack([c.add(tt, x) for tt, x in zip(t, X)])
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)
    assert np.array_equal(np.isnan(got), np.isnan(ref))


def test_online_alarm_matches_offline():
    rng = np.random.default_rng(1)
    t = np.arange(0, 5 * 3000, 5.0)
    s = np.clip(0.3 + 0.3 * np.sin(t / 400) + rng.normal(0, 0.1, len(t)), 0, 1)
    for thr in (0.4, 0.55, 0.7):
        a = E.OnlineAlarm(thr)
        online = [tt for tt, x in zip(t, s) if a.step(tt, x)[1]]
        assert online == list(alarm_times(t, s, thr, 1800, 36, 6))


def test_source_matches_whole_file_harmonization(tmp_path):
    p = _recording(tmp_path, minutes=2)
    src = E.RecordingSource(p, "scalp")
    parts = []
    while not src.done:
        parts.append(src.next(3.7))
    got = np.concatenate(parts, axis=1)
    ref = harmonize(read_header(p)).data
    assert got.shape == ref.shape
    np.testing.assert_allclose(got, ref, atol=1e-6)


def test_engine_is_causal_and_chunk_independent(tmp_path):
    p = _recording(tmp_path)
    runs = []
    for chunks in ([1.0], [0.1, 0.37, 2.0, 7.3], [60.0]):
        src = E.RecordingSource(p, "scalp")
        eng = E.StreamingEngine(_model(), "all", 5.0, src.present, baseline_s=120.0)
        rng = np.random.default_rng(2)
        while not src.done:
            eng.push(src.next(float(rng.choice(chunks))))
        runs.append(eng)
    a = runs[0]
    assert [r.t for r in a.results] == [30.0 + 5 * k for k in range(len(a.results))]
    assert a.baseline_done_at == 125.0 and all(r.phase == "baseline" for r in a.results if r.t <= 120)
    for b in runs[1:]:
        np.testing.assert_array_equal([r.risk for r in a.results], [r.risk for r in b.results])
        assert a.alarms == b.alarms
    assert a.alarms, "the theta build-up should raise an alarm"
    # causal: a run that stops early gives the same scores up to where it stopped
    src = E.RecordingSource(p, "scalp")
    short = E.StreamingEngine(_model(), "all", 5.0, src.present, baseline_s=120.0)
    while src.pos_s < 300:
        short.push(src.next(5.0))
    n = len(short.results)
    np.testing.assert_array_equal([r.risk for r in short.results], [r.risk for r in a.results[:n]])


def test_session_report_labels_alarms(tmp_path):
    p = _recording(tmp_path)
    src = E.RecordingSource(p, "scalp")
    eng = E.StreamingEngine(_model(), "all", 5.0, src.present, baseline_s=120.0)
    while not src.done:
        eng.push(src.next(5.0))
    rep = E.session_report(eng, {"seizures": [(400.0, 430.0)]})
    assert rep["n_alarms"] == len(eng.alarms) >= 1
    first = rep["alarms"][0]
    assert first["kind"] == "warning" and 0 < first["warning_min"] <= 30
    assert rep["seizures"][0]["warned"] and rep["proc_ms_p99"] < 2500
    assert E.subject_of(p, "chbmit") == "chbmit:chb77"
    assert E.subject_of(tmp_path / "chb21_03.edf", "chbmit") == "chbmit:chb01"
    assert E.recording_seizures(p, "chbmit", tmp_path) == [(400.0, 430.0)]


def test_model_bundle_picks_unseen_model(tmp_path):
    m = E.StreamModel("scalp", list(DERIVATIONS), {"all": ThetaClf(), "fold1": ThetaClf()},
                      {"chbmit:chb05": "fold1"}, {"all": {5.0: 0.5, 1.0: 0.7}, "fold1": {5.0: 0.4, 1.0: 0.6}}, 264)
    assert m.model_for("chbmit:chb05") == "fold1" and m.model_for("tuh:aaaaaxyz") == "all"
    f = tmp_path / "m.pkl"
    m.save(f)
    assert E.StreamModel.load(f).thresholds["fold1"][5.0] == 0.4


def test_live_tab_runs_a_session_offscreen(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from pyqtgraph.Qt import QtWidgets
    from preictal.ui.live_tab import LiveTab
    _recording(tmp_path, minutes=14, theta_from=640, onset=800)
    _model().save(tmp_path / "models" / "stream_scalp.pkl")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tab = LiveTab(tmp_path, tmp_path / "models")
    tab.out_dir = tmp_path / "out"
    tab.ds_box.setCurrentText("CHB-MIT")
    tab.select_file("chb77_01.edf")
    tab.start()
    tab.timer.stop()
    while not tab.src.done:
        tab.advance(5.0)
    tab.stop(finished=True)
    kinds = [e[1] for e in tab.events]
    assert kinds[0] == "start" and "baseline" in kinds and "onset" in kinds and "warning" in kinds
    assert (tab.out_dir / "chb77_01_target5_report.md").exists()
    assert list((tab.out_dir / "baselines").glob("*_baseline.npz"))
    sys.path.insert(0, str(E.REPO / "scripts"))
    import check_stream
    assert check_stream.check(tab.out_dir / "chb77_01_target5_session.json")


@pytest.mark.skipif(not os.environ.get("PREICTAL_SLOW"), reason="trains 16 models; set PREICTAL_SLOW=1 to run")
def test_train_stream_model_on_synthetic_features(tmp_path):
    import subprocess
    rng = np.random.default_rng(0)
    for k in range(6):
        ds = "chbmit" if k < 4 else "siena"
        starts = np.arange(0, 4 * 3600 - 30 + 1e-9, 5.0)
        t_end = starts + 30
        lab = np.full(len(starts), 3, np.int8)
        lab[t_end < 2 * 3600] = 2
        lab[(t_end >= 3 * 3600 - 1800) & (t_end <= 3 * 3600 - 5)] = 0
        f = rng.normal(0, 1, (len(starts), 18, 19)).astype(np.float32)
        f[lab == 0, :, :4] += 0.8
        d = tmp_path / "feat" / ds
        d.mkdir(parents=True, exist_ok=True)
        rec = f"{ds}/p{k}_01.edf"
        np.savez(d / (rec.replace("/", "__") + ".npz"), features=f, connectivity=rng.normal(size=(len(starts), 12)),
                 present=np.ones(18, bool), labels=lab, starts=starts, t_end=t_end, version=np.array("x"),
                 dataset=np.array(ds), subject=np.array(f"{ds}:p{k}"), timeline=np.array(f"{ds}|p{k}"),
                 role=np.array("train_test"), recording=np.array(rec))
    out = tmp_path / "m.pkl"
    r = subprocess.run([sys.executable, str(E.REPO / "scripts" / "train_stream_model.py"), "--kind", "scalp",
                        "--groups", "3", "--features", str(tmp_path / "feat"), "--synthetic", "--out", str(out),
                        "--report", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    m = E.StreamModel.load(out)
    assert set(m.models) == {"fold0", "fold1", "fold2", "all"} and len(m.fold_of_subject) == 6
    assert all(0 <= m.thresholds[k][tg] <= 1 for k in m.thresholds for tg in (5.0, 1.0))
    assert m.info["oof_auroc_mean"] > 0.6


# ---------------------------------------------------------------- personalized mode and pause

def _personal_bundle():
    info = {"mode": "personalized", "baseline_median": np.zeros(264, np.float32),
            "baseline_iqr": np.ones(264, np.float32), "earlier_normal_h": 4.0, "earlier_seizure_windows": 360}
    return E.StreamModel("scalp", list(DERIVATIONS), {"personal": ThetaClf()}, {},
                         {"personal": {5.0: 0.5, 1.0: 0.7}}, 264, info)


def test_engine_with_personal_baseline_monitors_from_the_start(tmp_path):
    p = _recording(tmp_path, minutes=3)
    m = _personal_bundle()
    assert m.personalized and m.model_for("chbmit:chb77") == "personal"
    src = E.RecordingSource(p, "scalp")
    eng = E.StreamingEngine(m, "personal", 5.0, src.present)
    while not src.done:
        eng.push(src.next(5.0))
    assert eng.baseline_done_at == 0.0
    assert all(r.phase == "monitoring" and np.isfinite(r.risk) for r in eng.results)
    rep = E.session_report(eng, {"seizures": [(100.0, 120.0)]})
    assert rep["seizures"][0]["in_monitoring"] and rep["baseline_s"] == 0.0


def _feature_file(root, subj, name, t0, hours, onsets, rng):
    starts = np.arange(0, hours * 3600 - 30 + 1e-9, 5.0)
    t_end = t0 + starts + 30
    lab = np.full(len(starts), 2, np.int8)
    for on in onsets:
        lab[(t_end > on - 4 * 3600) & (t_end < on + 4 * 3600)] = 3
        lab[(t_end >= on - 1800) & (t_end <= on - 5)] = 0
    d = root / "chbmit"
    d.mkdir(parents=True, exist_ok=True)
    rec = f"{subj}/{name}"
    np.savez(d / (rec.replace("/", "__") + ".npz"), features=rng.normal(size=(len(starts), 18, 19)).astype(np.float32),
             connectivity=rng.normal(size=(len(starts), 12)).astype(np.float32), present=np.ones(18, bool),
             labels=lab, starts=starts, t_end=t_end, version=np.array("x"), dataset=np.array("chbmit"),
             subject=np.array(f"chbmit:{subj}"), timeline=np.array(f"chbmit|{subj}"), role=np.array("train_test"),
             recording=np.array(rec))


def test_personal_history_uses_only_the_past(tmp_path):
    from preictal.live.personal import describe_history, history
    from preictal.live.training import load_pool
    from preictal.config import load_config
    from preictal.data.labels import LabelRules
    rng = np.random.default_rng(0)
    root = tmp_path / "feat"
    # earlier recording (0-10 h) with a seizure at 8 h; chb88_03 starts at 12.5 h (seizure 4.5 h before it);
    # chb88_02 starts at 11 h, too soon: the last 4 h before it hold the seizure's preictal period
    _feature_file(root, "chb88", "chb88_01.edf", 0, 10, [8 * 3600], rng)
    _feature_file(root, "chb88", "chb88_02.edf", 11 * 3600, 1, [8 * 3600], rng)
    _feature_file(root, "chb88", "chb88_03.edf", 12.5 * 3600, 1, [8 * 3600], rng)
    ok = describe_history("chbmit", Path("chb88_03.edf"), features=root, synthetic=True)
    early = describe_history("chbmit", Path("chb88_02.edf"), features=root, synthetic=True)
    assert ok["ok"] and ok["preictal_windows"] > 0 and ok["start_s"] == 12.5 * 3600
    assert not early["ok"] and "4 h" in early["why"]
    cfg = load_config()
    pool = load_pool("scalp", cfg, root, True)
    before, start, _ = history(pool, "chbmit:chb88", Path("chb88_03.edf"), LabelRules.from_config(cfg), 30.0)
    assert pool.W.t_end[before].max() <= start - 4 * 3600          # nothing from the last 4 h before the recording


def test_pause_and_resume(tmp_path):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from pyqtgraph.Qt import QtWidgets
    from preictal.ui.live_tab import LiveTab
    _recording(tmp_path, minutes=2)
    _model().save(tmp_path / "models" / "stream_scalp.pkl")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tab = LiveTab(tmp_path, tmp_path / "models")
    tab.out_dir = tmp_path / "out"
    tab.ds_box.setCurrentText("TUSZ")
    assert not tab.mode_box.model().item(1).isEnabled()           # no personalized mode for TUSZ
    tab.ds_box.setCurrentText("CHB-MIT")
    tab.select_file("chb77_01.edf")
    tab.start()
    tab.advance(40.0)
    tab.toggle_pause()
    assert not tab.timer.isActive() and tab.pause_btn.text().endswith("Resume") and "Paused" in tab.banner.text()
    t = tab.eng.elapsed_s
    tab.toggle_pause()
    assert tab.timer.isActive() and tab.eng.elapsed_s == t
    tab.stop()
    assert not tab.pause_btn.isEnabled() and (tab.out_dir / "chb77_01_target5_report.md").exists()


@pytest.mark.skipif(not os.environ.get("PREICTAL_SLOW"), reason="trains 4 models; set PREICTAL_SLOW=1 to run")
def test_personalized_session_end_to_end(tmp_path):
    from preictal.live.personal import build_personal_model
    rng = np.random.default_rng(1)
    root = tmp_path / "feat"
    for k in range(3):
        _feature_file(root, f"chb9{k}", f"chb9{k}_01.edf", 0, 6, [4 * 3600], rng)
    _feature_file(root, "chb77", "chb77_00.edf", 0, 10, [5 * 3600], rng)
    _feature_file(root, "chb77", "chb77_01.edf", 16 * 3600, 0.2, [5 * 3600], rng)
    m = build_personal_model("chbmit", Path("chb77_01.edf"), features=root, synthetic=True, cache_dir=tmp_path / "pc",
                             progress=lambda *_: None)
    assert m.personalized and set(m.models) == {"personal"} and m.info["earlier_seizure_windows"] > 0
    assert (tmp_path / "pc" / "chbmit" / "chb77_01_seed0.pkl").exists()
    p = _recording(tmp_path, minutes=12)
    eng, _ = E.score_recording(p, "chbmit", m, 5.0, tmp_path)
    assert eng.baseline_done_at == 0.0 and len(eng.results) == (12 * 60 - 30) // 5 + 1
