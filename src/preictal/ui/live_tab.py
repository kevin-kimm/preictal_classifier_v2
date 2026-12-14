"""Live stream tab: a recording played back as if it were arriving from a headset (REQ-R1 to REQ-R4).

The EEG goes through the streaming engine (src/preictal/live/engine.py) 5 s at a time: the first 10 min set
the personal baseline, then every window gets a risk score and the frozen alarm logic decides when to warn.
Nothing after the current moment is used. Annotated seizures are drawn when the playback reaches them, and
each alarm is labeled once the outcome is known: a warning if a seizure starts 5 s to 30 min later,
otherwise a false alarm.
"""

from __future__ import annotations

import csv
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from ..config import REPO
from ..live import engine as E

MODES = ["General", "Personalized"]


class _Trainer(QtCore.QThread):
    """Trains the personalized model in the background so the window stays responsive."""
    progress = QtCore.Signal(str)
    ready = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, dataset, path, cache_dir, features, synthetic):
        super().__init__()
        self.args = (dataset, path, cache_dir, features, synthetic)

    def run(self):
        from ..live.personal import NotEnoughHistory, build_personal_model
        ds, path, cache_dir, features, synthetic = self.args
        try:
            self.ready.emit(build_personal_model(ds, path, features=features, synthetic=synthetic,
                                                 progress=self.progress.emit, cache_dir=cache_dir))
        except NotEnoughHistory as e:
            self.failed.emit(f"Can't personalize this recording: {e}.")
        except Exception as e:                 # noqa: BLE001 - shown to the user
            self.failed.emit(f"Personalized training failed: {type(e).__name__}: {e}")

BLUE, BLUE_LIGHT, RED, GREEN, ORANGE, GREY = "#2a78d6", "#9cc3ef", "#d62728", "#1b9e77", "#e8833a", "#8a949c"
INK, INK2 = "#1f2a33", "#4a5560"
DATASETS = {"TUSZ": ("tusz", "scalp"), "CHB-MIT": ("chbmit", "scalp"), "Siena": ("siena", "scalp"),
            "SeizeIT2 (development)": ("seizeit2", "wearable")}
SPEEDS = {"1× (real time)": 1.0, "5×": 5.0, "10×": 10.0, "30×": 30.0, "60×": 60.0, "120×": 120.0}
EEG_SPAN_S = 10.0
RISK_SPAN_S = 1800.0


def clock(t: float) -> str:
    t = max(0.0, t)
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


class SessionAxis(pg.AxisItem):
    def tickStrings(self, values, scale, spacing):
        return [clock(v) for v in values]


def list_recordings(data_root: Path, dataset: str) -> list[Path]:
    folder = Path(data_root) / (E.SCALP_DATASETS.get(dataset) or E.WEARABLE_DATASETS[dataset])
    if not folder.exists():
        return []
    if dataset == "seizeit2":                              # development patients only: the lockbox stays sealed
        import yaml
        dev = yaml.safe_load((REPO / "configs" / "seizeit2_split.yaml").read_text())["development"]
        files = [p for sub in dev for p in sorted((folder / sub).glob("ses-*/eeg/*_eeg.edf"))]
    else:
        files = sorted(folder.rglob("*.edf"))
    return files


def has_seizure(path: Path, dataset: str) -> bool:
    try:
        if dataset == "tusz":
            ann = path.with_suffix(".csv_bi")
            return ann.exists() and ",seiz," in ann.read_text()
        if dataset == "seizeit2":
            ev = path.with_name(path.name[: -len("_eeg.edf")] + "_events.tsv")
            return ev.exists() and "\tsz" in ev.read_text()
    except OSError:
        return False
    return True                                             # CHB-MIT / Siena: checked from annotations instead


class LiveTab(QtWidgets.QWidget):
    def __init__(self, data_root: Path | None = None, model_dir: Path | None = None, parent=None,
                 personal_dir: Path | None = None, features: Path | None = None, synthetic: bool = False):
        super().__init__(parent)
        self.data_root = Path(data_root) if data_root else REPO / "data" / "raw"
        self.model_dir = Path(model_dir) if model_dir else E.MODEL_DIR
        self.personal_dir, self.features, self.synthetic = personal_dir, features, synthetic
        self.sync_training = False              # tests and off-screen screenshots train in the foreground
        self.trainer = None
        self.model_file = None
        self.files: list[Path] = []
        self.src = self.eng = None
        self.meta = {}
        self.events = []                    # [time, kind, text, alarm_index]
        self.eeg = None
        self.wall0 = None
        self.out_dir = REPO / "results" / "d3" / "stream"
        self._build()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._tick)
        self._fill_files()

    # ------------------------------------------------------------ layout
    def _build(self):
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)
        bar = QtWidgets.QHBoxLayout()
        self.ds_box = QtWidgets.QComboBox()
        self.ds_box.addItems(list(DATASETS))
        self.file_box = QtWidgets.QComboBox()
        self.file_box.setEditable(True)
        self.file_box.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        self.file_box.setMinimumContentsLength(22)
        self.file_box.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.file_box.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.file_box.completer().setFilterMode(QtCore.Qt.MatchContains)
        self.file_box.completer().setCompletionMode(QtWidgets.QCompleter.PopupCompletion)
        self.sz_chk = QtWidgets.QCheckBox("with a seizure")
        self.sz_chk.setToolTip("List only recordings with an annotated seizure")
        self.tg_box = QtWidgets.QComboBox()
        self.tg_box.addItems(["≤ 5 false alarms/day", "≤ 1 false alarm/day"])
        self.speed_box = QtWidgets.QComboBox()
        self.speed_box.addItems(list(SPEEDS))
        self.speed_box.setCurrentIndex(3)
        self.ff_chk = QtWidgets.QCheckBox("Fast baseline")
        self.ff_chk.setToolTip("Run the 10 min baseline as fast as it computes, then continue at the chosen speed")
        self.ff_chk.setChecked(True)
        self.start_btn = QtWidgets.QPushButton("▶ Start")
        self.pause_btn = QtWidgets.QPushButton("⏸ Pause")
        self.pause_btn.setEnabled(False)
        self.stop_btn = QtWidgets.QPushButton("■ Stop")
        self.stop_btn.setEnabled(False)
        self.mode_box = QtWidgets.QComboBox()
        self.mode_box.addItems(MODES)
        self.mode_box.setToolTip("General: trained on other people only, as for a new wearer.\n"
                                 "Personalized: also learns from this person's seizures that happened at least 4 h "
                                 "before the recording (the frozen design, made causal). Trains once per recording.")
        # two rows, so the tab fits a laptop screen: what to play, then how to play it
        for w, lab in ((self.ds_box, "Dataset"), (self.file_box, "Recording")):
            bar.addWidget(QtWidgets.QLabel(lab))
            bar.addWidget(w)
        bar.addWidget(self.sz_chk)
        outer.addLayout(bar)
        bar2 = QtWidgets.QHBoxLayout()
        for w, lab in ((self.mode_box, "Model"), (self.tg_box, "Target"), (self.speed_box, "Speed")):
            bar2.addWidget(QtWidgets.QLabel(lab))
            bar2.addWidget(w)
            bar2.addSpacing(6)
        bar2.addWidget(self.ff_chk)
        bar2.addStretch(1)
        bar2.addWidget(self.start_btn)
        bar2.addWidget(self.pause_btn)
        bar2.addWidget(self.stop_btn)
        outer.addLayout(bar2)

        self.banner = QtWidgets.QLabel("Choose a recording and press Start.")
        self.banner.setAlignment(QtCore.Qt.AlignCenter)
        self.banner.setWordWrap(True)
        self.banner.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self._banner("idle", "Choose a recording and press Start.")
        outer.addWidget(self.banner)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        self.info.setStyleSheet(f"color:{INK2}")
        self.info.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        outer.addWidget(self.info)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        left = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.risk_plot = pg.PlotWidget(axisItems={"bottom": SessionAxis("bottom")})
        self.risk_plot.setMouseEnabled(x=False, y=False)
        self.risk_plot.hideButtons()
        self.risk_plot.setYRange(0, 1, padding=0.02)
        self.risk_plot.setLabel("left", "seizure risk")
        self.risk_plot.showGrid(y=True, alpha=0.15)
        self.risk_plot.setTitle("Last 30 min", color=INK2, size="9pt")
        self.risk_plot.addLegend(offset=(10, 5), labelTextSize="8pt")
        self.raw_item = self.risk_plot.plot(pen=pg.mkPen(BLUE_LIGHT, width=1), name="risk (each 5 s)")
        self.avg_item = self.risk_plot.plot(pen=pg.mkPen(BLUE, width=2.4), name="3 min average (alarm logic)")
        self.thr_item = self.risk_plot.plot(pen=pg.mkPen(INK, width=1, style=QtCore.Qt.DashLine), name="alarm threshold")
        self.base_band = pg.LinearRegionItem((0, 0), movable=False, brush=(200, 205, 212, 90), pen=pg.mkPen(None))
        self.base_band.setZValue(-20)
        self.risk_plot.addItem(self.base_band)
        self.now_line = pg.InfiniteLine(0, angle=90, pen=pg.mkPen(INK, width=1))
        self.risk_plot.addItem(self.now_line)
        self.marks = []

        self.eeg_plot = pg.PlotWidget(axisItems={"bottom": SessionAxis("bottom")})
        self.eeg_plot.setMouseEnabled(x=False, y=False)
        self.eeg_plot.hideButtons()
        self.eeg_plot.setTitle("EEG, last 10 s (µV)", color=INK2, size="9pt")
        self.eeg_items = []
        left.addWidget(self.risk_plot)
        left.addWidget(self.eeg_plot)
        left.setSizes([330, 480])

        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(QtWidgets.QLabel("<b>Session log</b>"))
        self.log = QtWidgets.QTableWidget(0, 2)
        self.log.setHorizontalHeaderLabels(["Time", "Event"])
        self.log.verticalHeader().setVisible(False)
        self.log.horizontalHeader().setStretchLastSection(True)
        self.log.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.log.setWordWrap(True)
        rv.addWidget(self.log, 1)
        self.counts = QtWidgets.QLabel("")
        self.counts.setWordWrap(True)
        self.counts.setStyleSheet(f"color:{INK}; font-size:12px")
        rv.addWidget(self.counts)
        note = QtWidgets.QLabel(
            "General: the frozen design's general part, trained on other people only (a new wearer has no recorded "
            "seizures yet); dataset patients are streamed by a model that never saw them. Personalized: also learns "
            "from this person's seizures at least 4 h before the recording, as the frozen design does.")
        note.setWordWrap(True)
        note.setStyleSheet(f"color:{INK2}; font-size:11px")
        rv.addWidget(note)
        right.setMinimumWidth(260)
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 1)
        split.setSizes([900, 330])
        outer.addWidget(split, 1)

        self.ds_box.currentTextChanged.connect(lambda _: self._fill_files())
        self.ds_box.currentTextChanged.connect(lambda _: self._mode_allowed())
        self.sz_chk.toggled.connect(lambda _: self._fill_files())
        self.start_btn.clicked.connect(self.start)
        self.pause_btn.clicked.connect(self.toggle_pause)
        self.stop_btn.clicked.connect(lambda: self.stop())
        self._mode_allowed()

    def _mode_allowed(self):
        """TUSZ files are single sessions with no earlier seizures to learn from: general only."""
        tusz = DATASETS[self.ds_box.currentText()][0] == "tusz"
        item = self.mode_box.model().item(1)
        if item is not None:
            item.setEnabled(not tusz)
        if tusz:
            self.mode_box.setCurrentIndex(0)

    @property
    def personalized(self) -> bool:
        return self.mode_box.currentIndex() == 1

    def toggle_pause(self):
        if not self.eng:
            return
        if self.timer.isActive():
            self.timer.stop()
            self.pause_btn.setText("▶ Resume")
            self._banner("idle", f"Paused at {clock(self.eng.elapsed_s)} · press Resume to continue")
        else:
            self.timer.start()
            self.pause_btn.setText("⏸ Pause")

    def _banner(self, state: str, text: str):
        styles = {"idle": ("#eef1f4", INK), "baseline": ("#e3e9f2", INK), "monitor": ("#e4f3ec", "#145c45"),
                  "warning": ("#e8833a", "white"), "seizure": ("#d62728", "white"), "done": ("#eef1f4", INK)}
        bg, fg = styles[state]
        size = 22 if state in ("warning", "seizure") else 17
        self.banner.setStyleSheet(f"font-size:{size}px; font-weight:600; padding:8px; border-radius:6px; "
                                  f"background:{bg}; color:{fg}")
        self.banner.setText(text)

    # ------------------------------------------------------------ recordings
    def set_data_root(self, root: Path):
        self.data_root = Path(root)
        self._fill_files()

    def _fill_files(self):
        ds = DATASETS[self.ds_box.currentText()][0]
        files = list_recordings(self.data_root, ds)
        if self.sz_chk.isChecked():
            if ds in ("chbmit", "siena"):
                from ..data.loaders import discover
                with_sz = {r.path.resolve() for r in discover(self.data_root, datasets=(ds,)) if r.seizures}
                files = [p for p in files if p.resolve() in with_sz]
            else:
                files = [p for p in files if has_seizure(p, ds)]
        self.files = files
        self.file_box.clear()
        self.file_box.addItems([p.name for p in files])
        if not files:
            self.file_box.setEditText("")
            folder = E.SCALP_DATASETS.get(ds) or E.WEARABLE_DATASETS[ds]
            self.info.setText(f"No recordings found in {self.data_root / folder}.")

    def select_file(self, name_or_path: str):
        name = Path(name_or_path).name
        i = self.file_box.findText(name)
        if i < 0 and Path(name_or_path).exists():
            self.files.append(Path(name_or_path))
            self.file_box.addItem(name)
            i = self.file_box.count() - 1
        self.file_box.setCurrentIndex(i)

    def _current_file(self) -> Path | None:
        name = self.file_box.currentText().strip()
        return next((p for p in self.files if p.name == name), None)

    # ------------------------------------------------------------ session
    def start(self):
        path = self._current_file()
        if path is None:
            self._banner("idle", "Pick a recording first.")
            return
        ds, kind = DATASETS[self.ds_box.currentText()]
        if self.personalized:
            from ..live.personal import personal_model_path
            self.model_file = personal_model_path(ds, path, 0, self.personal_dir)
            self._banner("baseline", "Preparing the personalized model (a few minutes the first time for each "
                                     "recording)...")
            self.start_btn.setEnabled(False)
            self.trainer = _Trainer(ds, path, self.personal_dir, self.features, self.synthetic)
            self.trainer.progress.connect(lambda msg: self._banner("baseline", msg))
            self.trainer.ready.connect(lambda m: self._begin(path, ds, kind, m))
            self.trainer.failed.connect(self._training_failed)
            if self.sync_training:
                self.trainer.run()
            else:
                self.trainer.start()
            return
        mpath = self.model_dir / f"stream_{kind}.pkl"
        if not mpath.exists():
            self._banner("idle", f"No {kind} streaming model yet. Train it once: "
                                 f"python scripts/train_stream_model.py --kind {kind}")
            return
        self.model_file = mpath
        self._begin(path, ds, kind, E.StreamModel.load(mpath))

    def _training_failed(self, msg):
        self.start_btn.setEnabled(True)
        self._banner("idle", msg)

    def _begin(self, path, ds, kind, model):
        target = 5.0 if self.tg_box.currentIndex() == 0 else 1.0
        self.src = E.RecordingSource(path, kind)
        subject = E.subject_of(path, ds)
        mid = model.model_for(subject)
        self.eng = E.StreamingEngine(model, mid, target, self.src.present)
        self.meta = {"recording": str(path), "dataset": ds, "model_id": mid, "threshold": self.eng.threshold,
                     "seizures": E.recording_seizures(path, ds, self.data_root), "subject": subject,
                     "started": datetime.now().isoformat(timespec="seconds")}
        self.events, self.seen_onsets, self.seen_offsets = [], set(), set()
        self.log.setRowCount(0)
        self.eeg = np.zeros((len(self.src.channel_names), 0))
        self.eeg_t0 = 0.0
        self._setup_eeg_plot()
        for it in self.marks:
            self.risk_plot.removeItem(it)
        self.marks = []
        self.t, self.raw, self.avg = [], [], []
        if model.personalized:
            inf = model.info
            who = (f"personalized: other patients + this person's EEG up to 4 h before the recording "
                   f"({inf['earlier_normal_h']:.1f} h normal, {inf['earlier_seizure_windows'] * 5 / 60:.0f} min "
                   "before earlier seizures)")
            thr_note = "set on this person's earlier normal EEG"
        else:
            who = ("a model that never saw this patient" if mid != "all" else
                   ("the full model (this patient wasn't in training)" if subject else "the full model"))
            thr_note = "set on training patients"
        self.info.setText(f"{path.name} · {self.src.duration_s / 60:.1f} min · {kind} model, {who} · threshold "
                          f"{self.eng.threshold:.3f} (≤ {target:g} false alarms per 24 h, {thr_note})")
        self.meta["mode"] = "personalized" if model.personalized else "general"
        self._event(0.0, "start", f"Session started: {path.name} ({self.meta['mode']} model)")
        self.wall0 = time.perf_counter()
        self.start_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.pause_btn.setText("⏸ Pause")
        self.stop_btn.setEnabled(True)
        self.timer.start()

    def stop(self, finished: bool = False):
        if not self.eng:
            return
        self.timer.stop()
        self.start_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.pause_btn.setText("⏸ Pause")
        self.stop_btn.setEnabled(False)
        t = self.eng.elapsed_s
        self._settle_alarms(t, final=True)
        self._event(t, "stop", "Recording ended" if finished else "Session stopped")
        rep = self.save_report()
        n = len(self.eng.alarms)
        self._banner("done", f"{'Finished' if finished else 'Stopped'} at {clock(t)} · {n} alarm{'s' if n != 1 else ''}"
                             f" · report saved to {rep.relative_to(REPO) if rep.is_relative_to(REPO) else rep}")

    def _setup_eeg_plot(self):
        p = self.eeg_plot
        p.clear()
        self.eeg_items = []
        self.spacing = 150.0 if self.src.kind == "scalp" else 200.0
        ticks = []
        for k, ch in enumerate(self.src.channel_names):
            off = -k * self.spacing
            ticks.append((off, ch if self.src.present[k] else f"{ch} (absent)"))
            self.eeg_items.append(p.plot(pen=pg.mkPen(INK, width=0.8), connect="finite"))
        p.getAxis("left").setTicks([ticks])
        n = len(self.src.channel_names)
        p.setYRange(-(n - 0.4) * self.spacing, 0.9 * self.spacing, padding=0)
        bar = pg.PlotDataItem(pen=pg.mkPen(RED, width=2.5))
        p.addItem(bar)
        self.scale_bar = bar
        self.scale_txt = pg.TextItem(f"{self.spacing:g} µV", color=RED, anchor=(0, 0.5))
        p.addItem(self.scale_txt)

    def _tick(self):
        if not self.eng or self.src.done:
            if self.eng and self.src.done:
                self.stop(finished=True)
            return
        speed = SPEEDS[self.speed_box.currentText()]
        seconds = speed * self.timer.interval() / 1000.0
        if self.ff_chk.isChecked() and self.eng.elapsed_s < self.eng.baseline_s:
            seconds = max(seconds, 30.0)
        self.advance(seconds)

    def advance(self, seconds: float):
        """Feed the next `seconds` of the recording through the engine and redraw."""
        x = self.src.next(seconds)
        if x.shape[1] == 0:
            return
        new = self.eng.push(x)
        self.eeg = np.concatenate([self.eeg, x], axis=1)
        keep = int(EEG_SPAN_S * E.FS)
        if self.eeg.shape[1] > keep:
            self.eeg = self.eeg[:, -keep:]
        t_now = self.eng.elapsed_s
        for r in new:
            self.t.append(r.t)
            self.raw.append(r.risk)
            self.avg.append(r.average)
            if r.alarm:
                self._event(r.t, "alarm", "Alarm: seizure warning raised")
        if self.eng.baseline_done_at is not None and not any(e[1] == "baseline" for e in self.events):
            if self.eng.model.personalized:
                self._event(0.0, "baseline", f"Personal baseline from earlier normal EEG "
                                             f"({self.eng.model.info['earlier_normal_h']:.1f} h); monitoring from the start")
            else:
                self._event(self.eng.baseline_done_at, "baseline",
                            f"Personal baseline saved ({self.eng.baseline_saved['windows']} windows, first 10 min)")
            self._save_baseline()
        for on, off in self.meta["seizures"]:
            if on <= t_now and on not in self.seen_onsets:
                self.seen_onsets.add(on)
                self._onset(on)
            if off <= t_now and off not in self.seen_offsets:
                self.seen_offsets.add(off)
        self._settle_alarms(t_now)
        self._draw(t_now)

    # ------------------------------------------------------------ events
    def _event(self, t, kind, text):
        self.events.append([t, kind, text])
        r = self.log.rowCount()
        self.log.insertRow(r)
        col = {"alarm": ORANGE, "warning": GREEN, "false": ORANGE, "onset": RED, "baseline": BLUE}.get(kind, INK)
        it0, it1 = QtWidgets.QTableWidgetItem(clock(t)), QtWidgets.QTableWidgetItem(text)
        it1.setForeground(QtGui.QBrush(QtGui.QColor(col)))
        self.log.setItem(r, 0, it0)
        self.log.setItem(r, 1, it1)
        self.log.resizeRowToContents(r)
        self.log.scrollToBottom()
        return r

    def _onset(self, on):
        lead = [on - a for a in self.eng.alarms if 5.0 <= on - a <= 1800.0]
        bd = self.eng.baseline_done_at
        if bd is None or on <= bd:
            txt = "Annotated seizure onset (during the baseline, not scored)"
        elif lead:
            txt = f"Annotated seizure onset: WARNED {max(lead) / 60:.1f} min before"
        else:
            txt = "Annotated seizure onset: not warned"
        self._event(on, "onset", txt)
        line = pg.InfiniteLine(on, angle=90, pen=pg.mkPen(RED, width=2.4), label="seizure",
                               labelOpts={"position": 0.12, "color": RED})
        self.risk_plot.addItem(line)
        self.marks.append(line)

    def _settle_alarms(self, t_now, final=False):
        """Label each alarm once its outcome is known (a seizure 5 s-30 min later, or 30 min without one)."""
        for i, (t, kind, text) in enumerate(self.events):
            if kind != "alarm":
                continue
            lead = [on - t for on, _ in self.meta["seizures"] if 5.0 <= on - t <= 1800.0 and on <= t_now]
            if lead:
                new = ("warning", f"Alarm: warning, seizure {min(lead) / 60:.1f} min later")
            elif t_now >= t + 1800.0 or final:
                new = ("false", "Alarm: false alarm (no seizure in the next 30 min)" if t_now >= t + 1800.0
                       else "Alarm: no seizure before the recording ended")
            else:
                continue
            self.events[i][1:] = list(new)
            item = self.log.item(i, 1)
            if item:
                item.setText(new[1])
                item.setForeground(QtGui.QBrush(QtGui.QColor(GREEN if new[0] == "warning" else ORANGE)))

    # ------------------------------------------------------------ drawing
    def _draw(self, t_now):
        # EEG
        n = self.eeg.shape[1]
        tt = t_now - n / E.FS + np.arange(n) / E.FS
        for k, item in enumerate(self.eeg_items):
            y = self.eeg[k]
            if self.src.present[k] and np.isfinite(y).any():
                item.setData(tt, y - np.nanmedian(y) - k * self.spacing)
            else:
                item.setData([], [])
        nch = len(self.eeg_items)
        bx = t_now + 0.15
        self.scale_bar.setData([bx, bx], [-(nch - 0.5) * self.spacing, -(nch - 1.5) * self.spacing])
        self.scale_txt.setPos(bx + 0.05, -(nch - 1) * self.spacing)
        self.eeg_plot.setXRange(t_now - EEG_SPAN_S, t_now + 1.4, padding=0)
        # risk
        if self.t:
            t = np.array(self.t)
            self.raw_item.setData(t, np.array(self.raw), connect="finite")
            self.avg_item.setData(t, np.array(self.avg), connect="finite")
            mon = t[~np.isnan(np.array(self.raw))]
            if len(mon):
                self.thr_item.setData([mon[0], t_now], [self.eng.threshold] * 2)
        b = self.eng.baseline_done_at if self.eng.baseline_done_at is not None else min(t_now, self.eng.baseline_s)
        self.base_band.setRegion((0, b))
        for a in self.eng.alarms:
            if not any(getattr(m, "_alarm_t", None) == a for m in self.marks):
                band = pg.LinearRegionItem((a, a + 1800.0), movable=False, brush=(232, 131, 58, 45), pen=pg.mkPen(None))
                band._alarm_t = a
                band.setZValue(-10)
                self.risk_plot.addItem(band)
                pt = pg.ScatterPlotItem([a], [0.95], symbol="t", size=13, brush=ORANGE, pen=pg.mkPen(ORANGE))
                self.risk_plot.addItem(pt)
                self.marks += [band, pt]
        self.now_line.setValue(t_now)
        lo = max(0.0, t_now - RISK_SPAN_S)
        self.risk_plot.setXRange(lo, max(t_now, lo + 600) + 30, padding=0)
        # banner and counters
        in_sz = any(on <= t_now < off for on, off in self.meta["seizures"])
        warn = self.eng.alarms and t_now < self.eng.alarms[-1] + 1800.0
        if in_sz:
            self._banner("seizure", f"Annotated seizure in progress · {clock(t_now)}")
        elif warn:
            self._banner("warning", f"⚠ SEIZURE WARNING since {clock(self.eng.alarms[-1])} · {clock(t_now)}")
        elif self.eng.baseline_done_at is None:
            self._banner("baseline", f"Learning this person's normal EEG (personal baseline) · "
                                     f"{clock(t_now)} / {clock(self.eng.baseline_s)}")
        else:
            last = self.avg[-1] if self.avg else float("nan")
            self._banner("monitor", f"Monitoring · no warning · risk {last:.2f} (threshold {self.eng.threshold:.2f})"
                                    f" · {clock(t_now)}")
        proc = [r.proc_ms for r in self.eng.results[-200:]]
        wall = time.perf_counter() - self.wall0 if self.wall0 else float("nan")
        n_w = sum(e[1] == "warning" for e in self.events)
        n_f = sum(e[1] == "false" for e in self.events)
        n_open = sum(e[1] == "alarm" for e in self.events)
        mon_h = sum(r.phase == "monitoring" for r in self.eng.results) * E.STEP_S / 3600
        self.counts.setText(
            f"<b>{clock(t_now)}</b> of {clock(self.src.duration_s)} played · {len(self.eng.results)} windows · "
            f"monitored {mon_h * 60:.1f} min<br>Alarms: {len(self.eng.alarms)} ({n_w} warnings, {n_f} false"
            + (f", {n_open} pending" if n_open else "") + ")<br>"
            f"Processing: {np.median(proc) if proc else float('nan'):.0f} ms per window "
            f"(budget 2,500 ms) · playback {t_now / wall if wall and wall > 0 else float('nan'):.1f}× real time")

    # ------------------------------------------------------------ evidence
    def _stem(self):
        mode = "_personalized" if self.meta.get("mode") == "personalized" else ""
        return f"{Path(self.meta['recording']).stem}{mode}_target{self.eng.target:g}"

    def _save_baseline(self):
        d = self.out_dir / "baselines"
        d.mkdir(parents=True, exist_ok=True)
        b = self.eng.baseline_saved
        np.savez(d / f"{self._stem()}_baseline.npz", median=b["median"], iqr=b["iqr"], windows=b["windows"],
                 baseline_end_s=b["t"], saved_at=datetime.fromtimestamp(b["wall_time"]).isoformat(),
                 recording=self.meta["recording"])

    def save_report(self) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        rep = E.session_report(self.eng, self.meta)
        stem = self._stem()
        with open(self.out_dir / f"{stem}_windows.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_s", "phase", "risk", "average_3min", "alarm", "warning_on", "proc_ms"])
            for r in self.eng.results:
                w.writerow([f"{r.t:.1f}", r.phase, f"{r.risk:.6f}", f"{r.average:.6f}", int(r.alarm),
                            int(r.warning_on), f"{r.proc_ms:.2f}"])
        lines = [f"# Stream session: {Path(self.meta['recording']).name}", "",
                 f"Started {self.meta['started']} · dataset {self.meta['dataset']} · {self.meta.get('mode', 'general')} "
                 f"model {rep['model_id']} "
                 f"(threshold {rep['threshold']:.3f}, target ≤ {rep['target']:g} false alarms per 24 h)", "",
                 f"* Duration played: {clock(rep['duration_s'])}; baseline ended at "
                 f"{clock(rep['baseline_s']) if rep['baseline_s'] is not None else '–'}; monitored {rep['monitored_h'] * 60:.1f} min",
                 f"* Alarms: {rep['n_alarms']} ({rep['n_false']} false), "
                 f"{rep['alarms_per_10min']:.2f} per 10 min of monitoring",
                 f"* Processing per window: median {rep['proc_ms_median']:.0f} ms, 99th percentile "
                 f"{rep['proc_ms_p99']:.0f} ms (the step is 5,000 ms)", "",
                 "| Alarm time | Outcome | Warning time |", "|---|---|---|"]
        lines += [f"| {clock(a['time_s'])} | {a['kind']} | "
                  f"{'%.1f min' % a['warning_min'] if not math.isnan(a['warning_min']) else '–'} |" for a in rep["alarms"]]
        if not rep["alarms"]:
            lines.append("| – | no alarms | – |")
        lines += ["", "| Seizure onset | Scored (after the baseline) | Warned | Warning time |", "|---|---|---|---|"]
        lines += [f"| {clock(s['onset_s'])} | {'yes' if s['in_monitoring'] else 'no'} | "
                  f"{'yes' if s['warned'] else 'no'} | "
                  f"{'%.1f min' % s['warning_min'] if s['warned'] else '–'} |" for s in rep["seizures"]]
        if not rep["seizures"]:
            lines.append("| – | no annotated seizures | – | – |")
        lines += ["", f"Per-window log: `{stem}_windows.csv`. Check it against the offline engine with "
                      f"`python scripts/check_stream.py --session results/d3/stream/{stem}_session.json`.", ""]
        import json
        mpath = Path(self.model_file)
        (self.out_dir / f"{stem}_session.json").write_text(json.dumps({
            "recording": self.meta["recording"], "dataset": self.meta["dataset"], "target": self.eng.target,
            "model_id": self.eng.model_id, "threshold": self.eng.threshold, "model_file": str(mpath),
            "model_modified": datetime.fromtimestamp(mpath.stat().st_mtime).isoformat(timespec="seconds"),
            "data_root": str(self.data_root), "started": self.meta["started"], "duration_s": rep["duration_s"],
            "windows_csv": f"{stem}_windows.csv", "alarms_s": list(self.eng.alarms)}, indent=1))
        f = self.out_dir / f"{stem}_report.md"
        f.write_text("\n".join(lines))
        return f
