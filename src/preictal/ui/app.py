"""Local user interface: replay of dataset recordings (REQ-U1, VT-21).

Replays the frozen design on CHB-MIT, Siena and SeizeIT2 development patients: the EEG in µV, the risk
score, the alarm threshold, alarms with their times, annotated seizure onsets and warning times. Risk and
alarms come from the frozen design's saved out-of-sample scores, recomputed with the evaluation's own rules
(src/preictal/ui/replay_data.py), so every alarm shown is one the reported results counted.
The second tab shows the per-patient results of the sealed SeizeIT2 lockbox test.

Usage, from the repo root with .venv active (pip install PySide6 pyqtgraph first):
    python -m preictal.ui.app
    python -m preictal.ui.app --dataset seizeit2 --patient sub-034 --target 5
    python -m preictal.ui.app --dataset chbmit --patient chb05 --at 3:10:00 --screenshot shot.png

Keys: space play/pause · ←/→ previous/next alarm · ↑/↓ previous/next seizure.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

try:
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
except ImportError:                                          # pragma: no cover
    sys.exit("The interface needs PySide6 and pyqtgraph: pip install PySide6 pyqtgraph")

from ..config import REPO
from . import replay_data as rd

BLUE, BLUE_LIGHT, RED, GREEN, ORANGE, GREY = "#2a78d6", "#9cc3ef", "#d62728", "#1b9e77", "#e8833a", "#8a949c"
YELLOW = (241, 196, 15, 45)
INK, INK2 = "#1f2a33", "#4a5560"
DATASET_ARG = {"chbmit": "CHB-MIT", "siena": "Siena", "seizeit2": "SeizeIT2 (development)"}
EEG_LENGTHS = {"10 s": 10.0, "30 s (one window)": 30.0, "60 s": 60.0, "2 min": 120.0}
EEG_SCALES = {"50 µV": 50.0, "100 µV": 100.0, "200 µV": 200.0, "500 µV": 500.0, "1000 µV": 1000.0}
SPEEDS = {"1×": 1.0, "10×": 10.0, "60×": 60.0, "300×": 300.0, "1200×": 1200.0}

pg.setConfigOptions(background="w", foreground=INK, antialias=True)


def parse_time(text: str) -> float:
    """'3:10:00', '190:00', '11400' or 'day 2 05:30:00' / 'd2 05:30' -> seconds on the timeline."""
    import re
    text = str(text).strip().lower()
    day = 0
    m = re.match(r"^d(?:ay)?\s*(\d+)\s+(.*)$", text)
    if m:
        day, text = int(m.group(1)) - 1, m.group(2)
    parts = [float(x) for x in text.split(":")]
    if day and len(parts) == 2:
        parts.append(0.0)
    v = 0.0
    for x in parts:
        v = v * 60 + x
    return day * 86400 + v


class ClockAxis(pg.AxisItem):
    """Seconds on the timeline shown as clock time (CHB-MIT, Siena) or elapsed h:mm:ss (SeizeIT2)."""
    mode = "elapsed"

    def tickStrings(self, values, scale, spacing):
        if self.mode == "day":
            return [rd.format_clock(v, "day", short=spacing >= 60).replace("day ", "d") for v in values]
        return [rd.format_clock(v) for v in values]


class HoursAxis(pg.AxisItem):
    mode = "elapsed"

    def tickStrings(self, values, scale, spacing):
        if self.mode == "day":
            return [rd.format_clock(v, "day", short=True) for v in values]
        return [f"{v / 3600:.0f} h" if spacing >= 3600 else f"{v / 3600:.1f} h" for v in values]


def _table(headers: list[str]) -> QtWidgets.QTableWidget:
    t = QtWidgets.QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
    t.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
    t.horizontalHeader().setStretchLastSection(True)
    t.setAlternatingRowColors(True)
    return t


SORT_ROLE = int(QtCore.Qt.ItemDataRole.UserRole.value) + 1


class _Item(QtWidgets.QTableWidgetItem):
    """Table item that sorts by a number when it has one."""

    def __lt__(self, other):
        a, b = self.data(SORT_ROLE), other.data(SORT_ROLE)
        if a is not None and b is not None:
            return a < b
        return self.text() < other.text()


def _item(text, color=None, data=None, align_right=False, sort_value=None):
    it = _Item(str(text))
    if sort_value is not None and not (isinstance(sort_value, float) and math.isnan(sort_value)):
        it.setData(SORT_ROLE, float(sort_value))
    if color:
        it.setForeground(QtGui.QBrush(QtGui.QColor(color)))
    if data is not None:
        it.setData(QtCore.Qt.UserRole, data)
    if align_right:
        it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
    return it


class ReplayTab(QtWidgets.QWidget):
    def __init__(self, data_root: Path | None = None, parent=None):
        super().__init__(parent)
        self.data_root = Path(data_root) if data_root else REPO / "data" / "raw"
        self.replay: rd.PatientReplay | None = None
        self.eeg: rd.EEGSource | None = None
        self.eeg_cache: dict = {}
        self.timeline = ""
        self.cursor_t = 0.0
        self.mode = "elapsed"
        self._last_eeg_t = None
        self._build()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._tick)

    # ------------------------------------------------------------ layout
    def _build(self):
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)

        bar = QtWidgets.QHBoxLayout()
        self.ds_box = QtWidgets.QComboBox()
        self.ds_box.addItems(list(rd.DATASETS))
        self.pt_box = QtWidgets.QComboBox()
        self.pt_box.setMinimumWidth(90)
        self.tg_box = QtWidgets.QComboBox()
        self.tg_box.addItems(["≤ 5 false alarms/day", "≤ 1 false alarm/day"])
        self.tl_box = QtWidgets.QComboBox()
        self.tl_box.setMinimumWidth(140)
        self.load_btn = QtWidgets.QPushButton("Load")
        self.root_lbl = QtWidgets.QLabel()
        self.root_lbl.setStyleSheet(f"color:{INK2}")
        root_btn = QtWidgets.QPushButton("EEG folder…")
        for w, lab in ((self.ds_box, "Dataset"), (self.pt_box, "Patient"), (self.tg_box, "Alarm target"),
                       (self.tl_box, "Timeline")):
            bar.addWidget(QtWidgets.QLabel(lab))
            bar.addWidget(w)
        bar.addWidget(self.load_btn)
        bar.addStretch(1)
        bar.addWidget(root_btn)
        self.root_btn = root_btn
        outer.addLayout(bar)

        self.summary = QtWidgets.QLabel("Choose a patient and press Load.")
        self.summary.setStyleSheet(f"font-size:14px; color:{INK}")
        self.summary.setWordWrap(True)
        self.status = QtWidgets.QLabel("")
        self.status.setStyleSheet("font-size:14px; padding:4px 8px; border-radius:4px; background:#eef1f4")
        self.status.setWordWrap(True)
        for w in (self.summary, self.status):
            w.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        outer.addWidget(self.summary)
        outer.addWidget(self.status)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        left = QtWidgets.QSplitter(QtCore.Qt.Vertical)

        self.overview = pg.PlotWidget(axisItems={"bottom": HoursAxis("bottom")})
        self.overview.setMouseEnabled(x=True, y=False)
        self.overview.setLabel("left", "risk")
        self.overview.setYRange(0, 1, padding=0.02)
        self.overview.setTitle("Whole recording · drag the blue band to choose what's shown below", color=INK2,
                               size="9pt")
        self.region = pg.LinearRegionItem(brush=(42, 120, 214, 30), pen=pg.mkPen(BLUE, width=1))
        self.region.setZValue(20)
        self.overview.addItem(self.region)
        self.region.sigRegionChanged.connect(self._region_moved)

        self.detail = pg.PlotWidget(axisItems={"bottom": ClockAxis("bottom")})
        self.detail.setMouseEnabled(x=True, y=False)
        self.detail.setLabel("left", "seizure risk")
        self.detail.setYRange(0, 1, padding=0.02)
        self.detail.showGrid(y=True, alpha=0.15)
        self.detail.addLegend(offset=(10, 5), labelTextSize="8pt")
        self.detail.sigXRangeChanged.connect(self._detail_moved)
        self.cursor = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen(INK, width=1.5))
        self.cursor.setZValue(30)
        self.cursor.sigPositionChanged.connect(lambda: self.set_cursor(self.cursor.value(), from_line=True))
        self.detail.addItem(self.cursor, ignoreBounds=True)

        eeg_box = QtWidgets.QWidget()
        ev = QtWidgets.QVBoxLayout(eeg_box)
        ev.setContentsMargins(0, 0, 0, 0)
        erow = QtWidgets.QHBoxLayout()
        self.eeg_title = QtWidgets.QLabel("EEG")
        self.eeg_title.setStyleSheet(f"color:{INK2}")
        self.len_box = QtWidgets.QComboBox()
        self.len_box.addItems(list(EEG_LENGTHS))
        self.len_box.setCurrentIndex(1)
        self.scale_box = QtWidgets.QComboBox()
        self.scale_box.addItems(list(EEG_SCALES))
        self.scale_box.setCurrentIndex(1)
        self.filter_chk = QtWidgets.QCheckBox("Filter 0.5–45 Hz")
        self.filter_chk.setToolTip("Display only: band-pass filter the EEG traces. The model uses its own processing.")
        self.filter_chk.setChecked(True)
        self.eeg_title.setWordWrap(True)
        self.eeg_title.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        ev.addWidget(self.eeg_title)
        erow.addStretch(1)
        erow.addWidget(QtWidgets.QLabel("Length"))
        erow.addWidget(self.len_box)
        erow.addWidget(QtWidgets.QLabel("Spacing"))
        erow.addWidget(self.scale_box)
        erow.addWidget(self.filter_chk)
        ev.addLayout(erow)
        self.eeg_plot = pg.PlotWidget(axisItems={"bottom": ClockAxis("bottom")})
        self.eeg_plot.setMouseEnabled(x=False, y=False)
        self.eeg_plot.hideButtons()
        ev.addWidget(self.eeg_plot)

        left.addWidget(self.overview)
        left.addWidget(self.detail)
        left.addWidget(eeg_box)
        left.setSizes([140, 260, 420])

        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(QtWidgets.QLabel("<b>Alarms</b> (click to jump)"))
        self.alarm_table = _table(["Time", "Alarm", "Warning time", "Threshold"])
        rv.addWidget(self.alarm_table, 3)
        rv.addWidget(QtWidgets.QLabel("<b>Seizures</b> (annotated onsets)"))
        self.sz_table = _table(["Onset", "Scored", "Warned", "Earliest warning"])
        rv.addWidget(self.sz_table, 2)
        legend = QtWidgets.QLabel(
            f"<span style='color:{GREEN}'>▲ warning</span>: alarm 5 s–30 min before a seizure<br>"
            f"<span style='color:{ORANGE}'>▼ false alarm</span>: alarm in normal EEG<br>"
            f"<span style='color:{GREY}'>● too early</span>: 30–35 min ahead (not counted)<br>"
            "<span style='background:rgba(241,196,15,0.35)'>&nbsp;yellow&nbsp;</span> the 30 min warning window "
            "before a scored seizure<br>grey gaps: not scored (within 4 h of a seizure, or not recorded)")
        legend.setStyleSheet(f"color:{INK2}; font-size:11px")
        legend.setWordWrap(True)
        rv.addWidget(legend)
        split.addWidget(left)
        split.addWidget(right)
        right.setMinimumWidth(260)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setSizes([900, 340])
        outer.addWidget(split, 1)

        pbar = QtWidgets.QHBoxLayout()
        self.play_btn = QtWidgets.QPushButton("▶ Play")
        self.speed_box = QtWidgets.QComboBox()
        self.speed_box.addItems(list(SPEEDS))
        self.speed_box.setCurrentIndex(2)
        self.live_chk = QtWidgets.QCheckBox("Live view")
        self.live_chk.setToolTip("Hide everything after the cursor, as a device would see it")
        prev_a, next_a = QtWidgets.QPushButton("◀ alarm"), QtWidgets.QPushButton("alarm ▶")
        prev_s, next_s = QtWidgets.QPushButton("◀ seizure"), QtWidgets.QPushButton("seizure ▶")
        snap = QtWidgets.QPushButton("Save snapshot")
        snap.setToolTip("Save a screenshot and the alarm log to results/d3/replay/")
        self.time_lbl = QtWidgets.QLabel("")
        self.time_lbl.setStyleSheet("font-family: Menlo, monospace; font-size:13px")
        for w in (self.play_btn, QtWidgets.QLabel("Speed"), self.speed_box, prev_s, prev_a, next_a, next_s,
                  self.live_chk):
            pbar.addWidget(w)
        pbar.addStretch(1)
        pbar.addWidget(self.time_lbl)
        pbar.addWidget(snap)
        outer.addLayout(pbar)

        self.ds_box.currentTextChanged.connect(self._fill_patients)
        self.load_btn.clicked.connect(self.load)
        self.tl_box.currentTextChanged.connect(self._timeline_changed)
        root_btn.clicked.connect(self._choose_root)
        self.play_btn.clicked.connect(self.toggle_play)
        prev_a.clicked.connect(lambda: self.jump("alarm", -1))
        next_a.clicked.connect(lambda: self.jump("alarm", +1))
        prev_s.clicked.connect(lambda: self.jump("seizure", -1))
        next_s.clicked.connect(lambda: self.jump("seizure", +1))
        snap.clicked.connect(lambda: self.save_snapshot())
        self.alarm_table.cellClicked.connect(lambda r, c: self._jump_row(self.alarm_table, r))
        self.sz_table.cellClicked.connect(lambda r, c: self._jump_row(self.sz_table, r))
        for w in (self.len_box, self.scale_box):
            w.currentTextChanged.connect(lambda _: self._draw_eeg(force=True))
        self.filter_chk.toggled.connect(lambda _: self._draw_eeg(force=True))
        self.live_chk.toggled.connect(lambda _: self._draw_detail())
        for key, fn in (("Space", self.toggle_play), ("Left", lambda: self.jump("alarm", -1)),
                        ("Right", lambda: self.jump("alarm", +1)), ("Up", lambda: self.jump("seizure", -1)),
                        ("Down", lambda: self.jump("seizure", +1))):
            QtGui.QShortcut(QtGui.QKeySequence(key), self, activated=fn)
        self._fill_patients(self.ds_box.currentText())
        self._show_root()

    # ------------------------------------------------------------ loading
    def _show_root(self):
        self.root_btn.setToolTip(f"EEG is read from {self.data_root}")
        self.root_lbl.setText(str(self.data_root))

    def _choose_root(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder holding the raw datasets (data/raw)",
                                                       str(self.data_root))
        if d:
            self.data_root = Path(d)
            self._show_root()
            if getattr(self, "root_changed", None):
                self.root_changed(self.data_root)
            if self.replay:
                self._timeline_changed(self.tl_box.currentText())

    def _fill_patients(self, label):
        self.pt_box.clear()
        self.pt_box.addItems(rd.list_patients(label))

    def select(self, dataset_label: str, patient: str, target: float):
        self.ds_box.setCurrentText(dataset_label)
        self.pt_box.setCurrentText(patient)
        self.tg_box.setCurrentIndex(0 if target >= 5 else 1)

    def load(self):
        label, patient = self.ds_box.currentText(), self.pt_box.currentText()
        if not patient:
            return
        target = 5.0 if self.tg_box.currentIndex() == 0 else 1.0
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            self.replay = rd.load_patient(label, patient, target)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        r = self.replay
        far = f"{r.far_per_24h:.2f}" if not math.isnan(r.far_per_24h) else "–"
        self.summary.setText(
            f"<b>{r.subject.split(':')[-1]}</b> · frozen design, seed {r.seed}, target ≤ {r.target:g} false alarms "
            f"per 24 h · <b>{r.n_warned} of {r.n_scored}</b> scored seizures warned in time · "
            f"<b>{r.n_false}</b> false alarms in {r.normal_hours:.1f} h of normal EEG ({far} per 24 h)")
        self.tl_box.blockSignals(True)
        self.tl_box.clear()
        self.tl_box.addItems(r.timelines)
        self.tl_box.blockSignals(False)
        self._timeline_changed(r.timelines[0])

    def _timeline_changed(self, name):
        if not self.replay or not name:
            return
        self.timeline = name
        self.mode = rd.clock_mode(name)
        for plot in (self.overview, self.detail, self.eeg_plot):
            plot.getAxis("bottom").mode = self.mode
        self.eeg_cache.clear()
        self.eeg = rd.EEGSource(self.replay.scores_folder, name, self.data_root)
        self._draw_overview()
        self._fill_tables()
        first = next((s for s in self.replay.seizures if s.timeline == name and s.fold is not None), None)
        lo, hi = self.replay.extent(name)
        centre = first.onset if first else lo
        self.region.blockSignals(True)
        self.region.setRegion((max(lo, centre - 5400), centre + 1800))
        self.region.blockSignals(False)
        self._region_moved()
        self.set_cursor(first.onset - 600 if first else lo)

    # ------------------------------------------------------------ drawing
    def _onsets(self):
        return self.replay.all_onsets.get(self.timeline, [])

    def _scored_onsets(self):
        return {round(s.onset, 1) for s in self.replay.seizures if s.timeline == self.timeline and s.fold is not None}

    def _gap_bands(self, plot, lo, hi):
        ss = sorted(self.replay.stretches_on(self.timeline), key=lambda s: s.t[0])
        edges, cur = [], lo
        for s in ss:
            if s.t[0] - cur > 3 * self.replay.step_s:
                edges.append((cur, float(s.t[0])))
            cur = max(cur, float(s.t[-1]))
        if hi - cur > 3 * self.replay.step_s:
            edges.append((cur, hi))
        for a, b in edges:
            band = pg.LinearRegionItem((a, b), movable=False, brush=(227, 231, 234, 160), pen=pg.mkPen(None))
            band.setZValue(-20)
            plot.addItem(band)

    def _draw_overview(self):
        p = self.overview
        for it in list(p.items()):
            if it is not self.region:
                p.removeItem(it)
        lo, hi = self.replay.extent(self.timeline)
        self._gap_bands(p, lo, hi)
        scored = self._scored_onsets()
        for o in self._onsets():
            if round(o, 1) in scored:
                band = pg.LinearRegionItem((o - self.replay.horizon_s, o - self.replay.sph_s), movable=False,
                                           brush=YELLOW, pen=pg.mkPen(None))
                band.setZValue(-10)
                p.addItem(band)
        for s in self.replay.stretches_on(self.timeline):
            p.plot(s.t, s.smoothed, pen=pg.mkPen(BLUE, width=1))
        for o in self._onsets():
            p.addItem(pg.InfiniteLine(o, angle=90, pen=pg.mkPen(RED, width=1.5)))
        self._alarm_markers(p, size=8)
        p.setXRange(lo, hi, padding=0.01)
        p.setLimits(xMin=lo - 3600, xMax=hi + 3600)

    def _alarm_markers(self, plot, size=11, upto=None):
        style = {"true": (GREEN, "t1"), "false": (ORANGE, "t"), "early": (GREY, "o"), "late": (GREY, "o")}
        for kind, (col, sym) in style.items():
            xs = [a.time for a in self.replay.alarms if a.timeline == self.timeline and a.kind == kind
                  and (upto is None or a.time <= upto)]
            if xs:
                plot.plot(xs, [0.95] * len(xs), pen=None, symbol=sym, symbolSize=size, symbolBrush=col,
                          symbolPen=pg.mkPen(col))

    def _draw_detail(self):
        if not self.replay:
            return
        p = self.detail
        vr = p.viewRange()[0]
        for it in list(p.items()):
            if it is not self.cursor:
                p.removeItem(it)
        if p.plotItem.legend:
            p.plotItem.legend.clear()
        live = self.live_chk.isChecked()
        upto = self.cursor_t if live else None
        lo, hi = self.replay.extent(self.timeline)
        self._gap_bands(p, lo, hi)
        scored = self._scored_onsets()
        shown = [o for o in self._onsets() if upto is None or o <= upto]     # live view: no future seizures
        for o in shown:
            if round(o, 1) in scored:
                band = pg.LinearRegionItem((o - self.replay.horizon_s, o - self.replay.sph_s), movable=False,
                                           brush=YELLOW, pen=pg.mkPen(None))
                band.setZValue(-10)
                p.addItem(band)
        # warning periods after each alarm (until 30 min later, or its seizure)
        for a in self.replay.alarms:
            if a.timeline != self.timeline or a.kind not in ("true", "false") or (upto is not None and a.time > upto):
                continue
            end = min(a.time + self.replay.refractory_s, a.onset) if a.onset is not None else \
                a.time + self.replay.refractory_s
            if upto is not None:
                end = min(end, upto)
            col = QtGui.QColor(GREEN if a.kind == "true" else ORANGE)
            col.setAlpha(40)
            band = pg.LinearRegionItem((a.time, end), movable=False, brush=col, pen=pg.mkPen(None))
            band.setZValue(-5)
            p.addItem(band)
        first = {"raw": True, "avg": True, "thr": True}
        for s in self.replay.stretches_on(self.timeline):
            if s.t[-1] < vr[0] - 3600 or s.t[0] > vr[1] + 3600:
                continue
            k = s.t <= upto if upto is not None else np.ones(len(s.t), bool)
            if not k.any():
                continue
            p.plot(s.t[k], s.score[k], pen=pg.mkPen(BLUE_LIGHT, width=1),
                   name="risk (each 5 s)" if first.pop("raw", False) else None)
            p.plot(s.t[k], s.smoothed[k], pen=pg.mkPen(BLUE, width=2.2),
                   name="3 min average (alarm logic)" if first.pop("avg", False) else None)
            p.plot([s.t[0], s.t[k][-1]], [s.threshold] * 2, pen=pg.mkPen(INK, width=1, style=QtCore.Qt.DashLine),
                   name="alarm threshold" if first.pop("thr", False) else None)
        for o in shown:
            line = pg.InfiniteLine(o, angle=90, pen=pg.mkPen(RED, width=2.2),
                                   label="seizure", labelOpts={"position": 0.12, "color": RED})
            p.addItem(line)
        self._alarm_markers(p, upto=upto)
        for a in self.replay.alarms:          # warning time next to each true alarm
            if a.timeline == self.timeline and a.kind == "true" and (upto is None or a.onset <= upto):
                txt = pg.TextItem(f"{a.lead_s / 60:.0f} min ahead", color=GREEN, anchor=(0.5, -0.25))
                txt.setPos(a.time, 0.95)
                p.addItem(txt)

    def _region_moved(self):
        a, b = self.region.getRegion()
        self.detail.blockSignals(True)
        self.detail.setXRange(a, b, padding=0)
        self.detail.blockSignals(False)
        self._draw_detail()

    def _detail_moved(self, *_):
        a, b = self.detail.viewRange()[0]
        self.region.blockSignals(True)
        self.region.setRegion((a, b))
        self.region.blockSignals(False)
        self._draw_detail()

    # ------------------------------------------------------------ cursor and EEG
    def set_cursor(self, t: float, from_line: bool = False):
        if not self.replay:
            return
        lo, hi = self.replay.extent(self.timeline)
        t = float(min(max(t, lo), hi))
        self.cursor_t = t
        if not from_line:
            self.cursor.blockSignals(True)
            self.cursor.setValue(t)
            self.cursor.blockSignals(False)
        a, b = self.detail.viewRange()[0]
        if not from_line and not (a <= t <= b):
            w = b - a
            self.region.setRegion((t - 0.75 * w, t + 0.25 * w))
        elif self.live_chk.isChecked():
            self._draw_detail()
        self._update_status()
        self._draw_eeg()

    def _value_at(self, t):
        best = None
        for s in self.replay.stretches_on(self.timeline):
            if s.t[0] - 5 <= t <= s.t[-1] + 5:
                i = int(np.argmin(np.abs(s.t - t)))
                if abs(s.t[i] - t) <= self.replay.step_s:
                    best = (s, i)
        return best

    def _update_status(self):
        t = self.cursor_t
        self.time_lbl.setText(rd.format_clock(t, self.mode))
        v = self._value_at(t)
        warn = self.replay.warning_on(self.timeline, t)
        if v is None:
            text, bg = "not scored here", "#eef1f4"
        else:
            s, i = v
            text = (f"risk {s.score[i]:.2f} · 3 min average {s.smoothed[i]:.2f} · threshold {s.threshold:.2f}"
                    if not math.isnan(s.smoothed[i]) else f"risk {s.score[i]:.2f}")
            bg = "#eef1f4"
        if warn is not None:
            if warn.kind == "true":
                text = f"⚠ WARNING ON since {rd.format_clock(warn.time, self.mode)} (seizure {warn.lead_s / 60:.0f} min later) · " + text
                bg = "#d4efe6"
            else:
                text = f"⚠ WARNING ON since {rd.format_clock(warn.time, self.mode)} (false alarm) · " + text
                bg = "#fbe3d0"
        if warn is not None and self.live_chk.isChecked():         # the device can't know what follows
            text = f"⚠ WARNING ON since {rd.format_clock(warn.time, self.mode)} · " + text.split(" · ", 1)[1]
            bg = "#fde9b8"
        nxt = [o for o in self._onsets() if 0 <= o - t <= self.replay.horizon_s]
        if nxt and not self.live_chk.isChecked():
            text += f" · seizure in {(nxt[0] - t) / 60:.1f} min"
        self.status.setText(text)
        self.status.setStyleSheet(f"font-size:14px; padding:4px 8px; border-radius:4px; background:{bg}")

    def _draw_eeg(self, force: bool = False):
        if not self.replay:
            return
        t = self.cursor_t
        length = EEG_LENGTHS[self.len_box.currentText()]
        if not force and self._last_eeg_t is not None and abs(t - self._last_eeg_t) < 0.5:
            return
        self._last_eeg_t = t
        p = self.eeg_plot
        p.clear()
        if not self.eeg or not self.eeg.available:
            msg = self.eeg.error if self.eeg else ""
            self.eeg_title.setText("EEG not available here: risk and alarms are shown from the saved scores. "
                                   f"Point 'EEG folder…' at data/raw to see the EEG. ({msg})")
            p.getAxis("left").setTicks([[]])
            return
        key = (round(t - length, 2), round(t, 2))
        if key not in self.eeg_cache:
            if len(self.eeg_cache) > 40:
                self.eeg_cache.clear()
            self.eeg_cache[key] = self.eeg.read(t - length, t)
        times, data, name = self.eeg_cache[key]
        chans = self.eeg.channels
        spacing = EEG_SCALES[self.scale_box.currentText()]
        self.eeg_title.setText(f"EEG in µV, {self.eeg.timeline.split('|')[0].upper()} · {name or 'not recorded'} · "
                               f"the {length:g} s ending at the cursor (the risk at a moment comes from the 30 s "
                               f"window ending there)")
        ticks = []
        if data.size and self.filter_chk.isChecked():
            data = self._display_filter(data, self.eeg.fs)
        for k, ch in enumerate(chans):
            off = -k * spacing
            ticks.append((off, ch))
            if data.shape[1] and not np.all(np.isnan(data[k])):
                y = data[k] - np.nanmedian(data[k])
                p.plot(times, y + off, pen=pg.mkPen(INK, width=0.8), connect="finite")
            else:
                txt = pg.TextItem("absent", color=GREY, anchor=(0, 0.5))
                txt.setPos(t - length, off)
                p.addItem(txt)
        p.getAxis("left").setTicks([ticks])
        # scale bar, in a margin right of the traces
        bar_x = t + 0.012 * length
        p.plot([bar_x, bar_x], [-(len(chans) - 0.5) * spacing, -(len(chans) - 1.5) * spacing],
               pen=pg.mkPen(RED, width=2.5))
        lab = pg.TextItem(f"{spacing:g}\nµV", color=RED, anchor=(0, 0.5))
        lab.setPos(bar_x, -(len(chans) - 1) * spacing)
        p.addItem(lab)
        p.addItem(pg.InfiniteLine(t, angle=90, pen=pg.mkPen(GREY, width=1, style=QtCore.Qt.DashLine)))
        p.setXRange(t - length, t + 0.06 * length, padding=0)
        p.setYRange(-(len(chans) - 0.3) * spacing, 0.8 * spacing, padding=0)

    @staticmethod
    def _display_filter(data, fs):
        from scipy.signal import butter, sosfiltfilt
        sos = butter(2, [0.5, 45.0], btype="band", fs=fs, output="sos")
        out = np.array(data, dtype=float)
        for k in range(out.shape[0]):
            ok = np.isfinite(out[k])
            if ok.sum() > 3 * 2 * 6 + 1 and ok.all():
                out[k] = sosfiltfilt(sos, out[k])
        return out

    # ------------------------------------------------------------ tables and navigation
    def _fill_tables(self):
        r = self.replay
        al = [a for a in r.alarms if a.timeline == self.timeline]
        self.alarm_table.setRowCount(len(al))
        names = {"true": ("warning", GREEN), "false": ("false alarm", ORANGE), "early": ("too early", GREY),
                 "late": ("too late", GREY)}
        for i, a in enumerate(al):
            name, col = names[a.kind]
            self.alarm_table.setItem(i, 0, _item(rd.format_clock(a.time, self.mode), data=a.time))
            self.alarm_table.setItem(i, 1, _item(name, col))
            self.alarm_table.setItem(i, 2, _item(f"{a.lead_s / 60:.1f} min" if a.kind == "true" else "–",
                                                 align_right=True))
            self.alarm_table.setItem(i, 3, _item(f"{a.threshold:.3f}", align_right=True))
        sz = [s for s in r.seizures if s.timeline == self.timeline]
        self.sz_table.setRowCount(len(sz))
        for i, s in enumerate(sz):
            self.sz_table.setItem(i, 0, _item(rd.format_clock(s.onset, self.mode), data=s.onset - 600))
            self.sz_table.setItem(i, 1, _item("yes" if s.fold is not None else "no", None if s.fold is not None
                                              else GREY))
            self.sz_table.setItem(i, 2, _item("–" if s.fold is None else ("yes" if s.warned else "no"),
                                              GREEN if s.warned else (RED if s.fold is not None else GREY)))
            self.sz_table.setItem(i, 3, _item(f"{s.lead_s / 60:.1f} min" if s.warned else "–", align_right=True))
        self.alarm_table.resizeColumnsToContents()
        self.sz_table.resizeColumnsToContents()

    def _jump_row(self, table, row):
        t = table.item(row, 0).data(QtCore.Qt.UserRole)
        if t is not None:
            w = self.detail.viewRange()[0]
            width = w[1] - w[0]
            self.region.setRegion((t - 0.6 * width, t + 0.4 * width))
            self.set_cursor(t)

    def jump(self, what: str, direction: int):
        if not self.replay:
            return
        if what == "alarm":
            xs = sorted(a.time for a in self.replay.alarms if a.timeline == self.timeline)
        else:
            xs = sorted(self._onsets())
        t = self.cursor_t
        cand = [x for x in xs if (x > t + 1 if direction > 0 else x < t - 1)]
        if cand:
            x = cand[0] if direction > 0 else cand[-1]
            w = self.detail.viewRange()[0]
            width = w[1] - w[0]
            self.region.setRegion((x - 0.6 * width, x + 0.4 * width))
            self.set_cursor(x)

    def toggle_play(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play_btn.setText("▶ Play")
        elif self.replay:
            self.timer.start()
            self.play_btn.setText("⏸ Pause")

    def _tick(self):
        speed = SPEEDS[self.speed_box.currentText()]
        lo, hi = self.replay.extent(self.timeline)
        t = self.cursor_t + speed * self.timer.interval() / 1000.0
        if t >= hi:
            self.toggle_play()
            t = hi
        a, b = self.detail.viewRange()[0]
        if t > b - 0.1 * (b - a):                 # keep the cursor in view while playing
            self.region.setRegion((t - 0.75 * (b - a), t + 0.25 * (b - a)))
        self.set_cursor(t)

    # ------------------------------------------------------------ evidence
    def save_snapshot(self, path: Path | None = None) -> Path | None:
        if not self.replay:
            return None
        r = self.replay
        out = REPO / "results" / "d3" / "replay"
        out.mkdir(parents=True, exist_ok=True)
        stem = f"{r.scores_folder}_{r.subject.split(':')[-1]}_target{r.target:g}"
        img = Path(path) if path else out / f"{stem}_{rd.format_clock(self.cursor_t, self.mode).replace(':', '-').replace(' ', '_')}.png"
        self.window().grab().save(str(img))
        log = img.with_name(img.stem + "_alarms.csv") if path else out / f"{stem}_alarms.csv"
        with open(log, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["timeline", "alarm_time_s", "alarm_time", "kind", "fold", "threshold", "seizure_onset_s",
                        "warning_time_min"])
            for a in r.alarms:
                w.writerow([a.timeline, f"{a.time:.1f}", rd.format_clock(a.time, self.mode), a.kind, a.fold, f"{a.threshold:.6f}",
                            f"{a.onset:.1f}" if a.onset is not None else "",
                            f"{a.lead_s / 60:.2f}" if a.kind == "true" else ""])
        stamp = datetime.now().isoformat(timespec="seconds")
        print(f"[{stamp}] saved {img} and {log}")
        return img


class LockboxTab(QtWidgets.QWidget):
    """Per-patient results of the sealed SeizeIT2 test (D2 final test, frozen design)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        rows = rd.lockbox_rows()
        alarms = REPO / "results" / "lockbox" / "seizeit2_lockbox_alarms.csv"
        alarm_txt = ""
        if alarms.exists():
            for r in csv.DictReader(open(alarms)):
                if r["variant"] != "general":
                    alarm_txt += (f"≤ {float(r['far_target']):g} per 24 h: {r['warned']} of {r['seizures']} "
                                  f"seizures warned at {float(r['far_per_24h']):.2f} false alarms per 24 h "
                                  f"(chance {float(r['chance']):.1%})<br>")
        gp = [r["general_personal"] for r in rows if not math.isnan(r["general_personal"])]
        g = [r["general"] for r in rows if not math.isnan(r["general"])]
        better = sum(1 for r in rows if r["gain"] > 0)
        head = QtWidgets.QLabel(
            f"<h3>Sealed final test: SeizeIT2 lockbox, frozen design (tag freeze-v1.13)</h3>"
            f"{len(rows)} new patients with wearable behind-the-ear EEG, never seen during design. "
            f"Mean AUROC per patient, averaged over seeds: <b>{np.mean(gp):.3f}</b> for the frozen design "
            f"(other patients + this patient's own earlier seizures) against {np.mean(g):.3f} for other patients "
            f"only; personal data helped {better} of {len(rows)} patients.<br>"
            f"<b>Alarms</b> (20 patients drawn at random):<br>{alarm_txt}"
            "<span style='color:#4a5560'>Source: results/lockbox/. AUROC 0.5 is chance. The reported mean "
            "(0.621) is over seeds and patients as in docs/verification_results/D2.md.</span>"
            if rows else "results/lockbox/seizeit2_lockbox_auroc.csv not found.")
        head.setWordWrap(True)
        head.setTextFormat(QtCore.Qt.RichText)
        v.addWidget(head)
        t = _table(["Patient", "Seizures", "Folds scored", "AUROC, other patients only", "AUROC, frozen design",
                    "Change"])
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            vals = [r["subject"], r["seizures"], r["folds"], f"{r['general']:.3f}", f"{r['general_personal']:.3f}",
                    f"{r['gain']:+.3f}"]
            nums = [None, r["seizures"], r["folds"], round(r["general"], 3), round(r["general_personal"], 3),
                    round(r["gain"], 3)]
            for j, x in enumerate(vals):
                col = (GREEN if r["gain"] > 0 else RED) if j == 5 and not math.isnan(r["gain"]) else None
                t.setItem(i, j, _item(x, col, align_right=j > 0, sort_value=nums[j]))
        t.resizeColumnsToContents()
        t.setSortingEnabled(True)
        t.sortItems(0, QtCore.Qt.AscendingOrder)
        v.addWidget(t, 1)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, data_root=None, model_dir=None, live_kw=None):
        super().__init__()
        from .live_tab import LiveTab
        self.setWindowTitle("preictal_classifier_v2 · interface (Deliverable 3)")
        tabs = QtWidgets.QTabWidget()
        self.replay = ReplayTab(data_root)
        self.live = LiveTab(data_root, model_dir, **(live_kw or {}))
        tabs.addTab(self.replay, "Replay (frozen design)")
        tabs.addTab(self.live, "Live stream")
        tabs.addTab(LockboxTab(), "Lockbox results (untested patients)")
        self.replay.root_changed = self.live.set_data_root
        self.tabs = tabs
        self.setCentralWidget(tabs)
        # fit the screen it opens on (a laptop screen is often ~1500 x 950 points with the menu bar and dock)
        screen = QtGui.QGuiApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else QtCore.QRect(0, 0, 1500, 950)
        w, h = min(1500, int(avail.width() * 0.95)), min(950, int(avail.height() * 0.92))
        self.resize(w, h)
        self.move(avail.x() + (avail.width() - w) // 2, avail.y() + (avail.height() - h) // 2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(DATASET_ARG), default=None)
    ap.add_argument("--patient", default=None)
    ap.add_argument("--target", type=float, default=5.0, choices=[5.0, 1.0])
    ap.add_argument("--data-root", type=Path, default=None, help="folder with the raw datasets (default data/raw)")
    ap.add_argument("--at", default=None, help="put the cursor here: h:mm:ss for SeizeIT2, e.g. 1:21:00; 'day 2 05:30:00' for CHB-MIT and Siena")
    ap.add_argument("--window", default=None, help="width of the risk view, e.g. 1:30:00 (default 2 h)")
    ap.add_argument("--live-view", action="store_true", help="hide the risk after the cursor")
    ap.add_argument("--tab", choices=["replay", "live", "lockbox"], default="replay")
    ap.add_argument("--stream", default=None, metavar="DATASET:RECORDING",
                    help="live stream tab: e.g. tusz:aaaaaajy_s001_t000.edf (file name or path); starts at once")
    ap.add_argument("--mode", choices=["general", "personalized"], default="general",
                    help="live stream model: general (other people only) or personalized")
    ap.add_argument("--speed", default="30×", help="live stream speed: 1× (real time), 5×, 10×, 30×, 60× or 120×")
    ap.add_argument("--run-seconds", type=float, default=None, help=argparse.SUPPRESS)  # with --screenshot: play this far
    ap.add_argument("--model-dir", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--personal-dir", type=Path, default=None, help=argparse.SUPPRESS)      # tests
    ap.add_argument("--features", type=Path, default=None, help=argparse.SUPPRESS)          # tests
    ap.add_argument("--synthetic", action="store_true", help=argparse.SUPPRESS)             # tests
    ap.add_argument("--screenshot", type=Path, default=None, help="save a screenshot and exit (for the evidence)")
    args = ap.parse_args(argv)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    win = MainWindow(args.data_root, args.model_dir,
                     {"personal_dir": args.personal_dir, "features": args.features, "synthetic": args.synthetic})
    tab = win.replay
    if args.dataset:
        tab.select(DATASET_ARG[args.dataset], args.patient or tab.pt_box.itemText(0), args.target)
        tab.load()
        tab.live_chk.setChecked(args.live_view)
        if args.window or args.at:
            t = parse_time(args.at) if args.at else tab.cursor_t
            w = parse_time(args.window) if args.window else 7200.0
            tab.region.setRegion((t - 0.75 * w, t + 0.25 * w))
            tab.set_cursor(t)
    if args.stream:
        from .live_tab import DATASETS as LIVE_DATASETS
        ds, rec = args.stream.split(":", 1)
        label = next(k for k, v in LIVE_DATASETS.items() if v[0] == ds)
        win.live.ds_box.setCurrentText(label)
        win.live.select_file(rec)
        win.live.tg_box.setCurrentIndex(0 if args.target >= 5 else 1)
        win.live.mode_box.setCurrentIndex(1 if args.mode == "personalized" else 0)
        for i in range(win.live.speed_box.count()):
            if win.live.speed_box.itemText(i).startswith(args.speed.replace("x", "×")):
                win.live.speed_box.setCurrentIndex(i)
                break
        args.tab = "live"
    win.tabs.setCurrentIndex({"replay": 0, "live": 1, "lockbox": 2}[args.tab])
    win.show()
    if args.stream:
        if args.screenshot:                                  # off screen: play synchronously, then capture
            win.live.sync_training = True
            win.live.start()
            if win.live.eng:
                win.live.timer.stop()
                while not win.live.src.done and win.live.eng.elapsed_s < (args.run_seconds or 1e12):
                    win.live.advance(min(5.0, (args.run_seconds or 1e12) - win.live.eng.elapsed_s))
                if win.live.src.done:
                    win.live.stop(finished=True)
        else:
            win.live.start()
    if args.screenshot:
        for _ in range(5):
            app.processEvents()
        args.screenshot.parent.mkdir(parents=True, exist_ok=True)
        win.grab().save(str(args.screenshot))
        print(f"Screenshot: {args.screenshot}")
        if tab.replay and args.tab == "replay":
            tab.save_snapshot(args.screenshot)
        return 0
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
