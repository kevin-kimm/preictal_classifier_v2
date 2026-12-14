"""Streaming engine (REQ-R1 to REQ-R4): scores EEG window by window, as it arrives.

The same code runs on a recording played back as if live and, later, on the OpenBCI Cyton, so a live session
and its saved recording give identical risk scores and alarms (VT-22). Every step uses only the current and
earlier samples:

1. **Signal.** Harmonized EEG in µV at 256 Hz: the 18 bipolar derivations for scalp EEG (CHB-MIT, Siena,
   TUSZ; a Cyton gives 6 of them), or the behind-the-ear channels for SeizeIT2.
2. **Windows.** Every 5 s, the last 30 s become one window. Features are the frozen design's: feature set v2
   per channel, pooled over the channels present (mean, std, min, max), plus the 12 connectivity features.
   The connectivity filters run over the last 40 s, so they have 10 s to settle.
3. **Context.** The mean and slope of each feature over the windows ending in the last 10 min.
4. **Personal baseline.** The first 10 min of each session are the baseline (REQ-R3). Their median and
   interquartile range scale every later window, as the frozen design scales each patient by their own normal
   EEG. No alarm is evaluated during the baseline.
5. **Risk.** The streaming model's probability of preictal.
6. **Alarms.** The frozen alarm logic: 3 min average at or above the threshold for 30 s in a row, then 30 min
   with no new alarm.

The streaming model is the frozen design's general part (trained on other people only), because a new
wearer has no recorded seizures to personalize with. It is trained by scripts/train_stream_model.py.
"""

from __future__ import annotations

import math
import pickle
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import REPO
from ..features.build_features import HOMOLOGOUS, connectivity_features, pool, window_features

FS = 256.0
WINDOW_S, STEP_S, WARMUP_S = 30.0, 5.0, 10.0
CONTEXT_S = 600.0
BASELINE_S = 600.0
SMOOTHING, PERSISTENCE, REFRACTORY_S = 36, 6, 1800.0
IQR_FLOOR = 1e-3
MODEL_DIR = REPO / "data" / "models"


def model_path(kind: str) -> Path:
    return MODEL_DIR / f"stream_{kind}.pkl"


# ---------------------------------------------------------------- the model bundle

@dataclass
class StreamModel:
    """What scripts/train_stream_model.py saves: fold models and stream-style thresholds."""
    kind: str                                   # "scalp" (18 derivations) or "wearable" (behind the ear)
    channel_names: list[str]
    models: dict                                # model id -> fitted classifier ("all" or "fold0".."fold4")
    fold_of_subject: dict                       # training subject -> fold id of the model that never saw them
    thresholds: dict                            # model id -> {5.0: thr, 1.0: thr}
    n_columns: int
    info: dict = field(default_factory=dict)

    def model_for(self, subject: str | None) -> str:
        """The model that never saw this person (the full model for anyone outside the training set).
        A personalized bundle (src/preictal/live/personal.py) has one model, made for one person and recording."""
        if "personal" in self.models:
            return "personal"
        return self.fold_of_subject.get(subject, "all") if subject else "all"

    @property
    def personalized(self) -> bool:
        return self.info.get("mode") == "personalized"

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: Path) -> "StreamModel":
        with open(path, "rb") as fh:
            return pickle.load(fh)


# ---------------------------------------------------------------- features of one window

def window_vector(buf: np.ndarray, present: np.ndarray, channel_names, homologous) -> np.ndarray:
    """Pooled v2 features + connectivity (1 x 88) for the window at the end of buf.

    buf holds WARMUP_S + WINDOW_S seconds (channels x samples, µV at 256 Hz); the window is its last 30 s.
    """
    length = int(WINDOW_S * FS)
    start = np.array([buf.shape[1] - length])
    per = window_features(buf, present, FS, start, length, extra=True)          # 1 x C x 19
    conn = connectivity_features(buf, present, FS, start, length, channel_names=channel_names,
                                 homologous=homologous)
    return np.hstack([pool(per), conn]).astype(np.float32)


class Context:
    """Mean and slope (per minute) of each column over the windows ending in the last CONTEXT_S seconds.

    Incremental version of preictal.features.transforms.context_features (window (t - 600 s, t], times
    measured from the session's first window, missing values left out per column).
    """

    def __init__(self, context_s: float = CONTEXT_S):
        self.context_s = context_s
        self.rows: deque = deque()
        self.t0 = None

    def add(self, t: float, x: np.ndarray) -> np.ndarray:
        if self.t0 is None:
            self.t0 = t
        self.rows.append((t - self.t0, x.astype(np.float64)))
        tt = t - self.t0
        while self.rows and self.rows[0][0] <= tt - self.context_s:
            self.rows.popleft()
        ts = np.array([r[0] for r in self.rows])
        X = np.vstack([r[1] for r in self.rows])
        ok = ~np.isnan(X)
        v0 = np.where(ok, X, 0.0)
        n = ok.sum(0)
        sx = v0.sum(0)
        stx = (v0 * ts[:, None]).sum(0)
        st = (ok * ts[:, None]).sum(0)
        stt = (ok * (ts ** 2)[:, None]).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(n > 0, sx / n, np.nan)
            denom = n * stt - st * st
            slope = np.where(denom > 1e-9, (n * stx - st * sx) / denom * 60.0, np.nan)
        return np.concatenate([mean, slope]).astype(np.float32)


class OnlineAlarm:
    """The frozen alarm logic, one score at a time (identical to preictal.alarm.alarm.alarm_times)."""

    def __init__(self, threshold: float, smoothing: int = SMOOTHING, persistence: int = PERSISTENCE,
                 refractory_s: float = REFRACTORY_S):
        self.threshold, self.smoothing, self.persistence, self.refractory_s = threshold, smoothing, persistence, \
            refractory_s
        self.recent: deque = deque(maxlen=smoothing)
        self.run = 0
        self.last_alarm = -math.inf

    def step(self, t: float, score: float) -> tuple[float, bool]:
        """(3 min average, alarm now?)."""
        self.recent.append(score)
        avg = float(np.mean(self.recent))
        self.run = self.run + 1 if avg >= self.threshold else 0
        if self.run >= self.persistence and t >= self.last_alarm + self.refractory_s:
            self.last_alarm = t
            return avg, True
        return avg, False


# ---------------------------------------------------------------- the engine

@dataclass
class WindowResult:
    t: float                     # window end, seconds from the start of the session
    phase: str                   # "warmup" (less than 30 s of EEG), "baseline" or "monitoring"
    risk: float = float("nan")
    average: float = float("nan")
    alarm: bool = False
    warning_on: bool = False
    proc_ms: float = float("nan")


class StreamingEngine:
    """Feed it EEG with push(); it returns one WindowResult per completed 5 s step."""

    def __init__(self, model: StreamModel, model_id: str = "all", target: float = 5.0,
                 present: np.ndarray | None = None, baseline_s: float = BASELINE_S):
        self.model = model
        self.model_id = model_id
        self.clf = model.models[model_id]
        self.target = target
        self.threshold = float(model.thresholds[model_id][target])
        self.channel_names = list(model.channel_names)
        self.homologous = HOMOLOGOUS if model.kind == "scalp" else [("BTEleft SD", "BTEright SD")]
        self.present = np.ones(len(self.channel_names), bool) if present is None else np.asarray(present, bool)
        self.baseline_s = baseline_s
        self.buf_n = int((WARMUP_S + WINDOW_S) * FS)
        self.step_n = int(STEP_S * FS)
        self.buf = np.zeros((len(self.channel_names), 0))
        self.n_in = 0                            # samples received
        self.next_end = int(WINDOW_S * FS)       # sample index at which the next window ends
        self.context = Context()
        self.base_rows: list[np.ndarray] = []
        self.med = self.iqr = None
        self.alarm = OnlineAlarm(self.threshold)
        self.results: list[WindowResult] = []
        self.alarms: list[float] = []
        self.baseline_done_at: float | None = None
        if model.info.get("baseline_median") is not None:
            # personalized: the baseline is the person's earlier normal EEG, so monitoring starts at once
            self.med = np.asarray(model.info["baseline_median"], dtype=np.float64)
            self.iqr = np.asarray(model.info["baseline_iqr"], dtype=np.float64)
            self.baseline_s = 0.0
            self.baseline_done_at = 0.0
            self.baseline_saved = {"median": self.med, "iqr": self.iqr, "windows": 0, "t": 0.0,
                                   "wall_time": time.time(), "from": "earlier normal EEG"}

    @property
    def elapsed_s(self) -> float:
        return self.n_in / FS

    def push(self, x: np.ndarray) -> list[WindowResult]:
        """Add samples (channels x n, µV at 256 Hz). Absent channels may be NaN rows."""
        x = np.asarray(x, dtype=np.float64)
        out = []
        pos = 0
        while pos < x.shape[1]:
            take = min(x.shape[1] - pos, self.next_end - self.n_in)
            self.buf = np.concatenate([self.buf, x[:, pos:pos + take]], axis=1)[:, -self.buf_n:]
            self.n_in += take
            pos += take
            if self.n_in == self.next_end:
                out.append(self._window())
                self.next_end += self.step_n
        return out

    def _window(self) -> WindowResult:
        t0 = time.perf_counter()
        t = self.n_in / FS
        v = window_vector(self.buf, self.present, self.channel_names, self.homologous)[0]
        row = np.concatenate([v, self.context.add(t, v)])
        if self.med is None and t <= self.baseline_s:
            self.base_rows.append(row)
            r = WindowResult(t, "baseline")
        else:
            if self.med is None:
                self._fix_baseline(t)
            z = ((row - self.med) / self.iqr).astype(np.float32)[None, :]
            risk = float(self._predict(z))
            avg, fired = self.alarm.step(t, risk)
            if fired:
                self.alarms.append(t)
            warning = bool(self.alarms) and t < self.alarms[-1] + REFRACTORY_S
            r = WindowResult(t, "monitoring", risk, avg, fired, warning)
        r.proc_ms = (time.perf_counter() - t0) * 1000
        self.results.append(r)
        return r

    def _fix_baseline(self, t: float):
        ref = np.vstack(self.base_rows)
        with np.errstate(all="ignore"):
            self.med = np.nanmedian(ref, axis=0)
            q75, q25 = np.nanpercentile(ref, 75, axis=0), np.nanpercentile(ref, 25, axis=0)
        self.iqr = np.maximum(q75 - q25, IQR_FLOOR)
        self.baseline_done_at = t
        self.baseline_saved = {"median": self.med, "iqr": self.iqr, "windows": len(self.base_rows), "t": t,
                               "wall_time": time.time()}

    def _predict(self, z: np.ndarray) -> float:
        from ..models.model import predict_proba
        return predict_proba(self.clf, z)[0, 0]


# ---------------------------------------------------------------- recordings as a stream

SCALP_DATASETS = {"chbmit": "chbmit_v1.0.0", "siena": "siena_v1.0.0", "tusz": "tusz_v2.0.6"}
WEARABLE_DATASETS = {"seizeit2": "seizeit2_v1.1.0"}


class RecordingSource:
    """One EDF recording delivered in order, harmonized as the features are, read 10 s at a time."""

    BLOCK_S = 10.0

    def __init__(self, path: Path, kind: str):
        from ..data.edf import read_header
        self.path = Path(path)
        self.kind = kind
        self.hdr = read_header(self.path)
        self.duration_s = float(self.hdr.duration_s)
        self.pos_s = 0.0
        self._block = np.zeros((0, 0))
        self._block_t0 = 0.0
        if kind == "scalp":
            from ..data.harmonize import DERIVATIONS, plan_montage
            self.channel_names = list(DERIVATIONS)
            self.present = plan_montage(self.hdr.labels).present
        else:
            from ..data.seizeit2 import CHANNELS
            self.channel_names = list(CHANNELS)
            self.present = np.array([c in self.hdr.labels for c in CHANNELS])

    def _read(self, a: float, b: float) -> np.ndarray:
        if self.kind == "scalp":
            from ..data.harmonize import harmonize
            return harmonize(self.hdr, FS, start_s=a, stop_s=b).data
        from ..data.harmonize import resample
        from ..data.seizeit2 import read_bte
        rs = self.hdr.record_s
        r0 = int(math.floor(max(a - 2.0, 0.0) / rs))
        r1 = min(self.hdr.n_records, int(math.ceil(min(b + 2.0, self.duration_s) / rs)))
        x, present, fs_in, _ = read_bte(self.path, r0, r1 - r0)
        y = np.full((x.shape[0], int(round((r1 - r0) * rs * FS)) + 2), np.nan)
        for j in range(x.shape[0]):
            if present[j]:
                r = resample(x[j], fs_in, FS)
                y[j, :min(len(r), y.shape[1])] = r[:y.shape[1]]
        i0 = int(round((a - r0 * rs) * FS))
        return y[:, i0:i0 + int(round((b - a) * FS))]

    @property
    def done(self) -> bool:
        return self.pos_s >= self.duration_s - 1.0 / FS

    def next(self, seconds: float) -> np.ndarray:
        """The next `seconds` of EEG (fewer at the end of the recording)."""
        n_want = int(round(seconds * FS))
        parts, got = [], 0
        while got < n_want and not self.done:
            i0 = int(round((self.pos_s - self._block_t0) * FS))
            if i0 >= self._block.shape[1]:
                a = self.pos_s
                b = min(a + self.BLOCK_S, self.duration_s)
                self._block, self._block_t0 = self._read(a, b), a
                i0 = 0
                if self._block.shape[1] == 0:
                    self.pos_s = self.duration_s
                    break
            take = min(n_want - got, self._block.shape[1] - i0)
            parts.append(self._block[:, i0:i0 + take])
            got += take
            self.pos_s = self._block_t0 + (i0 + take) / FS
        return np.concatenate(parts, axis=1) if parts else np.zeros((len(self.channel_names), 0))


def recording_seizures(path: Path, dataset: str, data_root: Path) -> list[tuple[float, float]]:
    """Annotated seizures in one recording, in seconds from its start (for display and warning times)."""
    path = Path(path)
    try:
        if dataset == "tusz":
            from ..data.loaders import tuh_seizures
            ann = path.with_suffix(".csv_bi")
            return tuh_seizures(ann) if ann.exists() else []
        if dataset == "seizeit2":
            from ..data.seizeit2 import read_seizures
            return read_seizures(path.with_name(path.name[: -len("_eeg.edf")] + "_events.tsv"))
        from ..data.loaders import discover
        for rec in discover(data_root, datasets=(dataset,)):
            if rec.path.resolve() == path.resolve():
                return list(rec.seizures)
    except Exception:            # annotations are for display only
        return []
    return []


def subject_of(path: Path, dataset: str) -> str | None:
    """The subject ID the training data uses for this recording (to pick the model that never saw them)."""
    import re
    name = Path(path).name
    if dataset == "chbmit":
        m = re.match(r"(chb\d+)", name, re.I)
        if m:
            p = m.group(1).lower()
            return "chbmit:" + ("chb01" if p == "chb21" else p)
    if dataset == "siena":
        m = re.match(r"(PN\d+)", name, re.I)
        return f"siena:{m.group(1).upper()}" if m else None
    if dataset == "seizeit2":
        m = re.match(r"(sub-\d+)", name)
        return f"seizeit2:{m.group(1)}" if m else None
    if dataset == "tusz":
        m = re.match(r"^([a-z]{8})_", name)
        return f"tuh:{m.group(1)}" if m else None
    return None


def score_recording(path: Path, dataset: str, model: StreamModel, target: float = 5.0,
                    data_root: Path | None = None, chunk_s: float = 1.0) -> tuple[StreamingEngine, dict]:
    """Run a whole recording through the engine, as fast as it computes (the offline twin of a live run)."""
    kind = "wearable" if dataset in WEARABLE_DATASETS else "scalp"
    if kind != model.kind:
        raise ValueError(f"{dataset} needs the {kind} model, not {model.kind}")
    src = RecordingSource(path, kind)
    eng = StreamingEngine(model, model.model_for(subject_of(path, dataset)), target, src.present)
    while not src.done:
        eng.push(src.next(chunk_s))
    meta = {"recording": str(path), "dataset": dataset, "model_id": eng.model_id, "threshold": eng.threshold,
            "seizures": recording_seizures(path, dataset, data_root or REPO / "data" / "raw")}
    return eng, meta


def session_report(eng: StreamingEngine, meta: dict) -> dict:
    """Duration, alarms and warning times (REQ-R4). An alarm is a warning if a seizure starts 5 s-30 min after."""
    seizures = meta.get("seizures", [])
    rows = []
    for a in eng.alarms:
        lead = [on - a for on, _ in seizures if 5.0 <= on - a <= 1800.0]
        rows.append({"time_s": a, "kind": "warning" if lead else "false alarm",
                     "warning_min": min(lead) / 60 if lead else float("nan")})
    mon = [r for r in eng.results if r.phase == "monitoring"]
    proc = np.array([r.proc_ms for r in eng.results])
    hours = len(mon) * STEP_S / 3600
    sz_rows = []
    for on, off in seizures:
        lead = [on - a for a in eng.alarms if 5.0 <= on - a <= 1800.0]
        sz_rows.append({"onset_s": on, "offset_s": off,
                        "in_monitoring": eng.baseline_done_at is not None and on > eng.baseline_done_at,
                        "warned": bool(lead), "warning_min": max(lead) / 60 if lead else float("nan")})
    return {"duration_s": eng.elapsed_s, "monitored_h": hours, "baseline_s": eng.baseline_done_at,
            "alarms": rows, "n_alarms": len(rows), "n_false": sum(r["kind"] == "false alarm" for r in rows),
            "alarms_per_10min": len(rows) / (hours * 6) if hours else float("nan"),
            "seizures": sz_rows, "proc_ms_p99": float(np.percentile(proc, 99)) if len(proc) else float("nan"),
            "proc_ms_median": float(np.median(proc)) if len(proc) else float("nan"),
            "threshold": eng.threshold, "model_id": eng.model_id, "target": eng.target}
