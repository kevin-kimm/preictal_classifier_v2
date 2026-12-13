"""Data for the replay interface (REQ-U1, VT-21). No model is trained or run here.

The interface replays the frozen design's **saved out-of-sample scores** (written by
`scripts/run_d2_plus.py --arm frozen --alarms`, kept in `results/d2_plus/<dataset>/scores/`). For every
held-out seizure (a "fold"), the saved file holds:

* the risk scores of the 65 min before that seizure, from the model that never saw it;
* that fold's share of the patient's normal EEG (each stretch of normal EEG is scored by exactly one fold);
* the out-of-sample scores used to choose that fold's alarm threshold.

`load_patient` rebuilds thresholds and alarms with the same rules and code as the reported evaluation
(`scripts/d2_plus_alarms.py`, `fold_results`): thresholds by `choose_threshold_bisect` on the calibration
scores, alarm logic from 35 min before each seizure (30 min warning window + 5 min warm-up) and over each
fold's normal EEG, one timeline at a time. `scripts/check_replay.py` checks that the counts match (VT-21).

`EEGSource` reads the raw EEG for any moment of a patient's timeline from `data/raw`, in µV, through the
same harmonization as the features (18 bipolar derivations at 256 Hz for CHB-MIT and Siena; the
behind-the-ear channels resampled to 256 Hz for SeizeIT2).
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..alarm.alarm import alarm_times, smooth
from ..config import REPO, load_config
from ..data.labels import INTERICTAL, LabelRules
from ..evaluation.metrics import Sequence, choose_threshold_bisect

# Frozen alarm settings (docs/evaluation_methods.md, Section 11.2); must equal scripts/d2_plus_alarms.py
FROZEN_SMOOTHING, FROZEN_PERSISTENCE = 36, 6      # 3 min average; above threshold for 30 s
WARMUP_S = 300.0                                  # alarm logic starts 35 min before each held-out seizure
TARGETS = (5.0, 1.0)

DATASETS = {                                      # label shown in the interface -> scores folder
    "CHB-MIT": "chbmit_siena",
    "Siena": "chbmit_siena",
    "SeizeIT2 (development)": "seizeit2",
}
SUBJECT_PREFIX = {"CHB-MIT": "chbmit_", "Siena": "siena_", "SeizeIT2 (development)": "seizeit2_"}
RAW_FOLDERS = {"chbmit": "chbmit_v1.0.0", "siena": "siena_v1.0.0", "seizeit2": "seizeit2_v1.1.0"}


# ---------------------------------------------------------------- results

@dataclass
class Alarm:
    time: float                  # seconds on the patient's timeline
    kind: str                    # "true" (seizure 5 s to 30 min later), "false" (in normal EEG)
    fold: int
    threshold: float
    timeline: str
    onset: float | None = None   # the seizure it warned of (true alarms)

    @property
    def lead_s(self) -> float:
        return self.onset - self.time if self.onset is not None else float("nan")


@dataclass
class Stretch:
    """A continuous run of scored windows from one fold, on one timeline."""
    timeline: str
    kind: str                    # "pre" (the hour before a held-out seizure) or "normal"
    fold: int
    onset: float                 # the fold's held-out seizure
    t: np.ndarray                # window end times (s on the timeline)
    score: np.ndarray            # raw risk (model probability of preictal)
    smoothed: np.ndarray         # 3 min causal average, as the alarm logic uses
    threshold: float
    evaluated: np.ndarray        # windows the alarm logic runs over (pre: last 35 min before onset)


@dataclass
class Seizure:
    timeline: str
    onset: float
    fold: int | None             # None: not a held-out (scored) seizure, e.g. part of a cluster
    warned: bool = False
    lead_s: float = float("nan") # earliest true alarm before it


@dataclass
class FoldResult:
    """Per fold, the numbers the reported evaluation counts (compared in scripts/check_replay.py)."""
    fold: int
    onset: float
    threshold: float
    warned: int
    true_alarms: int
    false_alarms: int
    hours: float                 # hours of normal EEG the false alarms are counted over
    warning_min: float


@dataclass
class PatientReplay:
    dataset_label: str
    scores_folder: str
    subject: str                 # e.g. "seizeit2:sub-034"
    target: float
    seed: int
    stretches: list[Stretch]
    alarms: list[Alarm]
    seizures: list[Seizure]
    folds: list[FoldResult]
    timelines: list[str]         # timelines with scored windows, in order
    all_onsets: dict[str, list[float]] = field(default_factory=dict)
    refractory_s: float = 1800.0
    horizon_s: float = 1800.0
    sph_s: float = 5.0
    step_s: float = 5.0

    # summary numbers, as the evaluation counts them
    @property
    def n_scored(self) -> int:
        return len(self.folds)

    @property
    def n_warned(self) -> int:
        return sum(f.warned for f in self.folds)

    @property
    def n_false(self) -> int:
        return sum(f.false_alarms for f in self.folds)

    @property
    def normal_hours(self) -> float:
        return sum(f.hours for f in self.folds)

    @property
    def far_per_24h(self) -> float:
        return 24 * self.n_false / self.normal_hours if self.normal_hours > 0 else float("nan")

    def stretches_on(self, timeline: str) -> list[Stretch]:
        return [s for s in self.stretches if s.timeline == timeline]

    def extent(self, timeline: str) -> tuple[float, float]:
        ss = self.stretches_on(timeline)
        return (min(float(s.t[0]) for s in ss), max(float(s.t[-1]) for s in ss)) if ss else (0.0, 0.0)

    def warning_on(self, timeline: str, t: float) -> Alarm | None:
        """The alarm whose warning is on at time t (from the alarm until 30 min later or its seizure)."""
        for a in self.alarms:
            if a.timeline == timeline and a.time <= t < a.time + self.refractory_s:
                if a.onset is not None and t >= a.onset:
                    continue
                return a
        return None


# ---------------------------------------------------------------- loading saved scores

def scores_dir(scores_folder: str, repo: Path = REPO) -> Path:
    return repo / "results" / "d2_plus" / scores_folder / "scores"


def list_patients(dataset_label: str, seed: int = 0, repo: Path = REPO) -> list[str]:
    """Patients with saved frozen alarm scores, e.g. ['chb01', 'chb02', ...]."""
    d = scores_dir(DATASETS[dataset_label], repo)
    pre = "frozen_" + SUBJECT_PREFIX[dataset_label]
    out = []
    for f in sorted(d.glob(f"{pre}*_seed{seed}_alarms.npz")):
        out.append(f.name[len(pre):].split(f"_seed{seed}")[0])
    return sorted(out, key=_natural)


def _natural(s: str):
    import re
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", s)]


def _sequences(t, tl, y, s, onsets=()) -> list[Sequence]:
    """Sequences per timeline, in time order (identical to scripts/d2_plus_alarms.sequences)."""
    out = []
    order = np.lexsort((t, tl))
    t, tl, y, s = t[order], tl[order], y[order], s[order]
    on = np.array(onsets, float)
    for c in np.unique(tl):
        m = tl == c
        out.append(Sequence("", t[m], s[m], y[m], on, on))
    return out


def _segments(t: np.ndarray, step_s: float) -> list[np.ndarray]:
    if not len(t):
        return []
    cuts = np.flatnonzero(np.diff(t) > 1.5 * step_s) + 1
    return np.split(np.arange(len(t)), cuts)


def load_timeline_onsets(scores_folder: str, repo: Path = REPO) -> dict:
    """timelines.json from feature extraction (all annotated onsets per timeline), if it's on this computer."""
    feat = repo / "data" / "processed" / ("features_seizeit2" if scores_folder == "seizeit2" else "features_v2")
    f = feat / "timelines.json"
    return json.loads(f.read_text()) if f.exists() else {}


def load_patient(dataset_label: str, patient: str, target: float = 5.0, seed: int = 0, repo: Path = REPO,
                 cfg: dict | None = None) -> PatientReplay:
    """Risk, thresholds and alarms of one patient, exactly as the reported evaluation scores them."""
    cfg = cfg or load_config()
    rules = LabelRules.from_config(cfg)
    step_s = float(cfg["windows"]["step_s"])
    refractory_s = cfg["alarm"]["refractory_min"] * 60.0
    n_cand = cfg["alarm"]["threshold_candidates"]
    horizon_s = rules.preictal_start_s
    sm, pe = FROZEN_SMOOTHING, FROZEN_PERSISTENCE
    kw = dict(sph_s=rules.sph_s, horizon_s=horizon_s, refractory_s=refractory_s, smoothing=sm, persistence=pe)

    folder = DATASETS[dataset_label]
    f = scores_dir(folder, repo) / f"frozen_{SUBJECT_PREFIX[dataset_label]}{patient}_seed{seed}_alarms.npz"
    if not f.exists():
        raise FileNotFoundError(f"No saved alarm scores: {f}")
    z = dict(np.load(f, allow_pickle=False))
    names = [str(n) for n in z["timelines"]]

    stretches, alarms, folds, seizures = [], [], [], []
    for i in np.unique(z["fold"]):
        i = int(i)
        m = z["fold"] == i
        onset = float(z["onset"][m][0])
        t, tl, y, s = z["t"][m], z["tl"][m], z["label"][m], z["score"][m].astype(float)
        in_pre, in_test = z["in_pre"][m], z["in_test"][m]

        # threshold: from this fold's out-of-sample training scores only
        cm = z["cal_fold"] == i
        cal = []
        for k in np.unique(z["cal_k"][cm]):
            kk = cm & (z["cal_k"] == k)
            cal += _sequences(z["cal_t"][kk], z["cal_tl"][kk], z["cal_label"][kk], z["cal_score"][kk].astype(float))
        thr, _ = choose_threshold_bisect(cal, target, step_s, n_cand,
                                         **dict(kw, horizon_s=rules.preictal_start_s))

        # alarms, one timeline at a time, over exactly the windows the evaluation uses
        pre_m = in_pre & (t >= onset - horizon_s - WARMUP_S)
        chunk_m = in_test & (y == INTERICTAL)
        n_true, n_false, leads, hours = 0, 0, [], 0.0
        for kind, sel, ons in (("pre", pre_m, [onset]), ("normal", chunk_m, [])):
            for sq, c in zip(_sequences(t[sel], tl[sel], y[sel], s[sel], ons), np.unique(tl[sel])):
                for x in alarm_times(sq.times, sq.scores, thr, refractory_s, sm, pe):
                    d = onset - x
                    if kind == "normal":
                        alarms.append(Alarm(float(x), "false", i, thr, names[int(c)]))
                        n_false += 1
                    elif rules.sph_s <= d <= horizon_s:
                        alarms.append(Alarm(float(x), "true", i, thr, names[int(c)], onset))
                        n_true += 1
                        leads.append(d)
                    else:     # in the 5 min warm-up (30-35 min ahead): too early to count, and not a false alarm
                        alarms.append(Alarm(float(x), "early" if d > horizon_s else "late", i, thr, names[int(c)]))
                if kind == "normal":
                    hours += len(sq.times) * step_s / 3600
        folds.append(FoldResult(i, onset, thr, int(n_true > 0), n_true, n_false, hours,
                                min(leads) / 60 if leads else float("nan")))
        seizures.append(Seizure(names[int(tl[in_pre][0])] if in_pre.any() else names[int(tl[0])], onset, i,
                                n_true > 0, max(leads) if leads else float("nan")))

        # stretches to draw: the full saved hour before the seizure, and each piece of normal EEG. The drawn
        # 3 min average is computed over the same windows, per timeline, as the alarm logic used, so the line
        # crosses the threshold exactly where the alarm condition starts.
        for kind, sel in (("pre", in_pre), ("normal", chunk_m)):
            for c in np.unique(tl[sel]):
                idx = np.flatnonzero(sel & (tl == c))
                idx = idx[np.argsort(t[idx])]
                ev = (t[idx] >= onset - horizon_s - WARMUP_S) if kind == "pre" else np.ones(len(idx), bool)
                line = np.full(len(idx), np.nan)
                if ev.any():
                    line[ev] = smooth(s[idx][ev], sm)
                if (~ev).any():                    # context before the evaluated part: display only
                    line[~ev] = smooth(s[idx][~ev], sm)
                for seg in _segments(t[idx], step_s):
                    r = idx[seg]
                    stretches.append(Stretch(names[int(c)], kind, i, onset, t[r], s[r], line[seg], thr, ev[seg]))

    tl_info = load_timeline_onsets(folder, repo)
    used = sorted({st.timeline for st in stretches}, key=lambda n: min(s.t[0] for s in stretches if s.timeline == n))
    all_onsets = {n: [float(o) for o in tl_info.get(n, {}).get("onsets", [])] for n in used}
    scored = {(sz.timeline, round(sz.onset, 1)) for sz in seizures}
    for n, ons in all_onsets.items():
        for o in ons:
            if (n, round(o, 1)) not in scored:
                seizures.append(Seizure(n, o, None))
    for n in used:                 # without timelines.json, at least the held-out onsets are known
        all_onsets.setdefault(n, [])
        for sz in seizures:
            if sz.timeline == n and not any(np.isclose(sz.onset, o) for o in all_onsets[n]):
                all_onsets[n].append(sz.onset)
        all_onsets[n].sort()
    seizures.sort(key=lambda z_: (used.index(z_.timeline) if z_.timeline in used else 99, z_.onset))
    alarms.sort(key=lambda a: (used.index(a.timeline), a.time))
    return PatientReplay(dataset_label, folder, str(z["subject"]), target, seed, stretches, alarms, seizures, folds,
                         used, all_onsets, refractory_s, horizon_s, rules.sph_s, step_s)


# ---------------------------------------------------------------- lockbox table

def lockbox_rows(repo: Path = REPO) -> list[dict]:
    """Per-patient SeizeIT2 lockbox results (D2 final test), mean over seeds."""
    f = repo / "results" / "lockbox" / "seizeit2_lockbox_auroc.csv"
    if not f.exists():
        return []
    per = {}
    for r in csv.DictReader(open(f)):
        d = per.setdefault(r["subject"], {"subject": r["subject"].split(":")[-1], "seizures": int(r["seizures"]),
                                          "folds": int(r["folds"]), "general": [], "general_personal": []})
        for k in ("general", "general_personal"):
            try:
                v = float(r[k])
            except (TypeError, ValueError):
                v = float("nan")
            if not math.isnan(v):
                d[k].append(v)
    rows = []
    for d in per.values():
        g = float(np.mean(d["general"])) if d["general"] else float("nan")
        gp = float(np.mean(d["general_personal"])) if d["general_personal"] else float("nan")
        rows.append({"subject": d["subject"], "seizures": d["seizures"], "folds": d["folds"],
                     "general": g, "general_personal": gp, "gain": gp - g})
    return sorted(rows, key=lambda r: _natural(r["subject"]))


# ---------------------------------------------------------------- raw EEG

class EEGSource:
    """Raw EEG of one patient's timeline, in µV, read on demand from data/raw.

    Times are seconds on the patient's timeline (the same clock as the scores). Recordings are placed exactly
    as in feature extraction: build_timelines for CHB-MIT and Siena, back to back in run order for SeizeIT2.
    """

    def __init__(self, scores_folder: str, timeline: str, data_root: Path | None = None, cfg: dict | None = None):
        from ..data.harmonize import DERIVATIONS
        self.cfg = cfg or load_config()
        self.rules = LabelRules.from_config(self.cfg)
        self.data_root = Path(data_root) if data_root else REPO / "data" / "raw"
        self.timeline = timeline
        self.dataset = timeline.split("|")[0]
        self.fs = float(self.cfg["signal"]["target_fs_hz"])
        self.placed = []
        self.error = ""
        try:
            if self.dataset == "seizeit2":
                from ..data.seizeit2 import CHANNELS, discover_patient, timeline as sz2_timeline
                root = self.data_root / RAW_FOLDERS["seizeit2"]
                if not root.exists():
                    raise FileNotFoundError(f"{root} not found")
                tl = sz2_timeline(discover_patient(root, timeline.split("|")[1]), self.rules)
                self.channels = list(CHANNELS)
            else:
                from ..data.labels import build_timelines
                from ..data.loaders import discover
                if not (self.data_root / RAW_FOLDERS[self.dataset]).exists():
                    raise FileNotFoundError(f"{self.data_root / RAW_FOLDERS[self.dataset]} not found")
                patient = timeline.split("|")[1]
                recs = [r for r in discover(self.data_root, datasets=(self.dataset,)) if r.patient == patient]
                tls = [x for x in build_timelines(recs, self.rules) if "|".join(map(str, x.key)) == timeline]
                if not tls:
                    raise LookupError(f"timeline {timeline} not rebuilt from {self.data_root}")
                tl = tls[0]
                self.channels = list(DERIVATIONS)
            self.placed = sorted(tl.placed, key=lambda p: p.start)
        except Exception as e:               # the interface still shows the risk without the EEG
            self.error = str(e)
            self.channels = []

    @property
    def available(self) -> bool:
        return bool(self.placed)

    def recording_at(self, t: float):
        for p in self.placed:
            if p.start <= t < p.end:
                return p
        return None

    def read(self, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray, str]:
        """EEG between timeline times t0 and t1: (times, channels x samples in µV, recording name).

        Reads from the recording containing t1 (the latest moment shown), clipped to that recording.
        Returns empty arrays where nothing was recorded.
        """
        p = self.recording_at(t1 - 1e-6) or self.recording_at(t0)
        if p is None:
            return np.array([]), np.zeros((len(self.channels), 0)), ""
        a, b = max(t0, p.start) - p.start, min(t1, p.end) - p.start
        if b - a < 1.0 / self.fs:
            return np.array([]), np.zeros((len(self.channels), 0)), p.rec.rel_path
        if self.dataset == "seizeit2":
            from ..data.edf import read_header
            from ..data.harmonize import resample
            from ..data.seizeit2 import read_bte
            hdr = read_header(p.rec.path)
            r0 = int(math.floor(max(a - 2.0, 0.0) / hdr.record_s))
            r1 = int(math.ceil(min(b + 2.0, hdr.duration_s) / hdr.record_s))
            x, present, fs_in, _ = read_bte(p.rec.path, r0, r1 - r0)
            y = np.full((x.shape[0], int(round((r1 - r0) * hdr.record_s * self.fs)) + 2), np.nan)
            for j in range(x.shape[0]):
                if present[j]:
                    r = resample(x[j], fs_in, self.fs)
                    y[j, :len(r)] = r[:y.shape[1]]
            i0 = int(round((a - r0 * hdr.record_s) * self.fs))
            data = y[:, i0:i0 + int(round((b - a) * self.fs))]
        else:
            from ..data.edf import read_header
            from ..data.harmonize import harmonize
            data = harmonize(read_header(p.rec.path), self.fs, start_s=a, stop_s=b).data
        times = p.start + a + np.arange(data.shape[1]) / self.fs
        return times, data, p.rec.rel_path


def clock_mode(timeline: str) -> str:
    """CHB-MIT and Siena timelines are seconds from midnight of the first recording day (real clock times);
    SeizeIT2 clock times are anonymized, so its files are placed back to back from 0 (elapsed time)."""
    return "elapsed" if timeline.startswith("seizeit2") else "day"


def format_clock(t: float, mode: str = "elapsed", short: bool = False) -> str:
    """Seconds on the timeline as text: 'day 2 05:30:21' (mode 'day'; 'd2 05:30' if short) or elapsed
    h:mm:ss from the start of the patient's recordings (mode 'elapsed')."""
    sign = "-" if t < 0 else ""
    t = abs(t)
    if mode == "day":
        day, rem = divmod(int(round(t)), 86400)
        h, rem = divmod(rem, 3600)
        m, sec = divmod(rem, 60)
        return f"{sign}d{day + 1} {h:02d}:{m:02d}" if short else f"{sign}day {day + 1} {h:02d}:{m:02d}:{sec:02d}"
    h, rem = divmod(int(round(t)), 3600)
    m, sec = divmod(rem, 60)
    return f"{sign}{h}:{m:02d}:{sec:02d}"
