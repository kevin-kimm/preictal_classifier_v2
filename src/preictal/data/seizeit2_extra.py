"""SeizeIT2's other wearable signals: chest ECG and accelerometer (evaluation methods v1.34, Sections 11.15-11.16).

Every SeizeIT2 run has an EEG file and, for about 97% of runs, sibling ECG, EMG and movement files
with the same name in the same session folder:

    sub-001/ses-01/eeg/sub-001_ses-01_task-szMonitoring_run-01_eeg.edf
    sub-001/ses-01/ecg/sub-001_ses-01_task-szMonitoring_run-01_ecg.edf    1 channel, 256 Hz
    sub-001/ses-01/mov/sub-001_ses-01_task-szMonitoring_run-01_mov.edf    12 channels, 25 Hz

The files of one run start together (same RecordingDuration in their sidecars), so a window's
time within the EEG file is its time within the ECG and movement files too; the extraction
script checks the durations and reports any mismatch.

The movement file holds an accelerometer and a gyroscope on each of two sensors (back of the
neck, left chest). The movement index uses the first three accelerometer channels, the same
choice as the F3-02 breakdown (scripts/breakdown_false_alarms.py).

Extra features are saved per recording by scripts/extract_seizeit2_extra.py and lined up with the
loaded EEG windows by load_extra(), which checks that every window start matches.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .edf import read_header, read_signals

EXTRA_DIR_SUFFIX = "_extra"


def sibling(eeg_path: Path, kind: str) -> Path:
    """The ECG ("ecg"), EMG ("emg") or movement ("mov") file recorded alongside an EEG file."""
    eeg_path = Path(eeg_path)
    return eeg_path.parent.parent / kind / eeg_path.name.replace("_eeg.edf", f"_{kind}.edf")


def ecg_channel(labels: list[str]) -> int | None:
    """Index of the ECG channel: the first label containing "ecg", else the first non-annotation channel."""
    for i, l in enumerate(labels):
        if "ecg" in l.lower():
            return i
    for i, l in enumerate(labels):
        if "annot" not in l.lower():
            return i
    return None


def acc_channels(labels: list[str]) -> list[int]:
    """The first three accelerometer channels (as in F3-02), else the first three non-annotation channels."""
    acc = [i for i, l in enumerate(labels) if "acc" in l.lower()][:3]
    return acc or [i for i, l in enumerate(labels) if "annot" not in l.lower()][:3]


def read_stretch(path: Path, idx: list[int], a: float, b: float):
    """Channels idx from a to b seconds into the file: (signals channels x n, fs, start time) or None."""
    hdr = read_header(path)
    if not idx:
        return None
    fs = {hdr.fs(i) for i in idx}
    if len(fs) != 1:
        raise ValueError(f"{Path(path).name}: channels {idx} have different sampling rates {fs}")
    rs = hdr.record_s
    a, b = max(0.0, a), min(b, hdr.duration_s)
    if b <= a:
        return None
    r0, r1 = int(math.floor(a / rs)), min(hdr.n_records, int(math.ceil(b / rs)))
    sig = read_signals(hdr, idx, r0, r1 - r0)
    return np.vstack(sig), fs.pop(), r0 * rs


def load_extra(W, features_dir: Path, dataset: str = "seizeit2", subjects: set[str] | None = None) -> dict:
    """ECG features, ECG coverage and movement index lined up with the loaded windows W.

    Returns {"ecg": n x 5, "ecg_coverage": n, "movement": n} (NaN where the recording has no such
    signal). Only recordings of `subjects` are read (all if None): the feature folder also holds the
    lockbox patients' EEG features, which have no extra files and stay NaN. Raises if one of those
    recordings' extra file is missing or its window starts don't match.
    """
    from ..features.ecg import FEATURES_ECG
    from ..models.train import feature_file
    extra_dir = Path(features_dir).parent / (Path(features_dir).name + EXTRA_DIR_SUFFIX)
    n = len(W.y)
    out = {"ecg": np.full((n, len(FEATURES_ECG)), np.nan, dtype=np.float32),
           "ecg_coverage": np.zeros(n, dtype=np.float32),
           "movement": np.full(n, np.nan, dtype=np.float32)}
    for code, name in enumerate(W.recordings):
        idx = np.flatnonzero(W.recording == code)
        if len(idx) == 0:
            continue
        if subjects is not None and W.subjects[W.subject[idx[0]]] not in subjects:
            continue                                      # e.g. lockbox recordings: never read, left NaN
        f = feature_file(extra_dir, dataset, name)
        if not f.exists():
            raise FileNotFoundError(f"no ECG/movement features for {name} in {extra_dir}; "
                                    "run scripts/extract_seizeit2_extra.py first")
        z = np.load(f)
        st = z["starts"]
        pos = np.searchsorted(st, W.starts[idx])
        if np.any(pos >= len(st)) or not np.allclose(st[np.minimum(pos, len(st) - 1)], W.starts[idx]):
            raise ValueError(f"ECG/movement windows of {name} don't match the feature windows")
        out["ecg"][idx] = z["ecg"][pos]
        out["ecg_coverage"][idx] = z["ecg_coverage"][pos]
        out["movement"][idx] = z["movement"][pos]
    return out
