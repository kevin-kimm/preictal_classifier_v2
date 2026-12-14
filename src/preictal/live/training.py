"""Training the streaming models: shared by scripts/train_stream_model.py (general) and personalized mode.

Both follow the frozen design (docs/evaluation_methods.md): feature set v2 pooled over channels plus
connectivity, 10 min context per timeline, each patient scaled by their own normal EEG (median and
interquartile range), gradient boosting with seed 0, other patients' windows 30 s apart, each class and patient
weighted equally. Personalized models add the person's own windows with half of each class's weight
(blend_weights, personal share 0.5) and choose their threshold on the person's own normal EEG, held out in 3
chunks (inner_interictal_folds), as the frozen design does.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import REPO, load_config
from ..data.labels import INTERICTAL
from ..features.transforms import context_features
from ..models.model import build_model
from ..models.train import TRAIN_CLASSES, load_windows, sample_weights
from .engine import IQR_FLOOR

OTHERS_EVERY = 6           # frozen: other patients' windows 30 s apart
CONTEXT_S = 600            # frozen: 10 min context
PERSONAL_SHARE = 0.5       # frozen: the person's own windows carry half of each class's weight


def scale(M, ref):
    """Frozen personal baseline: minus ref's median, over ref's interquartile range (floor 0.001)."""
    med, iqr = baseline_of(ref)
    return ((M - med) / iqr).astype(np.float32)


def baseline_of(ref):
    with np.errstate(all="ignore"):
        med = np.nanmedian(ref, axis=0)
        iqr = np.maximum(np.nanpercentile(ref, 75, axis=0) - np.nanpercentile(ref, 25, axis=0), IQR_FLOOR)
    return med, iqr


def fit(X, y, w, seed=0):
    m = build_model(seed)
    m.fit(X, y, sample_weight=w)
    return m


@dataclass
class Pool:
    """Feature windows of one kind (scalp or wearable), as the frozen runs load them."""
    kind: str
    W: object                  # preictal.models.train.Windows
    pool: list                 # training subjects
    channel_names: list
    features: Path
    M: np.ndarray              # features + 10 min context per timeline (unscaled)

    def rows(self, subject: str) -> np.ndarray:
        return np.flatnonzero(self.W.subject == self.W.subjects.index(subject))

    def others(self, exclude: str | None):
        """Other patients' training rows (frozen: scaled by their own normal EEG, windows 30 s apart)."""
        Xs, ys, ss = [], [], []
        for s in self.pool:
            if s == exclude:
                continue
            r = self.rows(s)
            ref = r[self.W.y[r] == INTERICTAL]
            S = scale(self.M[r], self.M[ref]) if len(ref) else self.M[r]
            keep = np.isin(self.W.y[r], TRAIN_CLASSES) & \
                (np.round(self.W.t_end[r] / 5.0).astype(np.int64) % OTHERS_EVERY == 0)
            Xs.append(S[keep])
            ys.append(self.W.y[r][keep])
            ss.append(np.full(keep.sum(), self.W.subjects.index(s), np.int32))
        return np.vstack(Xs), np.concatenate(ys), np.concatenate(ss)


_POOLS: dict = {}


def load_pool(kind: str, cfg: dict | None = None, features: Path | None = None, synthetic: bool = False,
              extra_subjects: tuple = ()) -> Pool:
    """Load (once per process) the frozen runs' feature windows for the scalp or wearable model."""
    key = (kind, str(features), synthetic)
    if key in _POOLS:
        return _POOLS[key]
    cfg = cfg or load_config()
    from ..data.loaders import DEFAULT_CORRECTIONS
    from ..features.build_features import FEATURE_VERSION_V2, feature_version
    if kind == "scalp":
        features = features or REPO / "data" / "processed" / "features_v2"
        corrections = DEFAULT_CORRECTIONS.read_text() if DEFAULT_CORRECTIONS.exists() else ""
        version = None if synthetic else feature_version(cfg, corrections, FEATURE_VERSION_V2)
        W = load_windows(features, tuple(cfg["training"]["datasets"]), version=version, keep_per_channel=False)
        report = REPO / "results" / "d1" / "label_report.csv"
        if report.exists() and not synthetic:
            from ..evaluation.lopo import read_label_report
            roles = read_label_report(report)
            pool = [s for s in W.subjects if roles.get(s) and roles[s].role == "train_test"]
        else:
            pool = list(W.subjects)
        from ..data.harmonize import DERIVATIONS
        names = list(DERIVATIONS)
    else:
        import yaml
        from ..data.seizeit2 import CHANNELS, FEATURE_CODE, VERSION_TEXT
        features = features or REPO / "data" / "processed" / "features_seizeit2"
        split = yaml.safe_load((REPO / "configs" / "seizeit2_split.yaml").read_text())
        dev = {f"seizeit2:{s}" for s in split["development"]}
        version = None if synthetic else feature_version(cfg, VERSION_TEXT, FEATURE_CODE)
        W = load_windows(features, ("seizeit2",), subjects=dev, version=version, keep_per_channel=False)
        lock = {f"seizeit2:{s}" for s in split["lockbox"]}
        assert not (set(W.subjects) & lock), "a lockbox patient was loaded"
        pool = list(W.subjects)
        names = list(CHANNELS)
    ctx = context_features(W.X, W.timeline, W.t_end, CONTEXT_S)
    M = np.hstack([W.X, ctx]).astype(np.float32)
    p = Pool(kind, W, sorted(pool), names, features, M)
    _POOLS[key] = p
    return p


def weights_general(y, s):
    return sample_weights(y, s)
