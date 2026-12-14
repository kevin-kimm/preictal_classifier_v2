"""Personalized mode: a stream model that has learned from this person's earlier seizures.

This is the frozen design, made causal for one recording. Before a recording is streamed, a model is trained on:

* the other patients (the general part, as in the frozen design), plus
* this person's own EEG from before the recording, with half of each class's weight.

"Before" means windows ending at least 4 h (the interictal gap) before the recording starts. Every label used
then depends only on seizures that had already happened, so nothing about the streamed recording's seizures
leaks in.

The threshold is chosen as in the frozen design, on the person's own earlier normal EEG held out in 3 chunks.
The personal baseline is that earlier normal EEG, the same as the frozen design's, so the stream monitors
from its first window: there is no 10 min baseline phase.

A model is trained once per recording (a few minutes) and cached in data/models/personal/.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..config import REPO, load_config
from ..data.labels import INTERICTAL, PREICTAL, LabelRules
from ..evaluation.metrics import Sequence, choose_threshold_bisect
from ..evaluation.patient_specific import inner_interictal_folds
from ..models.model import predict_proba
from ..models.train import TRAIN_CLASSES, blend_weights
from .engine import SMOOTHING, PERSISTENCE, StreamModel, subject_of
from .training import PERSONAL_SHARE, baseline_of, fit, load_pool, scale

PERSONAL_DIR = REPO / "data" / "models" / "personal"
TARGETS = (5.0, 1.0)


class NotEnoughHistory(Exception):
    """The person has no earlier seizure (or no earlier normal EEG) to learn from before this recording."""


def personal_model_path(dataset: str, recording: Path, seed: int = 0, cache_dir: Path | None = None) -> Path:
    return (cache_dir or PERSONAL_DIR) / dataset / f"{Path(recording).stem}_seed{seed}.pkl"


def history(pool, subject: str, recording: Path, rules: LabelRules, length_s: float):
    """This person's windows usable before the recording: (rows, recording start on the timeline, timeline code)."""
    W = pool.W
    rows = pool.rows(subject)
    names = np.array([Path(str(r)).name for r in W.recording[rows]]) if W.recording.dtype.kind in "US" else \
        np.array([Path(str(W.recordings[c])).name for c in W.recording[rows]])
    mine = rows[names == Path(recording).name]
    if not len(mine):
        raise NotEnoughHistory(f"{Path(recording).name} has no extracted features, so its place in the person's "
                               "timeline is unknown")
    start = float(np.min(W.t_end[mine] - W.starts[mine] - length_s))
    tl = W.timeline[mine[0]]
    cutoff = start - rules.interictal_gap_s
    before = rows[(W.timeline[rows] == tl) & (W.t_end[rows] <= cutoff)]
    return before, start, tl


def describe_history(dataset: str, recording: Path, cfg: dict | None = None, features: Path | None = None,
                     synthetic: bool = False) -> dict:
    """How much of this person's past is available before a recording (for listing usable recordings)."""
    cfg = cfg or load_config()
    rules = LabelRules.from_config(cfg)
    kind = "wearable" if dataset == "seizeit2" else "scalp"
    pool = load_pool(kind, cfg, features, synthetic)
    subject = subject_of(recording, dataset)
    if subject not in pool.W.subjects:
        return {"ok": False, "why": "this person isn't in the feature files"}
    try:
        before, start, _ = history(pool, subject, recording, rules, cfg["windows"]["length_s"])
    except NotEnoughHistory as e:
        return {"ok": False, "why": str(e)}
    y = pool.W.y[before]
    n_pre = int((y == PREICTAL).sum())
    return {"ok": n_pre > 0 and (y == INTERICTAL).any(), "preictal_windows": n_pre,
            "normal_h": float((y == INTERICTAL).sum() * cfg["windows"]["step_s"] / 3600), "start_s": start,
            "why": "" if n_pre else "no seizure at least 4 h before this recording"}


def build_personal_model(dataset: str, recording: Path, seed: int = 0, cfg: dict | None = None,
                         features: Path | None = None, synthetic: bool = False, progress=print,
                         cache_dir: Path | None = None) -> StreamModel:
    """Train (or load from the cache) the personalized stream model for one recording."""
    out = personal_model_path(dataset, recording, seed, cache_dir)
    if out.exists():
        progress("Loaded the cached personalized model")
        return StreamModel.load(out)
    t0 = time.time()
    cfg = cfg or load_config()
    rules = LabelRules.from_config(cfg)
    step_s = cfg["windows"]["step_s"]
    kind = "wearable" if dataset == "seizeit2" else "scalp"
    progress("Loading features (once per session)...")
    pool = load_pool(kind, cfg, features, synthetic)
    W = pool.W
    subject = subject_of(recording, dataset)
    if subject not in W.subjects:
        raise NotEnoughHistory(f"{subject} isn't in the {kind} feature files")
    before, start, tl = history(pool, subject, recording, rules, cfg["windows"]["length_s"])
    y, t = W.y[before], W.t_end[before]
    tl_arr = W.timeline[before]
    if not (y == PREICTAL).any():
        raise NotEnoughHistory("no seizure at least 4 h before this recording, so there is nothing personal to "
                               "learn yet; pick a later recording of this person")
    if not (y == INTERICTAL).any():
        raise NotEnoughHistory("no normal EEG at least 4 h before this recording to set the baseline")

    progress("Other patients' training rows...")
    Xo, yo, so = pool.others(exclude=subject)
    M = pool.M[before]
    idx = np.arange(len(before))
    kw = dict(sph_s=rules.sph_s, horizon_s=rules.preictal_start_s, refractory_s=cfg["alarm"]["refractory_min"] * 60,
              smoothing=SMOOTHING, persistence=PERSISTENCE)

    def scaled(ref):
        r = ref[y[ref] == INTERICTAL]
        return scale(M, M[r])

    def train_gp(rel, P, n, total):
        rel = rel[np.isin(y[rel], TRAIN_CLASSES)]
        wg, wp = blend_weights(yo, so, y[rel], PERSONAL_SHARE)
        progress(f"Training: fit {n} of {total} ({len(rel):,} of this person's windows + {len(yo):,} from "
                 f"{len(set(so.tolist()))} other patients), {time.time() - t0:.0f} s")
        return fit(np.vstack([Xo, P[rel]]), np.concatenate([yo, y[rel]]), np.concatenate([wg, wp]), seed)

    # threshold: the frozen inner procedure on this person's own earlier normal EEG (3 chunks held out)
    inner = list(inner_interictal_folds(t, y, tl_arr, idx))
    seqs = []
    for k, (inner_train, chunk) in enumerate(inner, 1):
        P_in = scaled(inner_train)
        m = train_gp(inner_train, P_in, k, len(inner) + 1)
        sc = predict_proba(m, P_in[chunk])[:, 0]
        o = np.argsort(t[chunk])
        seqs.append(Sequence("", t[chunk][o], sc[o], y[chunk][o], np.array([]), np.array([])))
    thr = {tg: float(choose_threshold_bisect(seqs, tg, step_s, cfg["alarm"]["threshold_candidates"], **kw)[0])
           for tg in TARGETS}
    P = scaled(idx)
    model = train_gp(idx, P, len(inner) + 1, len(inner) + 1)
    med, iqr = baseline_of(M[y == INTERICTAL])
    bundle = StreamModel(kind, pool.channel_names, {"personal": model}, {}, {"personal": thr}, M.shape[1],
                         info={"mode": "personalized", "subject": subject, "recording": Path(recording).name,
                               "seed": seed, "recording_start_s": start,
                               "history_until_s": start - rules.interictal_gap_s,
                               "earlier_seizure_windows": int((y == PREICTAL).sum()),
                               "earlier_normal_h": float((y == INTERICTAL).sum() * step_s / 3600),
                               "baseline_median": med.astype(np.float32), "baseline_iqr": iqr.astype(np.float32),
                               "train_seconds": round(time.time() - t0, 1)})
    bundle.save(out)
    progress(f"Personalized model ready ({time.time() - t0:.0f} s), cached in {out.parent}")
    return bundle
