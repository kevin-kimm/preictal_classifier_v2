"""Train the streaming models (Deliverable 3): the frozen design's general part, for people it has never seen.

A stream from a new person (a TUSZ patient, or a live Cyton session) can't be personalized: there are no
recorded seizures of theirs to learn from. The streaming model is therefore the frozen design's general
part, trained on other people with the frozen design's features (feature set v2, 10 min context, personal
baseline) and model (gradient boosting, seed 0, other patients' windows 30 s apart, each class and patient
weighted equally).

Two models:
    scalp       CHB-MIT and Siena (18 bipolar derivations); streams CHB-MIT, Siena, TUSZ and, later, the Cyton
    wearable    the 25 SeizeIT2 development patients only (behind-the-ear EEG); streams those patients.
                The 100 lockbox patients' features are never loaded.

**Out of sample.** Patients are split into 5 groups. Each group's model is trained on the other 4, so a
dataset patient is always streamed by a model that never saw them. A full model (all patients) streams
everyone else, for example TUSZ.

**Thresholds, stream-style, from training patients only.** In a stream the personal baseline is the first
10 min of the session (REQ-R3), not all of the person's normal EEG, and the context starts at the session's
start. Thresholds are therefore chosen on training patients' recordings scored exactly that way: per recording,
the first 10 min are the baseline, and every later normal-EEG window is scored. For each group's model, its
4 training groups are scored by inner models that never saw them. For the full model, every patient is
scored by its group's model. The threshold is the lowest giving at most 5 (or 1) false alarms per 24 h with
the frozen alarm logic.

Usage, from the repo root with .venv active (needs the extracted features in data/processed):
    python scripts/train_stream_model.py --kind scalp         about 10-20 min on a laptop
    python scripts/train_stream_model.py --kind wearable

Outputs: data/models/stream_<kind>.pkl (not in Git) and results/d3/stream/stream_model_<kind>.md
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from preictal.config import load_config  # noqa: E402
from preictal.data.labels import INTERICTAL, PREICTAL, LabelRules  # noqa: E402
from preictal.evaluation.metrics import Sequence, choose_threshold_bisect, evaluate_all  # noqa: E402
from preictal.features.transforms import context_features  # noqa: E402
from preictal.live.engine import BASELINE_S, StreamModel, model_path  # noqa: E402
from preictal.live.training import CONTEXT_S, OTHERS_EVERY, load_pool, scale  # noqa: E402
from preictal.models.model import build_model, predict_proba  # noqa: E402
from preictal.models.train import TRAIN_CLASSES, sample_weights  # noqa: E402

N_FOLDS = 5
TARGETS = (5.0, 1.0)
SMOOTHING, PERSISTENCE = 36, 6


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["scalp", "wearable"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--groups", type=int, default=N_FOLDS, help="patient groups (default 5)")
    ap.add_argument("--features", type=Path, default=None, help="feature folder (default: the frozen runs')")
    ap.add_argument("--out", type=Path, default=None, help="model file (default data/models/stream_<kind>.pkl)")
    ap.add_argument("--report", type=Path, default=REPO / "results" / "d3" / "stream")
    ap.add_argument("--synthetic", action="store_true", help=argparse.SUPPRESS)      # tests only
    args = ap.parse_args()
    t_start = time.time()
    n_folds = args.groups
    if n_folds < 3:
        sys.exit("--groups must be at least 3 (each model's threshold needs at least 2 other groups)")
    cfg = load_config()
    rules = LabelRules.from_config(cfg)
    step_s = cfg["windows"]["step_s"]
    n_cand = cfg["alarm"]["threshold_candidates"]
    kw = dict(sph_s=rules.sph_s, horizon_s=rules.preictal_start_s, refractory_s=cfg["alarm"]["refractory_min"] * 60,
              smoothing=SMOOTHING, persistence=PERSISTENCE)

    print(f"Loading {args.kind} features...")
    P = load_pool(args.kind, cfg, args.features, args.synthetic)
    W, pool, names, features = P.W, P.pool, P.channel_names, P.features
    code_of = {s: i for i, s in enumerate(W.subjects)}
    print(f"  {len(W.y):,} windows, {len(pool)} training patients")

    # training rows: frozen features, each patient scaled by all of their own normal EEG, windows 30 s apart
    print("Building training rows (frozen design: features + 10 min context, personal baseline)...")
    M_all = P.M
    tr_X, tr_y, tr_s = {}, {}, {}
    for s in pool:
        rows = np.flatnonzero(W.subject == code_of[s])
        ref = rows[W.y[rows] == INTERICTAL]
        S = scale(M_all[rows], M_all[ref]) if len(ref) else M_all[rows]
        keep = np.isin(W.y[rows], TRAIN_CLASSES) & (np.round(W.t_end[rows] / 5.0).astype(np.int64) % OTHERS_EVERY == 0)
        tr_X[s], tr_y[s], tr_s[s] = S[keep], W.y[rows][keep], np.full(keep.sum(), code_of[s], np.int32)

    # stream-style rows: per recording, context from the recording's start, baseline = its first 10 min
    print("Building stream-style scoring rows (baseline = first 10 min of each recording)...")
    stream = {}
    for s in pool:
        rows = np.flatnonzero(W.subject == code_of[s])
        rec = W.recording[rows]
        C = context_features(W.X[rows], rec, W.t_end[rows], CONTEXT_S)
        M = np.hstack([W.X[rows], C]).astype(np.float32)
        base = W.starts[rows] + cfg["windows"]["length_s"] <= BASELINE_S + 1e-6
        Z, keep = np.empty_like(M), np.zeros(len(rows), bool)
        for r in np.unique(rec):
            m = rec == r
            if (m & base).sum() < 12:                 # recording shorter than ~1 min of baseline: not streamable
                continue
            Z[m] = scale(M[m], M[m & base])
            keep |= m & ~base & np.isin(W.y[rows], (PREICTAL, INTERICTAL))
        stream[s] = (Z[keep], W.t_end[rows][keep], rec[keep], W.y[rows][keep])
    print(f"  {sum(len(v[1]) for v in stream.values()):,} scored windows after each recording's baseline")

    rng = np.random.default_rng(args.seed)
    order = list(rng.permutation(pool))
    fold_of = {s: i % n_folds for i, s in enumerate(order)}
    folds = [[s for s in pool if fold_of[s] == k] for k in range(n_folds)]

    n_fit = [0]

    def fit(subjects):
        X = np.vstack([tr_X[s] for s in subjects])
        y = np.concatenate([tr_y[s] for s in subjects])
        g = np.concatenate([tr_s[s] for s in subjects])
        m = build_model(args.seed)
        m.fit(X, y, sample_weight=sample_weights(y, g))
        n_fit[0] += 1
        print(f"    fit {n_fit[0]:2d} on {len(subjects)} patients ({len(y):,} rows), {time.time() - t_start:5.0f} s")
        return m

    def scores(model, subjects):
        """{subject: (t, rec, y, score)} stream-style."""
        out = {}
        for s in subjects:
            Z, t, rec, y = stream[s]
            out[s] = (t, rec, y, predict_proba(model, Z)[:, 0] if len(y) else np.zeros(0))
        return out

    def sequences(sc):
        seqs = []
        for s, (t, rec, y, p) in sc.items():
            for r in np.unique(rec):
                m = (rec == r) & (y == INTERICTAL)
                if m.sum():
                    o = np.argsort(t[m])
                    seqs.append(Sequence(s, t[m][o], p[m][o], y[m][o], np.array([]), np.array([])))
        return seqs

    def thresholds(sc):
        seqs = sequences(sc)
        out = {}
        for tg in TARGETS:
            thr, _ = choose_threshold_bisect(seqs, tg, step_s, n_cand, **kw)
            out[tg] = float(thr)
        return out

    models, thr, oof = {}, {}, {}
    for k in range(n_folds):
        train = [s for s in pool if fold_of[s] != k]
        print(f"Group {k + 1} of {n_folds}: model on {len(train)} patients, inner models for its threshold")
        inner = {}
        for j in range(n_folds):
            if j == k:
                continue
            inner.update(scores(fit([s for s in train if fold_of[s] != j]), folds[j]))
        thr[f"fold{k}"] = thresholds(inner)
        models[f"fold{k}"] = fit(train)
        oof.update(scores(models[f"fold{k}"], folds[k]))
    print("Full model on all patients; threshold from every patient scored by its group's model")
    models["all"] = fit(pool)
    thr["all"] = thresholds(oof)

    # out-of-sample check, stream-style: AUROC and false alarms of each group's model on its own group
    auc = []
    for s, (t, rec, y, p) in oof.items():
        if (y == PREICTAL).any() and (y == INTERICTAL).any():
            auc.append(roc_auc_score(y == PREICTAL, p))
    fa = {}
    for tg in TARGETS:
        n_false = hours = 0.0
        for k in range(n_folds):
            seqs = sequences({s: oof[s] for s in folds[k]})
            r = evaluate_all(seqs, thr[f"fold{k}"][tg], step_s, **kw)
            n_false += r.n_false
            hours += r.far_hours
        fa[tg] = (24 * n_false / hours if hours else float("nan"), hours)

    bundle = StreamModel(args.kind, names, models, {s: f"fold{fold_of[s]}" for s in pool}, thr,
                         n_columns=tr_X[pool[0]].shape[1],
                         info={"created": datetime.now().isoformat(timespec="seconds"), "seed": args.seed,
                               "features": str(features), "patients": pool,
                               "folds": {f"fold{k}": folds[k] for k in range(n_folds)},
                               "oof_auroc_mean": float(np.mean(auc)) if auc else float("nan"),
                               "oof_patients_with_preictal": len(auc),
                               "oof_false_alarms_per_24h": {str(k): v[0] for k, v in fa.items()}})
    out = args.out or model_path(args.kind)
    bundle.save(out)

    args.report.mkdir(parents=True, exist_ok=True)
    lines = [f"# Streaming model: {args.kind}", "",
             f"Generated {bundle.info['created']} by `scripts/train_stream_model.py` in {time.time() - t_start:.0f} s. "
             f"Model file: `{out.relative_to(REPO) if out.is_relative_to(REPO) else out}` (not in Git).", "",
             "The frozen design's general part (feature set v2, 10 min context, personal baseline, gradient boosting, "
             f"seed {args.seed}), trained on other people only. {len(pool)} patients in {n_folds} groups; each group "
             "is streamed by the model trained on the other groups, and anyone else by the full model.", "",
             "## Out of sample, scored as a stream", "",
             "Each recording's first 10 min are its baseline; every later window is scored by the model that "
             "never saw that patient. This is a development check of the streaming setup, not a new test of the "
             "design.", "",
             f"* Mean per-patient AUROC (preictal vs normal EEG): **{bundle.info['oof_auroc_mean']:.3f}** over "
             f"{len(auc)} patients with preictal windows after the baseline (0.5 is chance).",
             *[f"* False alarms per 24 h at the ≤ {tg:g} setting: {fa[tg][0]:.2f} over {fa[tg][1]:.0f} h of normal EEG."
               for tg in TARGETS], "",
             "## Thresholds (frozen alarm logic: 3 min average, 30 s above, 30 min refractory)", "",
             "| Model | Trained on | ≤ 5 per 24 h | ≤ 1 per 24 h |", "|---|---|---|---|"]
    for mid in [f"fold{k}" for k in range(n_folds)] + ["all"]:
        n = len(pool) - (len(folds[int(mid[4:])]) if mid != "all" else 0)
        lines.append(f"| {mid} | {n} patients | {thr[mid][5.0]:.3f} | {thr[mid][1.0]:.3f} |")
    lines += ["", "## Groups", ""] + [f"* fold{k}: {', '.join(x.split(':')[-1] for x in folds[k])}"
                                      for k in range(n_folds)] + [""]
    rep = args.report / f"stream_model_{args.kind}.md"
    rep.write_text("\n".join(lines))
    print(f"\nModel: {out}\nReport: {rep}")
    print(f"Out-of-sample AUROC {bundle.info['oof_auroc_mean']:.3f}; false alarms per 24 h "
          + ", ".join(f"≤{k:g}: {v[0]:.2f}" for k, v in fa.items()))


if __name__ == "__main__":
    main()
