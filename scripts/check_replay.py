"""VT-21 replay consistency: the interface's alarms must match the reported evaluation exactly.

For every patient with saved frozen scores, the interface's data layer (src/preictal/ui/replay_data.py) is
compared with the code that produced the reported results (scripts/d2_plus_alarms.py, fold_results), fold by
fold: threshold, seizure warned or not, true alarms, false alarms, hours of normal EEG and warning time. The
totals are then compared with the reported files (results/d2_plus/<dataset>/alarms_frozen.csv, 30 min
warning window, seed 0).

Usage, from the repo root with .venv active:
    python scripts/check_replay.py                       all patients, both targets (about a minute)
    python scripts/check_replay.py --patients chb05 sub-034

Outputs: results/d3/replay/vt21_check.md and vt21_check.csv. Exit code 1 if anything differs.

TUSZ, the third recording VT-21 names, has no personalized scores (it was used only for cross-patient
false-alarm testing); it is replayed by the streaming engine and checked separately.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import d2_plus_alarms as offline  # noqa: E402
from preictal.config import load_config  # noqa: E402
from preictal.data.labels import LabelRules  # noqa: E402
from preictal.ui import replay_data as rd  # noqa: E402


def same(a, b, tol=1e-9):
    if isinstance(a, float) or isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return a == b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patients", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "d3" / "replay")
    args = ap.parse_args()

    assert (rd.FROZEN_SMOOTHING, rd.FROZEN_PERSISTENCE) == offline.FROZEN_SETTINGS, "alarm settings differ"
    assert rd.WARMUP_S == offline.WARMUP_S, "warm-up differs"
    cfg = load_config()
    rules = LabelRules.from_config(cfg)
    step_s = cfg["windows"]["step_s"]
    refractory_s = cfg["alarm"]["refractory_min"] * 60
    n_cand = cfg["alarm"]["threshold_candidates"]
    sm, pe = offline.FROZEN_SETTINGS

    rows, totals = [], {}
    fields = ("threshold", "warned", "true_alarms", "false_alarms", "hours", "warning_min")
    for label in rd.DATASETS:
        folder = rd.DATASETS[label]
        for patient in rd.list_patients(label, args.seed):
            if args.patients and patient not in args.patients:
                continue
            z = dict(np.load(rd.scores_dir(folder) / f"frozen_{rd.SUBJECT_PREFIX[label]}{patient}_seed{args.seed}"
                                                      f"_alarms.npz", allow_pickle=False))
            ref = offline.fold_results(z, rules, step_s, refractory_s, sm, pe, rules.preictal_start_s, n_cand)
            for tg in rd.TARGETS:
                got = {f.fold: f for f in rd.load_patient(label, patient, tg, args.seed, cfg=cfg).folds}
                for r in (r for r in ref if r["target"] == tg):
                    g = got.get(r["fold"])
                    diffs = [k for k in fields if g is None or not same(getattr(g, k), float(r[k]) if k in
                                                                         ("threshold", "hours", "warning_min")
                                                                         else int(r[k]))]
                    rows.append({"dataset": label, "patient": patient, "target": tg, "fold": r["fold"],
                                 "onset_s": round(float(g.onset), 1) if g else "", "threshold": r["threshold"],
                                 "warned": r["warned"], "interface_warned": g.warned if g else "",
                                 "true_alarms": r["true_alarms"], "interface_true": g.true_alarms if g else "",
                                 "false_alarms": r["false_alarms"], "interface_false": g.false_alarms if g else "",
                                 "match": not diffs, "differs": " ".join(diffs)})
                    t = totals.setdefault((folder, tg), {"seizures": 0, "warned": 0, "false_alarms": 0, "hours": 0.0})
                    if g:
                        t["seizures"] += 1
                        t["warned"] += g.warned
                        t["false_alarms"] += g.false_alarms
                        t["hours"] += g.hours
                if len(got) != len([r for r in ref if r["target"] == tg]):
                    rows.append({"dataset": label, "patient": patient, "target": tg, "fold": "count",
                                 "match": False, "differs": "number of folds"})
            print(f"{label:24s} {patient:8s} checked")

    # totals against the reported files (seed 0 rows are the only ones when seeds = 1)
    reported = []
    if not args.patients:
        for folder in sorted(set(rd.DATASETS.values())):
            f = REPO / "results" / "d2_plus" / folder / "alarms_frozen.csv"
            for r in csv.DictReader(open(f)):
                if int(r["horizon_min"]) != 30 or int(r["smoothing"]) != sm or int(r["persistence"]) != pe:
                    continue
                tg = float(r["target"])
                t = totals.get((folder, tg))
                exp = (int(float(r["seizures"])), int(float(r["warned"])), int(float(r["false_alarms"])),
                       float(r["hours"]))
                gotv = (t["seizures"], t["warned"], t["false_alarms"], t["hours"]) if t else None
                ok = gotv is not None and gotv[:3] == exp[:3] and abs(gotv[3] - exp[3]) < 1e-6 and r["seeds"] == "1"
                if not any(x[0] == folder and x[1] == tg for x in reported):     # the file repeats this row
                    reported.append((folder, tg, exp, gotv, ok, r["seeds"]))

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "vt21_check.csv", "w", newline="") as fh:
        keys = ["dataset", "patient", "target", "fold", "onset_s", "threshold", "warned", "interface_warned",
                "true_alarms", "interface_true", "false_alarms", "interface_false", "match", "differs"]
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    n_bad = sum(not r["match"] for r in rows) + sum(not x[4] for x in reported)
    lines = [
        "# VT-21 replay consistency (dataset recordings with saved frozen scores)",
        "",
        f"Generated {datetime.now().isoformat(timespec='seconds')} by `scripts/check_replay.py`, seed {args.seed}.",
        "",
        "The interface's thresholds and alarms (`src/preictal/ui/replay_data.py`) compared with the reported "
        "evaluation's own code (`scripts/d2_plus_alarms.py`, `fold_results`), fold by fold, for both alarm "
        "targets.",
        "",
        f"**Result: {'PASS' if n_bad == 0 else 'FAIL'}.** {sum(r['match'] for r in rows)} of {len(rows)} "
        f"fold comparisons match exactly ({len({(r['dataset'], r['patient']) for r in rows})} patients).",
        "",
    ]
    if reported:
        lines += ["## Totals against the reported results (30 min warning window)", "",
                  "| Scores | Target | Reported: seizures, warned, false alarms, hours | Interface | Match |",
                  "|---|---|---|---|---|"]
        for folder, tg, exp, gotv, ok, seeds in reported:
            g = f"{gotv[0]}, {gotv[1]}, {gotv[2]}, {gotv[3]:.1f}" if gotv else "–"
            lines.append(f"| {folder} | ≤ {tg:g} | {exp[0]}, {exp[1]}, {exp[2]}, {exp[3]:.1f} | {g} | "
                         f"{'yes' if ok else 'NO'} |")
        lines.append("")
    bad = [r for r in rows if not r["match"]]
    if bad:
        lines += ["## Differences", "", "| Dataset | Patient | Target | Fold | Differs in |", "|---|---|---|---|---|"]
        lines += [f"| {r['dataset']} | {r['patient']} | ≤ {r['target']:g} | {r['fold']} | {r['differs']} |"
                  for r in bad]
        lines.append("")
    lines += ["TUSZ has no personalized scores, so its replay is checked with the streaming engine (to come).", ""]
    (args.out / "vt21_check.md").write_text("\n".join(lines))
    print("\n".join(lines[6:8]))
    print(f"Report: {args.out / 'vt21_check.md'}")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
