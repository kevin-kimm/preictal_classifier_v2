"""Decide v3 Phase A experiments 3 (ECG heart-rate features) and 4 (movement gating) by the rules
fixed in docs/evaluation_methods.md v1.34 (Sections 11.15 and 11.16). Changes no model or result file.

Experiment 3 pairs the learning device with ECG features (learning_curve_ecg.csv) against the same
device without them (learning_curve_arms.csv), step by step. Experiment 4 compares, within one run
(learning_curve_gate.csv), the fast schedule with and without the movement gate.

Usage, from the repo root with .venv active:
    python scripts/compare_v3_signals.py --experiment ecg
    python scripts/compare_v3_signals.py --experiment gate
    python scripts/compare_v3_signals.py --experiment gate --gate-reference learning_curve_ecg.csv
                    (if experiment 3 adopted ECG, the gate run was made with --extra ecg; its fast arm must then
                     reproduce learning_curve_ecg.csv)

Output: results/seizeit2_dev/v3_signals_<experiment>.md
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from preictal.evaluation.metrics import chance_p_value  # noqa: E402

RES = REPO / "results" / "seizeit2_dev"
SOP_S = 1800.0 - 5.0
ALPHA = 0.05
MAX_FAR = 5.0
MAX_WARN_DROP = 0.05          # at most 5 percentage points fewer seizures warned (as in v1.22)
MIN_FAR_CUT = 0.10            # a gate arm that warns fewer seizures must cut false alarms by at least 10%


def read(path: Path) -> dict:
    rows = {}
    for r in csv.DictReader(open(path)):
        rows[(r["subject"], int(float(r["k"])))] = r
    return rows


def f(r, key):
    v = r.get(key, "")
    try:
        return float(v) if v not in ("", None) else math.nan
    except ValueError:
        return math.nan


def alarms(rows, key):
    """Pooled alarm result for one column family (e.g. personal_5_fast) over the given step rows."""
    ws = [f(r, f"warned_{key}") for r in rows if not math.isnan(f(r, f"warned_{key}"))]
    fa = sum(0.0 if math.isnan(f(r, f"fa_{key}")) else f(r, f"fa_{key}") for r in rows)
    hrs = sum(0.0 if math.isnan(f(r, f"hours_{key}")) else f(r, f"hours_{key}") for r in rows)
    far = 24 * fa / hrs if hrs else math.nan
    n_w, n = int(sum(ws)), len(ws)
    c, p = chance_p_value(n_w, n, far, SOP_S)
    return {"warned": n_w, "n": n, "share": n_w / n if n else math.nan, "far": far, "chance": c, "p": p}


def fmt_alarm(a):
    return (f"{a['warned']}/{a['n']} ({a['share']:.0%}) | {a['far']:.2f} | {a['chance']:.3f} | {a['p']:.2g}"
            if a["n"] else "– | – | – | –")


def check_same_steps(a: dict, b: dict, label: str):
    """The two runs must have scored exactly the same steps on the same windows."""
    if set(a) != set(b):
        sys.exit(f"{label}: the runs scored different steps ({len(a)} vs {len(b)}); they can't be paired.")
    for k in a:
        for col in ("test_preictal", "test_interictal"):
            if a[k].get(col) != b[k].get(col):
                sys.exit(f"{label}: step {k} has different test windows ({col}); the runs can't be paired.")


def experiment_ecg(base_file: Path, ecg_file: Path) -> list[str]:
    base, ecg = read(base_file), read(ecg_file)
    check_same_steps(base, ecg, "ECG vs base")
    keys = sorted(k for k in base if k[1] >= 1)
    lines = ["# v3 Phase A experiment 3: heart-rate features from the chest ECG", "",
             f"Generated {datetime.now().isoformat(timespec='seconds')} · docs/evaluation_methods.md v1.34, "
             f"Section 11.15 · `{ecg_file.name}` paired with `{base_file.name}` over {len(keys)} steps after at "
             "least one learned seizure (SeizeIT2 development patients, seed 0).", "",
             "## AUROC, paired step by step", "",
             "| Model | Steps | With ECG | Without ECG | Higher with ECG | Wilcoxon p |", "|---|---|---|---|---|---|"]
    res = {}
    for m, lab in (("personal", "Learning device"), ("general", "Never learns (secondary)")):
        pr = [(f(ecg[k], f"auroc_{m}"), f(base[k], f"auroc_{m}")) for k in keys]
        pr = [(a, b) for a, b in pr if not (math.isnan(a) or math.isnan(b))]
        if not pr:
            lines.append(f"| {lab} | 0 | – | – | – | – |")
            continue
        a, b = map(np.array, zip(*pr))
        p = wilcoxon(a, b).pvalue if np.any(a != b) and len(pr) >= 2 else math.nan
        res[m] = (a.mean(), b.mean(), p)
        lines.append(f"| {lab} | {len(pr)} | {a.mean():.3f} | {b.mean():.3f} | {(a > b).sum()} of {len(pr)} | {p:.3g} |")
    lines += ["", "## Alarms, fast schedule, learning device", "",
              "| Features | Target | Seizures warned | False alarms / 24 h | Chance | p |", "|---|---|---|---|---|---|"]
    a_ecg = {}
    for tg in ("5", "1"):
        for lab, rows in (("EEG + ECG", ecg), ("EEG only", base)):
            a = alarms([rows[k] for k in keys], f"personal_{tg}_fast")
            if lab == "EEG + ECG":
                a_ecg[tg] = a
            lines.append(f"| {lab} | ≤ {tg} | {fmt_alarm(a)} |")
    pe, pb, pv = res.get("personal", (math.nan, math.nan, math.nan))
    c1 = pe > pb and pv < ALPHA
    a5 = a_ecg["5"]
    c2 = a5["far"] <= MAX_FAR and a5["p"] < ALPHA
    lines += ["", "## Decision by the rule fixed in v1.34", "",
              f"1. Learning device AUROC higher with ECG (Wilcoxon p < {ALPHA}): "
              f"{'yes' if c1 else 'no'} ({pe:.3f} vs {pb:.3f}, p = {pv:.3g}).",
              f"2. With ECG, under fast at ≤ 5: false alarms at most {MAX_FAR:g} per 24 h and warnings better than "
              f"chance (p < {ALPHA}): {'yes' if c2 else 'no'} ({a5['far']:.2f} per 24 h, p = {a5['p']:.2g}).", "",
              f"**{'ECG heart-rate features are adopted.' if c1 and c2 else 'ECG heart-rate features are not adopted; the device keeps EEG features only.'}**"]
    return lines


def experiment_gate(gate_file: Path, reference: Path | None) -> list[str]:
    g = read(gate_file)
    keys = sorted(k for k in g if k[1] >= 1)
    lines = ["# v3 Phase A experiment 4: movement gating of alarms", "",
             f"Generated {datetime.now().isoformat(timespec='seconds')} · docs/evaluation_methods.md v1.34, "
             f"Section 11.16 · `{gate_file.name}`, {len(keys)} steps after at least one learned seizure "
             "(SeizeIT2 development patients, seed 0). All arms use the same models and scores.", ""]
    if reference is not None:
        ref = read(reference)
        check_same_steps(g, ref, "gate run vs reference")
        same = all(f(g[k], f"warned_personal_{tg}_fast") == f(ref[k], f"warned_personal_{tg}_fast")
                   or (math.isnan(f(g[k], f"warned_personal_{tg}_fast")) and math.isnan(f(ref[k], f"warned_personal_{tg}_fast")))
                   for k in g for tg in ("5", "1"))
        same &= all(f(g[k], f"fa_personal_{tg}_fast") == f(ref[k], f"fa_personal_{tg}_fast") for k in g for tg in ("5", "1"))
        lines += [f"Reproduction check: the fast arm {'reproduces' if same else 'does NOT reproduce'} "
                  f"`{reference.name}` at every step.", ""]
        if not same:
            lines += ["**Stopped: the gate run's fast arm should match the reference run exactly. "
                      "Find the difference before reading the gate results.**"]
            return lines
    lines += ["## Alarms, learning device", "",
              "| Arm | Target | Seizures warned | False alarms / 24 h | Chance | p | Warned by fast, lost |",
              "|---|---|---|---|---|---|---|"]
    res = {}
    for tg in ("5", "1"):
        for arm in ("fast", "fast_gate", "fast_gate_recal"):
            a = alarms([g[k] for k in keys], f"personal_{tg}_{arm}")
            lost = sum(1 for k in keys if f(g[k], f"warned_personal_{tg}_fast") == 1
                       and f(g[k], f"warned_personal_{tg}_{arm}") == 0) if arm != "fast" else 0
            res[(tg, arm)] = a
            lines.append(f"| {arm} | ≤ {tg} | {fmt_alarm(a)} | {lost if arm != 'fast' else '–'} |")
    gi = [f(g[k], "gated_share_interictal") for k in keys if not math.isnan(f(g[k], "gated_share_interictal"))]
    gp = [f(g[k], "gated_share_preictal") for k in keys if not math.isnan(f(g[k], "gated_share_preictal"))]
    lines += ["", f"Share of time gated: normal EEG {np.mean(gi):.1%}, 30 min before seizures {np.mean(gp):.1%} "
                  f"(means over steps).", ""]
    fast = res[("5", "fast")]
    lines += ["## Decision by the rule fixed in v1.34 (≤ 5 setting)", ""]
    qual = []
    for arm in ("fast_gate", "fast_gate_recal"):
        a = res[("5", arm)]
        ok_target = a["far"] <= MAX_FAR and a["p"] < ALPHA
        ok_cost = a["share"] >= fast["share"] - MAX_WARN_DROP
        fewer_fa = a["far"] <= (1 - MIN_FAR_CUT) * fast["far"]
        more_warn = a["share"] > fast["share"] and a["far"] <= fast["far"]
        q = ok_target and ok_cost and (fewer_fa or more_warn)
        lines.append(f"* **{arm}:** target met and better than chance: {'yes' if ok_target else 'no'}; at most "
                     f"{MAX_WARN_DROP:.0%} fewer seizures warned: {'yes' if ok_cost else 'no'} "
                     f"({a['share']:.0%} vs {fast['share']:.0%}); false alarms cut by at least {MIN_FAR_CUT:.0%} "
                     f"({a['far']:.2f} vs {fast['far']:.2f}): {'yes' if fewer_fa else 'no'}; or more seizures warned "
                     f"at no more false alarms: {'yes' if more_warn else 'no'}. Qualifies: **{'yes' if q else 'no'}**.")
        if q:
            qual.append((a["share"], -a["far"], arm))
    if qual:
        best = max(qual)[2]
        lines += ["", f"**{best} is adopted** (if both qualify, the one warning more seizures; then fewer false alarms)."]
    else:
        lines += ["", "**No gate is adopted; the device keeps the fast schedule without a movement gate.**"]
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", choices=["ecg", "gate"], required=True)
    ap.add_argument("--base", default="learning_curve_arms.csv")
    ap.add_argument("--ecg", default="learning_curve_ecg.csv")
    ap.add_argument("--gate", default="learning_curve_gate.csv")
    ap.add_argument("--gate-reference", default="learning_curve_arms.csv",
                    help="the run the gate run's fast arm must reproduce ('none' to skip)")
    args = ap.parse_args()
    if args.experiment == "ecg":
        lines = experiment_ecg(RES / args.base, RES / args.ecg)
    else:
        ref = None if args.gate_reference == "none" else RES / args.gate_reference
        lines = experiment_gate(RES / args.gate, ref)
    out = RES / f"v3_signals_{args.experiment}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nReport: {out}")


if __name__ == "__main__":
    main()
