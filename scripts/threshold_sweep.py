"""Alarm threshold trade-off of the frozen design (D2 feedback: "have you tried playing with the thresholds?").

For each false-alarm target, every fold's threshold is chosen exactly as the reported evaluation does (on that
fold's out-of-sample training scores only), using the frozen design's saved scores. The result is how many
seizures are warned against how many false alarms are raised, for development patients: CHB-MIT and Siena
together, and SeizeIT2 development separately. The lockbox's scores aren't kept, so it isn't swept.

Usage, from the repo root with .venv active:
    python scripts/threshold_sweep.py
Output: results/d3/threshold_sweep.md and .csv
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from preictal.config import load_config  # noqa: E402
from preictal.ui import replay_data as rd  # noqa: E402

TARGETS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
GROUPS = {"CHB-MIT and Siena": ("CHB-MIT", "Siena"), "SeizeIT2 development": ("SeizeIT2 (development)",)}


def main():
    cfg = load_config()
    rows = []
    for group, labels in GROUPS.items():
        for tg in TARGETS:
            sz = warned = fa = 0
            hours = 0.0
            leads = []
            for label in labels:
                for p in rd.list_patients(label):
                    r = rd.load_patient(label, p, tg, cfg=cfg)
                    sz += r.n_scored
                    warned += r.n_warned
                    fa += r.n_false
                    hours += r.normal_hours
                    leads += [s.lead_s / 60 for s in r.seizures if s.warned]
            far = 24 * fa / hours
            # PPV at the evaluation's own seizure rate: warned seizures / (warned + false alarms)
            rows.append({"group": group, "target_per_24h": tg, "seizures": sz, "warned": warned,
                         "warned_pct": round(100 * warned / sz, 1), "false_alarms": fa, "normal_hours": round(hours, 1),
                         "false_alarms_per_24h": round(far, 2),
                         "ppv": round(warned / (warned + fa), 3) if warned + fa else "",
                         "median_warning_min": round(sorted(leads)[len(leads) // 2], 1) if leads else ""})
            print(f"{group:22s} target {tg:5.1f}: {warned}/{sz} warned, {far:.2f} false alarms per 24 h")
    out = REPO / "results" / "d3"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "threshold_sweep.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["# Alarm threshold trade-off (frozen design, development patients, seed 0)", "",
             "Each fold's threshold is chosen on its own out-of-sample training scores for the target shown, as in the "
             "reported evaluation (`scripts/threshold_sweep.py`).", "",
             "| Patients | Target (false alarms per 24 h) | Seizures warned | False alarms per 24 h | PPV | "
             "Median warning time |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['group']} | ≤ {r['target_per_24h']:g} | {r['warned']} of {r['seizures']} "
                     f"({r['warned_pct']}%) | {r['false_alarms_per_24h']} | {r['ppv']} | {r['median_warning_min']} min |")
    (out / "threshold_sweep.md").write_text("\n".join(lines) + "\n")
    print(f"Report: {out / 'threshold_sweep.md'}")


if __name__ == "__main__":
    main()
