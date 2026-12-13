"""VT-21 evidence: interface screenshots and alarm logs for one recording per dataset.

Opens the interface (without showing it) at the first warned seizure of one patient per dataset, with the cursor
5 min before onset, so the EEG, the risk, the threshold, the alarm and its warning time are all in view. Saves
a screenshot and the patient's alarm log to results/d3/replay/, then writes an index. Run
scripts/check_replay.py for the alarm-time comparison itself.

Usage, from the repo root with .venv active (needs the raw data in data/raw for the EEG panel):
    python scripts/replay_evidence.py
    python scripts/replay_evidence.py --data-root /Volumes/EEG/raw

Outputs: results/d3/replay/vt21_<dataset>_<patient>.png and _alarms.csv, results/d3/replay/vt21_screenshots.md
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from preictal.ui import replay_data as rd  # noqa: E402

CASES = [("chbmit", "CHB-MIT", "chb20"), ("siena", "Siena", "PN01"), ("seizeit2", "SeizeIT2 (development)", "sub-034")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "d3" / "replay")
    ap.add_argument("--show", action="store_true", help="draw on screen instead of off screen")
    args = ap.parse_args()
    if not args.show:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from preictal.ui import app

    args.out.mkdir(parents=True, exist_ok=True)
    lines = ["# VT-21 replay screenshots", "",
             f"Generated {datetime.now().isoformat(timespec='seconds')} by `scripts/replay_evidence.py`. Frozen "
             "design, seed 0, target ≤ 5 false alarms per 24 h; cursor 5 min before the patient's first warned "
             "seizure. Alarm-time comparison with the reported evaluation: `vt21_check.md`.", "",
             "| Dataset | Patient | Cursor | Seizure | Warning time | EEG shown | Screenshot | Alarm log |",
             "|---|---|---|---|---|---|---|---|"]
    for arg, label, patient in CASES:
        r = rd.load_patient(label, patient, 5.0)
        sz = next(s for s in r.seizures if s.warned)
        mode = rd.clock_mode(sz.timeline)
        at = rd.format_clock(sz.onset - 300, mode)
        shot = args.out / f"vt21_{arg}_{patient}.png"
        app.main(["--dataset", arg, "--patient", patient, "--data-root", str(args.data_root), "--at", at,
                  "--window", "1:30:00", "--screenshot", str(shot)])
        eeg = rd.EEGSource(r.scores_folder, sz.timeline, args.data_root)
        if eeg.available:
            _, data, name = eeg.read(sz.onset - 330, sz.onset - 300)
            shown = f"yes ({name})" if data.shape[1] else "no: nothing recorded at the cursor"
        else:
            shown = "no: " + eeg.error
        shown = shown.replace("|", "\\|")
        lines.append(f"| {label} | {patient} | {at} | {rd.format_clock(sz.onset, mode)} | "
                     f"{sz.lead_s / 60:.1f} min | {shown} | "
                     f"[{shot.name}]({shot.name}) | [{shot.stem}_alarms.csv]({shot.stem}_alarms.csv) |")
    lines += ["", "TUSZ (the third recording VT-21 names) has no personalized scores; it is replayed with the "
                  "streaming engine.", ""]
    (args.out / "vt21_screenshots.md").write_text("\n".join(lines))
    print(f"Index: {args.out / 'vt21_screenshots.md'}")


if __name__ == "__main__":
    main()
