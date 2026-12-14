"""Check a live-stream session against the offline engine (VT-21 for TUSZ, and the recording half of VT-22).

The interface's Live stream tab saves every window's risk and every alarm (results/d3/stream/). This script
runs the same recording through the streaming engine again, offline and as fast as it computes, and checks
that every window's risk, 3 min average and alarm are identical, and that the alarm times match exactly.

Usage, from the repo root with .venv active:
    python scripts/check_stream.py --session results/d3/stream/<recording>_target5_session.json
    python scripts/check_stream.py --all              every saved session

Output: results/d3/stream/<recording>_target<N>_check.md. Exit code 1 if anything differs.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from preictal.live import engine as E  # noqa: E402


def check(session: Path) -> bool:
    s = json.loads(session.read_text())
    model = E.StreamModel.load(Path(s["model_file"]))
    eng, meta = E.score_recording(Path(s["recording"]), s["dataset"], model, float(s["target"]),
                                  Path(s["data_root"]))
    rows = list(csv.DictReader(open(session.with_name(s["windows_csv"]))))
    n = len(rows)                               # a stopped session covers only the start of the recording
    live_risk = np.array([float(r["risk"]) for r in rows])
    live_avg = np.array([float(r["average_3min"]) for r in rows])
    live_alarm = np.array([int(r["alarm"]) for r in rows])
    off = eng.results[:n]
    off_risk = np.array([r.risk for r in off])
    off_avg = np.array([r.average for r in off])
    off_alarm = np.array([int(r.alarm) for r in off])
    same_t = [float(r["t_s"]) for r in rows] == [round(r.t, 1) for r in off]
    tol = 5e-6                                  # the window log stores 6 decimals
    risk_ok = np.array_equal(np.isnan(live_risk), np.isnan(off_risk)) and \
        np.nanmax(np.abs(np.nan_to_num(live_risk) - np.nan_to_num(off_risk)), initial=0) <= tol
    avg_ok = np.array_equal(np.isnan(live_avg), np.isnan(off_avg)) and \
        np.nanmax(np.abs(np.nan_to_num(live_avg) - np.nan_to_num(off_avg)), initial=0) <= tol
    alarm_ok = np.array_equal(live_alarm, off_alarm) and \
        [a for a in s["alarms_s"]] == [a for a in eng.alarms if a <= (off[-1].t if off else 0)]
    model_ok = eng.model_id == s["model_id"] and abs(eng.threshold - s["threshold"]) < 1e-12
    ok = same_t and risk_ok and avg_ok and alarm_ok and model_ok and len(off) == n
    stem = session.name.replace("_session.json", "")
    lines = [f"# Stream check: {Path(s['recording']).name}", "",
             f"Generated {datetime.now().isoformat(timespec='seconds')} by `scripts/check_stream.py`. Live session "
             f"started {s['started']}; model `{s['model_file']}` ({s['model_id']}, modified {s['model_modified']}).",
             "", f"**Result: {'PASS' if ok else 'FAIL'}.** {n} windows compared.", "",
             "| Check | Result |", "|---|---|",
             f"| Same windows (times) | {'yes' if same_t and len(off) == n else 'NO'} |",
             f"| Same model and threshold ({s['threshold']:.3f}) | {'yes' if model_ok else 'NO'} |",
             f"| Risk identical (to the 6 decimals logged) | {'yes' if risk_ok else 'NO'} |",
             f"| 3 min average identical | {'yes' if avg_ok else 'NO'} |",
             f"| Alarms identical ({len(s['alarms_s'])} in the session) | {'yes' if alarm_ok else 'NO'} |", ""]
    out = session.with_name(f"{stem}_check.md")
    out.write_text("\n".join(lines))
    print(f"{Path(s['recording']).name}: {'PASS' if ok else 'FAIL'} ({n} windows) -> {out}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=Path, nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    sessions = list(args.session)
    if args.all:
        sessions += sorted((REPO / "results" / "d3" / "stream").glob("*_session.json"))
    if not sessions:
        sys.exit("Give --session FILE or --all")
    results = [check(s) for s in sessions]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
