"""Heart-rate features and a movement index for every SeizeIT2 development window
(docs/evaluation_methods.md v1.34, Sections 11.15 and 11.16; v3 Phase A experiments 3 and 4).

Reads the window start times from the existing SeizeIT2 feature files, so the new values line up
with them exactly, and for each recording reads its sibling ECG and movement files:

    data/processed/features_seizeit2_extra/seizeit2/<recording>.npz      (not in Git)
        ecg            n x 5   hr_30s, hr_5min, sdnn_5min, rmssd_5min, lfhf_5min (src/preictal/features/ecg.py)
        ecg_coverage   n       share of the 5 min before the window covered by clean beats
        movement       n       log10 SD of acceleration magnitude, 5 min (src/preictal/alarm/gating.py)

and a coverage report, results/seizeit2_dev/extra_signals_coverage.md.

Development patients only. The lockbox patients are Phase B's held-out patients (docs/v3_scope.md),
so this script refuses them; Phase B will add its own guarded option once Phase A is frozen.

Usage, from the repo root with .venv active (after scripts/extract_seizeit2.py):
    python scripts/extract_seizeit2_extra.py
    python scripts/extract_seizeit2_extra.py --workers 6

Resumable: files already made with the same version are skipped.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from preictal.alarm.gating import MOVE_LOOKBACK_S, MOVE_VERSION, movement_index  # noqa: E402
from preictal.config import load_config  # noqa: E402
from preictal.data.edf import read_header  # noqa: E402
from preictal.data.seizeit2_extra import (  # noqa: E402
    EXTRA_DIR_SUFFIX, acc_channels, ecg_channel, read_stretch, sibling,
)
from preictal.features.ecg import ECG_VERSION, FEATURES_ECG, LEAD_S, ecg_window_features  # noqa: E402

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

VERSION = f"{ECG_VERSION}+{MOVE_VERSION}"
CHUNK_WINDOWS = 720            # one hour of windows at a time
SZ2_ROOT = REPO / "data" / "raw" / "seizeit2_v1.1.0"


def work(job):
    raw_eeg, feat_file, out_file, length_s = job
    z = np.load(feat_file)
    starts = z["starts"].astype(float)
    ends = starts + length_s
    n = len(starts)
    ecg = np.full((n, len(FEATURES_ECG)), np.nan, dtype=np.float32)
    cover = np.zeros(n, dtype=np.float32)
    move = np.full(n, np.nan, dtype=np.float32)
    notes = []
    eeg_dur = read_header(raw_eeg).duration_s
    ecg_path, mov_path = sibling(Path(raw_eeg), "ecg"), sibling(Path(raw_eeg), "mov")
    ecg_ok = ecg_path.exists()
    mov_ok = mov_path.exists()
    if ecg_ok:
        hdr = read_header(ecg_path)
        i = ecg_channel(hdr.labels)
        if i is None:
            ecg_ok = False
            notes.append("ECG file has no signal channel")
        else:
            if abs(hdr.duration_s - eeg_dur) > 2.0:
                notes.append(f"ECG {hdr.duration_s:.0f} s vs EEG {eeg_dur:.0f} s")
            for k0 in range(0, n, CHUNK_WINDOWS):
                e = ends[k0:k0 + CHUNK_WINDOWS]
                got = read_stretch(ecg_path, [i], e[0] - LEAD_S, e[-1])
                if got is None:
                    continue
                x, fs, t0 = got
                f, c = ecg_window_features(x[0], fs, t0, e)
                ecg[k0:k0 + len(e)], cover[k0:k0 + len(e)] = f, c
    else:
        notes.append("no ECG file")
    if mov_ok:
        hdr = read_header(mov_path)
        idx = acc_channels(hdr.labels)
        if len(idx) < 3:
            mov_ok = False
            notes.append("movement file has fewer than 3 accelerometer channels")
        else:
            if abs(hdr.duration_s - eeg_dur) > 2.0:
                notes.append(f"movement {hdr.duration_s:.0f} s vs EEG {eeg_dur:.0f} s")
            for k0 in range(0, n, CHUNK_WINDOWS):
                e = ends[k0:k0 + CHUNK_WINDOWS]
                got = read_stretch(mov_path, idx, e[0] - MOVE_LOOKBACK_S - 5.0, e[-1])
                if got is None:
                    continue
                x, fs, t0 = got
                move[k0:k0 + len(e)] = movement_index(x, fs, t0, e)
    else:
        notes.append("no movement file")
    tmp = out_file.with_name(out_file.stem + ".tmp.npz")
    np.savez(tmp, starts=starts, ecg=ecg, ecg_coverage=cover, movement=move, version=np.array(VERSION),
             recording=z["recording"], subject=z["subject"], ecg_file=np.array(ecg_ok),
             mov_file=np.array(mov_ok), notes=np.array("; ".join(notes)))
    tmp.rename(out_file)
    return out_file.name, n


def coverage_report(out_dir: Path, subjects: list[str]) -> str:
    per = defaultdict(lambda: {"files": 0, "ecg_files": 0, "mov_files": 0, "windows": 0, "hr5": 0, "hr30": 0,
                               "move": 0, "notes": []})
    for f in sorted((out_dir / "seizeit2").glob("*.npz")):
        z = np.load(f)
        s = str(z["subject"])
        if s not in subjects:
            continue
        p = per[s]
        p["files"] += 1
        p["ecg_files"] += int(bool(z["ecg_file"]))
        p["mov_files"] += int(bool(z["mov_file"]))
        p["windows"] += len(z["starts"])
        p["hr30"] += int(np.isfinite(z["ecg"][:, 0]).sum())
        p["hr5"] += int(np.isfinite(z["ecg"][:, 1]).sum())
        p["move"] += int(np.isfinite(z["movement"]).sum())
        if str(z["notes"]):
            p["notes"].append(f"{str(z['recording']).split('/')[-1]}: {z['notes']}")
    lines = ["# SeizeIT2 development patients: ECG and movement coverage", "",
             f"Version {VERSION} (scripts/extract_seizeit2_extra.py; evaluation methods v1.34, Sections 11.15-11.16). "
             "Shares are of the patient's EEG windows.", "",
             "| Patient | Files | With ECG file | With movement file | hr_30s present | 5-min ECG features present | "
             "Movement index present |", "|---|---|---|---|---|---|---|"]
    tot = defaultdict(int)
    for s in subjects:
        p = per.get(s)
        if not p:
            continue
        w = max(p["windows"], 1)
        lines.append(f"| {s} | {p['files']} | {p['ecg_files']} | {p['mov_files']} | {p['hr30'] / w:.0%} | "
                     f"{p['hr5'] / w:.0%} | {p['move'] / w:.0%} |")
        for k in ("files", "ecg_files", "mov_files", "windows", "hr30", "hr5", "move"):
            tot[k] += p[k]
    w = max(tot["windows"], 1)
    lines.append(f"| **All** | {tot['files']} | {tot['ecg_files']} | {tot['mov_files']} | {tot['hr30'] / w:.0%} | "
                 f"{tot['hr5'] / w:.0%} | {tot['move'] / w:.0%} |")
    notes = [n for s in subjects if s in per for n in per[s]["notes"]]
    if notes:
        lines += ["", "## Notes", ""] + [f"* {n}" for n in notes]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--group", choices=["development", "lockbox"], default="development")
    ap.add_argument("--features", type=Path, default=REPO / "data" / "processed" / "features_seizeit2")
    args = ap.parse_args()
    if args.group != "development":
        sys.exit("Refusing to touch the lockbox: its 100 patients are v3's Phase B held-out patients, read once "
                 "after Phase A is frozen (docs/v3_scope.md). This script reads development patients only.")
    length_s = float(load_config()["windows"]["length_s"])
    out_dir = args.features.parent / (args.features.name + EXTRA_DIR_SUFFIX)
    split = yaml.safe_load((REPO / "configs" / "seizeit2_split.yaml").read_text())
    subjects = list(split["development"])
    allowed = {f"seizeit2:{s}" for s in subjects}
    jobs = []
    for f in sorted((args.features / "seizeit2").glob("*.npz")):
        z = np.load(f)
        if str(z["subject"]) not in allowed:
            continue                                      # never touch lockbox recordings
        rel = str(z["recording"])
        raw = SZ2_ROOT.parent / rel
        out = out_dir / "seizeit2" / f.name
        if out.exists():
            try:
                if str(np.load(out)["version"]) == VERSION:
                    continue
            except (OSError, ValueError, KeyError):
                pass
        out.parent.mkdir(parents=True, exist_ok=True)
        jobs.append((str(raw), str(f), out, length_s))
    print(f"{len(jobs)} recordings to process; output in {out_dir}")
    t0 = time.time()
    n_win = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, j) for j in jobs]
        it = tqdm(as_completed(futures), total=len(futures), unit="file") if tqdm else as_completed(futures)
        for fut in it:
            _, n = fut.result()
            n_win += n
    print(f"Done: {len(jobs)} recordings, {n_win:,} windows in {(time.time() - t0) / 60:.1f} min.")
    res = REPO / "results" / "seizeit2_dev"
    res.mkdir(parents=True, exist_ok=True)
    (res / "extra_signals_coverage.md").write_text(coverage_report(out_dir, sorted(allowed)))
    print(f"Coverage report: {res / 'extra_signals_coverage.md'}")


if __name__ == "__main__":
    main()
