"""Which recordings make the best live-stream demo? Streams them offline and ranks them.

Runs every recording that has an annotated seizure through the streaming engine (the same code and model as
the Live stream tab, as fast as it computes) and counts, per recording and per patient:

* seizures scored (after the 10 min baseline), and how many were warned 5 s to 30 min ahead;
* false alarms, and false alarms per 24 h of monitoring.

By default these are the general streaming model's results (other people only, on patients it never saw).
With --personalized, each recording gets its personalized model (other patients + this person's EEG up to
4 h before the recording; trained once per recording, a few minutes each, then cached), and recordings with
no earlier seizure are skipped. Development patients only for SeizeIT2: the lockbox stays sealed.

Usage, from the repo root with .venv active:
    python scripts/rank_stream_patients.py --dataset seizeit2
    python scripts/rank_stream_patients.py --dataset seizeit2 --patients sub-034 sub-073 --personalized
    python scripts/rank_stream_patients.py --dataset chbmit --target 1

Output: results/d3/stream/rank_<dataset>[_personalized]_target<N>.md and .csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from preictal.live import engine as E  # noqa: E402
from preictal.ui.live_tab import has_seizure, list_recordings  # noqa: E402


def patient_of(path: Path, dataset: str) -> str:
    s = E.subject_of(path, dataset)
    return s.split(":")[-1] if s else path.stem


def clock(t):
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["seizeit2", "chbmit", "siena", "tusz"], default="seizeit2")
    ap.add_argument("--patients", nargs="*", default=None)
    ap.add_argument("--target", type=float, default=5.0, choices=[5.0, 1.0])
    ap.add_argument("--data-root", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--model-dir", type=Path, default=E.MODEL_DIR)
    ap.add_argument("--limit", type=int, default=None, help="stop after this many recordings")
    ap.add_argument("--personalized", action="store_true", help="use each recording's personalized model")
    ap.add_argument("--features", type=Path, default=None, help=argparse.SUPPRESS)       # tests
    ap.add_argument("--synthetic", action="store_true", help=argparse.SUPPRESS)          # tests
    ap.add_argument("--personal-dir", type=Path, default=None, help=argparse.SUPPRESS)   # tests
    ap.add_argument("--out", type=Path, default=REPO / "results" / "d3" / "stream")
    args = ap.parse_args()

    kind = "wearable" if args.dataset == "seizeit2" else "scalp"
    mfile = args.model_dir / f"stream_{kind}.pkl"
    if args.personalized:
        if args.dataset == "tusz":
            sys.exit("TUSZ recordings have no earlier seizures to personalize with")
        from preictal.live.personal import NotEnoughHistory, build_personal_model
    elif not mfile.exists():
        sys.exit(f"No {kind} model: python scripts/train_stream_model.py --kind {kind}")
    model = None if args.personalized else E.StreamModel.load(mfile)
    files = list_recordings(args.data_root, args.dataset)
    if args.dataset in ("chbmit", "siena"):
        from preictal.data.loaders import discover
        with_sz = {r.path.resolve() for r in discover(args.data_root, datasets=(args.dataset,)) if r.seizures}
        files = [p for p in files if p.resolve() in with_sz]
    else:
        files = [p for p in files if has_seizure(p, args.dataset)]
    if args.patients:
        files = [p for p in files if patient_of(p, args.dataset) in args.patients]
    files = files[: args.limit] if args.limit else files
    if not files:
        sys.exit("No recordings with a seizure found.")
    mode = "personalized" if args.personalized else "general"
    print(f"{len(files)} recordings with a seizure; {mode} {kind} model; target ≤ {args.target:g} per 24 h")

    rows, t0 = [], time.time()
    for i, p in enumerate(files, 1):
        if args.personalized:
            try:
                model = build_personal_model(args.dataset, p, features=args.features, synthetic=args.synthetic,
                                             cache_dir=args.personal_dir, progress=lambda m: print(f"      {m}"))
            except NotEnoughHistory as e:
                print(f"  [{i}/{len(files)}] {p.name}: skipped ({e})")
                continue
        try:
            eng, meta = E.score_recording(p, args.dataset, model, args.target, args.data_root, chunk_s=60.0)
        except Exception as e:                       # one unreadable file shouldn't stop the ranking
            print(f"  [{i}/{len(files)}] {p.name}: skipped ({e})")
            continue
        rep = E.session_report(eng, meta)
        scored = [s for s in rep["seizures"] if s["in_monitoring"]]
        warned = [s for s in scored if s["warned"]]
        first = next((s for s in warned), None)
        rows.append({"patient": patient_of(p, args.dataset), "recording": p.name, "model": eng.model_id,
                     "hours": rep["duration_s"] / 3600, "monitored_h": rep["monitored_h"],
                     "seizures_scored": len(scored), "warned": len(warned), "false_alarms": rep["n_false"],
                     "first_warned_onset": clock(first["onset_s"]) if first else "",
                     "first_warning_min": round(first["warning_min"], 1) if first else ""})
        r = rows[-1]
        print(f"  [{i}/{len(files)}] {p.name}: {r['warned']}/{r['seizures_scored']} warned, "
              f"{r['false_alarms']} false alarms in {r['monitored_h']:.1f} h  ({time.time() - t0:.0f} s)")

    per = {}
    for r in rows:
        d = per.setdefault(r["patient"], {"patient": r["patient"], "recordings": 0, "monitored_h": 0.0,
                                          "seizures_scored": 0, "warned": 0, "false_alarms": 0, "best": None})
        d["recordings"] += 1
        for k in ("monitored_h", "seizures_scored", "warned", "false_alarms"):
            d[k] += r[k]
        # best demo recording: warned seizures first, then fewest false alarms, then shortest
        key = (-r["warned"], r["false_alarms"], r["hours"])
        if r["warned"] and (d["best"] is None or key < d["best"][0]):
            d["best"] = (key, r)
    ranked = sorted(per.values(), key=lambda d: (-d["warned"] / max(d["seizures_scored"], 1),
                                                 d["false_alarms"] / max(d["monitored_h"], 1e-9)))

    args.out.mkdir(parents=True, exist_ok=True)
    if not rows:
        sys.exit("No recording could be streamed.")
    stem = f"rank_{args.dataset}{'_personalized' if args.personalized else ''}_target{args.target:g}"
    with open(args.out / f"{stem}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"# Live-stream ranking: {args.dataset}, target ≤ {args.target:g} false alarms per 24 h", "",
             ("Personalized streaming models (other patients + this person's EEG up to 4 h before each recording, "
              "baseline from that earlier normal EEG); recordings with no earlier seizure skipped."
              if args.personalized else
              f"Streaming model `{mfile.name}` (general part, each patient scored by a model that never saw them); "
              "every recording with an annotated seizure, streamed offline with a 10 min baseline."), "",
             "| Patient | Recordings | Monitored | Seizures warned | False alarms (per 24 h) | Best demo recording |",
             "|---|---|---|---|---|---|"]
    for d in ranked:
        far = 24 * d["false_alarms"] / d["monitored_h"] if d["monitored_h"] else float("nan")
        best = d["best"][1] if d["best"] else None
        demo = (f"{best['recording']} (seizure at {best['first_warned_onset']}, warned "
                f"{best['first_warning_min']} min ahead; {best['false_alarms']} false alarms)") if best else "–"
        lines.append(f"| {d['patient']} | {d['recordings']} | {d['monitored_h']:.1f} h | {d['warned']} of "
                     f"{d['seizures_scored']} | {d['false_alarms']} ({far:.1f}) | {demo} |")
    tot_w = sum(d["warned"] for d in ranked)
    tot_s = sum(d["seizures_scored"] for d in ranked)
    lines += ["", f"Overall: {tot_w} of {tot_s} scored seizures warned. Per-recording results: `{stem}.csv`.", ""]
    (args.out / f"{stem}.md").write_text("\n".join(lines))
    print("\n" + "\n".join(lines[6:6 + min(len(ranked), 10)]))
    print(f"\nReport: {args.out / (stem + '.md')}")


if __name__ == "__main__":
    main()
