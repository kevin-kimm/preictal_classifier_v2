"""A day in the life: one patient's risk and alarms over 24 hours (development patients).

Uses the frozen design's saved alarm-calibration scores (scripts/run_d2_plus.py --arm frozen --alarms --seeds 0).
In leave-one-seizure-out testing, each seizure's model is tested on the hour before that seizure and on its own
share of the patient's normal EEG, so together the folds score every stretch of normal EEG exactly once, each
by a model that never saw it. This script lays those scored stretches back out in time order:

    blue line      the 3 min average risk (what the alarm logic uses); faint line: the raw risk
    dashed line    the alarm threshold of the model scoring that stretch (set from its own training data,
                   target <= 5 false alarms per 24 h)
    red lines      seizures (annotated onsets), with the 30 min warning window shaded before each scored one
    green / orange alarms followed by a seizure within 30 min / false alarms in normal EEG
    grey markers   alarms 30-35 min before a seizure (too early to count as a warning)
    grey bands     not scored: within 4 h of a seizure (except the hour before it), which the models trained
                   around, or the seizure itself

In seizure clusters, each lead-up is cut to start after the previous seizure, so overlapping test stretches of
neighbouring seizures don't draw the same moment twice. The alarm logic (3 min average, 30 s above threshold, 30 min
quiet period) is run over each scored stretch of
normal EEG, and from 35 min before each seizure (30 min warning window + 5 min warm-up), exactly as in the reported
evaluation (scripts/d2_plus_alarms.py), so the counts match it; the risk is shown for the full hour before.

Usage, from the repo root with .venv active:
    python scripts/plot_day_in_life.py --dataset seizeit2 --subject sub-034      picks the busiest 24 h
    python scripts/plot_day_in_life.py --dataset seizeit2 --subject sub-034 --start 20
    python scripts/plot_day_in_life.py --dataset chbmit_siena --subject chb05 --hours 12
    python scripts/plot_day_in_life.py --dataset seizeit2 --subject sub-034 --simple     plain version for slides

Output: results/d2_plus/day_in_life/<dataset>_<patient>_<start>h.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from d2_plus_alarms import FROZEN_SETTINGS, WARMUP_S, sequences  # noqa: E402
from preictal.alarm.alarm import alarm_times, smooth  # noqa: E402
from preictal.config import load_config  # noqa: E402
from preictal.data.labels import INTERICTAL, LabelRules  # noqa: E402
from preictal.evaluation.metrics import choose_threshold_bisect  # noqa: E402

GREEN, ORANGE, GREY, RED, BLUE = "#1b9e77", "#e8833a", "#8a949c", "#d62728", "#2a78d6"


def segments(t, step_s):
    """Index ranges of contiguous windows (t sorted)."""
    if not len(t):
        return []
    cuts = np.flatnonzero(np.diff(t) > 1.5 * step_s) + 1
    return np.split(np.arange(len(t)), cuts)


def count_warned(win, kinds, onsets):
    """Scored seizures warned by an alarm in their OWN scored lead-up (as the evaluation counts them): alarms from a
    neighbouring seizure's test stretch, or before an unscored seizure, don't count."""
    by_onset = {}
    for p in win:
        if p["kind"] == "pre" and round(p["onset"], 1) in onsets:     # seizures inside the plotted window
            key = round(p["onset"], 1)
            by_onset[key] = by_onset.get(key, False) or any(k in kinds for _, k in p["alarms"])
    return sum(by_onset.values())


def scored_onsets_of(win):
    return {round(p["onset"], 1) for p in win if p["kind"] == "pre"}


def plot_simple(args, subject, win, onsets_all, scored_onsets, s0, s1, t_lo, t_hi, step_s, sm, refractory, rules):
    """Risk, seizures and 'warning on' bands only, with large text (for slides)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    show_h = (s1 - s0) / 3600.0
    h = lambda x: (np.asarray(x) - s0) / 3600.0   # noqa: E731
    W = args.width
    fig, ax = plt.subplots(figsize=(W, 4.8), dpi=150)
    covered = np.zeros(int((s1 - s0) / step_s) + 1, bool)
    for p in win:
        sel = (p["t"] >= s0) & (p["t"] < s1)
        if sel.any():
            covered[np.clip(((p["t"][sel] - s0) / step_s).astype(int), 0, len(covered) - 1)] = True
            ax.plot(h(p["t"]), smooth(p["score"], sm), color="#2a78d6", lw=2.0, zorder=3)
    lo_i, hi_i = int(max(t_lo - s0, 0) / step_s), int(min(t_hi - s0, s1 - s0) / step_s)
    inside = np.zeros(len(covered), bool)
    inside[lo_i:hi_i + 1] = True
    gaps = np.flatnonzero(~covered & inside)
    if len(gaps):
        for g in np.split(gaps, np.flatnonzero(np.diff(gaps) > 1) + 1):
            ax.axvspan(g[0] * step_s / 3600, (g[-1] + 1) * step_s / 3600, color="#f0f2f4", lw=0, zorder=0)
    counts = {"true": 0, "false": 0}
    labels = []
    for p in win:
        for x, kind in p["alarms"]:
            if not (s0 <= x < s1) or kind == "early":
                continue
            counts[kind] = counts.get(kind, 0) + 1
            col = {"true": GREEN, "hour": "#7fd1b0", "false": ORANGE}[kind]
            end = min(x + refractory, s1)
            if kind == "true":                    # the warning ends when the seizure it predicted starts
                nxt = [o for o in onsets_all if rules.sph_s <= o - x <= rules.preictal_start_s]
                end = min([end] + nxt)
            ax.axvspan(h(x), h(end), ymin=0, ymax=1, color=col, alpha=0.22, lw=0, zorder=1)
            # arrow + (for warnings) how far ahead of its seizure it came; drawn below, stacked if crowded
            labels.append((h(x), f"{(p['onset'] - x) / 60:.0f} min" if kind in ("true", "hour") else "", col))
    for o in onsets_all:
        ax.axvline(h(o), color=RED, lw=2.4, zorder=4)
    # arrows and lead-time labels, stacked in up to 3 rows so neighbours never overlap
    min_gap = show_h * 0.6 / (W * 0.78)          # about 0.6 inch of axis between items in one row
    last = [-1e9, -1e9, -1e9]
    rows_used = 0
    tr = ax.get_xaxis_transform()
    for xh, txt, col in sorted(labels):
        row = next((r for r in range(3) if xh - last[r] >= min_gap), int(np.argmin(last)))
        last[row] = xh
        rows_used = max(rows_used, row + 1)
        y = 1.045 + 0.13 * row
        ax.plot(xh, y, marker="v", color=col, ms=10, clip_on=False, zorder=5, transform=tr)
        if row:
            ax.plot([xh, xh], [1.0, y - 0.02], color=col, lw=0.8, clip_on=False, transform=tr, zorder=4)
        if txt:
            ax.text(xh, y + 0.035, txt, ha="center", va="bottom", fontsize=9.5, color="#1f2a33", transform=tr,
                    clip_on=False)
    n_scored = sum(1 for o in onsets_all if round(o, 1) in scored_onsets)
    warned = count_warned(win, ("true",), {round(o, 1) for o in onsets_all})
    warned_hour = count_warned(win, ("true", "hour"), {round(o, 1) for o in onsets_all})
    ax.set_xlim(0, show_h)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["low", "", "high"], fontsize=13)
    ax.set_xticks(np.arange(0, show_h + 0.01, 2 if show_h > 12 else 1))
    ax.tick_params(axis="x", labelsize=12)
    ax.set_xlabel("hours", fontsize=13)
    ax.set_ylabel("seizure risk", fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    who = subject.split(":")[-1]

    warned_txt = (f"warned within an hour: {warned_hour} of {n_scored} that could be scored ({warned} within 30 min)"
                  if args.lenient else f"warned in time: {warned} of {n_scored} that could be scored")
    sub_pt = 30 + (12 if any(t for _, t, _ in labels) else 0) + 31 * max(rows_used - 1, 0)
    ax.annotate(f"{len(onsets_all)} seizures · {warned_txt} · {counts['false']} false alarm"
                f"{'s' if counts['false'] != 1 else ''}", xy=(0, 1), xycoords="axes fraction", xytext=(0, sub_pt),
                textcoords="offset points", ha="left", va="bottom", fontsize=13, color="#4a5560")
    ax.annotate(f"One day with the device: patient {who}", xy=(0, 1), xycoords="axes fraction",
                xytext=(0, sub_pt + 22), textcoords="offset points", ha="left", va="bottom", fontsize=17)
    handles = [Line2D([], [], color="#2a78d6", lw=2.0, label="seizure risk"),
               Line2D([], [], color=RED, lw=2.4, label="seizure"),
               Patch(color=GREEN, alpha=0.35, label="warning on, seizure within 30 min"),
               *([Patch(color="#7fd1b0", alpha=0.45, label="warning on, seizure 30–65 min later")] if args.lenient else []),
               Patch(color=ORANGE, alpha=0.35, label="warning on, no seizure (false alarm)"),
               Patch(color="#f0f2f4", label="not scored (near a seizure)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=11.5)
    if args.lenient:
        fig.text(0.125, -0.2, "Illustration: alarms up to an hour before a seizure count as warned here; the reported "
                 "results count only alarms within 30 min.", fontsize=10, color="#4a5560")
    out = REPO / "results" / "d2_plus" / "day_in_life"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{args.dataset}_{who}_{s0 / 3600:.0f}h_simple{'_hour' if args.lenient else ''}.png"
    fig.savefig(f, bbox_inches="tight")
    print(f"{subject}: {s0 / 3600:.0f}-{s1 / 3600:.0f} h · {len(onsets_all)} seizures ({n_scored} scored), {warned} warned"
          + (f" ({warned_hour} within an hour)" if args.lenient else "") + ", "
          f"{counts['false']} false alarms")
    print(f"Figure: {f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["seizeit2", "chbmit_siena"], default="seizeit2")
    ap.add_argument("--subject", required=True, help="e.g. sub-034 or chb05")
    ap.add_argument("--start", type=float, default=None, help="hours into the patient's timeline (default: busiest)")
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--target", type=float, default=5.0, help="false-alarm target per 24 h (5 or 1)")
    ap.add_argument("--simple", action="store_true",
                    help="a plain version for slides: risk, seizures and 30 min 'warning on' bands only")
    ap.add_argument("--width", type=float, default=22.0, help="figure width in inches for --simple (default 22)")
    ap.add_argument("--lenient", action="store_true",
                    help="illustration only: also count alarms 30-65 min before a seizure as warned (alarm logic run "
                         "over the whole scored hour before each seizure); reported results use 30 min")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = load_config()
    rules = LabelRules.from_config(cfg)
    step_s = cfg["windows"]["step_s"]
    refractory = cfg["alarm"]["refractory_min"] * 60
    n_cand = cfg["alarm"]["threshold_candidates"]
    sm, pe = FROZEN_SETTINGS
    kw_cal = dict(sph_s=rules.sph_s, horizon_s=rules.preictal_start_s, refractory_s=refractory,
                  smoothing=sm, persistence=pe)

    ds_prefix = "seizeit2" if args.dataset == "seizeit2" else None
    sdir = REPO / "results" / "d2_plus" / args.dataset / "scores"
    cands = sorted(sdir.glob(f"frozen_*{args.subject}_seed0_alarms.npz"))
    if not cands:
        sys.exit(f"No saved alarm scores for {args.subject} in {sdir}; run "
                 f"scripts/run_d2_plus.py --arm frozen --alarms --seeds 0" + (" --dataset seizeit2" if ds_prefix else ""))
    z = dict(np.load(cands[0], allow_pickle=False))
    subject = str(z["subject"])
    names = [str(n) for n in z["timelines"]]
    feat = REPO / "data" / "processed" / ("features_seizeit2" if args.dataset == "seizeit2" else "features_v2")
    tl_info = json.loads((feat / "timelines.json").read_text())

    # ------------------------------------------------------------ scored stretches, per fold
    pieces = []          # dicts: tl name, t, score, threshold, kind ("pre" or "normal"), onset
    for i in np.unique(z["fold"]):
        m = z["fold"] == i
        onset = float(z["onset"][m][0])
        cm = z["cal_fold"] == i
        cal = []
        for k in np.unique(z["cal_k"][cm]):
            kk = cm & (z["cal_k"] == k)
            cal += sequences(z["cal_t"][kk], z["cal_tl"][kk], z["cal_label"][kk], z["cal_score"][kk].astype(float))
        thr, _ = choose_threshold_bisect(cal, args.target, step_s, n_cand, **kw_cal)
        t, tl, lab, sc = z["t"][m], z["tl"][m], z["label"][m], z["score"][m].astype(float)
        for kind, sel in (("pre", z["in_pre"][m]), ("normal", z["in_test"][m] & (lab == INTERICTAL) & ~z["in_pre"][m])):
            for c in np.unique(tl[sel]):
                idx = np.flatnonzero(sel & (tl == c))
                idx = idx[np.argsort(t[idx])]
                for seg in segments(t[idx], step_s):
                    r = idx[seg]
                    pieces.append({"tl": names[int(c)], "t": t[r], "score": sc[r], "thr": thr, "kind": kind,
                                   "onset": onset})

    # ------------------------------------------------------------ one model per moment
    # In seizure clusters the hours before neighbouring seizures overlap, and each seizure's own model scored its
    # hour. Cut each lead-up so it starts after the previous seizure, so every moment is drawn (and alarmed) once.
    clipped = []
    for p in pieces:
        if p["kind"] == "pre":
            prev = [o for o in tl_info.get(p["tl"], {}).get("onsets", []) if o < p["onset"] - 1.0]
            if prev:
                keep = p["t"] > max(prev)
                if not keep.any():
                    continue
                p = dict(p, t=p["t"][keep], score=p["score"][keep])
        clipped.append(p)
    pieces = clipped

    # ------------------------------------------------------------ alarms on each stretch
    for p in pieces:
        if p["kind"] == "normal":
            a = alarm_times(p["t"], p["score"], p["thr"], refractory, sm, pe)
        else:      # as the reported evaluation: alarm logic from 35 min before onset (30 min window + 5 min warm-up)
            k = (p["t"] >= p["onset"] - rules.preictal_start_s - WARMUP_S) if not args.lenient else np.ones(len(p["t"]), bool)
            a = alarm_times(p["t"][k], p["score"][k], p["thr"], refractory, sm, pe) if k.sum() else np.array([])
        if p["kind"] == "normal":
            p["alarms"] = [(x, "false") for x in a]
        else:
            lead = p["onset"] - a
            p["alarms"] = [(x, "true" if rules.sph_s <= d <= rules.preictal_start_s else
                            ("hour" if args.lenient else "early")) for x, d in zip(a, lead)]

    # ------------------------------------------------------------ choose the window
    tls = sorted({p["tl"] for p in pieces})
    best = None
    span = args.hours * 3600
    for name in tls:
        info = tl_info.get(name, {})
        elig = [o for o in info.get("eligible_onsets", []) if any(p["tl"] == name and p["kind"] == "pre"
                                                                 and np.isclose(p["onset"], o) for p in pieces)]
        tmax = max(p["t"].max() for p in pieces if p["tl"] == name)
        starts = [args.start * 3600] if args.start is not None else np.arange(0, max(tmax - span, 0) + 3600, 3600)
        for s0 in starts:
            n_sz = sum(s0 <= o < s0 + span for o in elig)
            scored = sum(((p["t"] >= s0) & (p["t"] < s0 + span)).sum() for p in pieces if p["tl"] == name) * step_s / 3600
            key = (n_sz, scored)
            if best is None or key > best[0]:
                best = (key, name, float(s0))
    (n_sz, scored_h), tl_name, s0 = best
    s1 = s0 + span
    info = tl_info.get(tl_name, {})
    onsets_all = [o for o in info.get("onsets", []) if s0 <= o < s1]
    win = [p for p in pieces if p["tl"] == tl_name and p["t"].max() >= s0 and p["t"].min() < s1]
    t_lo = min(p["t"].min() for p in pieces if p["tl"] == tl_name)        # first and last scored window: the
    t_hi = max(p["t"].max() for p in pieces if p["tl"] == tl_name)        # recording's extent, roughly
    s0 = max(s0, t_lo - 600)
    s1 = min(s0 + span, t_hi + 600)
    show_h = (s1 - s0) / 3600.0

    if args.simple:
        plot_simple(args, subject, win, onsets_all, scored_onsets_of(win), s0, s1, t_lo, t_hi, step_s, sm,
                    refractory, rules)
        return

    # ------------------------------------------------------------ plot
    fig, ax = plt.subplots(figsize=(16, 5.6), dpi=140)
    h = lambda x: (np.asarray(x) - s0) / 3600.0   # noqa: E731
    covered = np.zeros(int((s1 - s0) / step_s) + 1, bool)
    for p in win:
        sel = (p["t"] >= s0) & (p["t"] < s1)
        if not sel.any():
            continue
        covered[np.clip(((p["t"][sel] - s0) / step_s).astype(int), 0, len(covered) - 1)] = True
        ax.plot(h(p["t"]), p["score"], color="#9cc3ef", lw=0.5, alpha=0.7, zorder=2)
        ax.plot(h(p["t"]), smooth(p["score"], sm), color=BLUE, lw=1.6, zorder=3)
        ax.plot([h(p["t"][0]), h(p["t"][-1])], [p["thr"], p["thr"]], color="#1f2a33", ls="--", lw=0.9, zorder=3)
    # not-scored bands
    lo_i, hi_i = int(max(t_lo - s0, 0) / step_s), int(min(t_hi - s0, s1 - s0) / step_s)
    inside = np.zeros(len(covered), bool)
    inside[lo_i:hi_i + 1] = True
    gaps = np.flatnonzero(~covered & inside)
    if len(gaps):
        for g in np.split(gaps, np.flatnonzero(np.diff(gaps) > 1) + 1):
            ax.axvspan(g[0] * step_s / 3600, (g[-1] + 1) * step_s / 3600, color="#e3e7ea", lw=0, zorder=0)
    # seizures and warning windows
    scored_onsets = {round(p["onset"], 1) for p in win if p["kind"] == "pre"}
    for o in onsets_all:
        if round(o, 1) in scored_onsets:
            ax.axvspan(h(o - rules.preictal_start_s), h(o - rules.sph_s), color="#f1c40f", alpha=0.18, lw=0, zorder=1)
        ax.axvline(h(o), color=RED, lw=2.2, zorder=4)
    # alarms
    counts = {"true": 0, "false": 0, "early": 0}
    style = {"true": (GREEN, "^", "alarm followed by a seizure within 30 min"),
             "false": (ORANGE, "v", "false alarm"), "early": (GREY, "o", "alarm 30-35 min ahead (too early to count)")}
    seen = set()
    for p in win:
        for x, kind in p["alarms"]:
            if not (s0 <= x < s1):
                continue
            counts[kind] += 1
            col, mk, lab = style[kind]
            ax.axvline(h(x), color=col, lw=1.2, alpha=0.8, zorder=4)
            ax.plot(h(x), 1.04, marker=mk, color=col, ms=11, clip_on=False, zorder=5,
                    label=lab if kind not in seen else None)
            seen.add(kind)
    n_scored = sum(1 for o in onsets_all if round(o, 1) in scored_onsets)
    warned = count_warned(win, ("true",), {round(o, 1) for o in onsets_all})
    # legend proxies
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=BLUE, lw=1.6, label="risk, 3 min average"),
               Line2D([], [], color="#1f2a33", ls="--", lw=0.9, label="alarm threshold (≤ 5 false alarms a day)"),
               Line2D([], [], color=RED, lw=2.2, label="seizure"),
               Patch(color="#f1c40f", alpha=0.3, label="30 min warning window"),
               Patch(color="#e3e7ea", label="not scored (near a seizure)")]
    handles += [Line2D([], [], color=style[k][0], marker=style[k][1], ls="", ms=9, label=style[k][2])
                for k in ("true", "false", "early") if counts[k]]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=False, fontsize=10)
    ax.set_xlim(0, show_h)
    ax.set_ylim(0, 1)
    ax.set_xticks(np.arange(0, show_h + 0.01, 2 if show_h > 12 else 1))
    ax.set_xlabel(f"hours (from {s0 / 3600:.0f} h into the recording)", fontsize=11)
    ax.set_ylabel("risk", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=10)
    n_on = len(onsets_all)
    ax.set_title(f"A day in the life: {subject}, {show_h:.0f} h · {n_on} seizure{'s' if n_on != 1 else ''} "
                 f"({n_scored} with a scored lead-up), {warned} warned in time · {counts['false']} false alarm{'s' if counts['false'] != 1 else ''}"
                 + (f" · {counts['early']} too early" if counts['early'] else ""),
                 fontsize=13, loc="left", pad=22)
    fig.text(0.125, 0.005, "Frozen design, seed 0. Each stretch is scored by a model that never trained on it "
             "(leave one seizure out); development patient.", fontsize=9, color="#4a5560")
    out = REPO / "results" / "d2_plus" / "day_in_life"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{args.dataset}_{subject.split(':')[-1]}_{s0 / 3600:.0f}h.png"
    fig.savefig(f, bbox_inches="tight")
    print(f"{subject}: {tl_name}, {s0 / 3600:.0f}-{s1 / 3600:.0f} h · {n_on} seizures ({n_scored} scored), {warned} warned, "
          f"{counts['false']} false alarms, {counts['early']} too early · scored {scored_h:.1f} h")
    print(f"Figure: {f}")


if __name__ == "__main__":
    main()
