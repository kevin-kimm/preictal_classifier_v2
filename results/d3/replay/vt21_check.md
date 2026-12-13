# VT-21 replay consistency (dataset recordings with saved frozen scores)

Generated 2026-12-13T10:24:24 by `scripts/check_replay.py`, seed 0.

The interface's thresholds and alarms (`src/preictal/ui/replay_data.py`) compared with the reported evaluation's own code (`scripts/d2_plus_alarms.py`, `fold_results`), fold by fold, for both alarm targets.

**Result: PASS.** 454 of 454 fold comparisons match exactly (36 patients).

## Totals against the reported results (30 min warning window)

| Scores | Target | Reported: seizures, warned, false alarms, hours | Interface | Match |
|---|---|---|---|---|
| chbmit_siena | ≤ 5 | 93, 14, 63, 476.0 | 93, 14, 63, 476.0 | yes |
| chbmit_siena | ≤ 1 | 93, 8, 24, 476.0 | 93, 8, 24, 476.0 | yes |
| seizeit2 | ≤ 5 | 134, 61, 158, 828.3 | 134, 61, 158, 828.3 | yes |
| seizeit2 | ≤ 1 | 134, 27, 59, 828.3 | 134, 27, 59, 828.3 | yes |

TUSZ has no personalized scores, so its replay is checked with the streaming engine (to come).
