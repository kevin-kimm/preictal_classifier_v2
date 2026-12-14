# Stream session: chb01_01.edf

Started 2026-12-13T13:14:38 · dataset chbmit · model fold1 (threshold 0.927, target ≤ 5 false alarms per 24 h)

* Duration played: 0:16:15; baseline ended at 0:10:05; monitored 6.2 min
* Alarms: 0 (0 false), 0.00 per 10 min of monitoring
* Processing per window: median 12 ms, 99th percentile 35 ms (the step is 5,000 ms)

| Alarm time | Outcome | Warning time |
|---|---|---|
| – | no alarms | – |

| Seizure onset | Scored (after the baseline) | Warned | Warning time |
|---|---|---|---|
| – | no annotated seizures | – | – |

Per-window log: `chb01_01_target5_windows.csv`. Check it against the offline engine with `python scripts/check_stream.py --session results/d3/stream/chb01_01_target5_session.json`.
