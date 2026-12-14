# Stream session: sub-001_ses-01_task-szMonitoring_run-03_eeg.edf

Started 2026-12-13T15:03:28 · dataset seizeit2 · model fold3 (threshold 0.586, target ≤ 5 false alarms per 24 h)

* Duration played: 0:47:58; baseline ended at 0:10:05; monitored 37.9 min
* Alarms: 0 (0 false), 0.00 per 10 min of monitoring
* Processing per window: median 6 ms, 99th percentile 10 ms (the step is 5,000 ms)

| Alarm time | Outcome | Warning time |
|---|---|---|
| – | no alarms | – |

| Seizure onset | Scored (after the baseline) | Warned | Warning time |
|---|---|---|---|
| 16:06:15 | yes | no | – |

Per-window log: `sub-001_ses-01_task-szMonitoring_run-03_eeg_target5_windows.csv`. Check it against the offline engine with `python scripts/check_stream.py --session results/d3/stream/sub-001_ses-01_task-szMonitoring_run-03_eeg_target5_session.json`.
