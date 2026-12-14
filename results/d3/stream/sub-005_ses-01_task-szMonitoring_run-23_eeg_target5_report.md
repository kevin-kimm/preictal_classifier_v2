# Stream session: sub-005_ses-01_task-szMonitoring_run-23_eeg.edf

Started 2026-12-13T15:03:59 · dataset seizeit2 · model fold0 (threshold 0.535, target ≤ 5 false alarms per 24 h)

* Duration played: 4:12:39; baseline ended at 0:10:05; monitored 242.6 min
* Alarms: 1 (1 false), 0.04 per 10 min of monitoring
* Processing per window: median 5 ms, 99th percentile 9 ms (the step is 5,000 ms)

| Alarm time | Outcome | Warning time |
|---|---|---|
| 2:07:00 | false alarm | – |

| Seizure onset | Scored (after the baseline) | Warned | Warning time |
|---|---|---|---|
| 8:16:53 | yes | no | – |

Per-window log: `sub-005_ses-01_task-szMonitoring_run-23_eeg_target5_windows.csv`. Check it against the offline engine with `python scripts/check_stream.py --session results/d3/stream/sub-005_ses-01_task-szMonitoring_run-23_eeg_target5_session.json`.
