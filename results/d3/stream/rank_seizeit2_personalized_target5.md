# Live-stream ranking: seizeit2, target ≤ 5 false alarms per 24 h

Personalized streaming models (other patients + this person's EEG up to 4 h before each recording, baseline from that earlier normal EEG); recordings with no earlier seizure skipped.

| Patient | Recordings | Monitored | Seizures warned | False alarms (per 24 h) | Best demo recording |
|---|---|---|---|---|---|
| sub-034 | 5 | 44.6 h | 13 of 22 | 25 (13.5) | sub-034_ses-01_task-szMonitoring_run-07_eeg.edf (seizure at 13:19:54, warned 19.2 min ahead; 16 false alarms) |
| sub-073 | 25 | 122.9 h | 18 of 74 | 50 (9.8) | sub-073_ses-01_task-szMonitoring_run-51_eeg.edf (seizure at 0:16:17, warned 14.9 min ahead; 7 false alarms) |

Overall: 31 of 96 scored seizures warned. Per-recording results: `rank_seizeit2_personalized_target5.csv`.
