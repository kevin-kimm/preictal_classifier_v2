# Live-stream ranking: seizeit2, target ≤ 5 false alarms per 24 h

Streaming model `stream_wearable.pkl` (general part, each patient scored by a model that never saw them); every recording with an annotated seizure, streamed offline with a 10 min baseline. These are the streaming model's results, not the personalized design's.

| Patient | Recordings | Monitored | Seizures warned | False alarms (per 24 h) | Best demo recording |
|---|---|---|---|---|---|
| sub-070 | 2 | 11.1 h | 1 of 1 | 2 (4.3) | sub-070_ses-01_task-szMonitoring_run-12_eeg.edf (seizure at 4:57:44, warned 3.8 min ahead; 2 false alarms) |
| sub-020 | 1 | 20.5 h | 1 of 1 | 20 (23.4) | sub-020_ses-01_task-szMonitoring_run-05_eeg.edf (seizure at 7:07:13, warned 1.4 min ahead; 20 false alarms) |
| sub-005 | 2 | 11.6 h | 1 of 2 | 2 (4.1) | sub-005_ses-01_task-szMonitoring_run-22_eeg.edf (seizure at 1:43:49, warned 6.1 min ahead; 1 false alarms) |
| sub-050 | 1 | 13.8 h | 1 of 3 | 15 (26.2) | sub-050_ses-01_task-szMonitoring_run-05_eeg.edf (seizure at 7:00:35, warned 29.8 min ahead; 15 false alarms) |
| sub-103 | 7 | 88.4 h | 3 of 13 | 23 (6.2) | sub-103_ses-01_task-szMonitoring_run-04_eeg.edf (seizure at 1:03:38, warned 4.0 min ahead; 1 false alarms) |
| sub-073 | 26 | 121.2 h | 9 of 70 | 33 (6.5) | sub-073_ses-01_task-szMonitoring_run-36_eeg.edf (seizure at 3:40:07, warned 7.9 min ahead; 2 false alarms) |
| sub-001 | 4 | 57.2 h | 0 of 4 | 0 (0.0) | – |
| sub-002 | 7 | 73.3 h | 0 of 15 | 0 (0.0) | – |
| sub-009 | 1 | 3.3 h | 0 of 1 | 0 (0.0) | – |
| sub-029 | 2 | 36.9 h | 0 of 4 | 0 (0.0) | – |
| sub-033 | 1 | 2.8 h | 0 of 1 | 0 (0.0) | – |
| sub-034 | 7 | 56.7 h | 0 of 30 | 0 (0.0) | – |
| sub-074 | 7 | 33.8 h | 0 of 9 | 0 (0.0) | – |
| sub-083 | 1 | 0.8 h | 0 of 1 | 0 (0.0) | – |
| sub-085 | 3 | 1.4 h | 0 of 2 | 0 (0.0) | – |
| sub-086 | 4 | 2.6 h | 0 of 4 | 0 (0.0) | – |
| sub-090 | 4 | 2.9 h | 0 of 3 | 0 (0.0) | – |
| sub-100 | 2 | 13.5 h | 0 of 2 | 0 (0.0) | – |
| sub-065 | 2 | 18.4 h | 0 of 2 | 1 (1.3) | – |
| sub-067 | 1 | 11.7 h | 0 of 4 | 1 (2.1) | – |
| sub-057 | 1 | 8.7 h | 0 of 1 | 1 (2.8) | – |
| sub-113 | 5 | 82.9 h | 0 of 10 | 13 (3.8) | – |
| sub-112 | 4 | 42.8 h | 0 of 7 | 7 (3.9) | – |
| sub-053 | 2 | 18.1 h | 0 of 2 | 3 (4.0) | – |
| sub-118 | 2 | 9.6 h | 0 of 1 | 4 (10.0) | – |

Overall: 16 of 193 scored seizures warned. Per-recording results: `rank_seizeit2_target5.csv`.
