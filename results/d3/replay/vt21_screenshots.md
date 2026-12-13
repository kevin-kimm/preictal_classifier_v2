# VT-21 replay screenshots

Generated 2026-12-13T10:24:25 by `scripts/replay_evidence.py`. Frozen design, seed 0, target ≤ 5 false alarms per 24 h; cursor 5 min before the patient's first warned seizure. Alarm-time comparison with the reported evaluation: `vt21_check.md`.

| Dataset | Patient | Cursor | Seizure | Warning time | EEG shown | Screenshot | Alarm log |
|---|---|---|---|---|---|---|---|
| CHB-MIT | chb20 | day 2 03:53:27 | day 2 03:58:27 | 13.5 min | yes (chbmit_v1.0.0/chb20/chb20_11.edf) | [vt21_chbmit_chb20.png](vt21_chbmit_chb20.png) | [vt21_chbmit_chb20_alarms.csv](vt21_chbmit_chb20_alarms.csv) |
| Siena | PN01 | day 2 07:48:17 | day 2 07:53:17 | 4.5 min | yes (siena_v1.0.0/PN01/PN01-1.edf) | [vt21_siena_PN01.png](vt21_siena_PN01.png) | [vt21_siena_PN01_alarms.csv](vt21_siena_PN01_alarms.csv) |
| SeizeIT2 (development) | sub-034 | 1:26:17 | 1:31:17 | 18.6 min | yes (seizeit2_v1.1.0/sub-034/ses-01/eeg/sub-034_ses-01_task-szMonitoring_run-01_eeg.edf) | [vt21_seizeit2_sub-034.png](vt21_seizeit2_sub-034.png) | [vt21_seizeit2_sub-034_alarms.csv](vt21_seizeit2_sub-034_alarms.csv) |

TUSZ (the third recording VT-21 names) has no personalized scores; it is replayed with the streaming engine.
