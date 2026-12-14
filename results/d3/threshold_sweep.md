# Alarm threshold trade-off (frozen design, development patients, seed 0)

Each fold's threshold is chosen on its own out-of-sample training scores for the target shown, as in the reported evaluation (`scripts/threshold_sweep.py`).

| Patients | Target (false alarms per 24 h) | Seizures warned | False alarms per 24 h | PPV | Median warning time |
|---|---|---|---|---|---|
| CHB-MIT and Siena | ≤ 0.5 | 8 of 93 (8.6%) | 1.16 | 0.258 | 4.6 min |
| CHB-MIT and Siena | ≤ 1 | 8 of 93 (8.6%) | 1.21 | 0.25 | 4.6 min |
| CHB-MIT and Siena | ≤ 2 | 8 of 93 (8.6%) | 1.81 | 0.182 | 4.6 min |
| CHB-MIT and Siena | ≤ 5 | 14 of 93 (15.1%) | 3.18 | 0.182 | 4.6 min |
| CHB-MIT and Siena | ≤ 10 | 26 of 93 (28.0%) | 7.76 | 0.144 | 15.0 min |
| CHB-MIT and Siena | ≤ 20 | 41 of 93 (44.1%) | 15.88 | 0.115 | 4.6 min |
| SeizeIT2 development | ≤ 0.5 | 21 of 134 (15.7%) | 1.3 | 0.318 | 11.4 min |
| SeizeIT2 development | ≤ 1 | 27 of 134 (20.1%) | 1.71 | 0.314 | 5.4 min |
| SeizeIT2 development | ≤ 2 | 38 of 134 (28.4%) | 2.29 | 0.325 | 6.5 min |
| SeizeIT2 development | ≤ 5 | 61 of 134 (45.5%) | 4.58 | 0.279 | 5.6 min |
| SeizeIT2 development | ≤ 10 | 76 of 134 (56.7%) | 8.26 | 0.211 | 4.6 min |
| SeizeIT2 development | ≤ 20 | 87 of 134 (64.9%) | 17.41 | 0.126 | 4.5 min |
