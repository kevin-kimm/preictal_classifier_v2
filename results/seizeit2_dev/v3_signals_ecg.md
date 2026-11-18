# v3 Phase A experiment 3: heart-rate features from the chest ECG

Generated 2026-11-18T05:12:05 · docs/evaluation_methods.md v1.34, Section 11.15 · `learning_curve_ecg.csv` paired with `learning_curve_arms.csv` over 103 steps after at least one learned seizure (SeizeIT2 development patients, seed 0).

## AUROC, paired step by step

| Model | Steps | With ECG | Without ECG | Higher with ECG | Wilcoxon p |
|---|---|---|---|---|---|
| Learning device | 31 | 0.604 | 0.606 | 18 of 31 | 0.854 |
| Never learns (secondary) | 31 | 0.472 | 0.454 | 15 of 31 | 0.839 |

## Alarms, fast schedule, learning device

| Features | Target | Seizures warned | False alarms / 24 h | Chance | p |
|---|---|---|---|---|---|
| EEG + ECG | ≤ 5 | 28/95 (29%) | 4.59 | 0.091 | 1.4e-08 |
| EEG only | ≤ 5 | 27/95 (28%) | 4.77 | 0.094 | 1.2e-07 |
| EEG + ECG | ≤ 1 | 20/95 (21%) | 2.74 | 0.055 | 2.1e-07 |
| EEG only | ≤ 1 | 17/95 (18%) | 2.47 | 0.050 | 4.7e-06 |

## Decision by the rule fixed in v1.34

1. Learning device AUROC higher with ECG (Wilcoxon p < 0.05): no (0.604 vs 0.606, p = 0.854).
2. With ECG, under fast at ≤ 5: false alarms at most 5 per 24 h and warnings better than chance (p < 0.05): yes (4.59 per 24 h, p = 1.4e-08).

**ECG heart-rate features are not adopted; the device keeps EEG features only.**
