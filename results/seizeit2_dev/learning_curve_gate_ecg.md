# Continuous personalization, simulated forward in time (SeizeIT2 development patients)

Generated 2026-11-18T08:41:24 · seed 0 · 25 patients, 126 steps · docs/evaluation_methods.md v1.19. Each step is scored only on the time after it was trained.

| Seizures learned | Steps | AUROC, learning device | AUROC, general + baseline only | Warned (≤ 5 / 24 h), learning device | False alarms / 24 h | Warned, general only | False alarms / 24 h |
|---|---|---|---|---|---|---|---|
| 0 | 23 | 0.496 (0.42–0.58, n=19) | 0.496 (0.42–0.58, n=19) | 0.35 (n=23) | 9.14 | 0.35 (n=23) | 9.14 |
| 1 | 16 | 0.603 (0.40–0.82, n=9) | 0.548 (0.38–0.71, n=9) | 0.38 (n=13) | 11.83 | 0.31 (n=13) | 12.73 |
| 2 | 11 | 0.507 (0.25–0.78, n=5) | 0.224 (0.11–0.31, n=5) | 0.25 (n=8) | 5.70 | 0.00 (n=8) | 6.65 |
| 3 | 8 | 0.864 (0.81–0.91, n=3) | 0.484 (0.23–0.79, n=3) | 0.43 (n=7) | 5.70 | 0.14 (n=7) | 3.80 |
| 4 | 6 | 0.760 (0.76–0.76, n=1) | 0.385 (0.39–0.39, n=1) | 0.60 (n=5) | – | 0.20 (n=5) | – |
| 5+ | 62 | 0.570 (0.43–0.70, n=13) | 0.518 (0.40–0.63, n=13) | 0.42 (n=62) | 15.94 | 0.19 (n=62) | 5.50 |

## Fixed and adaptive thresholds, over all steps after at least one learned seizure

| Model | Threshold | Target | Seizures warned | False alarms / 24 h | Chance | p |
|---|---|---|---|---|---|---|
| learning device | fixed | ≤ 5 | 39/95 (0.41) | 12.89 | 0.235 | 0.00011 |
| learning device | fixed | ≤ 1 | 22/95 (0.23) | 7.15 | 0.138 | 0.0094 |
| learning device | adaptive | ≤ 5 | 37/95 (0.39) | 9.62 | 0.181 | 1.57e-06 |
| learning device | adaptive | ≤ 1 | 24/95 (0.25) | 6.27 | 0.122 | 0.00037 |
| never learns | fixed | ≤ 5 | 18/95 (0.19) | 8.39 | 0.160 | 0.253 |
| never learns | fixed | ≤ 1 | 10/95 (0.11) | 4.41 | 0.088 | 0.32 |
| never learns | adaptive | ≤ 5 | 18/95 (0.19) | 7.33 | 0.141 | 0.117 |
| never learns | adaptive | ≤ 1 | 9/95 (0.09) | 4.33 | 0.086 | 0.432 |

## v1.22 arms, over all steps after at least one learned seizure

Same models; only the threshold schedule differs. `strict24` and `fast_strict24` exist for the ≤ 5 setting only (they use the stricter of the ≤ 5 and ≤ 1 thresholds in the first 24 h after each retraining).

| Model | Arm | Target | Seizures warned | False alarms / 24 h | Chance | p |
|---|---|---|---|---|---|---|
| learning device | adaptive | ≤ 5 | 37/95 (0.39) | 9.62 | 0.181 | 1.57e-06 |
| learning device | fast | ≤ 5 | 28/95 (0.29) | 4.59 | 0.091 | 1.43e-08 |
| learning device | strict24 | ≤ 5 | 25/95 (0.26) | 6.53 | 0.127 | 0.00026 |
| learning device | fast_strict24 | ≤ 5 | 21/95 (0.22) | 3.09 | 0.062 | 3.14e-07 |
| learning device | fast_gate | ≤ 5 | 26/95 (0.27) | 4.33 | 0.086 | 7.77e-08 |
| learning device | fast_gate_recal | ≤ 5 | 26/95 (0.27) | 5.74 | 0.112 | 1.22e-05 |
| learning device | adaptive | ≤ 1 | 24/95 (0.25) | 6.27 | 0.122 | 0.00037 |
| learning device | fast | ≤ 1 | 20/95 (0.21) | 2.74 | 0.055 | 2.15e-07 |
| learning device | fast_gate | ≤ 1 | 18/95 (0.19) | 2.38 | 0.048 | 6.34e-07 |
| learning device | fast_gate_recal | ≤ 1 | 19/95 (0.20) | 2.91 | 0.059 | 2.4e-06 |
| never learns | adaptive | ≤ 5 | 18/95 (0.19) | 7.33 | 0.141 | 0.117 |
| never learns | fast | ≤ 5 | 18/95 (0.19) | 5.56 | 0.109 | 0.0139 |
| never learns | strict24 | ≤ 5 | 9/95 (0.09) | 4.86 | 0.096 | 0.567 |
| never learns | fast_strict24 | ≤ 5 | 11/95 (0.12) | 3.44 | 0.069 | 0.0631 |
| never learns | fast_gate | ≤ 5 | 16/95 (0.17) | 4.86 | 0.096 | 0.0186 |
| never learns | fast_gate_recal | ≤ 5 | 16/95 (0.17) | 6.27 | 0.122 | 0.114 |
| never learns | adaptive | ≤ 1 | 9/95 (0.09) | 4.33 | 0.086 | 0.432 |
| never learns | fast | ≤ 1 | 11/95 (0.12) | 2.91 | 0.059 | 0.0237 |
| never learns | fast_gate | ≤ 1 | 9/95 (0.09) | 2.47 | 0.050 | 0.0487 |
| never learns | fast_gate_recal | ≤ 1 | 9/95 (0.09) | 2.74 | 0.055 | 0.0799 |

## v1.34 movement gate, over steps after at least one learned seizure

Share of time gated (no alarm possible): normal EEG 12.0% (mean over 31 steps), 30 min before seizures 11.2% (103 steps). Steps without enough movement data for a gate level (no gating): 9 of 103. The arms fast_gate and fast_gate_recal are in the arms table above.

v1.34 ECG features: 5-minute heart-rate features present in 87% of scored windows (mean over 126 steps).
