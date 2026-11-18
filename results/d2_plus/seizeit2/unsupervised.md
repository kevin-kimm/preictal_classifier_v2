# Unsupervised test: does EEG change before seizures, with no labels?

Generated 2026-11-02T13:00:25 · seizeit2 · seeds [0, 1, 2, 3, 4] · docs/evaluation_methods.md v1.25, Section 14.6. Same patients, folds and test windows as the frozen design.

| Model | Patients | Mean AUROC | 95% CI | Patients above 0.5 |
|---|---|---|---|---|
| Learns normal EEG only (seizure times known, nothing about what precedes them) | 14 | 0.540 | 0.444–0.635 | 7 of 14 |
| Learns from all EEG (no labels at all) | 14 | 0.482 | 0.386–0.568 | 7 of 14 |
| Frozen design (supervised, same patients; from progress.jsonl) | 14 | 0.666 | | |

## Time course over the 4 h before seizures (seed 0)

Mean anomaly z-score per 5 min bin (per patient first, then across patients), against the same 4 h at the end of the held-out interictal stretch (shorter when that stretch is shorter). Both are windows the model never trained on, so compare the two curves with each other rather than with zero: unseen EEG always looks a little unusual. A rise towards the seizure that the control doesn't show would mean the EEG becomes unusual before seizures without anyone labelling it. Other seizures in the 4 h before a seizure also show up as peaks.

| Minutes before | Learns normal EEG only: before seizures | Learns from all EEG: before seizures | Learns normal EEG only: control | Learns from all EEG: control |
|---|---|---|---|---|
| 230–225 | +0.32 | +0.12 | +0.24 | +0.22 |
| 215–210 | +0.52 | +0.30 | +0.56 | +0.58 |
| 200–195 | +0.74 | +0.62 | +0.08 | +0.08 |
| 185–180 | +0.61 | +0.42 | +0.13 | +0.09 |
| 170–165 | +0.69 | +0.48 | +0.70 | +0.65 |
| 155–150 | +0.33 | +0.13 | +0.18 | +0.18 |
| 140–135 | +0.51 | +0.30 | +0.44 | +0.39 |
| 125–120 | +0.50 | +0.28 | +0.33 | +0.25 |
| 110–105 | +1.21 | +1.14 | +0.32 | +0.31 |
| 95–90 | +0.63 | +0.37 | +0.11 | +0.07 |
| 80–75 | +0.70 | +0.36 | +0.23 | +0.18 |
| 65–60 | +0.77 | +0.54 | +0.21 | +0.16 |
| 50–45 | +1.27 | +1.02 | +0.36 | +0.34 |
| 35–30 | +0.68 | +0.53 | +0.24 | +0.20 |
| 30–25 | +0.58 | +0.37 | +0.22 | +0.19 |
| 25–20 | +0.48 | +0.17 | +0.22 | +0.16 |
| 20–15 | +0.37 | +0.01 | +0.27 | +0.21 |
| 15–10 | +0.49 | +0.13 | +0.32 | +0.22 |
| 10–5 | +0.54 | +0.20 | +0.23 | +0.21 |
| 5–0 | +0.28 | +0.05 | +0.13 | +0.07 |

Figure: `results/d2_plus/seizeit2/unsupervised_timecourse.png`
