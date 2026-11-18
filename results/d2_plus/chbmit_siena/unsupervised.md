# Unsupervised test: does EEG change before seizures, with no labels?

Generated 2026-11-02T12:53:42 · chbmit_siena · seeds [0, 1, 2, 3, 4] · docs/evaluation_methods.md v1.25, Section 14.6. Same patients, folds and test windows as the frozen design.

| Model | Patients | Mean AUROC | 95% CI | Patients above 0.5 |
|---|---|---|---|---|
| Learns normal EEG only (seizure times known, nothing about what precedes them) | 22 | 0.609 | 0.517–0.699 | 16 of 22 |
| Learns from all EEG (no labels at all) | 22 | 0.561 | 0.482–0.634 | 14 of 22 |
| Frozen design (supervised, same patients; from progress.jsonl) | 22 | 0.705 | | |

## Time course over the 4 h before seizures (seed 0)

Mean anomaly z-score per 5 min bin (per patient first, then across patients), against the same 4 h at the end of the held-out interictal stretch (shorter when that stretch is shorter). Both are windows the model never trained on, so compare the two curves with each other rather than with zero: unseen EEG always looks a little unusual. A rise towards the seizure that the control doesn't show would mean the EEG becomes unusual before seizures without anyone labelling it. Other seizures in the 4 h before a seizure also show up as peaks.

| Minutes before | Learns normal EEG only: before seizures | Learns from all EEG: before seizures | Learns normal EEG only: control | Learns from all EEG: control |
|---|---|---|---|---|
| 230–225 | +0.68 | +0.25 | +0.62 | +0.54 |
| 215–210 | +0.84 | +0.45 | +0.39 | +0.20 |
| 200–195 | +0.81 | +0.42 | +0.56 | +0.37 |
| 185–180 | +0.84 | +0.41 | +0.56 | +0.32 |
| 170–165 | +0.94 | +0.37 | +0.53 | +0.32 |
| 155–150 | +1.21 | +0.70 | +0.47 | +0.31 |
| 140–135 | +1.20 | +0.52 | +0.49 | +0.33 |
| 125–120 | +1.55 | +1.21 | +0.63 | +0.50 |
| 110–105 | +1.41 | +0.93 | +0.75 | +0.63 |
| 95–90 | +1.19 | +0.76 | +0.48 | +0.27 |
| 80–75 | +1.36 | +0.83 | +0.56 | +0.37 |
| 65–60 | +1.44 | +0.97 | +0.97 | +0.78 |
| 50–45 | +1.45 | +1.16 | +0.86 | +0.65 |
| 35–30 | +1.69 | +1.31 | +0.73 | +0.54 |
| 30–25 | +1.72 | +1.37 | +0.69 | +0.47 |
| 25–20 | +1.52 | +1.20 | +0.53 | +0.32 |
| 20–15 | +1.37 | +1.05 | +0.46 | +0.26 |
| 15–10 | +1.36 | +0.94 | +0.59 | +0.39 |
| 10–5 | +1.36 | +0.97 | +0.60 | +0.37 |
| 5–0 | +1.27 | +0.82 | +0.69 | +0.45 |

Figure: `results/d2_plus/chbmit_siena/unsupervised_timecourse.png`
