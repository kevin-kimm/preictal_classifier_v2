# Streaming model: wearable

Generated 2026-12-13T13:42:50 by `scripts/train_stream_model.py` in 1604 s. Model file: `data/models/stream_wearable.pkl` (not in Git).

The frozen design's general part (feature set v2, 10 min context, personal baseline, gradient boosting, seed 0), trained on other people only. 25 patients in 5 groups; each group is streamed by the model trained on the other groups, and anyone else by the full model.

## Out of sample, scored as a stream

Each recording's first 10 min are its baseline; every later window is scored by the model that never saw that patient. This is a development check of the streaming setup, not a new test of the design.

* Mean per-patient AUROC (preictal vs normal EEG): **0.507** over 24 patients with preictal windows after the baseline (0.5 is chance).
* False alarms per 24 h at the ≤ 5 setting: 4.56 over 1660 h of normal EEG.
* False alarms per 24 h at the ≤ 1 setting: 0.33 over 1660 h of normal EEG.

## Thresholds (frozen alarm logic: 3 min average, 30 s above, 30 min refractory)

| Model | Trained on | ≤ 5 per 24 h | ≤ 1 per 24 h |
|---|---|---|---|
| fold0 | 20 patients | 0.535 | 0.775 |
| fold1 | 20 patients | 0.426 | 0.737 |
| fold2 | 20 patients | 0.506 | 0.767 |
| fold3 | 20 patients | 0.586 | 0.834 |
| fold4 | 20 patients | 0.563 | 0.787 |
| all | 25 patients | 0.486 | 0.700 |

## Groups

* fold0: sub-005, sub-009, sub-067, sub-085, sub-090
* fold1: sub-020, sub-073, sub-086, sub-103, sub-113
* fold2: sub-033, sub-050, sub-053, sub-057, sub-070
* fold3: sub-001, sub-002, sub-034, sub-065, sub-083
* fold4: sub-029, sub-074, sub-100, sub-112, sub-118
