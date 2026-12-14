# Streaming model: scalp

Generated 2026-12-13T13:12:45 by `scripts/train_stream_model.py` in 536 s. Model file: `data/models/stream_scalp.pkl` (not in Git).

The frozen design's general part (feature set v2, 10 min context, personal baseline, gradient boosting, seed 0), trained on other people only. 37 patients in 5 groups; each group is streamed by the model trained on the other groups, and anyone else by the full model.

## Out of sample, scored as a stream

Each recording's first 10 min are its baseline; every later window is scored by the model that never saw that patient. This is a development check of the streaming setup, not a new test of the design.

* Mean per-patient AUROC (preictal vs normal EEG): **0.532** over 25 patients with preictal windows after the baseline (0.5 is chance).
* False alarms per 24 h at the ≤ 5 setting: 11.21 over 527 h of normal EEG.
* False alarms per 24 h at the ≤ 1 setting: 6.02 over 527 h of normal EEG.

## Thresholds (frozen alarm logic: 3 min average, 30 s above, 30 min refractory)

| Model | Trained on | ≤ 5 per 24 h | ≤ 1 per 24 h |
|---|---|---|---|
| fold0 | 29 patients | 0.926 | 0.968 |
| fold1 | 29 patients | 0.927 | 0.961 |
| fold2 | 30 patients | 0.927 | 0.967 |
| fold3 | 30 patients | 0.946 | 0.976 |
| fold4 | 30 patients | 0.926 | 0.961 |
| all | 37 patients | 0.973 | 0.993 |

## Groups

* fold0: chb02, chb04, chb05, chb11, chb13, chb16, chb18, chb20
* fold1: chb01, PN00, PN03, PN07, PN11, PN12, PN14, PN16
* fold2: chb09, chb10, chb14, chb15, chb22, chb24, PN01
* fold3: chb07, chb08, chb12, chb17, chb19, PN09, PN10
* fold4: chb03, chb06, chb23, PN05, PN06, PN13, PN17
