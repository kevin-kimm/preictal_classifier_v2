# v3 development results

v3 is a personalized, adaptive algorithm (`docs/v3_scope.md`). It was developed after v2's final test. The SeizeIT2 lockbox has been used, so every result here is a **development result**, on CHB-MIT, Siena or the 25 SeizeIT2 development patients. None of them changes v2's reported results (`D2.md`). Each experiment was written into `docs/evaluation_methods.md`, with a decision rule, before it was run.

| Experiment | Evaluation methods | Status | Evidence |
|---|---|---|---|
| Adaptive alarm thresholds | v1.20, Section 11.10 | Improvement by the pre-set rule | `results/seizeit2_dev/learning_curve_adaptive.md` |
| Threshold schedules (Phase A, experiment 1) | v1.22 and v1.23, Section 11.12 | By the rule: `adaptive` kept; recorded deviation: `fast` to Phase B | `results/seizeit2_dev/learning_curve_arms.md` |
| Learning recipes (Phase A, experiment 2) | v1.23 and v1.24, Section 11.13 | 50% blend kept; patient-only becomes a Phase B secondary question | `results/seizeit2_dev/learning_curve_recipes.md` |
| False-alarm breakdown | v1.21, Section 11.11 | Reported | `results/seizeit2_dev/false_alarm_breakdown.md`, `alarm_log_breakdown.csv` |
| Heart-rate features from the chest ECG (Phase A experiment 3) | v1.34, Section 11.15 | By the rule: not adopted (EEG features only) | `results/seizeit2_dev/v3_signals_ecg.md`, `learning_curve_ecg.md`, `extra_signals_coverage.md` |
| Movement gating of alarms (Phase A experiment 4) | v1.34, Section 11.16 | By the rule: no gate adopted | `results/seizeit2_dev/v3_signals_gate.md`, `learning_curve_gate.md` |

## Findings

**F3-01. Adaptive thresholds cut false alarms by a quarter to a third, but not to target.** In the forward-in-time simulation, recalibrating the learning device's threshold every 6 h on recent confirmed-normal EEG lowered its false alarms from 13.8 to 10.2 per 24 h at the ≤ 5 target, while warning 35% of seizures instead of 38% (chance 19%, p = 0.0003). At the ≤ 1 target, false alarms fell from 9.2 to 6.0 per 24 h, and warnings went from no better than chance (23%, p = 0.09) to clearly better (24%, p = 0.0005). The never-learning model gained nothing. Both targets are still exceeded, so the breakdown (v1.21) looks for where the remaining false alarms come from.

**F3-02. Most remaining false alarms come in the first day after each retraining. Movement contributes, but less.** The simulation was rerun with alarm logging. It reproduced every earlier number exactly, and the 2,018 logged alarms matched its own counts in every configuration. Looking at the learning device's false alarms:

* **Time since retraining.** With adaptive thresholds at ≤ 5, the rates were 9.6 per 24 h in the 0–6 h after retraining, 12.3 at 6–24 h and 3.4 after 24 h. With fixed thresholds they were 9.6, 13.6 and 18.9. So recalibration fixed the long-term drift, but not the first day after each seizure, when the newly set threshold doesn't yet fit and recalibration must wait for 4 h of confirmed normal EEG. The higher rate at 5 or more learned seizures (12.1 per 24 h) is consistent with this, since frequent-seizure patients spend most of their time within a day of a seizure.
* **Patients.** Three patients produced 48% of the false alarms (adaptive, ≤ 5), but 13 patients had some, so they aren't confined to a few patients.
* **Movement.** 15–25% of the learning device's false alarms fell in the patient's most active 10% of time, judged by the wearable's accelerometer (fixed ≤ 5: 20%, p = 0.0001; adaptive ≤ 1: 21%, p = 0.007). EMG was slightly raised (14–18%), and the EEG-based muscle index was not (11–15%). The never-learning model's false alarms showed no such link.

The personal model seems to have partly learned movement-related patterns. Gating movement could therefore also cost true warnings. Removing every high-movement false alarm would cut them by only about a fifth, so the first-day problem comes first.

**F3-03. Hourly threshold recalibration halves false alarms and brings them under target, at a cost in warnings.** Recalibrating every hour on EEG at least 1 h old (`fast`), instead of every 6 h on EEG at least 4 h old, lowered the learning device's false alarms from 10.24 to 4.77 per 24 h at the ≤ 5 setting. That is the first schedule to meet the target in the forward-in-time simulation. It warned 28% of seizures instead of 35%, about 3 times chance against 1.8 times (p = 1.2×10⁻⁷). At the ≤ 1 setting it warned 18% at 2.47 per 24 h, 3.6 times chance. Adding a stricter first day after each seizure lowered false alarms further (2.91 per 24 h) but cost more warnings (19%).

By the pre-set rule (at most 5 percentage points fewer warnings), no arm qualified, so `adaptive` was retained. As a recorded deviation, `fast` was chosen for Phase B because it alone met the scope's false-alarm criterion (S2); see evaluation methods v1.23.

**F3-04. Per-patient models rank risk best but produce weaker alarms; the 50% blend stays.** At every step of the forward-in-time simulation, three recipes were trained on the same data.

* **AUROC.** Patient-only models had the highest AUROC: 0.676 against the blend's 0.624 on the same 28 steps, and 0.664 against 0.580 after 5 or more learned seizures. Neither difference was significant (p = 0.13 and 0.19). 75% personal weight scored about the same as 50% (0.631 against 0.606, p = 0.27).
* **Alarms** (`fast` schedule, ≤ 5). Patient-only models warned fewer seizures (16% against 28%) at fewer false alarms (3.4 against 4.8 per 24 h), and were less clearly better than chance (2.4 times against 3.0, p = 0.002 against 10⁻⁷).

A plausible reading: a model trained on one person's few hours ranks windows within a period well, but its scores are less stable from one period to the next, so thresholds carry over less well. The base data steadies them.

By the pre-set rule the 50% blend is kept. Because the AUROC trend favors per-patient models with more seizures, but 28 steps can't settle it, the comparison is pre-registered as a Phase B secondary question, where 100 patients give about four times the data.

**F3-05. Heart rate from the chest ECG adds nothing measurable; the device keeps EEG features only.** Five heart-rate features (heart rate over 30 s and 5 min, SDNN, RMSSD and LF/HF over 5 min) were extracted causally from all 538 development recordings (1.74 million windows). The 5-minute features were present in 87% of scored windows, so this isn't a missing-data result. Added to every model's inputs, with the same context and personal baseline as the EEG features:

* **AUROC.** The learning device scored 0.604 with ECG against 0.606 without it, over the same 31 steps, higher in 18 of 31 (Wilcoxon p = 0.85). The never-learning model: 0.472 against 0.454 (p = 0.84).
* **Alarms** (`fast` schedule). At ≤ 5, ECG warned 28 of 95 seizures at 4.59 false alarms per 24 h, against 27 at 4.77 without it. At ≤ 1: 20 at 2.74 against 17 at 2.47. Differences of one to three seizures are within noise on 95.

By the pre-set rule, which requires a significant AUROC gain, ECG features aren't adopted. Possible reasons, as listed in v1.34 before the run: the patients were in hospital and mostly in bed, heart-rate changes that start at onset can't count as warnings, and 31 scored steps give limited power. Heart rate could still matter in daily life, which these data can't show.

**F3-06. Movement gating cost about as many warnings as false alarms; no gate is adopted.** As the rule requires, the gate was tested on the model experiment 3 kept (EEG features only). Its `fast` arm reproduced `learning_curve_arms.csv` exactly at every step.

| Arm | Target | Seizures warned | False alarms / 24 h | Chance | Seizures lost vs `fast` |
|---|---|---|---|---|---|
| `fast` | ≤ 5 | 27/95 (28%) | 4.77 | 0.094 | – |
| `fast_gate` | ≤ 5 | 24/95 (25%) | 4.59 | 0.091 | 3 |
| `fast_gate_recal` | ≤ 5 | 24/95 (25%) | 5.83 | 0.114 | 3 |
| `fast` | ≤ 1 | 17/95 (18%) | 2.47 | 0.050 | – |
| `fast_gate` | ≤ 1 | 14/95 (15%) | 2.30 | 0.047 | 3 |
| `fast_gate_recal` | ≤ 1 | 14/95 (15%) | 2.83 | 0.057 | 3 |

* **Why it didn't help.** The gate blocked 12.0% of normal EEG and 11.2% of the 30 minutes before seizures (means over steps): movement was about as common before seizures as at other times. So it removed warnings at nearly the same rate as false alarms. 9 of 103 steps had too little movement data to set a gate level and weren't gated.
* **Smaller than F3-02 suggested.** F3-02 put an upper bound of about a fifth on the false alarms gating could remove; the gate removed 4%. One possible reason, not tested: a blocked alarm may only be delayed, firing once movement stops if the risk is still high. Checking this needs a rerun with alarm logging for the gated arms.
* **Re-tuning with the gate backfired.** Choosing thresholds with the gate in place lowered them, and false alarms rose above target on new data (5.83 per 24 h), another sign of the threshold drift seen in F3-02 and F3-03.

By the pre-set rule, neither gate arm qualifies (`fast_gate` cut false alarms by 4%, not the required 10%; `fast_gate_recal` missed the target), so no gate is adopted.

*Record:* a second gate run on the ECG model (`learning_curve_gate_ecg.md`) was made in parallel, before experiment 3 was decided, so as not to wait for it. Because ECG wasn't adopted, it plays no part in any decision. Its `fast` arm reproduced `learning_curve_ecg.csv` exactly.

**Phase A configuration after experiments 3 and 4:** unchanged. EEG features only, the 50% blend, the `fast` threshold schedule and no movement gate. Neither of the wearable's extra signals helped in the form tested.
