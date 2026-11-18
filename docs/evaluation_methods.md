# Evaluation Methods

| Doc | Version | Written |
|---|---|---|---|
| EVM-001 | 1.34 | v1.0 before any model was trained; v1.1 and v1.2 after D1, before any D2 result / v1.3 after a one seed D2 preview / v1.4 after the full D2 run / v1.5 after the personalized variants / v1.6 while the v1.5 test was running, before any v1.6 result / v1.7 before the lockbox audit / v1.8 and v1.9 after it / v1.10 before the final development round / v1.11 before splitting SeizeIT2 / v1.12 during the final development round / v1.13 freezes the design / v1.14 ... / v1.15 adds the sensitivity analysis and SeizeIT2 adapter details / v1.16 the dry run and lockbox commands / v1.17 fixes the lockbox protocol before the lockbox is opened / v1.18 records the lockbox AUROC result and changes the alarm part before any alarm result was seen / v1.19 adds the continuous personalization simulation before running it / v1.20 starts v3 development with adaptive thresholds / v1.21 records that result and adds the false alarm breakdown / v1.22 adopts the v3 scope and adds the first Phase A experiment / v1.23 records its result, a recorded deviation, and Phase A experiment 2 / v1.24 records experiment 2's result and a Phase B secondary question / v1.25 adds the D2 improvement round after the D1 feedback, before any of its results / v1.26 adds two challengers before any challenger result / v1.27 sets the challengers' seeds and run order from the measured run time, before any challenger result / v1.28 defers the unfinished per-patient-length challenger and fixes the D2.1 decision and lockbox protocol before the last challenger's result / v1.29 records the `slow` result and runs the combination step / v1.30 records the D2.1 choice and its lockbox AUROC result / v1.31 records D2.1's lockbox alarm result and the model-explanation figures / v1.32 adds the annotation and artifact audit before running it / v1.33 records its result and the development alarm and warning-window results / v1.34 adds v3 Phase A experiments 3 (ECG) and 4 (movement gating) before running them (see Section 13) |

This document fixes how models are trained, tuned and scored for Deliverables 1 and 2. It adds detail to the verification plan (tag `vtp-1.0`) and doesn't change any of its pass/fail criteria. It is committed before any model is trained so the Git history shows these choices came first. Anything changed after results are seen goes in the version history (Section 11).

## 1. What each dataset is used for

| Dataset | D1 training | D1 test patients | False alarm testing |
|---|---|---|---|
| CHB-MIT | All 23 subjects | 21 eligible | Yes, through the cross patient folds |
| Siena | All 14 subjects | 4 eligible | Yes, through the cross patient folds |
| TUSZ | No (Section 6) | None: no eligible seizures (D1 finding F-13) | Yes: all interictal time, 1,052.8 h from 675 patients |
| Mental arithmetic | No | None | Yes: 2.4 h, a task-state check only (finding F-03) |
| TUAR | No | None | Artifact tests in D3 (VT-26) |

Eligible test patients are defined in the verification plan: at least one eligible seizure and at least 1 h of interictal data. Subjects who aren't eligible test patients are still used for training.

## 2. Windows and labels

30 s windows every 5 s, each labeled by its end time (`configs/default.yaml`, label report VT-07). Training uses preictal, ictal and interictal windows. Excluded windows are never used for training, but they are scored when evaluating alarms, because false alarms during excluded time still count (plan, Section 3).

## 3. Cross validation

Leave one patient out over the 25 eligible test patients (decision D-6: 25 is under the threshold of 40). Patients are grouped by subject, so chb01 and chb21 are always on the same side of a split.

In each fold:

1. The test patient is held out completely.
2. From the remaining subjects, 20% of those who are themselves eligible test patients (rounded to the nearest whole number, at least 2) form the inner validation set, drawn with the fold's seed. They need both preictal and interictal data for thresholds to be meaningful.
3. The model is trained on all other remaining CHB-MIT and Siena subjects.
4. The threshold is chosen on the inner validation set (Section 7).
5. Only then is the test patient scored.

## 4. Seeds

Seeds 0, 1, 2, 3 and 4 (plan, Section 4). The seed sets the inner validation draw and the model's random state. Every result is reported for all five seeds as mean and no seed is dropped or replaced.

## 5. The D1 baseline model

The D1 model is fully specified here and is not tuned, so no choice can be influenced by test results. Richer options are D2 experiments (Section 10).

**Features, per derivation, per window.** Power spectrum by Welch's method (2 s Hann segments, 50% overlap), then:

| Feature | Count |
|---|---|
| Log absolute band power: delta 0.5–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–45 Hz | 5 |
| Relative band power (each band over 0.5–45 Hz) | 5 |
| Log line length, log variance | 2 |
| Hjorth mobility and complexity | 2 |
| Spectral edge frequency (90% of 0.5–45 Hz power) | 1 |

**Montage agnostic pooling.** Each of the 15 features is summarized across the derivations present in that window by its mean, standard deviation, minimum and maximum, which gives 60 numbers whatever the number of channels. Absent derivations are ignored. The number of present derivations is deliberately not a feature, because it would reveal which dataset a window came from.

**Normalization.** None per patient in D1. Per patient normalization is a D2 experiment.

**Classifier.** scikit learn `HistGradientBoostingClassifier` with default settings and `random_state` set to the seed. It has three classes: preictal, ictal and interictal. The risk score is the predicted probability of preictal.

**Sample weights.** Each class gets the same total weight, and within a class, each subject counts equally. So a patient with many hours of EEG doesn't outweigh a patient with few.

## 6. Why TUSZ is not in D1 training

TUSZ has no usable preictal data (finding F-13), so in training it would add only interictal examples, about 64% of all interictal time. TUSZ recordings also differ systematically from CHB-MIT and Siena: a different hospital and different equipment, more routine daytime clinic EEG, and missing channels in 625 recordings. A model could then learn "looks like a TUSZ recording, so no seizure coming", which is a fingerprint of the dataset rather than a sign of an approaching seizure. That shortcut says nothing about the CHB-MIT and Siena test patients and can distort what the model learns.

Without TUSZ, every training subject contributes both preictal and interictal EEG from the same equipment, so the only consistent difference between the classes within a patient is how close a seizure is. TUSZ is used instead as the main false alarm test in D1, and adding its interictal EEG to training is a D2 experiment (Section 10).

## 7. Thresholds and D1 alarm logic

**Alarm logic (D1).** An alarm is raised when the risk score is at or above the threshold, with no smoothing, after which no new alarm is raised for 30 min (plan, Section 3).

**Threshold (plan, Section 4).** 1,000 evenly spaced candidates from 0 to 1 are tried on the inner validation patients. The chosen threshold is the lowest one whose false alarm rate on those patients is at most 10 per 24 h. False alarms are counted over all time outside preictal and ictal periods, as the plan defines.

## 8. Metrics

As defined in the plan, Section 3.

* **Primary:** the mean of per patient AUROC (preictal vs interictal windows) across the 25 test patients, each patient counting equally. The AUROC of all test windows pooled is reported alongside it.
* **Three class results:** the confusion matrix and macro F1.
* **Alarms:** event sensitivity, false alarms per 24 h, time in warning, warning time (including the share of true alarms at least 30 s before onset), and comparison with a random predictor at the same false alarm rate.

Intervals are 95% bootstrap intervals over patients (1,000 resamples, seed 0).

## 9. False alarm test sets

For TUSZ and mental arithmetic, a "full" model is trained on all CHB-MIT and Siena subjects for each seed, with an inner validation draw for its threshold as in Section 3. It scores every TUSZ interictal window and every mental arithmetic window, and false alarms per 24 h are reported for each dataset, plus the spread across TUSZ patients.

## 10. D2 experiments, fixed in advance

**Reference baseline (added in v1.1).** Every AUROC from D2 on is reported next to a clock only model: a logistic regression on the sine and cosine of the time of day, trained on the same training patients' preictal and interictal windows and tested on the same folds. In D1 it scored 0.697, higher than the EEG model (D1 finding F-18), so it is the bar a useful EEG model has to beat.

Candidates are tried one at a time, in this order. Each is kept only if it improves the mean inner validation AUROC across folds, test patients are never used to choose.

1. **Per patient normalization:** each feature scaled by that recording's median and interquartile range over the preceding 30 min. It uses past data only, so it would work live. Moved first in v1.1, because D1 showed risk scores sitting at very different levels for different patients (F-19).
2. **Context length:** 0, 2, 5 or 10 min of preceding windows, summarized by the mean and slope of each feature over that time.
3. **Time of day features (added in v1.1):** the sine and cosine of the clock time, which a live device would know. Part of the time of day effect may reflect when hospitals recorded rather than biology, so results are also reported without these features. TUSZ start times are anonymized, so if TUSZ is also kept (item 4), its windows get missing time features, and the dataset check in item 4 is repeated.
4. **TUSZ interictal in training:** on or off, with each patient weighted equally. As a check, I'll also report how well a model can tell which dataset a window came from.
5. **Model family:** gradient boosting (D1) or a small neural network on the per channel features with the same channel pooling. The network is specified in advance and not tuned (v1.3):
   * **Architecture.** Each derivation's 15 features pass through a shared layer (15→32, ReLU, 32→32, ReLU). The result is pooled over the derivations present by mean and max, and joined with the setup's other features (context and time of day), each with a flag for when it is missing. Then a layer of 64 (ReLU, dropout 0.2) leads to the 3 classes.
   * **Training.** Weighted cross entropy with the same sample weights as D1, AdamW (learning rate 0.001, weight decay 0.0001), batches of 1,024, 6 epochs, and seeded initialization and shuffling.
   * **Normalization.** When normalization is on, the same causal 30 min rule is applied to each channel's features before pooling.
   * **Implementation.** NumPy (`src/preictal/models/nn.py`), so runs are exactly reproducible; its gradients are checked numerically in `tests/test_nn.py`.
6. **Alarm smoothing and persistence:** risk averaged over 1, 6, 12 or 36 windows, and required to stay above threshold for 1, 3 or 6 windows. Chosen to give the highest inner-validation sensitivity with at most 5 false alarms per 24 h.

**How choices are made (v1.2).** Choices are made separately for each test patient's fold, which is stricter than choosing one setup from the average over all folds. An average over folds would include the test patient's own data, because every patient is an inner validation patient in some other folds.

* **Comparing candidates.** In each fold, every candidate is trained on that fold's training patients and scored on its inner validation patients (mean per patient AUROC), averaged over the five seeds.
* **Keeping a candidate.** A candidate is kept only if it beats the current setup, ties keep the current setup.
* **Using the choice.** The setup chosen for a fold is used only for that fold's test patient. A setup is also chosen the same way on all patients (inner draw as in Section 9), for the false alarm sets and the final model.
* **Selection fits.** To keep run time reasonable, selection fits use every third window (15 s apart; overlapping windows are highly redundant). This was every second window in v1.2, changed in v1.3 after the one seed preview took 106 min. Final models use all windows.

**Implementation details (v1.2).**

* **Normalization and context.** Both use the windows ending in the preceding 30 min (normalization) or 2, 5 or 10 min (context) on the same timeline, so they continue across consecutive files. They are computed on the 60 pooled features.
* **Normalization limits.** Normalization needs at least 12 windows (1 min) of history and uses an interquartile-range floor of 0.001. Context slopes are per minute, and missing values are skipped.
* **Time-of-day features.** Only CHB-MIT and Siena recordings placed on a timeline have real clock times. All other windows get missing time features.
* **TUSZ patient split.** TUSZ patients are split in half with seed 0. Only half A can be used for training, with interictal windows taken 30 s apart. Half B is used only for false alarm testing, so that test always stays on unseen patients.
* **Alarm step.** Smoothing and persistence are chosen per fold by mean inner validation sensitivity over the seeds, and the threshold is set per seed. The threshold search uses the same 1,000 candidates but a binary search, because it runs many more times than in D1. This assumes the false alarm rate doesn't rise with the threshold, which holds closely but not exactly with a refractory period.
* **False-alarm sets and the time of day (v1.3).** TUSZ and mental arithmetic have no real clock time. If the setup chosen on all patients uses time of day features, a model with the same setup minus those features is trained, with its own threshold and the same alarm smoothing and persistence, and that model is scored on these sets. Otherwise, a missing time can simply switch alarms off, as happened in the preview (0.00 false alarms per 24 h).

D2 is compared with D1 on the same folds and seeds (VT-15), using D1's per patient AUROC for the same seeds. As a robustness check, D2 is also evaluated without the seizures whose annotations were corrected or questioned (D1 findings F-06 and F-08).

## 11. Patient specific test (added in v1.3)

This test is a characterization. It doesn't replace or change VT-11 or VT-15, and it has no pass/fail threshold. It asks how well the same pipeline predicts seizures when it has seen the patient before, which is how a wearable would realistically be used.

* **Patients.** CHB-MIT and Siena patients with at least two eligible seizures and at least 1 h of interictal EEG.
* **Folds.** Leave one eligible seizure out at a time (`src/preictal/evaluation/patient_specific.py`).
  * *Test:* that seizure's preictal windows, plus one of n equal chunks of the patient's interictal windows in time order, where n is the number of eligible seizures.
  * *Training:* all other preictal, ictal and interictal windows of the same patient, except anything within 4 h of the held out seizure's onset and anything within 5 min of the held out interictal chunk.
* **Model.** The D1 model and features, unchanged, with the D1 sample weights, and seeds 0 to 4.
* **Metrics.**
  * *Per patient:* AUROC over all of the patient's test windows pooled across folds, averaged over seeds.
  * *Overall:* the mean over patients, with a 95% bootstrap interval.
  * *Comparisons:* a patient-specific clock only model trained on exactly the same windows, and the same patients' cross patient D1 and D2 results.

### 11.1 Personalized variants (added in v1.4)

This is also a characterization, with no pass/fail threshold. It uses the same 22 patients, the same folds and buffers, and seeds 0 to 4, so every variant is scored on exactly the same test windows as the patient specific test. Settings are fixed in advance and not tuned (`scripts/run_personalized.py`):

* **This patient only, EEG + time of day:** the D1 features plus the sine and cosine of the time of day.
* **This patient only, EEG + 10 min context + time of day:** as above, plus the 10 min context of the D1 features (mean and slope). 10 min was the context length D2 chose most often.
* **Other patients only, EEG + time of day:** trained on every other CHB-MIT and Siena patient, never on this one, this is D2's setup chosen on all patients. It is trained once per patient and seed, and scored on each fold's test windows.
* **Other patients + this patient, EEG + time of day:** the same, plus this patient's training windows for the fold. Within each class, the patient's own windows carry half of the total weight, and the other patients share the other half as in D1.

Other patients' windows are taken 30 s apart (non overlapping) to keep the run time reasonable; the patient's own windows are all used. Results are reported as the mean per-patient AUROC with a 95% bootstrap interval. They are compared with the patient specific EEG and clock-only results, using paired Wilcoxon tests and the number of patients where each variant is higher.

Two risks are stated in advance. With only a few seizures per patient, a patient only model may learn the clock times of the training seizures rather than a daily pattern, so the time of day variants could do worse, not better. And a model trained partly on other patients may lean on the time of day pattern that works across patients.

### 11.2 Alarm-level test of the personalized designs (added in v1.5)

This is a characterization, with no pass/fail threshold. It measures what share of seizures the personalized designs would warn about, and how many false alarms they would raise, when the alarm threshold is chosen from each patient's training data only (`scripts/run_personalized_alarms.py`). It uses the same patients, folds, buffers and seeds as Sections 11 and 11.1.

* **Variants:**
  * other patients only, EEG + time of day;
  * other patients + this patient, EEG + time of day;
  * this patient only, EEG + 10 min context + time of day.
* **Threshold.** Within each fold, the training data's interictal windows are split into 3 chunks in time order. Each chunk is scored by a model trained on the rest of the fold's training data, excluding anything within 5 min of the chunk. For the other patients only model, which never sees this patient, the training windows are simply scored. The threshold is the lowest of 1,000 candidates, found by binary search, whose false alarm rate on these out-of-sample scores is at most the target. The targets are 5 per 24 h (the D2 target) and 1 per 24 h.
* **Alarm settings.** Fixed to the D2 settings chosen on all patients: risk averaged over 36 windows, above threshold for 6 windows in a row, and a 30 min refractory period.
* **Warned seizures.** The held-out seizure's timeline is scored from 35 min to 5 s before onset, which gives smoothing 5 min to warm up. The seizure counts as warned if an alarm falls 5 s to 30 min before onset.
* **False alarms.** Every alarm on the held-out interictal chunk is a false alarm, and the rate is false alarms over that chunk's hours.
* **Reporting.** Sensitivity, false alarms per 24 h and the chance comparison are pooled over patients for each seed and averaged over seeds. The report also gives the number of patients with at least one seizure warned, and per-patient results.

### 11.3 Feature set v2 and a personal baseline (added in v1.6)

This is a characterization, with no pass/fail threshold. It uses the same patients, folds, buffers and seeds as Section 11.1, and settings fixed in advance (`scripts/run_personalized.py --feature-set v2`).

* **Feature set v2** (`src/preictal/features/build_features.py`, version `d2-v2`):
  * *Per derivation:* D1's 15 features plus 4 more: spectral entropy, peak frequency, log(theta/alpha) and log((delta+theta)/(alpha+beta)), pooled by mean, standard deviation, minimum and maximum as in D1 (76).
  * *Connectivity (12):* for 1–40, 4–8 and 13–30 Hz (causal 4th-order Butterworth filters, with 10 s of warm-up where the recording allows), the correlation matrix of the present derivations over each window gives four numbers. They are the mean absolute correlation, the largest eigenvalue as a fraction of the number of channels, the normalized entropy of the eigenvalues, and the mean absolute correlation between left-right homologous derivations.
  * *In total:* 88 EEG features, plus the time of day. Extracted with `scripts/extract_features.py --feature-set v2` into `data/processed/features_v2/`; the v1 features are unchanged.
* **Personal baseline.** Each patient's EEG features (not the time of day) are scaled by the median and interquartile range of their own interictal windows (floor 0.001). For the test patient, only the fold's training interictal windows are used; other patients use all their interictal windows. It needs no seizures, so a device could learn it from its wearer's first days of normal EEG.
* **Variants.** Other patients only, and other patients + this patient (half the weight), each with feature set v2 and each without and with the personal baseline: four results.
* **Without the time of day (added in v1.8).** The lockbox audit (Section 12) found that SeizeIT2's EEG files all start at 00:00:00, so its clock times are anonymized and the design tested there can't use the time of day. The two personal-baseline variants are therefore also run without time-of-day features (`--no-clock`), so their performance on CHB-MIT and Siena is known before the design is frozen. Each is compared per patient with the same design using feature set v1 (Section 11.1), by Wilcoxon test and the number of patients where it is higher.
* **Risks stated in advance:**
  * more features give the patient-specific part more room to overfit a few seizures;
  * scaling to a baseline may remove differences between states (for example sleep and wake) that carry information;
  * with 22 patients, real gains of a few hundredths may not be distinguishable from noise.

### 11.4 Final development round (added in v1.10)

CHB-MIT and Siena now serve as the development set and SeizeIT2 as the sealed test set (Section 12). This round picks the design to freeze.

* **Base design:** other patients + this patient, feature set v2, personal baseline, no time of day (AUROC 0.681 in Section 11.3). It doesn't use the time of day because SeizeIT2 can't.
* **Four challengers,** each changing one thing (`scripts/run_personalized.py`):
  1. a 10 min context: the mean and slope of each feature over the preceding 10 min, scaled by the personal baseline like the other features;
  2. a 30 min context;
  3. a personal share of 0.75, so the patient's own windows carry three quarters of each class's weight;
  4. more cautious trees: minimum leaf size 200, at most 15 leaves per tree, L2 regularization 1.0.
* **Evaluation.** Same 22 patients, folds, buffers and seeds as Section 11.1. Each challenger is compared per patient with the base design.
* **Selection rule, fixed now.** The design to freeze is the base design, unless a challenger's mean AUROC is at least 0.01 higher; if several are, the highest. Combinations of challengers aren't tested, to keep the number of choices small. The choice is made on these 22 patients, so the chosen design's score here is slightly optimistic; the lockbox gives the unbiased estimate.
* **Challenger 5 (added in v1.12): training with a 1-hour gap.** This is the base design with every training window labeled using a 1 h interictal gap instead of 4 h (`--train-gap-h 1`), so EEG 1–4 h from a seizure is used as normal for training. That covers the patient's and the other patients' training windows, and the windows used for the personal baseline. Testing is unchanged: the held-out interictal chunks are the 4 h interictal windows, nothing within 4 h of the held-out seizure is trained on, and the same 22 patients are tested. The aim is more training data, especially from Siena, without making the test easier.
* **Combination step (v1.12).** If two or more challengers qualify, the two best are combined in one more run, and the design frozen is the highest-scoring among the qualifying challengers and that combination. This step was added after challengers 1–3 were seen (10 min context 0.700 qualifies; 30 min context 0.654 and personal share 0.75 at 0.688 don't), and before the results of challengers 4 and 5.

### 11.5 Frozen design (v1.13, 2026-09-30)

**Selection.** The rule in Section 11.4 was applied to the final development round (base design 0.681):

| Challenger | Mean AUROC | Beat the base in |
|---|---|---|
| 10 min context | 0.700 | 11 of 22 |
| 30 min context | 0.654 | 12 of 22 |
| personal share 0.75 | 0.688 | 15 of 22 |
| more cautious trees | 0.677 | 11 of 22 |
| trained with a 1 h gap | 0.684 | 11 of 22 |

Only the 10 min context is at least 0.01 above the base, so there is no combination step. The frozen design is the base design with 10 min context. Its development score, AUROC 0.700 (95% CI 0.630–0.768) on 22 patients, is optimistic, because it was chosen on those patients. It improved only 11 of 22 patients, so the gain may not hold on new data.

**The frozen design.** Nothing below may change after this point.

* **Labels:** as in the verification plan.
  * *Before seizure:* 30 min to 5 s before onset.
  * *Normal:* at least 4 h from any seizure.
  * *Seizure grouping:* seizures less than 30 min apart form one event.
  * *Eligibility:* an event is eligible if at least 90% of its preictal period is recorded.
  * *Windows:* 30 s long, every 5 s.
* **Features:** feature set v2 (Section 11.3: 76 pooled per-derivation features and 12 connectivity features), plus the mean and slope over the preceding 10 min of each (Section 10), giving 264 columns. No time of day.
* **Personal baseline:** every column minus its median, divided by its interquartile range (floor 0.001), over reference windows. For the person being predicted, the references are their own interictal training windows; each model uses only the windows it was trained on. For other patients, the references are all their interictal windows.
* **Model:** scikit-learn `HistGradientBoostingClassifier` with default settings and `random_state` equal to the seed. Three classes; the risk is the probability of preictal.
* **Training data:**
  * *Other patients:* their preictal, ictal and interictal windows, taken 30 s apart, weighted as in D1 (each class equal, each patient equal within a class).
  * *The person:* their own training windows, which carry half of each class's weight.
* **Alarms:**
  * *Rules:* the risk averaged over 36 windows (3 min), above threshold for 6 windows in a row (30 s), then a 30 min refractory period.
  * *Threshold:* the lowest of 1,000 candidates (binary search) whose false alarm rate is at most the target (5 and 1 per 24 h). It is measured on out-of-sample scores of the person's own training interictal windows: 3 chunks, each scored by a model trained without it and with a 5 min gap around it.
* **Personalized evaluation (Section 11):**
  * *Folds:* leave one eligible seizure out at a time; the test is that seizure's preictal windows and one of n interictal chunks.
  * *Buffers:* nothing within 4 h of the held-out seizure, or within 5 min of the held-out chunk, is used for training.
  * *Patients:* those with at least 2 eligible seizures and at least 1 h of interictal windows.
  * *Seeds:* 0 to 4.

**Applying it to SeizeIT2 (the lockbox).**

* **Channels:** the behind-the-ear EEG channels present (`BTEleft SD`, `BTEright SD`, `CROSStop SD`), resampled to 256 Hz where a file uses another rate (erratum, v1.21: the text said "from 250 Hz", but files can already be at 256 Hz; the code resamples from each file's own rate), are the "derivations". Features are pooled over the channels present. For connectivity, `BTEleft SD` and `BTEright SD` form the left-right homologous pair when both are present.
* **Seizures:** annotation rows whose `eventType` starts with `sz` are seizures (onset and duration from the file). Other rows are ignored.
* **Timeline:** clock times are anonymized, so each patient's files are placed back to back in run-number order. Distances used for the 4 h normal-EEG rule are measured on this timeline; real breaks between files can only make true distances longer, so normal EEG stays at least 4 h from any seizure. Preictal windows come only from the same file as their seizure, and the 90% rule is applied within that file.
* **Other patients** for the general part are all other SeizeIT2 patients (development and lockbox), never the test patient. Everything else is as above.
* **What may still change:** only technical adapter code (loading, channel mapping, the timeline rule above), written and checked on the 25 development patients. The design does not change, and lockbox data is not used before the lockbox run.

**Planned next, in this order:**

1. **Alarm-level test of the frozen design on CHB-MIT and Siena** (`scripts/run_personalized_alarms.py --frozen`), with the same folds and targets as Section 11.2. It uses seeds 0 and 1 only, because each seed takes several hours with 264 features and the seed changes little (D2's spread across seeds was ±0.007).
2. **1 h sensitivity analysis** on CHB-MIT and Siena: the frozen design with every label, for training and testing, using a 1 h gap, on the patients eligible under that definition.
3. **SeizeIT2 adapter,** built and checked on the 25 development patients, including how many seizures have their preictal period inside their own file.
4. **The lockbox run,** once, on the 100 lockbox patients.

**Erratum (v1.14, 2026-09-30).** While writing a plotting script after the freeze, it turned out that the list of left-right homologous pairs in feature set v2 spells the frontopolar derivations "FP1"/"FP2", while the derivation names are "Fp1"/"Fp2". Those two pairs (Fp1-F7/Fp2-F8 and Fp1-F3/Fp2-F4) never matched. So the homologous-correlation connectivity feature (1 of the 4 connectivity measures, in each of the 3 bands) was computed from the other 6 pairs, in every v2 result. The frozen design is kept exactly as it was developed and evaluated, so the lockbox runs the same code. The behaviour is documented in the code and pinned by a test. For SeizeIT2, the homologous pair is specified separately (`BTEleft SD` with `BTEright SD`) and is unaffected.

### 11.6 After the freeze: sensitivity analysis and the SeizeIT2 adapter (v1.15)

Neither changes the frozen design.

**1 h sensitivity analysis.** This is the frozen design (general + personal, feature set v2, personal baseline, 10 min context, no time of day) with every window, for training and testing, labeled using a 1 h interictal gap (`scripts/run_personalized.py --test-gap-h 1`).

* **Patients:** those with at least 2 eligible seizures and 1 h of interictal windows under 1 h labels.
* **Buffer:** the buffer around the held-out seizure is 1 h, the same as the gap; the 5 min buffer around the held-out interictal chunk is unchanged.
* **Seeds:** 0 to 4. The result is the mean per-patient AUROC.
* **Comparison:** per patient with the frozen design's 4 h result (`personalized_dev_ctx10`), for the patients in both.
* **Reporting:** alongside the 4 h results, never instead of them.

**SeizeIT2 adapter** (`src/preictal/data/seizeit2.py`, `scripts/extract_seizeit2.py`, tested in `tests/test_seizeit2.py`). These are technical details of the rules in Section 11.5:

* **Files:** each subject's `ses-*/eeg/*_eeg.edf` files are ordered by session and run number from the file names, and the seizures are read from the matching `_events.tsv`.
* **Signals:** the channels are matched by exact label and converted to µV using the EDF physical units. They are resampled from each file's own rate to 256 Hz (unchanged if it is already 256 Hz) with the same polyphase resampler as the other datasets, read in 1 h pieces with 2 s of padding and 10 s of filter warm-up, as in feature set v2. A channel that's absent is left out of pooling, as elsewhere.
* **Features:** the feature version is `d2-v2-bte`. Features go to `data/processed/features_seizeit2/`, with timeline keys `seizeit2|sub-XXX`.
* **Lockbox guard:** the extraction script refuses lockbox patients unless it is given `--lockbox-run` and the `freeze-v1.13` Git tag exists.
* **Development patients:** a feasibility report (`results/seizeit2_dev/feasibility.md`) counts, per development patient, seizures, eligible events, preictal and interictal hours, and whether the patient qualifies for the personalized test.
* **Next, a dry run:** the frozen design is run on the development patients only, as a check that the full pipeline works on SeizeIT2. Its general part uses the other development patients. It is reported as development, never as the lockbox result.

**Development feasibility (2026-09-30).** The 25 development patients have 538 EEG files. They contain 204 seizures in 169 events, of which 154 are eligible, with the preictal period inside the seizure's own file. There are 76.7 h of preictal and 1,719.9 h of interictal windows. 16 of the 25 patients qualify for the personalized test.

**Dry run and lockbox commands (v1.16).** `scripts/run_personalized.py` and `scripts/run_personalized_alarms.py` take `--dataset seizeit2 --group development`. This runs the frozen design (general + personal, feature set v2, personal baseline, 10 min context, no time of day, plus the frozen alarm settings) on the development patients, with the general part trained on the other development patients.

* **The dry run** uses seed 0 only. It checks that the pipeline works end to end and measures run time; its numbers are reported as development results.
* **For the lockbox run,** the same commands take `--group lockbox --lockbox-run`, which the scripts refuse without the `freeze-v1.13` tag. The general part is trained on all other SeizeIT2 patients.
* **Lockbox seeds:** the seeds for the lockbox run will be fixed from the dry run's measured run time, and written here before the lockbox run, never after seeing lockbox results.

**Dry run (2026-09-30, development patients, seed 0).** 14 patients qualified.

* **AUROC:** the frozen design scored 0.669 (95% CI 0.585–0.743), against 0.516 (0.409–0.602) for other patients only. Adding the patient's own data helped in 13 of 14 patients.
* **Alarms, target ≤ 5 per 24 h:** the frozen design warned 46% of seizures at 4.58 false alarms per 24 h (chance 9%).
* **Alarms, target ≤ 1 per 24 h:** it warned 20% at 1.71 per 24 h (chance 3.5%).
* **Other patients only:** alarms were at chance level.

The alarm part took about 2.3 h.

### 11.7 Lockbox protocol (v1.17, fixed before the lockbox is opened)

* **Seeds:** seed 0 only, for both the AUROC part and the alarm part. Scaled from the dry run, the lockbox (about 60 or more qualifying patients, with all 125 patients in the training pool) takes about 12–15 h per seed for the AUROC part and about 2 days per seed for the alarm part. Seeds have changed results by about ±0.007 throughout.
* **Runner:** `scripts/run_seizeit2.py`. It does the same computations as the dry-run scripts, restructured to fit in memory: context is computed one patient at a time, and only the other patients' training rows are kept. It saves progress after every patient, so an interrupted run resumes.
* **Check before opening the lockbox:** `--check` reruns chosen development patients and must report identical results to the dry run ("CHECK PASSED") before the lockbox is opened.
* **Order:**
  1. extract the lockbox features (`scripts/extract_seizeit2.py --group lockbox --lockbox-run`);
  2. the AUROC part;
  3. the alarm part.
* **Reporting:** results are reported whatever they are, with nothing changed after seeing them. The protocol commit is tagged `lockbox-protocol-v1.17` before the lockbox is opened.

### 11.8 Lockbox AUROC result, the check, and the alarm part (v1.18, 2026-10-02)

**AUROC part (seed 0), completed 2026-10-01.** 67 lockbox patients qualified, and 62 had at least one usable fold.

* **The frozen design:** mean per-patient AUROC 0.621 (95% CI 0.564–0.671).
* **Other patients only:** 0.547 (0.510–0.583).
* **Adding the patient's own data** helped in 38 of 62 patients.

These are the lockbox AUROC results and are reported as they are.

**The equivalence check.** Two things differ from v1.17's plan:

* **The check came after the AUROC part.** It was run after the lockbox AUROC part, not before the lockbox was opened.
* **The first attempt compared nothing.** The patient IDs were passed as one shell argument (zsh doesn't split `$SUBS`), so no patient qualified, but the runner still printed "CHECK PASSED". That was a bug. The runner now splits the IDs and fails if any given patient doesn't qualify, or if nothing is compared.

The real check, on development patients sub-001 and sub-002, reproduced all 12 dry-run results exactly (both parts), confirming that the lockbox runner computes the same as the dry-run scripts.

**Alarm part.** After 10 h it had finished 3 of 62 patients (about 3.3 h each), so all 62 would take about 8 more days on the laptop. The protocol is therefore changed as follows, decided before anyone looked at the 3 finished alarm results:

* the alarm part runs on **20 patients drawn at random** (seed 0, `--subset 20`) from the 62 scored in the AUROC part, using only their IDs;
* any of the 3 finished patients that are drawn are kept; the others are left out of the report;
* the method is otherwise unchanged, and the report lists the 20 patients.

### 11.9 Continuous personalization, simulated forward in time (v1.19)

This is a characterization. It asks how prediction improves as a device keeps learning its wearer. The frozen recipe is re-run as a device would run it, strictly forward in time, on the 25 SeizeIT2 development patients (seed 0; `scripts/run_learning_curve.py`, step logic in `src/preictal/evaluation/learning_curve.py` and tested in `tests/test_learning_curve.py`).

* **Calibration (step 0).** This is the first 6 h of recording, or up to 30 min before the first eligible seizure if that comes sooner. It must be at least 1 h, otherwise there is no step 0. The personal baseline comes from all non-ictal windows in it, which the device assumes are normal. The device then predicts with the general model until the first seizure.
* **Retraining (step k).** The device retrains 1 h after the onset of the k-th eligible seizure, using only what it could know by then:
  * preictal and ictal windows of seizures that have already happened;
  * interictal windows ending at least 4 h before the retraining time, since only then can they be confirmed as normal.

  The personal baseline comes from those interictal windows. The model is the frozen recipe: other patients plus this patient's windows with half of each class's weight, feature set v2, 10 min context, no time of day.
* **General part.** It is trained on the other development patients only, so the lockbox patients aren't used and run time stays at a few hours.
* **Scoring.** Each step is scored from its retraining time until the next eligible seizure, never on anything it was trained on.
  * *AUROC:* that seizure's preictal windows against the interictal windows in between.
  * *Alarms:* the frozen settings (36-window smoothing, persistence 6, 30 min refractory, targets 5 and 1 per 24 h). The threshold comes from what the device knew: at step 0, and for the comparison model, from its own training-period windows; for the learning device, from 3 inner chunks of its interictal training windows, as frozen. The next seizure counts as warned if an alarm falls 5 s to 30 min before it.
* **Comparison.** At every step, the general model with the same updated personal baseline, which never learns seizures, is scored too.
* **Reporting.** Results are given by the number of seizures learned (0, 1, 2, 3, 4, 5 or more): mean AUROC over steps with a 95% bootstrap interval, alarms pooled, and a learning-curve figure.
  * *Skipped steps:* a step is skipped when the next seizure comes before retraining; steps with no interictal windows in their test period have no AUROC.
* **Interpretation.** Later points come only from patients with many seizures, so they describe those patients, not everyone.
* **When it runs:** after the lockbox alarm part has finished.

### 11.10 v3 development: adaptive alarm thresholds (v1.20)

**Status of v3.** The SeizeIT2 lockbox has been used for v2's final test, so it can no longer give an untouched estimate. Every v3 result is a development result, labeled that way, and none of them changes v2's reported results. A fresh final test for v3 would need new data.

**Why adaptive thresholds.** The main failure in the lockbox and in the forward-in-time simulation was that false alarms exceeded their targets: 5.8 per 24 h against 5 on the lockbox, and 13.8 in the simulation. A threshold set once, at retraining, doesn't follow the wearer's changing EEG.

**Method.** This uses the simulation of Section 11.9 (`scripts/run_learning_curve.py --adaptive --tag _adaptive`), with the same models, seed 0 and patients. Each step's alarms are evaluated twice:

* **Fixed:** the threshold set at retraining, as in v1.19.
* **Adaptive:** the threshold is recalibrated every 6 h after retraining, with the same rule as at retraining (the lowest of 1,000 candidates with a false-alarm rate at most the target). It is recalibrated on the model's scores for the wearer's recent confirmed-normal EEG:
  * *Which EEG:* interictal windows from the 24 h ending 4 h before recalibration, and only after the last retraining, so the model was never trained on them.
  * *Minimum:* if there are fewer than 2 h of them, the previous threshold is kept.
  * *Before the first recalibration,* the threshold from retraining is used.

Both models (the learning device and the never-learning comparison) and both targets (5 and 1 per 24 h) are evaluated. The AUROC results are recomputed and must match the v1.19 run exactly, which checks that the run is reproducible.

**Decision rule, fixed in advance.** The primary comparison is the learning device at the ≤ 5 target, over all steps after at least one learned seizure. Adaptive thresholds count as an improvement if:

* the false-alarm rate is closer to the target than with the fixed threshold (or at or below it), and
* the share of seizures warned still beats chance (p < 0.05).

The ≤ 1 target and the never-learning model are reported as secondary results.

**Result (2026-10-03).** The AUROC results and the fixed-threshold alarms reproduced the v1.19 run exactly. Over the 95 seizures after at least one learned seizure, for the learning device:

| Thresholds | Target | Warned | False alarms per 24 h | Chance | p |
|---|---|---|---|---|---|
| Fixed | ≤ 5 | 36/95 (38%) | 13.77 | 0.249 | 0.0034 |
| Adaptive | ≤ 5 | 33/95 (35%) | 10.24 | 0.192 | 0.00026 |
| Fixed | ≤ 1 | 22/95 (23%) | 9.18 | 0.174 | 0.091 |
| Adaptive | ≤ 1 | 23/95 (24%) | 6.00 | 0.117 | 0.00052 |

**Decision.** By the decision rule, adaptive thresholds count as an improvement: false alarms came closer to the target (10.24 against 13.77, target 5) while warnings still beat chance. The never-learning model gained nothing (16% against 14% warned, both at chance). False alarms remain well above both targets.

### 11.11 v3 development: false-alarm breakdown (v1.21)

**Status.** This is a diagnostic, not a verification test. It describes where false alarms come from in the forward-in-time simulation (Sections 11.9 and 11.10), and changes no model, threshold or alarm rule. Any change it motivates needs its own written plan, added to this document before it is run.

**What is logged.** The simulation is rerun with `--adaptive --log-alarms --tag _breakdown` (same seed, same models; its counts must equal the earlier run's). Every alarm is written to `results/seizeit2_dev/alarm_log_breakdown.csv`: true and false alarms, under fixed and adaptive thresholds, for both models and both targets (≤ 5 and ≤ 1 per 24 h). For each alarm it records:

* **Learning stage:** hours since monitoring started, seizures learned so far, hours since the last retraining, and hours since the last threshold recalibration.
* **Patient:** the subject ID, the file and the time within it, to see whether a few patients produce most of the false alarms.
* **Signal quality** in the 5 min before the alarm, computed afterwards by `scripts/breakdown_false_alarms.py`:
  * *movement:* the variability of the accelerometer magnitude, from SeizeIT2's `mov` recording of the same run;
  * *muscle:* the EMG RMS above 20 Hz, from the `emg` recording;
  * *EEG muscle index:* 30–45 Hz power on the behind-the-ear channels, which is always available.

  The `mov` and `emg` files are assumed to share the EEG file's start and timing (the same run). A measure that can't be read is left out and counted.
* **Clock time:** not available, since SeizeIT2's times are anonymized (F2-14).

**What is reported.**

1. False alarms per 24 h by learning stage (1, 2, 3, 4, or 5 or more seizures learned) and by time since retraining (0–6 h, 6–24 h, more than 24 h).
2. The share of false alarms from the 3 patients with the most, and per-patient false-alarm rates.
3. For each measure, the share of false alarms during high activity, meaning above the same patient's 90th percentile in 150 randomly sampled normal-EEG windows (seed 0). That compares with the 10% expected by chance (one-sided binomial test).
4. All of the above side by side for fixed and adaptive thresholds, with a check that the logged false alarms equal the simulation's own counts.

**Candidate follow-up experiments.** Each needs its own amendment and decision rule before it is run:

* **Warm-up:** no personal-model alarms until a minimum amount of confirmed-normal EEG has been seen, with a stricter threshold until then.
* **Artifact gating:** windows with high movement or muscle activity can't contribute to an alarm.
* **Stricter persistence:** a longer time above threshold before an alarm fires, reported with its cost in warned seizures.
* **Personal time prior:** a record of when this person's own seizures occur, combined with the EEG risk score. CHB-MIT and Siena only, since SeizeIT2 has no clock. It must be compared against a personal clock-only model.

All results are reported as seizures warned at ≤ 1 and ≤ 5 false alarms per 24 h, against random alarms at the same rate, and labeled as v3 development results.

### 11.12 v3 scope, and Phase A experiment 1: threshold schedules (v1.22)

**Scope.** v3 is a personalized, adaptive algorithm (`docs/v3_scope.md`). Its success criteria (S1 to S3) and data plan are fixed there, before any v3 evaluation on held-out patients:

* *Phase A:* tune on the 25 SeizeIT2 development patients;
* *Phase B:* evaluate once on the other 100.

**Why this experiment.** The breakdown (F3-02) found that, with adaptive thresholds, the remaining false alarms concentrate in the first 24 h after each retraining (9.6 and 12.3 per 24 h, against 3.4 later). Recalibration can't act sooner because it waits for 4 h of confirmed normal EEG, then needs 2 h of it.

**Method.** This uses the simulation of Section 11.9 (`scripts/run_learning_curve.py --adaptive --arms --tag _arms`), with the same models, seed 0 and the 25 development patients. Four threshold schedules are evaluated on the same models:

* **`adaptive`:** as in v1.20 (every 6 h; interictal windows ending at least 4 h before; at least 2 h of them; the last 24 h). It must reproduce the v1.20 numbers.
* **`fast`:** recalibrate every 1 h on any non-seizure windows (interictal or excluded) recorded since retraining that ended at least 1 h before (at most the last 24 h, at least 1 h of them), with the same threshold rule. One hour after its end, a window can no longer be preictal for an upcoming seizure. If preictal-like EEG slips in, the threshold only gets stricter.
* **`strict24`** (≤ 5 setting only): `adaptive`, but for the first 24 h after each retraining it uses the stricter (higher) of that step's ≤ 5 and ≤ 1 thresholds.
* **`fast_strict24`** (≤ 5 setting only): the same, built on `fast`.

**Decision rule, fixed in advance.** For the learning device at the ≤ 5 setting, over steps after at least one learned seizure, the chosen schedule is the arm with the lowest observed false-alarm rate, among the arms whose:

* warned share beats chance (one-sided binomial, p < 0.05), and
* warned share is no more than 5 percentage points below `adaptive`'s.

If no other arm qualifies, `adaptive` is kept. The chosen schedule becomes part of the configuration taken to Phase B.

**Result of experiment 1 (2026-10-04).** The `adaptive` arm reproduced the v1.20 numbers exactly. For the learning device, over the 95 seizures after at least one learned seizure:

| Arm | Target | Warned | False alarms per 24 h | Chance | p |
|---|---|---|---|---|---|
| `adaptive` | ≤ 5 | 33/95 (35%) | 10.24 | 0.192 | 0.00026 |
| `fast` | ≤ 5 | 27/95 (28%) | 4.77 | 0.094 | 1.2×10⁻⁷ |
| `strict24` | ≤ 5 | 23/95 (24%) | 6.62 | 0.129 | 0.0018 |
| `fast_strict24` | ≤ 5 | 18/95 (19%) | 2.91 | 0.059 | 9.7×10⁻⁶ |
| `adaptive` | ≤ 1 | 23/95 (24%) | 6.00 | 0.117 | 0.00052 |
| `fast` | ≤ 1 | 17/95 (18%) | 2.47 | 0.050 | 4.7×10⁻⁶ |

The never-learning model stayed at chance under every schedule.

**Decision by the rule.** No arm qualified: every alternative lost more than 5 percentage points of warned seizures (`fast` lost 6.3). So by the rule as written, `adaptive` is retained, and that is the rule's recorded outcome.

**Recorded deviation (decided by Kevin Kim on 2026-10-04, after seeing these results).** The configuration taken to Phase B uses `fast`, not `adaptive`. The reasons:

1. **It meets the scope's own criterion.** The v3 scope's success criteria, fixed before this experiment, put false alarms at most 5 per 24 h first (S2). `fast` is the only arm that met S2 (4.77), and it kept the most warnings among those below 5.
2. **The margin was arbitrary.** The 5-point margin was an arbitrary choice that conflicts with S2.
3. **Phase B stays fair.** Phase B's 100 patients played no part in this choice, so it remains a fair held-out test of the chosen configuration.

Both outcomes are reported, and the deviation is listed among the threats to validity.

### 11.13 Phase A experiment 2: learning recipes (v1.23)

**Question.** Does a learning device do better with more, or only, of the wearer's own data than with the current 50% blend, and from which learning stage? D2 found the 50% blend ahead of patient-only models across patients (0.700 against 0.662), while 75% personal weight improved the most patients (15 of 22).

**Method.** This uses the simulation of Section 11.9 (`scripts/run_learning_curve.py --adaptive --arms --recipes --tag _recipes`), with seed 0 and the 25 development patients. At every step it trains three learning recipes on the same training windows:

* **`personal`:** the current blend, base data plus this patient at 50% of each class's weight. It must reproduce earlier runs.
* **`personal75`:** the same blend at 75%.
* **`patient_only`:** this patient's windows only, with balanced class weights. It can't be trained without both preictal and interictal training windows, and such steps are left out of its comparisons.

Each recipe uses the same personal baseline and the same threshold procedures, with inner models trained by the same recipe. Alarms are reported under `fast` (the primary schedule from now on) and `adaptive`.

**Decision rule, fixed in advance.** The comparisons are paired against `personal`, over steps after at least one learned seizure where both are scored.

1. **Full replacement.** A recipe replaces `personal` if:
   * its AUROC is higher (Wilcoxon signed-rank, p < 0.05), and
   * under `fast` at the ≤ 5 setting, its observed false alarms are at most 5 per 24 h and its warnings beat chance (p < 0.05).

   If both recipes qualify, the one with the larger mean AUROC difference is chosen.
2. **Switch point.** If neither qualifies overall, but a recipe meets the same conditions within the "3–4" or "5 or more" learned-seizure stages (judged on steps at or beyond that stage), the device switches to it from the earliest such stage, using `personal` before then.
3. **Otherwise,** `personal` is kept.

Several comparisons are made here, and Phase B tests the final configuration.

**Implementation note (2026-10-04, before any result).** The first run stopped at the first patient-only model. Some patients lack a channel pair, so some columns have no values in their own data, and the installed scikit-learn version fails on such columns. Patient-only models (including their inner models) therefore train and predict without columns that have fewer than two distinct values in their training windows (`ColumnSubsetModel`, tested). Those columns carry no information for that model. The blended recipes are unchanged.

The second run finished all 25 patients and saved every step's results to `learning_curve_recipes.csv`, but its report step then stopped: it expected a patient-only result at every step, and patient-only models can't be trained at steps without both preictal and interictal training windows. The report code now treats those steps as missing, as the plan specifies, and the report was rebuilt from the saved results with `--summarize-only`, without rerunning anything.

**Result of experiment 2 (2026-10-05).** The `personal` recipe reproduced every earlier number exactly. Over steps after at least one learned seizure:

| Recipe | AUROC, paired with `personal` | Higher in | p | `fast`, ≤ 5: warned | False alarms per 24 h | p (chance) |
|---|---|---|---|---|---|---|
| `personal` | – | – | – | 27/95 (28%) | 4.77 | 1.2×10⁻⁷ |
| `personal75` | 0.631 against 0.606 | 18 of 31 | 0.27 | 26/95 (27%) | 4.50 | 1.7×10⁻⁷ |
| `patient_only` | 0.676 against 0.624 | 18 of 28 | 0.13 | 15/95 (16%) | 3.36 | 0.0017 |

After 5 or more learned seizures, `patient_only` scored 0.664 against 0.580 (9 of 13, p = 0.19), and `personal75` 0.618 against 0.580 (9 of 13, p = 0.13).

**Decision by the rule.** Neither recipe's AUROC advantage reached p < 0.05, overall or at any stage, so `personal` (the 50% blend) is kept, with no switch point.

**Phase B secondary question, added now, before Phase B.** Phase B will also train `patient_only` models alongside the configuration under test, and report, without affecting the configuration or its pass/fail:

* the paired AUROC of `patient_only` against `personal`, over steps after 5 or more learned seizures and over all steps after at least 1;
* the alarms of both under `fast`.

### 11.14 D2 improvement round (v1.25)

See Section 14, at the end of this document, after the version history.

### 11.15 Phase A experiment 3: heart-rate features from the chest ECG (v1.34, written before it is run)

**Question.** Does the wearer's heart rate help the learning device predict seizures? Heart rate often rises in the minutes before and at the start of focal seizures, and SeizeIT2 records a chest ECG alongside the behind-the-ear EEG. This is experiment 5 of the v3 scope (`docs/v3_scope.md`, Section 6); it is run third because it was asked for first after experiments 1 and 2.

**Data.** The 25 SeizeIT2 development patients only. The 100 lockbox patients are Phase B's held-out patients and aren't read: the extraction script refuses them.

**Features** (`src/preictal/features/ecg.py`, version `ecg-v1`; extracted by `scripts/extract_seizeit2_extra.py`). Every number for a window uses only ECG up to that window's end, and a beat counts only once the 0.27 s after it have been seen.

* **Beats:** causal 5–20 Hz band-pass, squared first difference, 150 ms moving average; a beat is a local maximum at least 0.27 s after the previous one and above 30% of the median of the maxima of the 8 preceding seconds. This doesn't depend on the ECG's polarity.
* **Intervals:** RR intervals of 0.27–2.0 s, within 25% of the median of the previous 9 kept intervals. Two intervals in a row that agree with each other start a new level, so a real rise in heart rate isn't discarded as artifact.
* **Five features:** mean heart rate over the last 30 s and over the last 5 min, SDNN and RMSSD over the last 5 min, and log10 LF/HF (0.04–0.15 Hz over 0.15–0.4 Hz) of the 5-minute interval series resampled at 4 Hz.
* **Missing values:** the 30 s feature needs clean intervals covering at least half of its 30 s, and the 5-minute features at least 80% of the 5 minutes. Runs without an ECG file (about 3%) are missing throughout. The model handles missing values natively.

**Method.** The simulation of Section 11.9 with the current Phase A configuration (50% blend, `fast` as the primary schedule), seed 0: `python scripts/run_learning_curve.py --adaptive --arms --extra ecg --tag _ecg`. The five features are appended to every model's inputs, for the other patients and the wearer alike, and get the same 10 min context (mean and slope) and personal baseline as the EEG features (15 more columns). Nothing else changes. The run is paired step by step with `learning_curve_arms.csv`; `scripts/compare_v3_signals.py --experiment ecg` stops if the two runs didn't score exactly the same steps and test windows.

**Decision rule, fixed in advance.** Over steps after at least one learned seizure where both are scored, ECG features are adopted if both hold:

1. the learning device's AUROC is higher with them (Wilcoxon signed-rank, p < 0.05); and
2. with them, under `fast` at the ≤ 5 setting, false alarms are at most 5 per 24 h and warnings beat chance (p < 0.05).

Otherwise the device keeps EEG features only. Reported whatever the result: the never-learning model with and without ECG, the ≤ 1 setting, and ECG coverage (`results/seizeit2_dev/extra_signals_coverage.md`).

**Implementation note (2026-11-17, before any result).** The extraction finished for all 538 development recordings, but both runs stopped while loading: the SeizeIT2 feature folder also holds the lockbox patients' EEG features (from the D2 lockbox run), and the new loader asked for ECG and movement files for every recording in it. The loader now reads them only for the development patients the simulation uses; lockbox recordings are never read and stay empty (tested). Nothing about the method changes.

**Known limits.** The patients were in hospital, mostly in bed, so their heart rate varies less than in daily life. Heart-rate changes that start at seizure onset can't help, because warnings must come at least 5 s before onset. 31 scored steps give limited power, which is why Phase B, with about four times the data, is the deciding test.

### 11.16 Phase A experiment 4: movement gating of alarms (v1.34, written before it is run)

**Question.** F3-02 found the learning device's false alarms about twice as likely in the wearer's most active 10% of time. Does stopping alarms while the wearer moves a lot cut false alarms enough to be worth the warnings it costs? This is experiment 2 of the v3 scope. It runs after experiment 3, on the model experiment 3 keeps.

**Movement index** (`src/preictal/alarm/gating.py`, version `move-v1`). F3-02's definition, so the experiment tests the effect F3-02 found: for each window end, log10 of the standard deviation of the acceleration magnitude over the 5 minutes ending there, from the movement file's first three accelerometer channels. At least 60 s of accelerometer data are needed, otherwise it is missing.

**Gate.**

* **Level:** the 90th percentile of the movement index over the windows the device knows are normal EEG at that step (step 0: its calibration windows; later steps: the training interictal windows, at least 4 h before retraining). It needs at least 1 h of such windows with movement data; otherwise that step isn't gated. The level is fixed for the step.
* **Effect:** where the index is above the level, no alarm can be raised and the persistence count starts over (the threshold is infinite there). Missing movement data never gates.

**Arms,** all on the same models and scores (`python scripts/run_learning_curve.py --adaptive --arms --movement-gate --tag _gate`, plus `--extra ecg` if experiment 3 adopts it):

* **`fast`:** the reference, unchanged. It must reproduce the reference run (`learning_curve_arms.csv`, or `learning_curve_ecg.csv` if ECG is adopted) exactly; `scripts/compare_v3_signals.py --experiment gate` stops otherwise.
* **`fast_gate`:** `fast`'s thresholds, with the gate applied to alarms only. It shows what suppression alone does.
* **`fast_gate_recal`:** the gate also applies whenever a threshold is chosen (the first one, from the inner folds, and every hourly recalibration), so the device aims for the same false-alarm target with the gate in place, which can lower its thresholds and recover warnings.

**Decision rule, fixed in advance** (learning device, ≤ 5 setting, steps after at least one learned seizure). A gate arm qualifies if all hold:

1. its false alarms are at most 5 per 24 h and its warnings beat chance (p < 0.05);
2. it warns at most 5 percentage points fewer seizures than `fast` (the bar of Section 11.12); and
3. either its false alarms are at least 10% lower than `fast`'s, or it warns more seizures than `fast` with no more false alarms.

If both arms qualify, the one warning more seizures is adopted (then the one with fewer false alarms). If neither does, no gate is adopted. Reported whatever the result: the ≤ 1 setting, how many seizures `fast` warned that the gate lost, and the share of time gated, in normal EEG and in the 30 minutes before seizures.

Experiments 3 and 4 add more comparisons on the same 25 patients; Phase B tests the final configuration once.

## 12. Lockbox: SeizeIT2 (added in v1.7)

SeizeIT2 v1.1.0 (OpenNeuro ds005873, CC0 licence) was downloaded on 2026-09-28 into `data/raw/seizeit2_v1.1.0/`: 24,877 files, 117.2 GiB. It has 125 patients with focal epilepsy, behind-the-ear EEG and other wearable signals. It is kept sealed until the final design is frozen, so it can give one unbiased test of that design.

**Allowed before the design is frozen:**

* file counts and sizes;
* `dataset_description.json` and `CHANGES`, to confirm the version;
* the blind feasibility audit (`scripts/audit_seizeit2.py`). It reads only file listings, EDF headers (channel names, sampling rates, durations and start times), and the column names and event categories of the annotation files. It reports seizure numbers only as totals across the whole dataset. Its report, `results/lockbox/seizeit2_feasibility.md`, is committed as a record of what was looked at.
* since v1.8, the recording start times in the BIDS `scans.tsv` files and the gaps between consecutive EEG recordings. This is recording timing only, nothing about seizures, and it decides whether recordings can be placed on one timeline.
* since v1.9, the `dateTime` and `recordingDuration` columns of the annotation files. They are used only if every row of a file carries the same `dateTime`, which makes it the recording's start time rather than an event's. Otherwise they are counted and not used, and no time is printed. Only totals, and the gaps between consecutive recordings, are reported.

**What the first audit found (2026-09-28).**

* **Coverage:** 125 subjects and 11,009 EDF files, all readable. EEG is in 2,850 files (11,626 h) with behind-the-ear channels `BTEleft SD`, `BTEright SD` and `CROSStop SD`, plus ECG, EMG and movement recordings.
* **Clock times:** every EEG file starts at 00:00:00.
* **Seizures:** 883 in total; 97 subjects have at least two.
* **Recording timing (second run, v1.8):** there are no `scans.tsv` files. All 2,850 annotation files have the columns onset, duration, eventType, lateralization, localization, vigilance, confidence, channels, dateTime and recordingDuration.

**Not allowed before the design is frozen:** reading or plotting EEG samples, computing features, looking at any seizure timing or at any per-patient seizure information, or running any model on the data.

**Development and lockbox split (v1.11).** Before anything beyond the audit is looked at, SeizeIT2 is split once by `scripts/split_seizeit2.py`. It draws 25 of the 125 subject IDs at random (seed 0) for development and leaves the other 100 as the lockbox. It uses only the subject folder names, no seizure or recording information. The split is saved to `configs/seizeit2_split.yaml`, and the script refuses to run again once that file exists.

* **Development patients** may be used to build and debug the behind-the-ear channel adapter and loaders, to check that the pipeline runs end to end, and later for wearable-specific development. They are never part of a lockbox result.
* **Lockbox patients** stay sealed under the rules above.

**Planned use.** Once the design is frozen, and written down here as a new version, the frozen method is applied once to SeizeIT2. The personalized pipeline and its rules stay unchanged, apart from a channel-mapping adapter for the behind-the-ear EEG, which is written using only the audit's header information. It is applied to the 100 lockbox patients. The results are reported whatever they are, and nothing is changed after seeing them.

## 13. Version history

| Version | Date | Change |
|---|---|---|
| 1.0 | 2026-09-26 | Written before any model was trained |
| 1.1 | 2026-09-26 | After the D1 results and before any D2 work: added the clock-only reference baseline and time-of-day features, and moved per-patient normalization to first, based on D1 findings F-18 and F-19. Nothing about D1 changed |
| 1.2 | 2026-09-26 | Before any D2 result: choices made per fold (nested) instead of averaged over folds; implementation details for normalization, context, time-of-day features, the TUSZ patient split and the alarm step; selection fits on every second window; binary threshold search in D2 |
| 1.3 | 2026-09-26 | After a one-seed D2 preview (v1.2), which showed cross-patient EEG performance at chance without time-of-day features (0.505; 0.600 with them; clock-only 0.697) and 0.00 false alarms on the false-alarm sets because those recordings have no clock time. Added: the neural network specification (step 5 was already planned), the false-alarm scoring fix, selection fits on every third window, and the patient-specific test (Section 11). The step order and selection rules are unchanged. The preview itself is kept as a record and not reported as the D2 result |
| 1.4 | 2026-09-27 | After the full D2 run (VT-15 and VT-17 failed; the patient-specific test gave 0.662): added the personalized variants (Section 11.1), before running them. Nothing about D1, D2 or the patient-specific test changed |
| 1.5 | 2026-09-27 | After the personalized variants (best: other patients + this patient, AUROC 0.698): added the alarm-level test of the personalized designs (Section 11.2), before running it |
| 1.6 | 2026-09-27 | While the v1.5 test was running and before any v1.6 result: added feature set v2 and the personal baseline (Section 11.3) |
| 1.7 | 2026-09-28 | Before any look at SeizeIT2 beyond file counts and the version files: added the lockbox rules and the blind feasibility audit (Section 12) |
| 1.8 | 2026-09-28 | After the blind audit (anonymized SeizeIT2 clock times; 97 subjects with at least two seizures): added no-time-of-day versions of the personal-baseline variants (Section 11.3) and a recording-timing check to the audit (Section 12), before running either |
| 1.9 | 2026-09-28 | After the second audit run (no `scans.tsv`; annotation files have dateTime and recordingDuration columns): added the recording-timing check from the annotation files (Section 12), before running it |
| 1.10 | 2026-09-29 | After the v1.6 and v1.8 results (best no-clock design 0.681): added the final development round and its selection rule (Section 11.4), before running it |
| 1.11 | 2026-09-29 | Before splitting SeizeIT2: 25 development and 100 lockbox patients, drawn once from subject IDs with seed 0 (Section 12) |
| 1.12 | 2026-09-29 | During the final development round, after challengers 1–3 and before 4 and 5: added challenger 5 (training with a 1 h gap, testing with 4 h) and the combination step (Section 11.4) |
| 1.13 | 2026-09-30 | Final development round complete (challenger 5: 0.684): design frozen as the base design with 10 min context (Section 11.5), including how it is applied to SeizeIT2, and the remaining steps in order |
| 1.14 | 2026-09-30 | Erratum: the frontopolar homologous pairs never matched, so the homologous correlation used 6 of 8 pairs; kept as frozen (Section 11.5) |
| 1.15 | 2026-09-30 | Details of the planned 1 h sensitivity analysis and the SeizeIT2 adapter, including the lockbox guard and the development-patient dry run (Section 11.6); no design change |
| 1.16 | 2026-09-30 | Development feasibility results; dry-run and lockbox commands; lockbox seeds to be fixed from the dry run's run time before the lockbox run (Section 11.6) |
| 1.17 | 2026-10-01 | Dry-run results; lockbox protocol (seed 0 for both parts, memory-efficient runner checked against the dry run, order of steps) fixed before the lockbox is opened (Section 11.7) |
| 1.18 | 2026-10-02 | Lockbox AUROC result; the equivalence check (run after the AUROC part; first attempt compared nothing, runner fixed; real check identical); alarm part reduced to 20 random patients (seed 0) because of run time, before any alarm result was seen (Section 11.8) |
| 1.19 | 2026-10-02 | Added the continuous-personalization simulation, forward in time, on the SeizeIT2 development patients (Section 11.9), before running it |
| 1.20 | 2026-10-03 | v3 development begins (development results only; the lockbox is used). Adaptive alarm thresholds, recalibrated every 6 h on recent confirmed-normal EEG, with a decision rule fixed in advance (Section 11.10) |
| 1.21 | 2026-10-03 | Adaptive-threshold result and decision (an improvement by the pre-set rule); false-alarm breakdown plan (Section 11.11); erratum on SeizeIT2 sampling rates |
| 1.22 | 2026-10-04 | Adopts the v3 scope (`docs/v3_scope.md`: intended use, success criteria S1 to S3, Phase A and Phase B data plan); Phase A experiment 1, threshold schedules, with its decision rule (Section 11.12) |
| 1.23 | 2026-10-04 | Experiment 1 result: by the rule, `adaptive` is retained; recorded deviation: `fast` is taken to Phase B (S2). Phase A experiment 2, learning recipes (50%, 75%, patient-only), with its decision rule (Section 11.13) |
| 1.24 | 2026-10-05 | Experiment 2 result: the 50% blend is kept (no recipe beat it at p < 0.05); patient-only against the blend becomes a pre-registered Phase B secondary question |
| 1.25 | 2026-10-26 | After the D1 feedback and before any of its results: the D2 improvement round (Section 14). Answers from existing results; challengers to the frozen design (training preictal length, per-patient length, windows that straddle two states, infra-slow features) with an adoption rule; alarms, PPV/NPV and confusion matrices from saved scores, with an alarm-settings rule and a warning-window characterization; unsupervised, missed-seizure and interictal-gap characterizations; a second look at the lockbox only if a change is adopted |
| 1.26 | 2026-10-26 | Before any challenger result (only the Section 14.1 analyses, the infra-slow check and the missed-seizure review had been run): two more challengers, `per_channel` and `blend_patient` (Section 14.2), prompted by the missed-seizure review and by Section 11.13; the adoption rule is unchanged |
| 1.27 | 2026-10-26 | The equivalence checks passed (22 of 22 and 14 of 14 identical) and measured 2.5–2.7 min per patient and seed, so the full plan would take about 60 h. Before any challenger result: challengers run with seeds 0 and 1, paired with the frozen arm on the same seeds; the frozen arm's results are taken from the committed files the checks reproduced; arms run in a fixed order (Section 14.11). The adoption rule is unchanged |
| 1.28 | 2026-10-29 | Seven challengers complete on both development sets (only `per_channel` meets the adoption rule); `pp_length` complete on CHB-MIT and Siena but only 4 of 14 SeizeIT2 patients after a day, so it is deferred as partial; before the `slow` result: the D2.1 decision and its lockbox protocol (Section 14.12) |
| 1.29 | 2026-10-29 | `slow` result: it also meets the adoption rule (+0.012, higher in 19 of 36), so the combination step of Section 14.12 applies: `per_channel_slow` is run on both development sets before D2.1 is chosen. The lockbox runner and the slow-feature extraction gain the options that the winner may need (Section 14.13) |
| 1.30 | 2026-10-31 | D2.1 = `per_channel_slow` (pooled development AUROC 0.720 against 0.690, higher in 27 of 36); its equivalence check passed (14 of 14); frozen as `freeze-d2.1`. Lockbox AUROC: 0.624 against the frozen design's 0.621 on the same 62 patients (+0.003, 95% CI −0.013 to +0.017): not confirmed, so the frozen design remains the final design (Section 14.14) |
| 1.31 | 2026-10-31 | D2.1's lockbox alarm part (Section 14.12, item 3; same 20 patients): 33/78 seizures warned (42%) at 6.26 false alarms per 24 h, against the frozen design's 30/78 (38%) at 5.83; similar, and as for its AUROC, no change to the final design. Development-only figures of the EEG and of what the model relies on (Section 14.15), characterization only |
| 1.32 | 2026-11-01 | Before it is run: an annotation and artifact audit of the development patients (Section 14.16), with its definitions and reading rules fixed; characterization only |
| 1.33 | 2026-11-01 | Results of the audit (Section 14.16) and of the development alarm, PPV and warning-window analyses (Section 14.4), frozen design, seed 0 (Section 14.17). By the rules fixed in v1.32: no evidence that EEG just before the onset drives the result, no label confound, and an artifact gate worth testing on SeizeIT2 (false-alarm lift 1.5) but not on CHB-MIT and Siena (1.2). Nothing is adopted |
| 1.34 | 2026-11-17 | Before they are run: v3 Phase A experiment 3, heart-rate features from SeizeIT2's chest ECG (Section 11.15), and experiment 4, movement gating of alarms (Section 11.16), each with its decision rule; development patients only. No earlier result changes |

## 14. D2 improvement round (v1.25, 2026-10-26), written before any of its results

**Why.** The D1 report came back with comments from the course instructor. They ask whether the 30 min preictal period suits every patient, whether windows that straddle two states hurt accuracy, whether 30 s windows can see infra-slow activity, whether an unsupervised method finds anything, how the device compares with patients' own warning signs, why seeds mattered so much in v1, why fewer channels scored slightly higher, why detection isn't higher, and suggest PPV and a confusion matrix. This round answers each with evidence, and tries to improve the frozen design's AUROC and alarms where the comments suggest a way.

**What data.** The SeizeIT2 lockbox was used once for the frozen design (Sections 11.7–11.8). Every experiment here runs on development patients only: the 22 CHB-MIT and Siena patients of Section 11.1, and the SeizeIT2 development patients (Section 11.6). Results are development results. A change chosen on these patients scores optimistically on them, which is why Section 14.10 describes one confirmatory run.

**Nothing frozen changes.** The frozen code, features, labels and results stay as they are. Every new script reproduces the frozen design first (Sections 14.2 and 14.4) and changes one thing at a time.

### 14.1 Answers from existing results (no new model)

`scripts/analyze_existing_results.py` reads committed result files only:

* **Alarm-level PPV and NPV** for D1, the frozen design on CHB-MIT and Siena, the SeizeIT2 dry run and the lockbox. Definitions are in Section 14.5. Where true alarms weren't saved, warned seizures stand in for them (at most slightly low), and NPV is approximated from counts.
* **PPV and NPV at home seizure rates** of 1 a day, 1 a week and 1 a month, if the same sensitivity and false-alarm rate held.
* **D1 window-level confusion matrix,** from the per-patient matrices already in `results/d1/lopo_metrics.csv`.
* **Seed variability:** per patient and overall, plus the mean when each patient's best seed is kept, to show the selection effect behind v1's 0.713.
* **Channel subsets (VT-12):** per seed and per patient, with a paired Wilcoxon test against all channels.

### 14.2 Challengers to the frozen design

`scripts/run_d2_plus.py`. Each arm is the frozen design with one change. Every arm uses the same patients, the same leave-one-seizure-out folds and buffers, and the same test windows with the frozen labels (30 min preictal, 4 h interictal), so arms compare patient by patient. Seeds 0 to 4. On each development set, every arm is run alongside the `frozen` arm.

**Equivalence check first.** Before any challenger result is read, the `frozen` arm must reproduce the committed frozen development AUROC for every patient and seed (`--check`, tolerance 10⁻⁹). If it doesn't, the cause is found and fixed before anything else runs.

**The arms:**

1. **`train_pre10`, `train_pre20`, `train_pre45`, `train_pre60`: training preictal length.** Every training window (this patient's and the other patients') is labeled with a preictal period of 10, 20, 45 or 60 min instead of 30. The 5 s horizon, 4 h interictal gap, 30 min merge rule and 90% coverage rule are unchanged, so only windows 0–60 min before seizures move between preictal and excluded. Test labels stay at 30 min. This asks whether a different training definition finds the frozen target better (the instructor's first hypothesis).
2. **`pp_length`: preictal length chosen per patient, nested.** In each outer fold, the training preictal length is chosen from 10, 20, 30, 45 and 60 min using that fold's training data only. Each training seizure is left out in turn (same buffers), a patient-only model is trained with each length, and the held-out training seizure's 30 min preictal windows are scored against an interictal chunk. The length with the highest pooled AUROC wins; ties go to 30 min, then to the length nearest 30. Folds with fewer than 2 training seizures use 30 min. The outer model then uses that length for this patient's and the other patients' training windows. Patient-only inner models keep the run time manageable; they use `ColumnSubsetModel` (Section 11.13).
3. **`pure`: no windows that straddle two states.** Training leaves out every window whose start falls in a different state from its end, under the frozen rules (for example a window ending 10 s after onset contains 20 s of preictal EEG). The test windows are unchanged, and every arm that computes this also reports AUROC on test windows that don't straddle two states.
4. **`slow`: infra-slow features** (Section 14.7), added to the frozen features and scaled by the same personal baseline.
5. **`per_channel`: per-channel features (added in v1.26).** Each channel's own feature set v2 features (18 × 19 for CHB-MIT and Siena, 3 × 19 for SeizeIT2) are added to the frozen features, unpooled, and scaled by the same personal baseline; absent channels stay missing, and columns with fewer than two distinct values in a model's training data are dropped for that model (`ColumnSubsetModel`). The frozen features summarize each feature across channels, which hides changes on a few channels (the missed-seizure review in Section 14.8 found detection failures of exactly that kind).
6. **`blend_patient`: the frozen model averaged with a patient-only model (added in v1.26).** In each fold, the frozen blend and a patient-only model (the patient's training windows only, balanced class weights, `ColumnSubsetModel`) are trained on the same windows, and the risk is the mean of their class probabilities. In the forward-in-time simulation, patient-only models ranked risk better than the blend (Section 11.13, 0.676 against 0.624, not significant), while the blend gave steadier alarms; averaging may keep both.

**Risks stated in advance.**

* Labels other than 30 min change what the model learns, but the test target stays 30 min. A shorter training period could rank the last minutes well and the earlier ones badly.
* `pp_length` chooses among 5 lengths on 1–9 training seizures, so its choices may be noise. It is nested, so that noise lowers its score rather than inflating it.
* Windows that straddle two states are a small share of any class (at most 6 per seizure boundary), so `pure` is expected to change little.
* Hospital amplifiers may have removed infra-slow activity (Section 14.7).
* With about 36 development patients, real gains of 0.01–0.02 may not be distinguishable from noise.
* `per_channel` adds several hundred features, which gives the patient's own part more room to overfit a few seizures.
* With 8 arms, the best of them is likely to beat the frozen design by chance alone; the adoption rule's margin, the majority-of-patients condition and the confirmatory run (Section 14.10) guard against that.

### 14.3 Adoption rule, fixed now

For each arm, take each patient's mean AUROC over seeds, and pool the qualifying patients of both development sets. An arm **qualifies** if:

* its mean AUROC is at least 0.01 higher than the `frozen` arm's on the same patients, and
* it is higher than the `frozen` arm in more than half of those patients.

An arm must have been run on both development sets to qualify. If no arm qualifies, the frozen design stays. If one qualifies, it is adopted. If two or more qualify, the two best are combined in one more run, and the design adopted is the highest-scoring of the qualifying arms and that combination, by the same pooled mean. The adopted design is called **D2.1**. Its development score is optimistic, because it was chosen on these patients.

### 14.4 Alarms from saved scores

`scripts/run_d2_plus.py --alarms` also saves the out-of-sample training scores that the frozen alarm test uses to choose each fold's threshold (Section 11.2). `scripts/d2_plus_alarms.py` then scores alarms without retraining.

* **Equivalence check first.** The `frozen` arm with `--alarms`, seeds 0 and 1, must reproduce `results/d2/personalized_alarms_frozen.csv` (warned seizures and false alarms per patient, seed and target) exactly, and the SeizeIT2 development file likewise (`d2_plus_alarms.py --check`).
* **Alarm settings.** Smoothing over 1, 12, 36 or 72 windows × persistence of 1, 3, 6 or 12 windows, each with thresholds re-chosen on the same out-of-sample training scores. **Choice rule, fixed now:** pooled over both development sets, at the ≤ 5 target, the setting with the largest warned share minus chance probability, among settings whose pooled false-alarm rate is at most 5 per 24 h. If no other setting does better, or none meets the rate, the frozen setting (36 and 6) stays (`d2_plus_alarms.py --choose-settings`). A changed setting becomes part of D2.1.
* **Warning window (the instructor's comment on timing).** The same model and thresholds scored with warning windows of 10, 20, 30, 45 and 60 min. Chance is recomputed for each window, so a shorter window is judged fairly. Alarms in the hour before a seizure that come too early for the window are counted separately ("early alarms"), with a PPV that includes them. This is a characterization; the intended use keeps 30 min.

### 14.5 PPV, NPV and confusion matrices: definitions

None of these is a pass/fail criterion (Section 8): they depend on how often the person has seizures as much as on the device.

* **Alarm PPV:** true alarms ÷ all alarms. A true alarm is followed by a seizure within 5 s to 30 min.
* **Time PPV and NPV:** every scored window counts once. A warning is on during the 30 min after an alarm. Time PPV is the share of warning time followed by a seizure within 30 min; time NPV is the share of warning-free time with no seizure in the next 30 min.
* **Window confusion matrix:** preictal against interictal test windows, flagged or not at each fold's alarm threshold on the raw score.
* **Home rates:** PPV and NPV recomputed for 1 seizure a day, a week and a month, with the same sensitivity and false-alarm rate.

### 14.6 Unsupervised test (characterization)

`scripts/run_unsupervised.py`. On the same folds and test windows, an isolation forest (200 trees, seed 0–4) learns either the fold's interictal training windows (`normal_only`) or all of the patient's training windows whatever their label (`label_free`), on the frozen features with the personal baseline. Its anomaly score is evaluated by AUROC, and its time course over the 4 h before each held-out seizure (never trained on, because of the 4 h buffer) is compared with the same 4 h at the end of an interictal stretch. No result here changes the design.

### 14.7 Infra-slow activity

* **Check first.** `scripts/check_infraslow.py` reads the EDF prefiltering text and plots the median 0.005–3 Hz spectrum of 12 random recordings per dataset (seed 0; SeizeIT2 development patients only), to see whether the amplifiers recorded activity below 0.5 Hz.
* **Features.** `scripts/extract_slow_features.py` (`src/preictal/features/slow.py`): for the 5 min ending at each window's end, after a causal 3 Hz low-pass and decimation to 8 Hz, power spectra of 100 s Hann segments (5 per look-back). Per derivation: log power at 0.01–0.1 Hz and 0.1–0.5 Hz, and log infra-slow power relative to 0.5–2 Hz, pooled over derivations like the frozen features (12 numbers). The `slow` arm (Section 14.2) is run on both development sets whatever the check shows, and interpreted with it.

### 14.8 Missed seizures (characterization)

`scripts/plot_missed_seizures.py` reruns the D1 model and folds for seed 0 and scores each seizure on its own: the AUROC of the ictal probability for its windows lying entirely inside it, against the patient's interictal windows. Seizures shorter than one window can't be scored this way and are counted separately. It plots the EEG of the three best and three worst detected seizures. The D1 model is unchanged.

### 14.9 Interictal gap (characterization)

The 1 h sensitivity analysis (Section 11.6, F2-15) is extended with 2 h and 8 h gaps, using the existing script unchanged: `scripts/run_personalized.py --feature-set v2 --personal-baseline --no-clock --context-min 10 --variants general_personal --test-gap-h 2 --tag _sens_gap2h` (and 8 h). Patients are selected with each gap, as in Section 11.6.

### 14.10 After the development round

* **If D2.1 differs from the frozen design,** it is frozen (Git tag `freeze-d2.1`) and written here as a new version, together with a runner for the lockbox, before the lockbox is touched. It is then run once on the 62 SeizeIT2 lockbox patients scored in Section 11.8 (AUROC part, seed 0), paired patient by patient with the frozen design's lockbox AUROC, and once on the same 20 patients for alarms. This is a **second look** at those patients: they played no part in any choice, but they aren't untouched. It is reported that way, whatever the result.
* **If nothing is adopted,** the lockbox isn't opened again, and D2 reports the frozen design's results with the new analyses.
* **v3 isolation.** Nothing from a D2.1 lockbox result may be used to choose anything in v3. v3 may adopt a D2.1 component only on the strength of development results, and its Phase B stays as planned in Section 11.12.

**Patients' own warning signs (the instructor's comment on prodromes).** This is answered from the literature, not by an experiment. Published e-diary studies report that some patients can predict their own seizures above chance, mostly over 6–12 h windows; in prospective diary studies, prodromes 30 or more minutes ahead are uncommon and weren't better than chance. AuraSense's 30 min window is compared with those numbers in the D2 report.

### 14.11 Run time, seeds and order (v1.27, before any challenger result)

**Measured.** The equivalence checks (seed 0) reproduced the committed frozen development AUROC exactly for all 22 CHB-MIT and Siena patients and all 14 scored SeizeIT2 development patients, and took 2.5 and 2.7 min per patient and seed. With 5 seeds, the 10 arms of Section 14.2 would take about 60 h.

**Changes, decided before any challenger result:**

* **Seeds 0 and 1** for every challenger, with the frozen arm compared on the same seeds, patient by patient. Across 5 seeds the frozen design's development mean moved by an SD of 0.008 (Section 14.1); pairing on the same seeds cancels much of that.
* **The frozen arm's results come from the committed files** (`results/d2/personalized_dev_ctx10.csv`, `results/seizeit2_dev/personalized_seizeit2_dev.csv`), which the checks reproduced exactly (`run_d2_plus.py --import-frozen`). Seeds missing from them (SeizeIT2 seed 1) are run.
* **Order,** each arm on both development sets before the next: `per_channel`, `blend_patient`, `train_pre10`, `train_pre60`, `train_pre20`, `train_pre45`, `pure`, then `pp_length` and `slow`. Every arm that finishes is reported, whatever its result. If time runs out, the arms not run are listed as not run.
* **Alarms** (Section 14.4) are run with `--alarms`, seeds 0 and 1, for the frozen arm and for any arm adopted under Section 14.3.

The adoption rule (Section 14.3) is unchanged and is applied to the seeds actually run.

### 14.12 Deferred challenger, the D2.1 decision and the lockbox protocol (v1.28, before the `slow` result was looked at)

**Where things stand (2026-10-29).** Seven challengers are complete on both development sets (seeds 0 and 1; `results/d2_plus/*/arms.md`). Pooled over the 36 patients, only `per_channel` meets the adoption rule: +0.023 mean AUROC (0.690 to 0.713), higher in 25 of 36. `slow` was running when this was written.

**Timing note (added 2026-10-29, same day).** `slow` had in fact finished by the time this version was committed, and its result files went into the same commit (`5efc754`). Its result hadn't been looked at by anyone when this section was written or committed; it was read only afterwards. The commit therefore doesn't by itself prove the order, and this note records it.

**`pp_length` is deferred.** It is complete on CHB-MIT and Siena (no change, 0.705 against 0.705, higher in 7 of 22). On SeizeIT2, its inner choice of length per fold made it far slower than the other arms: after about a day it had finished 4 of 14 patients, and about 1.5–2 more days were needed. It is reported as partial, and the D2.1 decision is made without it. This was decided after seeing that 2 of those 4 patients aren't higher than the frozen design, which means it could only still qualify by winning in all 10 remaining patients; no other part of its SeizeIT2 results was looked at. It may be finished later, when the computer is free, and is then reported as an addition.

**The D2.1 decision, fixed now.**

* If `slow` doesn't meet the adoption rule, **D2.1 is the frozen design plus per-channel features** (`per_channel`).
* If `slow` also meets it, the combination step of Section 14.3 applies: `per_channel` + `slow` together are run on both development sets (seeds 0 and 1), and D2.1 is whichever of `per_channel`, `slow` and the combination has the highest pooled mean AUROC.
* D2.1 is frozen with the Git tag `freeze-d2.1`, and its development scores are reported as optimistic, because it was chosen on these patients.

**Lockbox protocol, fixed now** (for D2.1 = `per_channel`; if the combination wins, the runner gains the slow features, its equivalence check is repeated, and this is recorded as a new version before the lockbox is touched):

1. **Equivalence check first.** `scripts/run_seizeit2_d21.py --check` must reproduce the `per_channel` challenger's SeizeIT2 development AUROC (seed 0) exactly, for every patient. The runner is the frozen lockbox runner (`scripts/run_seizeit2.py`, unchanged) with per-channel features added, and it refuses the lockbox without the `freeze-d2.1` tag.
2. **AUROC part.** D2.1 once on the SeizeIT2 lockbox patients, seed 0, the same patients and folds as the frozen design's lockbox run (Section 11.8). The general part is trained on all other SeizeIT2 patients, as before.
3. **Alarm part.** D2.1 with the frozen alarm settings on the same 20 patients as the frozen design's lockbox alarm result (v1.18), seed 0, targets 5 and 1 false alarms per 24 h, with alarm PPV and NPV.
4. **Primary comparison, fixed now.** The paired per-patient difference in AUROC, D2.1 minus the frozen design's lockbox result (0.621 over 62 patients). D2.1 is reported as **confirmed better on new patients** only if the mean difference is positive and its 95% bootstrap interval excludes zero. Otherwise the result is reported as **not confirmed**, with the difference and interval, and the frozen design remains the reported final design. Either way, every number is reported.
5. **A second look.** These patients took no part in any D2.1 choice, but the frozen design was tested on them on 2026-10-02, so this is a second look at the lockbox, not an untouched test, and is reported that way. Section 14.10's v3 isolation applies: nothing from this result is used to choose anything in v3.

**Development alarms (characterization).** `run_d2_plus.py --arm per_channel --alarms --seeds 0` on both development sets, scored with `d2_plus_alarms.py`, gives D2.1's development alarms, PPV/NPV, confusion matrices and warning-window results, next to the frozen design's committed alarm results.

### 14.13 The `slow` result and the combination step (v1.29)

**Result.** Pooled over the 36 development patients (seeds 0 and 1), `slow` raised mean AUROC from 0.690 to 0.702 (+0.012), higher in 19 of 36 (CHB-MIT and Siena +0.012, 11 of 22; SeizeIT2 +0.012, 8 of 14). That just meets the adoption rule (at least +0.01, and more than half of the patients). `per_channel` is +0.023, higher in 25 of 36.

**Interpretation, recorded now.** The infra-slow check (Section 14.7) found CHB-MIT's power falling steeply below about 0.5 Hz (its amplifiers' high-pass filter), so on CHB-MIT these features mostly carry the weakened activity just below 0.5 Hz, measured over a 5 min look-back. A gain there shouldn't be read as infra-slow brain activity. On SeizeIT2, low-frequency power includes electrode drift and movement.

**Combination step (Section 14.12, unchanged rule).** `per_channel_slow` (the frozen features, the slow features and the per-channel features, in that column order, with the per-channel rule for empty columns) is run on both development sets, seeds 0 and 1. D2.1 is whichever of `per_channel`, `slow` and `per_channel_slow` has the highest pooled mean AUROC over the 36 patients. Nothing else changes.

**What the winner needs on the lockbox.** `scripts/run_seizeit2_d21.py --design {per_channel, slow, per_channel_slow}` runs that design; its `--check` must reproduce the same challenger's SeizeIT2 development AUROC exactly before the lockbox is touched. If D2.1 uses slow features, they are extracted for the lockbox patients only after the `freeze-d2.1` tag exists (`scripts/extract_slow_features.py --dataset seizeit2 --group lockbox --lockbox-run`, which refuses otherwise). The protocol of Section 14.12 (items 2 to 5) applies to whichever design wins.

### 14.14 D2.1 and its lockbox result (v1.30)

**Choice (rule of Section 14.13).** Pooled over the 36 development patients (seeds 0 and 1):

| Design | Mean AUROC | Change vs frozen | Higher than frozen in |
|---|---|---|---|
| Frozen design | 0.690 | – | – |
| `slow` | 0.702 | +0.012 | 19 of 36 |
| `per_channel` | 0.713 | +0.023 | 25 of 36 |
| **`per_channel_slow`** | **0.720** | **+0.030** | **27 of 36** |

D2.1 is therefore `per_channel_slow`: the frozen design plus per-channel and infra-slow features (CHB-MIT and Siena +0.015, 15 of 22; SeizeIT2 development +0.055, 12 of 14).

**Equivalence check.** `run_seizeit2_d21.py --check --design per_channel_slow` reproduced the challenger's SeizeIT2 development AUROC exactly for all 14 patients (seed 0). D2.1 was then frozen as the Git tag `freeze-d2.1` (2026-10-30), and the slow features were extracted for the lockbox patients only after that.

**Lockbox AUROC (seed 0, the same 62 patients and folds as Section 11.8).**

| Design | Mean AUROC | 95% CI |
|---|---|---|
| D2.1 | 0.624 | 0.566–0.677 |
| Frozen design | 0.621 | 0.564–0.671 |

Paired: +0.003 (95% bootstrap interval −0.013 to +0.017); D2.1 higher in 35 of 62; Wilcoxon p = 0.148.

**Verdict, by the rule fixed in v1.28: not confirmed.** The frozen design remains the reported final design, and its lockbox result (0.621) the project's estimate on new patients.

**Reading.** The development gain (+0.030 pooled, +0.055 on SeizeIT2) mostly didn't carry over to new patients. The likeliest reason is selection: D2.1 was the best of ten challengers on the same 36 patients, so part of its development advantage was luck. The interval rules out a lockbox gain larger than about 0.017 and a loss larger than about 0.013. These patients were a second look at the lockbox (Section 14.12), and, as fixed there, nothing from this result is used to choose anything in v3.

**Alarm part (v1.31; Section 14.12, item 3).** On the same 20 patients (78 seizures), seed 0, frozen alarm settings (`results/lockbox/d21_per_channel_slow_seizeit2_lockbox_alarms.md`, which also gives alarm PPV and NPV):

| Design | Target | Seizures warned | False alarms per 24 h | Chance | p | Alarm PPV | NPV |
|---|---|---|---|---|---|---|---|
| D2.1 | ≤ 5 | 33/78 (42%) | 6.26 | 12.2% | 3×10⁻¹¹ | 0.100 | 0.978 |
| Frozen design | ≤ 5 | 30/78 (38%) | 5.83 | 11.4% | 7×10⁻¹⁰ | 0.098 | 0.977 |
| D2.1 | ≤ 1 | 18/78 (23%) | 1.94 | 4.0% | 1×10⁻⁹ | 0.164 | 0.973 |
| Frozen design | ≤ 1 | 14/78 (18%) | 1.69 | 3.5% | 4×10⁻⁷ | 0.149 | 0.972 |

D2.1 warned a few more seizures at a slightly higher false-alarm rate, so both sit at about 3.5 times chance at the ≤ 5 target and 5–6 times chance at ≤ 1, with the same alarm PPV (0.10 at ≤ 5; 0.16 and 0.15 at ≤ 1). Both exceed their false-alarm targets. No paired test of alarms was fixed in advance, and with 20 patients and one seed the difference (3 seizures at ≤ 5) isn't distinguishable from noise. The frozen design remains the reported final design.

### 14.15 What the model relies on (characterization, v1.31; development patients only)

Two scripts look inside the per-channel + infra-slow design (`per_channel_slow`, seed 0) on SeizeIT2 **development** patients. Both refuse lockbox patients.

* `scripts/plot_seizeit2_leadup.py` plots the three behind-the-ear channels at 60, 20 and 5 min before a seizure, just before it and during it. Each snapshot is labeled with each channel's RMS amplitude in µV and has a µV scale bar. Below it are a spectrogram of the hour before the seizure and the risk the model gave when that seizure was held out.
* `scripts/explain_seizeit2.py` rebuilds the exact fold model and checks that it reproduces the saved scores; for the four seizures shown, the differences were about 1e-8. Over the hour before onset and the first two minutes of the seizure, it plots the preictal risk, the ictal (seizure-now) probability and the RMS µV per band for each channel. It also plots an **occlusion map**: one feature group at a time is reset to the person's normal (0 after the personal baseline scaling), and the plot shows how much the risk falls. The groups are band power, signal shape, connectivity, 10 min trend, infra-slow, and each channel on its own (`results/d2_plus/seizeit2_explain/`).

**Readings of four seizures (sub-005, sub-034, sub-053, sub-065), recorded as engineering observations, not clinical interpretations:**

* **sub-034.** The risk rose from about 0.17 an hour before to about 0.45 on average over the preictal period, peaking at 0.91 about 18 min before onset. About 0.40 of that came from the 10 min trend group. The ictal probability went from about 0.01 to 0.83 within 23 s of onset.
* **sub-053 and sub-065.** The highest risk came outside the preictal period (0.54 about 32 min before onset; 0.72 about 59 min before). It coincided with bursts of several hundred µV, up to about 1000 µV on BTEright for sub-065, including a long 13–30 Hz plateau. Normal EEG is about 10–50 µV, so these bursts are most likely movement, muscle or electrical interference. Neither seizure was recognized (ictal probability ≤ 0.01).
* **sub-005.** The risk stayed low (at most 0.20) and the ictal probability reached only 0.04 during the seizure: on these three channels the model doesn't see this seizure.

**What this suggests, for v3 to pre-register before testing:** the model mostly reacts to a change from the person's normal over the last 10 minutes, and large artifacts look like such a change. Rejecting windows above an amplitude limit, or gating alarms with the wearable's accelerometer, might remove some false alarms. Four seizures can't establish this. As fixed in Section 14.10, these development-only observations may inform v3; the D2.1 lockbox result may not.

### 14.16 Annotation and artifact audit (v1.32, written before it was run; development patients only)

**Why.** Two things could make the reported results wrong without any modeling error. First, a seizure onset annotated later than it really began would put seizure EEG into the "preictal" windows, which flatters the AUROC. Second, a seizure that was never annotated would put seizure EEG into the "normal" windows. Separately, Section 14.15 suggested that wearable artifacts drive part of the risk. This audit measures all three. It is a characterization: it changes no design and adopts nothing, and like Section 14.15 it loads development patients only (the 37 CHB-MIT and Siena subjects and the 25 SeizeIT2 development patients). Its script is `scripts/audit_annotations_artifacts.py`, with its definitions in `src/preictal/evaluation/audit.py`, pinned by tests.

**Fixed definitions.**

* **Seizure detector (the auditor).** For each patient, a gradient-boosting model (`build_model(0)`, scikit-learn defaults) separates ictal from normal windows. It uses the frozen pooled features, each patient's rows scaled by that patient's own normal EEG, as in the frozen design. It is trained only on the other patients of the same data (normal windows every 6th, balanced class weights), so it never sees the audited patient's seizures. A patient's threshold is the 99.9th percentile of the detector's output on their own normal EEG, and never below 0.5. Patients with fewer than 200 normal windows aren't audited. "Sustained" means at least 3 windows in a row (15 s of new data).
* **Onset check (each eligible seizure).** A seizure is detected if a sustained run above threshold includes a window ending within 2 min after the annotated onset. The run's lead is the onset minus the end time of its first window, searched up to 5 min before onset.
  * A lead of 15 s or more, with the run beginning inside that 5 min, is flagged as a **possible late onset**.
  * A run that is already on at the start of the 5 min is counted separately. It is more likely a change of state, an artifact or a genuine pre-seizure change than a late annotation.
* **Does EEG just before the onset drive the result?** For each flagged seizure, the preictal windows ending from 30 s before the run began up to the onset are set aside. The saved risk scores (frozen design, seed 0; `--arm` can name another saved arm) are then re-scored without them, per patient, against the AUROC on all test windows.
  * **Reading rule:** a mean drop of 0.01 or more means seizure-like EEG just before the annotated onset contributes to the result. That could be because onsets are marked late (flattering) or because the change is a real early sign; the review figures decide which, and a confirmed late-onset effect is reported as a threat to validity.
  * Otherwise there is no evidence that it does.
* **Possible unannotated seizures.** Runs of at least 6 normal windows in a row (30 s) at or above the patient's threshold, counted per 24 h of normal EEG, with the share of each run that is artifact-flagged. A detection isn't a seizure until someone reading the EEG says so; the longest runs are plotted for review.
* **Artifact flag (each window).** A recorded channel's RMS amplitude (from the window's variance) is either:
  * above 5 times that channel's median on the patient's normal EEG; or
  * below 0.1 times it (a flat or disconnected electrode).

  For SeizeIT2, the share of windows with any channel above 150 µV RMS is reported alongside. A "recent artifact" is a flagged window in the last 3 min on the same timeline, which is the alarm smoothing span and looks backwards only.
* **Label confound.** Artifact rates in preictal against normal windows, per patient (Wilcoxon).
  * **Reading rule:** preictal flagged 1.5 times as often or more, with p < 0.05, means artifacts may be part of what the model learned as "preictal".
* **Risk and artifacts.**
  * AUROC without test windows that had a recent artifact, against all test windows, per patient (paired; descriptive).
  * The share of normal windows with a recent artifact, among each patient's top 5% by risk against all.
  * Where alarm-calibration scores exist (`<arm>_*_seed0_alarms.npz`): the share of false alarms, at the frozen settings and the ≤ 5 per 24 h target, that had a recent artifact, against the share of all normal windows (the lift).
  * **Reading rule:** a false-alarm lift of 1.5 or more makes an artifact gate worth pre-registering as a v3 development experiment; otherwise it isn't supported by this audit.

**What it can't do.** The review is an engineering look by someone who isn't a clinical EEG reader. It can flag obvious problems but can't overrule expert annotations. SeizeIT2's annotations were made from full video-EEG, so a seizure that is invisible on the behind-the-ear channels (Section 14.15, sub-005) is a limit of the sensor, not an annotation error. Nothing from the audit relabels data or changes a reported result. A confirmed problem is reported, and any correction would be a new, pre-registered experiment.

### 14.17 Results of the audit and of the development alarm analyses (v1.33, 2026-11-01)

**Runs.** `run_d2_plus.py --arm frozen --alarms --seeds 0` on both development sets saved alarm-calibration scores; its SeizeIT2 AUROCs matched the earlier frozen results. Then `d2_plus_alarms.py --arm frozen` (Section 14.4) and `audit_annotations_artifacts.py` (Section 14.16) were run. The outputs are `results/d2_plus/<dataset>/alarms_frozen.md` and `results/d2_plus/audit/`.

**Development alarms (frozen design, seed 0, 30 min warning window).**

| | Target | Seizures warned | False alarms per 24 h | Chance | Alarm PPV | Time NPV |
|---|---|---|---|---|---|---|
| CHB-MIT and Siena (22 patients) | ≤ 5 | 14/93 (15%) | 3.18 | 6.4% | 0.18 | 0.92 |
| | ≤ 1 | 8/93 (9%) | 1.21 | 2.5% | 0.25 | 0.92 |
| SeizeIT2 development (14 patients) | ≤ 5 | 61/134 (46%) | 4.58 | 9.1% | 0.28 | 0.95 |
| | ≤ 1 | 27/134 (20%) | 1.71 | 3.5% | 0.31 | 0.94 |

These match the committed frozen-design results: 16% at 3.43 per 24 h on CHB-MIT and Siena (over seeds), and the SeizeIT2 dry run exactly. The 16 smoothing and persistence settings gave 14–18% warned on CHB-MIT and Siena, and 44–47% on SeizeIT2, at similar false-alarm rates. So the frozen settings aren't what limits the alarms, and none is changed (choosing the best of 16 here would repeat the selection problem of Section 14.14).

**Warning window (the instructor's comment on timing; ≤ 5 setting, same thresholds, chance recomputed for each window).**

| Warning window | CHB-MIT and Siena: warned (chance) | Times chance | SeizeIT2: warned (chance) | Times chance |
|---|---|---|---|---|
| 10 min | 2% (2.2%) | 1.0 | 15% (3.1%) | 4.8 |
| 20 min | 5% (4.3%) | 1.3 | 20% (6.1%) | 3.3 |
| 30 min | 15% (6.4%) | 2.4 | 46% (9.1%) | 5.0 |
| 45 min | 18% (9.4%) | 1.9 | 51% (13.3%) | 3.9 |
| 60 min | 20% (12.4%) | 1.7 | 60% (17.3%) | 3.5 |

* **Shorter windows: chance or close to it.** At 10–20 min, the design is at chance on CHB-MIT and Siena, and above chance but warns only 15–20% of seizures on SeizeIT2.
* **Many alarms come 20–30 min ahead.** On SeizeIT2 there were 0.78 alarms per seizure in the hour before onset that came too early for a 20 min window. Two things contribute. The model was trained on a 30 min preictal period. And with a 30 min refractory period, an alarm 25 min before onset can't be followed by another at 8 min before.
* **So it doesn't give precise timing.** It signals raised risk over the next 30–60 min.

**Audit (Section 14.16), by the rules fixed in v1.32.**

* **Onsets.** The detector caught 54 of 111 eligible seizures within 2 min on CHB-MIT and Siena, typically 14 s after the annotated onset. On SeizeIT2 it caught 11 of 151, typically 48 s after.
  * One onset was flagged (chb10, run beginning 78 s before). Its review figure shows the amplitude rising only at the annotated onset, while the detector sits near its threshold (0.83) through most of the preceding 5 min. That points to the detector misjudging chb10's background, not to a late onset.
  * The flagged windows were 0.1% of preictal test windows, and AUROC without them was unchanged (0.710 against 0.710; SeizeIT2 0.669 against 0.669). **No evidence that EEG just before the onset drives the result.**
  * The check covers only the seizures the detector found, which on the behind-the-ear channels is 7%.
* **Possible unannotated seizures.** 14 sustained detections in 584 h of normal EEG on CHB-MIT and Siena (13 mostly artifact-flagged), and 18 in 1,720 h on SeizeIT2 (11 mostly artifact-flagged). The 8 others lasted 30–45 s, the shortest a candidate can be.
  * In the review figures, none was clearly a missed seizure. Most were movement, muscle or electrode artifacts, or recording plateaus where every channel sits at a constant raised level.
  * Three are left for a closer look (chb04 at 137.1 h, chb18 at 48.2 h, sub-083 at 7.2 h). The last shows sharp transients at about 1 per second, which could be ECG artifact.
  * These are engineering readings, not clinical ones.
* **Artifacts.** Windows were flagged on CHB-MIT and Siena at 8.8% of normal, 6.0% of preictal and 21.9% of ictal windows, and on SeizeIT2 at 12.4%, 17.4% and 49.2%. On SeizeIT2, 8.4% of normal windows had a channel above 150 µV RMS.
  * **Label confound:** preictal against normal was 0.68 times (CHB-MIT and Siena) and 1.40 times (SeizeIT2; higher in 10 of 24 patients, p = 0.77). **No evidence of a confound** by the rule, though SeizeIT2 is close in the pooled rate.
  * Removing test windows with a recent artifact left AUROC unchanged (0.710 → 0.715, p = 0.23; 0.669 → 0.668).
* **False alarms and artifacts.**

  | | False alarms with a recent artifact | True alarms with one | Normal EEG with one | Lift |
  |---|---|---|---|---|
  | CHB-MIT and Siena | 19% of 63 | 21% of 14 | 15% | 1.2 |
  | SeizeIT2 | 42% of 158 | 31% of 61 | 28% | 1.5 |

  **By the rule:** an artifact gate is worth pre-registering for the wearable (SeizeIT2), and isn't supported for hospital EEG. The lift just meets the bar, and true alarms also follow artifacts more often than normal EEG does, so a gate that blocks alarms would also cost warnings. This agrees with the v3 breakdown (F3-02), where 15–25% of false alarms fell in the wearer's most active 10% of time by accelerometer.
* **Channels.** Several SeizeIT2 development recordings have only two working behind-the-ear channels (one flat throughout in the reviewed figures: sub-029, 073, 083 and 118 without BTEright, and sub-074 without CROSStop).

**What follows.**

* **For v3 (development data only, so Section 14.10's isolation allows it):** the artifact gate becomes a candidate Phase A experiment. Its method and decision rule will be written as a new version before it is run. Two forms are to be compared:
  * leaving artifact-flagged windows out of the 3 min risk average, so noise can't push the average over the threshold while real changes still count;
  * suppressing alarms that follow a recent artifact.
* **For the D2 design:** nothing is adopted. The frozen design and its lockbox result stand.
