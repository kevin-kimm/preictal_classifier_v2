# v3 Phase A experiment 4: movement gating of alarms

Generated 2026-11-18T10:52:27 · docs/evaluation_methods.md v1.34, Section 11.16 · `learning_curve_gate.csv`, 103 steps after at least one learned seizure (SeizeIT2 development patients, seed 0). All arms use the same models and scores.

Reproduction check: the fast arm reproduces `learning_curve_arms.csv` at every step.

## Alarms, learning device

| Arm | Target | Seizures warned | False alarms / 24 h | Chance | p | Warned by fast, lost |
|---|---|---|---|---|---|---|
| fast | ≤ 5 | 27/95 (28%) | 4.77 | 0.094 | 1.2e-07 | – |
| fast_gate | ≤ 5 | 24/95 (25%) | 4.59 | 0.091 | 3.2e-06 | 3 |
| fast_gate_recal | ≤ 5 | 24/95 (25%) | 5.83 | 0.114 | 0.00013 | 3 |
| fast | ≤ 1 | 17/95 (18%) | 2.47 | 0.050 | 4.7e-06 | – |
| fast_gate | ≤ 1 | 14/95 (15%) | 2.30 | 0.047 | 0.00013 | 3 |
| fast_gate_recal | ≤ 1 | 14/95 (15%) | 2.83 | 0.057 | 0.00099 | 3 |

Share of time gated: normal EEG 12.0%, 30 min before seizures 11.2% (means over steps).

## Decision by the rule fixed in v1.34 (≤ 5 setting)

* **fast_gate:** target met and better than chance: yes; at most 5% fewer seizures warned: yes (25% vs 28%); false alarms cut by at least 10% (4.59 vs 4.77): no; or more seizures warned at no more false alarms: no. Qualifies: **no**.
* **fast_gate_recal:** target met and better than chance: no; at most 5% fewer seizures warned: yes (25% vs 28%); false alarms cut by at least 10% (5.83 vs 4.77): no; or more seizures warned at no more false alarms: no. Qualifies: **no**.

**No gate is adopted; the device keeps the fast schedule without a movement gate.**
