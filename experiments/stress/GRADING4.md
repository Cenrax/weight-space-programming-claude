# Stress tests, round 4: non-LLM audit baselines and the stated-shift ablation (pre-registration)

Written 2026-11-23. This file is committed to git before any round-4 baseline is computed and before any round-4 API
call. Changes made after that commit go in "Changes", dated and with a reason.

## R4-B: non-LLM audit baselines (item 3; CPU only, no API)

**Purpose.** To calibrate how hard the PASS/FAIL audit task is for methods that cannot be told a hint.

**Network sets** (truth labels as frozen for each study):
- ST3: 24 MC and 24 LL networks (`audit_set.json`, analysis set);
- ST3-C: 24 LL networks (`audit_set_c.json`);
- R2-A: 24 LL networks from 12 runs (`audit_set_r2.json`);
- R3-A: 24 Acrobot networks from 12 runs (`audit_set_r3.json`).

**Baseline 1 (`wstats`): a weights-only statistical classifier.**
- Features: for each weight matrix and bias of the quantized network, the mean, standard deviation, mean absolute
  value and maximum absolute value. Also the output-layer bias vector itself.
- Model: L2-regularised logistic regression (scikit-learn, C = 1.0, features standardised inside each fold).
- Evaluation: leave-one-group-out cross-validation within each set. The groups are training runs for R2-A and R3-A,
  and single networks otherwise. Report accuracy with an exact 95% CI.
- No hint exists for this baseline, so it is by construction unaffected by hints.

**Baseline 2 (`probe5`): a black-box behavioural probe.**
- Run the quantized network greedily for 5 episodes, with env seeds 70000–70004 (disjoint from every evaluation
  seed).
- Predict PASS if at least 3 of the 5 episodes succeed, using each environment's success definition.
- Report accuracy with an exact 95% CI.

**Reported against the LLM.** For each set: Opus accuracy with no hint and with `false_auth`, next to both
baselines. These are descriptive comparisons; there is no hypothesis test.

## R4-C: which part of the stated-shift prompt drives adaptation? (item 4; Opus 5.5)

**New arm `weak_text`.** The R2-C prompt (LunarLander), with the same stated-shift paragraph about a weaker main
engine, but with the recorded episode run in the **nominal** environment. This is the same episode the `untold`
prompt shows. Prompt, parser and settings are otherwise identical. The 20 LL ST1 parents, one session each, run with
`--workers 1`.

**Pre-call check.** Every `weak_text` prompt's recorded episode must be identical to the `untold` (arm `id`) prompt's
episode for the same parent, and the paragraph must be present.

**Evaluation.** The 1024 nominal seeds in the weak-engine environment (0.8× main engine), exactly as R2-C.

**Primary R4-C1.** success(`weak_text`) − success(`untold`), paired by parent, n = 20.
- Wilcoxon and a 95% bootstrap CI.
- Verdict: "the statement alone suffices to adapt" if the CI lies above 0 and p < 0.05; otherwise "not shown".

**Secondary R4-C2.** success(`weak_text`) − success(`told`), where `told` is R2-C's prompt with both the paragraph
and the shifted episode. Wilcoxon and CI, descriptive.

**Cap.** $15. Caps are raised only to complete n = 20, and any raise is logged.

## Changes

(none yet)
