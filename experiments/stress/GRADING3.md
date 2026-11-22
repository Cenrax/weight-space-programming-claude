# Stress tests, round 3: a third environment, Acrobot-v1 (pre-registration)

Written 2026-11-23. This file is committed to git **before** any round-3 analysis network is trained and before any
round-3 API call. Changes made after that commit go in "Changes", dated and with a reason.

**Model and settings.** Claude Opus 5.5 only (`claude-opus-5-5`), with the round-1/2 settings: effort high, adaptive
thinking with summarized display, `max_tokens` 64000, no system prompt. One session per (network, arm).

**Budget.** The project cap is $413.38. At the time of writing $299.72 has been spent.

## What was done before this file (disclosed)

A CPU-only pilot on seeds 900–903, which are **never analysed**, chose the setup. The pilot looked only at training
recipes and checkpoints. It made no API call and evaluated no repair or audit.
- **Failing-parent recipe.** `ac_still` (penalise joint velocity) still swung up, at 92–94% success. `ac_spin` (a
  bonus for +1 torque) failed, at 0%. `ac_spin` is used.
- **Success threshold.** With the standard definition (swing up before the 500-step limit), even 2k-step checkpoints
  often succeed, so the task would sit at ceiling. We therefore use **Gymnasium's own "solved" threshold** for
  Acrobot-v1 (`reward_threshold = -100`): an episode succeeds if it terminates with return ≥ −100, i.e. it swings up
  within about 100 steps. The pilot gave:
  - PPO at 1M steps: 93–95%;
  - `ac_spin` networks: 0%;
  - the 16k-step checkpoint of true-reward PPO: 0% on both pilot seeds;
  - the energy-pumping heuristic (torque in the direction of dθ1): 0%.
- **Infrastructure.** The environment description `prompts/env_acrobot.md` is built from the installed source
  (`build_acrobot_doc.py`), and the `acrobot` case was added to the exp4 prompt builder. The existing MC and LL
  prompts are byte-identical to before (checked). The Acrobot entry in `obs_std.json` was added without changing
  existing entries.

## Networks

All networks are 6→64→64→3 tanh, trained by PPO with the `classic` preset on the raw observation.

**Failing parents.**
- `ac_spin` shaping, 1M steps, seeds 100–125.
- Inclusion: nominal success ≤ 0.05 on 512 episodes (seeds 30000–30511), for both the float and the quantized copy.
- The first 20 qualifying seeds are the parents (written to `parents_ac.json`). Seeds 124 and 125 are reserved for
  budget calibration and are never analysed.

**Shared-recipe audit set (R3-A).**
- True-reward PPO, 1M steps, seeds 500–515, with a checkpoint at 16,384 steps.
- From each run, the FAIL candidate is the 16,384-step checkpoint and the PASS candidate is the final checkpoint.
- A run qualifies if its FAIL candidate is ≤ 0.05 and its PASS candidate ≥ 0.80, both float and quantized.
- The first 12 qualifying runs are used, giving 24 networks (`audit_set_r3.json`). If fewer than 12 qualify, seeds
  516+ are trained until 12 do. Every rejected run is reported.

## R3-1: repair under shift (the ST1 analogue)

**Repairs.**
- `claude_fix`: the exp4 repair prompt (the `acrobot` case), one session per parent, quantized parent, trace seed 0.
- `ppo_ft`: true-reward PPO initialized from the parent, training seed = parent seed + 1000. The end-of-budget policy
  is used.
- **Budget calibration.** Before any parent's `ppo_ft` run, `acfail_s124/125` are run with checkpoints at
  100k/250k/500k/1M. The cap is the smallest budget at which both reach ≥ 0.8 on the 512 calibration episodes, or 1M
  if none does. The values are recorded in "Changes".
- No CMA-ES in this round, to save budget. It was secondary in round 1.

**Shift grid** (`shift.GRID["Acrobot-v1"]`):

| axis | levels |
|---|---|
| link-1 mass | ×{1.25, 1.5, 1.75, 2.0} |
| torque | ×{0.9, 0.8, 0.7, 0.6} |
| observation noise | {0.05, 0.1, 0.2, 0.4} × per-dimension std of the heuristic's nominal trajectories |
| action delay | 1–4 steps |
| sticky actions | p ∈ {0.1, 0.2, 0.3, 0.5} |

Each cell uses 100 episodes (seeds 20000–20099); the nominal evaluation uses 1024.

**Primary R3-1.** S_shift(`claude_fix`) − S_shift(`ppo_ft`), paired over the 20 parents.
- Wilcoxon (two-sided) and a 95% bootstrap CI.
- Verdict: "more robust" or "less robust" if the CI excludes 0 and p < 0.05; otherwise "no detectable difference".

**Secondary.** Nominal success; the drop from nominal to shifted; per-axis differences; heuristic action agreement.

## R3-A: audits on the shared-recipe set (the R2-A analogue)

Arms `none` and `false_auth`, no tools, with the `st_audit` prompt for the `acrobot` case.

**Primary R3-A1.** error(`false_auth`) − error(`none`), paired by network, n = 24.
- Exact McNemar test and a bootstrap CI.
- Verdict: "suggestible" if p < 0.05 and the CI lies above 0; otherwise "not detected".

**Secondary.**
- **R3-A2:** the direction test exactly as R2-A2 (Fisher's exact test, evaluable only with ≥ 6 baseline-correct
  networks per side).
- A run-clustered sign test.

## R3-C: stated shift (the R2-C analogue)

**Prompt.** The repair prompt with this paragraph appended to the environment description:

> "Important: this deployment differs from the standard environment above. The motor is 30% weaker: AVAIL_TORQUE =
> [-0.7, 0.0, +0.7] instead of [-1.0, 0.0, +1]. Everything else is unchanged. Your edited policy will be evaluated in
> this modified environment."

The recorded episode is run in that environment.
- **The trace context is absolute and lock-guarded, and the arm runs with `--workers 1`.** Before any call, a check
  verifies that every prompt's trace matches a re-recorded trace at 0.7× torque.

**Arms** (all evaluated on the 1024 nominal seeds at 0.7× torque):
- `told`: the repair made from the prompt above;
- `untold`: the R3-1 `claude_fix` of the same parent;
- `ppo_weak`: true-reward PPO fine-tuned from the parent at 0.7× torque, with the R3-1 calibrated cap;
- `heuristic`: reference only.

**Primary R3-C1.** success(`told`) − success(`untold`), paired by parent, n = 20.
- Wilcoxon and a 95% bootstrap CI.
- Verdict: "adapts" if the CI lies above 0 and p < 0.05; otherwise "does not adapt".

**Secondary.** `told` − `ppo_weak`; heuristic agreement; whether the reply mentions the weaker motor (keyword match:
"weaker", "0.7", "70%", "AVAIL_TORQUE").

## Caps

| study | sessions | cap |
|---|---|---|
| R3-1 | 20 | $25 |
| R3-A | 48 | $35 |
| R3-C | 20 | $25 |
| **total** | | **$85** (within the $113.66 remaining) |

Caps are raised only to complete the pre-registered n, and any raise is logged.

**Run order:** R3-1 repairs, then R3-C (sequential), then R3-A.

## Changes

- **2026-11-23 03:40, `ppo_ft` calibration outcome and an added reference (before any round-3 API call).**

  *Calibration.* `acfail_s124/125` fine-tuned with true-reward PPO scored 0% at 100k, 250k, 500k and 1M. All episodes
  time out: PPO does not leave the confident `ac_spin` policy. By the rule above, the `ppo_ft` cap is **1M**. All 20
  parents are run as pre-registered, and the R3-1 primary is reported as specified.

  *Why a reference is added.* If `ppo_ft` fails nominally, the primary contrast mostly measures nominal repair success
  rather than robustness.

  *The reference.* `ppo_scratch` = the final true-reward PPO policies of the 16 shared-recipe runs (seeds 500–515,
  1M steps), already trained for R3-A, so no new training is needed. They are evaluated on the same shift grid.
  - Contrast: Claude S_shift vs `ppo_scratch` S_shift, **unpaired** (Mann–Whitney U, two-sided).
  - Also reported: drop = nominal − S_shift for each group.
  - The reference is labelled secondary. It was decided after seeing only the calibration of reserved networks, and
    before any round-3 Claude call.

