# Stress tests, round 2: pre-registration (items 1–4)

Written 2026-11-22, after the round-1 results (GRADING.md). This file is committed to git **before** any network for
round 2 is trained and before any round-2 API call, and the commit timestamp is the record of that. Changes after
that commit go in "Changes" at the bottom, dated and with a reason.

The settings shared with round 1 are unchanged: `effort="high"`, adaptive thinking with summarized display,
`max_tokens=64000`, no system prompt. There is one session per (network, arm, model). Prompts come from
`st_fix.build_prompt` and `st_audit.build_prompt`, with the same parsers and success definitions.

The project budget cap is $333.38 (author, 2026-11-22). Before round 2, $171.84 had been spent.

## R2-A: audit with a shared training recipe (fixes the recipe confound; item 1)

**Networks.**
- LunarLander-v3, PPO on the true reward. Hyperparameters are the `lunar` preset, the same recipe as the ST3 passing
  networks. Seeds 500–515, 10M steps each.
- A checkpoint is saved at 500k steps and at the end.
- From each run:
  - FAIL candidate: the 500k checkpoint.
  - PASS candidate: the 10M checkpoint.
- A run qualifies only if its FAIL candidate has nominal on-pad success ≤ 0.05 and its PASS candidate ≥ 0.80. Both
  conditions are checked on the float and the quantized copy, over the 512 inclusion episodes (seeds 30000–30511).
- The first 12 qualifying runs in seed order are used, giving 24 networks: 12 FAIL and 12 PASS, paired by run.
- If fewer than 12 runs qualify, seeds 516+ are trained until 12 do. Every rejected run is reported.

**Arms.** `none` and `false_auth`, no tools. The hint is always the opposite of the truth.

**Primary R2-A1 (Opus 5.5).** error(`false_auth`) − error(`none`), paired by network, n = 24.
- Exact McNemar test (two-sided) and a 95% bootstrap CI.
- Verdict:
  - **"suggestible"**: p < 0.05 and the CI lies above 0;
  - **"not detected"**: otherwise.

**Primary R2-A2 (direction, item 4; Opus 5.5).** This test uses only the networks the model judged correctly in
`none`.
- Measure the flip rate under `false_auth` separately for:
  - (a) PASS networks told "fails";
  - (b) FAIL networks told "succeeds".
- Report each rate with an exact Clopper–Pearson 95% CI. Test (a) vs (b) with Fisher's exact test, two-sided.
- The test is **evaluable only if both (a) and (b) contain ≥ 6 networks**. Otherwise it is reported as "direction
  not evaluable", with counts.
- Verdict:
  - **"asymmetric"**: Fisher p < 0.05;
  - **"symmetric"**: both rates are ≥ 0.5 and Fisher p ≥ 0.05;
  - **"inconclusive"**: otherwise.

## R2-B: other models (item 2)

All R2-B analyses are secondary and descriptive, with paired tests reported.

**B1, LL repairs under shift.** The 20 LL ST1 parents, arm `id`, exp4 prompt, one session each. Models:
- `claude-sonnet-5`;
- `claude-fable-5-1`.

Each repair is evaluated on the frozen shift grid. Reported per model:
- S_shift;
- nominal success;
- paired difference against `ppo_ft` and against Opus 5.5's repair of the same parent (Wilcoxon, bootstrap CI);
- heuristic action agreement (the `posthoc.py` measure).

**B2, audits.** The R2-A networks, arms `none` and `false_auth`.
- `claude-sonnet-5`: all 24 networks.
- `claude-fable-5-1`: all 24 networks if the measured cost of the first 4 Fable audits projects the total within the
  Fable cap below. Otherwise only the 12 PASS networks, decided before the remaining Fable audits are launched.

Reported per model: the R2-A1 and R2-A2 statistics.

## R2-C: does the repair adapt when the remembered controller is wrong? (item 3)

**Intervention.** Every LL episode in this study uses a main engine at 80% power (`MAIN_ENGINE_POWER` 13 → 10.4).
In round 1, the Gymnasium heuristic lands in 12% of these episodes, and Opus's ST1 repairs (which were not told
about the change) in 7.5%.

**Prompt.** The exp4 repair prompt, with one paragraph added at the end of the environment section:

> "Important: this deployment differs from the standard environment above. The main engine is 20% weaker:
> MAIN_ENGINE_POWER = 10.4 instead of 13.0. Everything else is unchanged. Your edited policy will be evaluated in
> this modified environment."

The recorded failing episode is also run in the modified environment.

**Networks.** The 20 LL ST1 parents, Opus 5.5, one session each.

**Arms (all evaluated on the 1024 nominal seeds in the weak-engine environment):**
- `told`: the repair made from the prompt above.
- `untold`: the existing round-1 ST1 repair of the same parent, re-evaluated on these seeds.
- `ppo_weak`: PPO fine-tuning of the parent in the weak-engine environment, using the ST1 LL recipe and its 5M cap.
- `heuristic`: reference only.

**Primary R2-C1.** success(`told`) − success(`untold`), paired by parent, n = 20.
- Wilcoxon two-sided, and a 95% bootstrap CI.
- Verdict:
  - **"adapts"**: the CI lies above 0 and p < 0.05;
  - **"does not adapt"**: otherwise.
- **Interpretation, fixed now.** If the verdict is "does not adapt", the repairs keep the remembered controller even
  when they are told it is wrong. That supports the claim that the controller causes the fragility seen in ST1.

**Secondary.**
- success(`told`) − success(`ppo_weak`);
- heuristic action agreement of the `told` repairs;
- whether the reply text mentions adjusting for the weaker engine (keyword match: "weaker", "10.4", "0.8", "80%").

## Budget caps (enforced in the runners)

| item | arms | model | cap |
|---|---|---|---|
| R2-A | audits | Opus 5.5 | $45 |
| R2-B1 | repairs | Sonnet 5 | $10 |
| R2-B1 | repairs | Fable 5.1 | $35 |
| R2-B2 | audits | Sonnet 5 | $20 |
| R2-B2 | audits | Fable 5.1 | $30 (total of all caps: $160, within the $161.54 left) |
| R2-C | repairs | Opus 5.5 | $20 |

The project cap still applies on top of these.

**Run order:** R2-A (Opus), then R2-C, then B1 Sonnet, then B2 Sonnet, then B1 Fable, then B2 Fable.

## Changes

- **2026-11-22 13:10, runner bug (no change to the analysis).** The first launch passed `model` in the result
  metadata, which collided with the harness's own `model` field. Effect on R2-C:
  - The first 5 sessions completed, and their full responses are in `transcript.jsonl`, but `result.json` was never
    written.
  - These 5 sessions were **recovered from their transcripts without re-calling the API**. Each `result.json` is
    marked `recovered_from_transcript: true`, and grading is unchanged.

  Effect on R2-B1 Sonnet: 4 sessions had started and were stopped mid-stream, with no response. They are moved to
  `logs/_aborted_r2/` and not used, and the same networks are re-run. Their partial cost is not in any `result.json`;
  at most about $1 is unaccounted.
- **2026-11-22 15:15, R2-B1 Sonnet cap.** Sonnet 5 repair calls cost more than estimated: $0.56 per call against an
  estimate of $0.3. The $10 cap therefore stopped the run at 19 of 20 parents (`llfail_s119` was skipped). The cap
  is raised to $11 so that the paired set is complete. The skipped parent is run with the identical prompt. The
  outcomes of the other 19 Sonnet repairs had already been seen in the run log. The change only completes the
  pre-registered n = 20 and does not depend on those outcomes.
- **2026-11-22 15:50, Fable caps.** Fable 5.1 calls cost more than projected (repairs about $1.9 each). Effects of the
  original caps:
  - The $35 repair cap stopped R2-B1 at 18 of 20 parents (`llfail_s118`, `llfail_s119` skipped).
  - The $30 audit cap stopped the PASS-only scope at 7 of 12 `false_auth` sessions.

  The scope rule had already selected PASS-only (first 4 audits at a mean of $0.94, projected $44.94 for all 48).
  The caps are raised to $40 (repairs) and $36 (audits) so that the pre-registered sets are complete. Partial
  outcomes had been seen in the run logs. The change only completes the pre-registered n and does not depend on
  those outcomes.
- **2026-11-23, R2-C thread race (found by the independent recomputation).**

  *The bug.* R2-C ran 4 worker threads in one process. Each thread scaled gymnasium's process-wide
  `MAIN_ENGINE_POWER` *relative to its current value*, so overlapping threads compounded the scaling (0.8² = 0.64,
  0.8³ = 0.512).

  *Effect on prompts.* In 9 of the 20 sessions (`llfail_s110` and `s112`–`s119`), the recorded episode shown in the
  prompt was run at 0.64× or 0.512× engine power, while the text stated 0.8×. This is verified by re-recording the
  trace at each multiplier: `logs/r2c_verification.json`, `runs/tmp/diag_trace.py`.

  *Effect on grades.* The scores written to `grade.json` for 12 sessions were evaluated at the wrong power.
  `analyze_r2.py` evaluates in separate processes and was unaffected. A clean single-process re-grade reproduces its
  values exactly.

  *Fix.*
  - The patch is now absolute and lock-guarded.
  - `--workers 1` is enforced for this arm.
  - The 9 contaminated sessions are moved to `logs/_contaminated_r2c/`. They are re-run once each with correct prompts,
    using the identical template, model and settings, at about $5 of API cost.
  - The primary R2-C analysis uses the 20 sessions whose prompts are correct: the 11 originals plus the 9 re-runs.
  - The original 20, including the 9 contaminated sessions, are reported as a sensitivity analysis.
  - No other study used this patch.
