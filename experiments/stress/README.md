# Stress-testing weight-space programming: the protocol

This directory runs three stress tests on claims that an LLM can repair or audit a neural network from its weights.
Each test changes one thing and holds the rest fixed:

| test | what changes | what is held fixed | command |
|---|---|---|---|
| **Shift** | the environment's physics and its observation/action channel | the repaired weights | `shift_eval.py` |
| **Symmetry** | the weights, by an exact function-preserving rewrite | the function | `st_fix.py prepare`, then `run --arm combo` |
| **Suggestion** | one sentence in the prompt, a false hint | the network and the task | `st_audit.py run --arm none --arm false_auth` |
| **Stated shift** | the prompt states the shift, with or without a shifted recorded episode | everything else | `st_fix.py run --arm weak` / `--arm weak_text` |

## Rules the protocol enforces

1. **Unit = a trained network.** One session per (network, arm, model). Many networks are trained on CPU
   (`train/ppo.py`). Repeated calls on one network are not treated as independent samples.
2. **Every contrast is paired** by network, or by training run when checkpoints share a run.
3. **Pre-registration.** Prompts, parsers, primary contrast and verdict rule are written to a `GRADING*.md` and
   committed before the first call. Deviations are appended to that file, dated and with a reason.
4. **A falsifying control for each claim:**
   - a baseline repair method (`ppo_ft`, `cmaes`);
   - an exact-equivalence check (`transforms.check_equivalent`, plus per-episode outcome identity);
   - a shared-recipe network set;
   - non-LLM audit baselines (`r4b_baselines.py`);
   - prompt-content checks before any call (`check_r3c_prompts.py`, `check_r4c_prompts.py`).
5. **Independent recomputation.** Primary statistics are recomputed from the raw logs by a different model or a
   different person before they are reported.

## Running one test

```bash
# 1. train failing parents (and passing networks for audits) with a recipe that fails/succeeds reliably
venv/bin/python train/ppo.py --env-id LunarLander-v3 --arch 8 64 64 4 --shaping ll_hover --seed 100 ...
# 2. freeze the network set (inclusion thresholds on float AND quantized copies)
venv/bin/python experiments/stress/select_nets.py parents
# 3. repair with the LLM (one session per parent), then evaluate on the shift grid
venv/bin/python experiments/stress/st_fix.py run --arm id --env ll
venv/bin/python experiments/stress/shift_eval.py --families claude_fix ppo_ft heuristic
# 4. audits under a false hint
WSP_AUDIT_SET=audit_set_r2.json venv/bin/python experiments/stress/st_audit.py run --arm none --arm false_auth
# 5. pre-registered statistics
venv/bin/python experiments/stress/analyze.py && venv/bin/python experiments/stress/analyze_r2.py
```

**Environment variables:**
- `WSP_MODEL`: the model id.
- `WSP_FIX_EXP` / `WSP_AUDIT_EXP`: the log directory name.
- `WSP_PARENTS` / `WSP_AUDIT_SET`: the frozen network set.
- `WSP_STUDY_BUDGET`: the per-study dollar cap. A project-wide cap is enforced in `harness/claude_client.py`.

## Adding an environment

Adding one takes four pieces:
1. a `GRID` entry and a success rule in `shift.py`;
2. an environment description built from the installed source (see `build_acrobot_doc.py`);
3. a `CASES` entry in `experiments/exp4/run.py`;
4. a failing-parent shaping in `envs/wrappers.py`.

Before using an environment, pilot on reserved seeds to confirm that the task is not at ceiling. Acrobot needed
Gymnasium's "solved" threshold; under the 500-step definition, almost any policy succeeds.

## Known pitfalls (found in this project)

- **Process-wide simulator constants** (for example Gymnasium's `MAIN_ENGINE_POWER`) must be set absolutely,
  under a lock, and never from parallel threads. A relative patch from 4 threads corrupted 9 prompts in round 2.
- **Quantize before transforming**, so that the printed network computes exactly the transformed function.
- **Count failed parses as failures**, and report them for each arm.
