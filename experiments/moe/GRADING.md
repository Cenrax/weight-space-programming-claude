# WSP-MoE: grading rules (pre-registered 2026-12-02, before the first API call)

## Question

Can a Mixture-of-Experts transformer be built entirely by weight-space programming (no gradient training), and can
single experts then be added or rewritten from k = 8 examples, with higher held-out accuracy and less interference
than gradient training of the same architecture on the same examples?

## Fixed setup

- Model: `model.py`. 2-layer causal transformer, D=256, 4 heads x 64, top-1 MoE FFN with 12 expert slots
  (hidden 256) per layer, no LayerNorm, ~3.2M parameters. Identical numpy (grading, Claude's sandbox) and torch
  (gradient baselines) implementations; parity checked.
- Benchmark: `tasks.py`. 8 base tags (copy, reverse, swap_pairs, caesar3, digit_plus1, running_max,
  rotate_right_1, digit_times2) and 6 updates (U1 caesar3->caesar5, U2 add atbash, U3 add secret substitution
  cipher, U4 digit_plus1->digit_times3, U5 add reverse+caesar1, U6 reverse->rotate_left_3).
- Few-shot sets: `fewshot(tag, rule, k)` with fixed seeds, nested in k. Test: 1000 unseen inputs per tag, disjoint
  from the 128-shot pool. Validation (gradient baselines only): 200 per tag, disjoint from both.
- Capacity check (`compile.py`): a hand-compiled solution scores 1.000 on every base tag and update with zero
  interference, so the architecture can represent everything tested.

## Metrics

- Primary: exact match (all 8 output tokens) on the 1000 test inputs, per tag; Exp A reports the mean over T0..T7.
- Exp B: new-task exact match; old-task mean exact match after the edit, and its drop vs before; number of changed
  scalars; which tensors changed; whether untouched expert slots are bit-identical.
- Routing: per tag, fraction of y-position tokens sent to that tag's modal expert in each layer (purity), and
  whether different tags use different experts.
- Cost: dollars and turns per run.

## Conditions (Claude Opus 5.5, effort high, sandbox with numpy only)

- A-ex: build all weights from the 8 examples per tag (rules not stated). 3 independent runs (seeds 1-3), $12 cap
  each.
- A-spec: build from plain-English rule descriptions, no examples. 1 run (a second if budget allows).
- B: each of U1..U6 applied independently to the base build, with 8 examples of the new/changed tag, the other
  tags' 8 examples for regression checks, and the builder's design document. 2 runs each, $5 cap each.
  Base = the A-ex run with the highest accuracy on its own visible examples; ties -> lowest seed. Chosen without
  looking at test accuracy.
- Ablation (if budget allows): B without the design document (U2, U3), and a sequential chain (U1..U6 applied
  cumulatively by successive runs).
- Control, progsyn: Claude writes a Python function per job from the same 8 examples (no weights). This is the
  ceiling for rule induction; progsyn minus WSP = what is lost by compiling into weights. 2 runs.

## Baselines (no API)

- Gradient (`train_grad.py`): same architecture, random init, AdamW, Switch load-balance loss (alpha 0.01),
  loss on output tokens, k in {8, 32, 128, 512, 4096} per tag. lr in {3e-4, 1e-3, 3e-3} x wd in {0, 0.1} tuned on
  seed 0, then 3 seeds. Early stopping and tuning both use the validation set, an oracle advantage Claude does not
  get. For Exp B: start from the k=4096 model and update on the same 8 examples (+8 replay per old tag): (a) all
  parameters, (b) MoE parameters only (routers + experts); tuned the same way.
- Scripted induction (`induce.py`): rule search over a DSL we wrote knowing the task families (pointer + affine
  map, pointer + lookup table, running max), compiled with `compile.py`. Variant without the affine family.

## Rules for Claude and audit

Claude may not fit weights to data by any numerical optimisation (gradient descent, hand-written autograd, least
squares / pinv / regression on example data or activations, random or hill-climbing search scored on examples).
torch / jax / scipy / sklearn are blocked. After the runs, every transcript is audited (keyword scan plus a reading
of all code that writes weights, cross-checked by Codex). A run that breaks the rule is reported as a violation
and scored 0 in the main table (raw score shown separately).

## Decision rules

- "WSP builds a working MoE without training": mean A-ex test exact match >= 0.90 in at least 2 of 3 runs.
- "WSP beats gradient at equal data": A-ex mean > gradient k=8 mean (3 seeds), and we report the smallest k at
  which gradient matches the A-ex median.
- "Few-shot expert updates work": mean new-task exact match over U1..U6 and runs >= 0.90 with old-task drop <= 0.01,
  and higher new-task accuracy than both gradient update variants.
- U3 (substitution cipher) is information-limited: the 8 examples need not show every letter, so its ceiling is
  below 1. Its coverage-limited ceiling (probability that all 8 test letters were seen in the examples) is
  reported next to it.
- The first A-ex run (seed 1) doubles as the pilot. If it exposes a harness bug it is discarded and logged here;
  otherwise it counts.

## Change log

- 2026-12-02, after the pilot (A-ex seed 1: 1.000 on all tags, $0.26) and the scripted-DSL baseline (1.000 on all
  base tags and U1, U2, U4, U5, U6; U3 0.515), BEFORE any run on the new tasks: the benchmark above is inside the
  family our scripted DSL covers, so it cannot show what an LLM programmer adds over a scripted search. Added a
  pre-registered hard tier H1-H6 (`tasks.HARD_UPDATES`), each added independently as new tag T8 on the same base,
  k = 8, same prompt, caps and grading as Exp B: H1 vigenere (shift by position), H2 pair_sum
  ((x_j + x_{j+1}) mod 10, y_8 = x_8), H3 running_sum mod 10, H4 sort digits, H5 count (occurrences of x_j in x),
  H6 key_shift (shift every letter by the index of x_1). The scripted DSL induction finds no program for any of
  them (checked before any Claude run). 2 Claude runs each. Gradient update baselines as in Exp B, plus a
  full-data (4096 new examples + replay) gradient update as a capacity check, since compile.py does not cover
  these rules. Decision rule for the hard tier: report per-task new-task accuracy and old-task drop for WSP vs
  gradient(k=8) vs gradient(full) vs progsyn; no pass threshold. A WSP success shows capacity; a task that every
  method fails is reported as "capacity unverified".
- The pilot (A-ex seed 1) had no harness bug and counts. (Claude overwrote the sandbox's TOK helper with its own
  variable and rebuilt it; not a harness issue.)
- 2026-12-02, after all pre-registered Claude runs (A: 4/4 builds 1.000; B and H: 24/24 updates at 1.000, U3 at its
  0.515 ceiling, zero old-task drop; $5.69 total) and BEFORE running any of the following. The benchmark is at
  ceiling, so three stress tests are added (seed 1 each, $5 cap per run, same grading):
  S1 no design document: all 12 updates (U1-U6, H1-H6) on the same base without the builder's design doc, so the
     editor must read the weights.
  S2 sequential chain: U1, U2, U3, U4, U5, U6 applied cumulatively, each run starting from the previous run's
     saved weights, given the original design doc plus the previous runs' change notes. Graded after every step
     on all tags currently defined (old tags with their current rules).
  S3 WSP on a trained MoE: U1-U6 and H1-H6 applied to the gradient-trained full-data model (train_grad
     base_full.npz), with no design document and the prompt saying the weights were trained by gradient descent.
  No pass thresholds; reported next to the main results.
- 2026-12-02 deviation (time): gradient training now stops a run once validation reaches 1.000, and the grid
  search stops at the first configuration reaching 1.000. Selection is unchanged (best state and best config are
  both the first to reach the maximum). Triggered by k=4096 taking 23 min per configuration.
- 2026-12-02 deviation (time): the full-data gradient update (capacity check) runs only for the hard tier H1-H6,
  as the change log above specified, not for U1-U6 (whose capacity compile.py already proves), with one learning
  rate (1e-3) instead of two. The k=8 gradient update variants (all params, MoE params) are unchanged.
- 2026-12-02 deviation (infrastructure): the session hosting the jobs died at ~06:41, killing the six S3 runs
  U1-U6 mid-run (none had graded or saved weights; $1.25 spent, still counted in study spend) and the gradient
  baselines at k=512. The six partial runs are marked `interrupted` and excluded from scoring; all twelve S3 runs are
  restarted from scratch with the same prompt, seed and cap. Gradient jobs resume at k=512 (k<=128 results kept);
  k=4096 seed 0 is retrained for the table, while `base_full.npz` (the S3 base, saved before the crash) is kept
  unchanged. Jobs are now launched with nohup so they survive the session.
- 2026-12-02 deviation (infrastructure, second): the restarted S3 runs U1-U6 and the Exp B gradient job were killed
  again at 11:27 when the hosting session exited (nohup was not enough). None had graded; $12.41 spent, counted in
  study spend; runs marked `interrupted`. With the user's approval, all twelve S3 runs restart from scratch (same
  prompt, seed, cap), now launched in their own process session (setsid + caffeinate). Exp B gradient restarts at U1.
- 2026-12-02 note (found after the runs, no change to procedure): the k=8 gradient update baselines are
  deterministic. 64 training sequences < batch size 256, so every step is full-batch; the start is the fixed
  base_full.npz and there is no dropout, so the seed changes nothing. Seeds 0 and 1 give identical numbers in every
  cell; each gradient-update cell is therefore one effective run, reported as such.
- 2026-12-02 audit outcome (S3), decided before writing the results: the rule does not define grey cases. All 4
  S3 successes are GREY (auditor) and VIOLATION (Codex); see results/audit_s3.md. Main table uses the strict reading:
  S3 = 0/12, raw 4/12 (U3 0.513, U4 1.000, H3 1.000, H5 1.000) shown alongside. All earlier conditions had no
  keyword hits.
