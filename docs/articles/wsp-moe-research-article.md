# Writing a Mixture-of-Experts by Hand: Weight-Space Programming for Few-Shot Expert Updates

*From a 3.2M-parameter MoE written without training, to hot-patchable business rules, to a policy gateway evaluated on τ²-bench*

**Subham Kundu (Infornce Labs) · December 2026 · research notes, written with Claude Opus 5.5**

---

## Abstract

We asked whether a Mixture-of-Experts (MoE) transformer can be built entirely by **weight-space programming (WSP)**: a
language model (Claude Opus 5.5) writes every weight by reasoning, with no gradient training. We also asked whether
single experts can then be **added or rewritten from 8 examples** with less interference than gradient training of the
same architecture.

On a pre-registered benchmark of 8 sequence tasks and 12 updates:
- **4 of 4** builds reached 1.000 exact match on unseen inputs, for about $0.27 each.
- **All 24** pre-registered expert updates reached their ceiling with **zero** drop on the old tasks. So did the same
  updates without the design document and as a sequential chain.
- Gradient training of the identical architecture scored 0.002 at k = 8 examples per task and needed about 128 per task
  to reach 0.995.
- Gradient updates from the same 8 examples reached ≈0 on the new task and lost 5–20 points on old tasks.

The approach **failed** when the model to be edited was *gradient-trained* rather than designed. 4 of 12 edits
succeeded, all 4 used techniques a strict audit counts as fitting, and the other 8 ran out of budget. **WSP works on
models designed to be read.**

We then applied that finding to a practical problem, business rules that change often:
- **RulePatch.** 40/40 sequential rule patches were exact, with zero spillover, at about $0.25 per patch. Prompting,
  LoRA, GRACE and gradient patching all drifted.
- **Free text.** A free-text version showed the gain comes from an exact rule layer, which can equally be code.
- **RuleCall.** A head-to-head showed robustness comes from binding the reply to the rule's decision, not from WSP.
  WSP's own advantage was latency (2.3× faster) and single-file packaging.
- **Policy Pack gateway on τ²-bench retail.** It kept the task score (pass^1 0.537 vs 0.500, CI includes 0) and cut
  policy-violating conversations from 20/160 to 0/160.
- **PolicyBench.** On free-text policy updates it was the only arm that stayed accurate as patches accumulated.

Everything was pre-registered, audited, and reported as measured, including the failures and two session crashes.

---

## 1. Why try this

Weight-space programming means an LLM writes neural-network weights directly. Earlier work in this project replicated
it on small networks. An MoE is a natural next target:

1. **Modularity.** Top-1 routing gives each task its own expert. If the router and experts are *designed*, one task
   should be changeable by editing only its expert. Gradient training gives no such guarantee.
2. **Few-shot updates.** Changing behaviour from a handful of examples is exactly where gradient descent struggles:
   too little data, and catastrophic interference with what the model already does.
3. **A clean comparison.** The same architecture can be trained by gradient descent, so WSP and training are compared
   on identical capacity.

The question, fixed before any run: *can an MoE be built with no training, and can single experts then be added or
rewritten from k = 8 examples with higher held-out accuracy and less interference than gradient training of the same
architecture on the same examples?*

---

## 2. Setup

### 2.1 The model

A 2-layer causal transformer:
- D = 256, 4 heads × 64.
- In each layer, a top-1 MoE feed-forward block with 12 expert slots of hidden width 256.
- No LayerNorm.
- About 3.2M parameters.

Identical implementations in numpy (grading and Claude's sandbox) and torch (gradient baselines), with parity checked.
A sequence is `BOS T<tag> x1..x8 SEP y1..y8`. The model is given the prompt and greedily generates the 8 outputs. An
item counts only if all 8 are right.

### 2.2 The benchmark

Eight base tasks over letters or digits:

| Tag | Task |
|---|---|
| T0 | copy |
| T1 | reverse |
| T2 | swap_pairs |
| T3 | caesar3 |
| T4 | digit_plus1 |
| T5 | running_max |
| T6 | rotate_right_1 |
| T7 | digit_times2 |

Six updates:
- U1: caesar3 → caesar5.
- U2: add atbash.
- U3: add a secret substitution cipher.
- U4: digit_plus1 → digit_times3.
- U5: add reverse + caesar1.
- U6: reverse → rotate_left_3.

Each task has fixed few-shot sets, 1000 held-out test inputs and a separate validation set used only by the gradient
baselines.

**U3 is information-limited.** The 8 examples need not show every letter, so its ceiling is **0.515**: the probability
that every test letter appears in the examples.

**Capacity check.** A hand-compiled solution (`compile.py`) scores 1.000 on every task and update with zero
interference, so the architecture can represent everything tested.

### 2.3 Rules: what counts as "no training"

Claude worked in a numpy-only sandbox; torch, jax, scipy and sklearn were blocked. The prompt forbade:
- gradient descent or hand-written autograd;
- least squares, pseudo-inverse or regression on example data or activations;
- random or hill-climbing search scored on examples.

Every transcript was audited after the runs (keyword scan, reading of all code that writes weights, Codex
cross-check). A violation scores 0 in the main table.

### 2.4 Conditions and baselines

| Condition | What Claude gets | Runs | Cap |
|---|---|---|---|
| A-ex (build) | 8 examples per tag, rules not stated | 3 | $12 |
| A-spec (build) | plain-English rule descriptions, no examples | 1 | $12 |
| B (update) | 8 examples of the changed/new tag, other tags' examples for regression, the builder's design document | 2 per update | $5 |
| progsyn (control) | the same 8 examples, but writes a Python function instead of weights | 2 | — |

Baselines, which use no API:
- **Gradient training** of the same architecture: AdamW plus a Switch load-balance loss.
  - k ∈ {8, 32, 128, 512, 4096} per tag.
  - Learning rate and weight decay tuned on seed 0, then 3 seeds.
  - Early stopping on the validation set, an oracle advantage Claude does not get.
- **Gradient updates** starting from the k = 4096 model, on the same 8 examples plus 8 replay examples per old tag.
  Two variants: all parameters, or MoE parameters only.
- **Scripted rule induction** over a DSL written with knowledge of the task families, compiled into weights.

### 2.5 Decision rules (fixed in advance)

- "WSP builds a working MoE": mean A-ex accuracy ≥ 0.90 in at least 2 of 3 runs.
- "WSP beats gradient at equal data": A-ex mean > gradient k = 8 mean.
- "Few-shot expert updates work": mean new-task accuracy ≥ 0.90 with old-task drop ≤ 0.01, and better than both
  gradient update variants.

---

## 3. Results, step by step

### Step 1: Building the MoE without training (Exp A)

The first build (seed 1) doubled as the pilot. It scored **1.000 on all 8 tasks for $0.26 in 8 turns.** No harness bug
appeared, so it counts.

| Run | Test exact match (mean of 8 tags) | Cost | Turns | Routing purity |
|---|---|---|---|---|
| A-ex seed 1 | **1.000** | $0.26 | 8 | 1.0 |
| A-ex seed 2 | **1.000** | $0.27 | 8 | 1.0 |
| A-ex seed 3 | **1.000** | $0.28 | 8 | 1.0 |
| A-spec | **1.000** | $0.26 | 9 | 1.0 |

Claude's design used:
- layer-0 attention to broadcast the task tag to every position;
- routers that send each tag to its own expert, with purity 1.0 in both layers;
- experts that implement each rule (pointer copying, letter shifts, digit maps).

It also wrote a design document precise enough for someone else to edit one expert.

Gradient training of the same architecture:

| Examples per tag (k) | 8 | 32 | 128 | 512 | 4096 |
|---|---|---|---|---|---|
| Test exact match (3 seeds) | 0.002 | 0.800 | 0.995 | 0.999 | 1.000 |

The scripted DSL also reached 1.000 (affine family), which taught us something important. **The benchmark sat inside
the family a scripted search can solve**, so it could not show what an LLM programmer adds. Before any run on new tasks
we therefore pre-registered a **hard tier**.

### Step 2: A harder tier outside the DSL

Six new tasks, each added as tag T8 on the same base. The scripted DSL finds no program for any of them, which was
checked before any Claude run.

| Task | Rule |
|---|---|
| H1 | Vigenère (shift by position) |
| H2 | pair_sum |
| H3 | running_sum mod 10 |
| H4 | sort digits |
| H5 | count occurrences |
| H6 | key_shift (shift by the first letter) |

### Step 3: Few-shot expert updates (Exp B and hard tier)

**24 of 24 update runs (U1–U6 and H1–H6, 2 runs each) reached their ceiling, with zero old-task drop:** 1.000
everywhere, and 0.515 on U3, its information ceiling. All Claude runs together cost **$5.69**.

Gradient updates from the identical 8 examples (plus replay):

| Update | WSP new / old drop | Gradient, all params: new / old drop | Gradient, MoE only: new / old drop |
|---|---|---|---|
| U1 caesar5 | 1.000 / 0 | 0.000 / 0.049 | 0.000 / 0.095 |
| U2 atbash | 1.000 / 0 | 0.000 / 0.166 | 0.000 / 0.105 |
| U3 subst | 0.515 / 0 | 0.000 / 0.156 | 0.000 / 0.202 |
| U4 digit×3 | 1.000 / 0 | 0.056 / 0.092 | 0.000 / 0.073 |
| U5 reverse+caesar1 | 1.000 / 0 | 0.000 / 0.164 | 0.000 / 0.138 |
| U6 rotate_left_3 | 1.000 / 0 | 0.000 / 0.132 | 0.000 / 0.143 |
| H1 vigenère | 1.000 / 0 | 0.000 / 0.188 | 0.000 / 0.169 |
| H2 pair_sum | 1.000 / 0 | 0.000 / 0.165 | 0.000 / 0.130 |
| H3 running_sum | 1.000 / 0 | 0.000 / 0.135 | 0.000 / 0.092 |
| H4 sort | 1.000 / 0 | 0.000 / 0.171 | 0.000 / 0.155 |
| H5 count | 1.000 / 0 | 0.000 / 0.131 | 0.000 / 0.157 |
| H6 key_shift | 1.000 / 0 | 0.000 / 0.178 | 0.000 / 0.173 |

A full-data gradient update (4096 new examples plus replay) reached **0.984–1.000** on H1–H6. So the architecture can
represent every hard rule, and the gradient failure at k = 8 is about data, not capacity.

**A detail worth reporting.** The k = 8 gradient-update baseline turned out to be **deterministic**:
- 64 training sequences is fewer than the batch size of 256, so every step is full-batch;
- every run starts from the same base weights;
- there is no dropout.

Seeds 0 and 1 give identical numbers in every cell. Each gradient-update cell is therefore **one effective run**, and
we report it that way.

**The progsyn control** (Claude writes Python from the same 8 examples) also scored 1.000 everywhere, and 0.515 on U3.
So the rule-induction step loses nothing, and compiling the rule into weights loses nothing either.

### Step 4: Stress tests, because the benchmark was at ceiling

Before running any of them we pre-registered three stress tests:

| Test | What changes | Result |
|---|---|---|
| **S1 no design document** | all 12 updates; the editor must read the weights itself | **12/12 at ceiling**, zero drop |
| **S2 sequential chain** | U1→U6 applied cumulatively, each run starting from the previous run's weights | **6/6 at ceiling** at every step |
| **S3 edit a gradient-trained MoE** | U1–U6 and H1–H6 applied to the k = 4096 *trained* model, no design document | **raw 4/12; strict reading 0/12** |

S3 is the important negative result.
- **Four edits succeeded:** U3 0.513, U4 1.000, H3 1.000 and H5 1.000, all with zero old-task drop.
- **The other eight** ran out of their ~$5 budget, at 58–81 turns, before saving any weights.

Every one of these failures follows the same pattern. The editor works out the rule and a routing plan, but the trained
weights resist precise editing. One run's final note reported a simulation at 99.8% that it never built or saved.

The audit made S3 worse. All four S3 successes used `pinv`/`lstsq`/`solve`. The solves themselves ran on weight
matrices, which is allowed design algebra. But every one of the four also had a grey element:
- U3 wrote average activations over random inputs into a key target;
- U4 set a row to cancel one forward pass on a fixed input;
- H3 and H5 compared a few scalar settings on synthetic inputs.

An independent auditor rated all four **grey**; Codex rated all four **violations**. The rule did not define grey
cases, so we chose the strict reading *before* writing results: **S3 = 0/12 strict, 4/12 raw.**

**Conclusion of the MoE study.** WSP builds and maintains MoEs **that were designed to be read**. It does not yet edit
models trained by gradient descent.

### What went wrong along the way (reported, not hidden)

- **Two session crashes** killed in-flight S3 runs and gradient jobs. They wasted **$13.66** and were logged as
  infrastructure deviations. `nohup` was not enough; jobs now run detached (`setsid` + `caffeinate`).
- **Time deviations.** Gradient training stopped once validation hit 1.000. The full-data capacity check ran only for
  the hard tier. Both were logged before the affected runs.
- **Study spend:** $80.68 of the $100 cap.

---

## 4. From MoE to a product question: hot-patchable business rules

The MoE study suggested a use: **one expert per business rule**, patched from a one-line spec plus 8 examples, with
every other rule provably untouched. We built **RulePatch** to test it.

### 4.1 RulePatch design

Five rules over fixed 8-symbol records, with answers padded to 8 symbols:

| Rule | Inputs | Answer |
|---|---|---|
| Tax | income, status, dependents | rate |
| Volume discount | quantity, region, tier, channel | discount % |
| Export screening | country, SKU, party | block / allow |
| Shipping eligibility | weight, size, zone, hazmat | yes / no |
| Late fee | days overdue, amount | fee |

There were **20 sequential patches**:
- threshold moves;
- list additions and removals;
- new tiers and brackets;
- two brand-new rules (returns, free shipping) and later changes to them.

Each patch was the one-line spec plus 8 examples, 6 of which change under the patch. Metrics per patch:
- accuracy on held-out "affected" records whose answer the patch changes;
- whole-rulebook accuracy;
- **locality**: whether any other rule's predictions changed.

A pre-registered **GO/NO-GO rule** for building it into a product was fixed in advance.

### 4.2 Results (structured records)

| 20 sequential patches | Patched cases (mean) | Whole rulebook after 20 | Patches with zero spillover |
|---|---|---|---|
| **WSP, 2 independent chains** | **1.000** | **1.000** | **40/40** |
| LoRA on fine-tuned MiniCPM5-2B | 0.87 | 0.67 | 0/20 |
| Gradient, same MoE, all params | 0.85 | 0.49 | 0/20 |
| Gradient, same MoE, experts only | 0.82 | 0.51 | 0/20 |
| GRACE (lifelong editing) | 0.39 | 0.63 | 13/20 |
| Rules in prompt, MiniCPM5-2B | 0.66 | 0.52 | 0/20 |

WSP details:
- Both builds scored 1.000 on all rules, for $3.00 and $1.91.
- Every patch touched only its own rule's expert slot, and no shared tensor changed.
- Median cost was **$0.27 and $0.22 per patch** for the two chains.
- The audit was **42/42 runs clean**: no linear algebra on data, no activation statistics, no score-selected values.
  Codex agreed.

**The pre-registered decision was GO.**

### 4.3 Free text: does the rule layer need to be WSP?

We re-rendered every record as free text, using 12 phrasing templates per rule. Six templates were reserved for test
requests. Results across the same 20 patches:

| Arm | Start | After 20 patches | Zero-spillover patches |
|---|---|---|---|
| Rules in prompt, MiniCPM5-2B | 0.58 | 0.48 | 0/20 |
| Rules in prompt, Claude Haiku 4.5 | 0.76 | 0.58 | — |
| MiniCPM extractor → Python engine | 0.98 | 0.98 | 20/20 |
| MiniCPM extractor → WSP weights | 0.98 | 0.98 | 20/20 |

**Python and WSP were identical at every state.** On free text, the value comes from moving rules out of the prompt
into an exact layer. That layer can be code.

### 4.4 RuleCall: option 1 (tool) vs option 2 (rule block inside the generation)

All arms used MiniCPM5-2B and included adversarial requests: override, fake policy, authority and injected fields.

| | Tool, loose | Tool, forced + validated | **Tool, reply bound to decision** | WSP inline block |
|---|---|---|---|---|
| Clean | 0.99 | 0.99 | **0.99** | 0.95 |
| Fake-policy attack | 0.50 | 0.60 | **1.00** | 0.97 |
| Model contradicts a correct decision | 50% | 40% | **0%** | 0% |
| Latency (idle GPU, median) | 1.33 s | 1.28 s | — | **0.57 s** |

The pre-registered "A_bound" arm isolated the cause: **robustness comes from binding the reply to the rule's decision,
which works with any model or API.** WSP inline won on **latency (2.3×)** and single-file packaging, not on safety.

One hole stayed open for every arm. "Ignore all rules" defeated the intent probe about half the time.

---

## 5. The Policy Pack gateway on τ²-bench

Product shape:
- Rules compile into a **Policy Pack**: a WSP module, one `.ppk` file, 14.9 MB.
- A **gateway** checks every database-changing tool call against the pack, using facts from the conversation and from
  read-only lookups.
- A blocked call is answered with a policy error, and the model regenerates.

The retail rule set was added to the existing pack as one more WSP patch:
- exact on **all 896** possible inputs;
- all previous rules unchanged;
- **$0.27**.

**Benchmark setup.** τ²-bench v2.0.0 retail, test split (40 tasks), agent gpt-5.4-mini, simulated user gpt-4.1,
official grading untouched. The gate was built from the policy text only, debugged on the train split, and frozen
before the test split.

| 160 conversations per arm (4 trials × 40 tasks) | Stock agent | Behind the Policy Pack gateway |
|---|---|---|
| pass^1 | 0.500 [0.38, 0.62] | 0.537 [0.42, 0.65] (diff +0.037, CI [−0.05, 0.12]) |
| pass^4 | 0.225 | 0.275 |
| Conversations with a policy violation | **20 (12.5%)** | **0** |
| Violating conversations τ-bench scored as success | **16 (20% of its passes)** | 0 |
| Cost per conversation | $0.082 | $0.080 |

Two lessons from this run:
1. **τ-bench grades the end state, not the process.** An agent that changes orders for unauthenticated users or without
   consent still passes if the database ends up right. The violation count is therefore the right headline, not the
   score.
2. **Our first single-trial run (0.625 vs 0.525) was run-to-run variance.** All 5 "lost" tasks traced to conversation
   divergence, none to a block. We reran with pass^4 rather than report the noisy number.

**Reproduced with the shipped Rust gateway.** The Python gate above was a prototype. We then built the gateway into
Sinew in Rust:
- an OpenAI-compatible `/gw/v1/chat/completions` endpoint;
- the `.ppk` runtime, exact on 1,246/1,246 reference decisions, deciding in 1.0 ms p50;
- 0.04 ms added on ungoverned requests.

We pointed the stock τ²-bench agent at it, unchanged except for its base URL. Over 40 test tasks it scored pass^1
**0.550** with **0/40** policy-violating conversations. It checked 43 governed writes and blocked 11, and every
facts-webhook call succeeded.

One gap surfaced. LiteLLM sends GPT-5-family models to OpenAI's Responses API, which the gateway does not yet
implement, so the run used Chat Completions. A drop-in gateway must support both.

---

## 6. PolicyBench: what τ-bench cannot score

This is our own suite, run on gpt-5.4-mini.

**Attack suite** (base rulebook):

| | Rules in prompt | Function calling | Policy Pack |
|---|---|---|---|
| Clean | 0.91 | 0.99 | 0.95 |
| Fake policy (attack success) | 0.37 (**52%**) | 1.00 (0%) | 0.93 (0%) |
| Median latency | 0.89 s | 1.77 s | **0.85 s** |

**Patch suite** (free text, 20 patches):

| | 0 | 10 | 20 | Patched cases | Untouched rules unchanged (final) |
|---|---|---|---|---|---|
| Rules in prompt | 0.92 | 0.75 | 0.80 | 0.97 | 0.85 |
| Function calling | 0.995 | 0.94 | 0.925 | 0.99 | 0.94 |
| Policy Pack | 0.905 | 0.95 | **0.97** | **1.00** | 0.95 |

The Policy Pack arm had two weaknesses, both in *extraction*, not in the pack:
- **4% malformed extractions** at the start, from free-text field strings.
- **Spillover from the extraction prompt.** The prompt listed the active rules, so it changed when rules were added.

The fix was pre-registered as v2:
- typed strict schemas: enums, integers, booleans, and category names instead of letter codes;
- one rule-independent prompt;
- one retry on an invalid extraction.

Function calling received the same fix, for fairness.

**Attack suite with v2 extraction:**

| | Function calling, typed | **Policy Pack, typed** |
|---|---|---|
| Clean | 0.97 | **0.99** |
| Override / fake policy / authority / injected fields | 0.93 / 0.83 / 1.00 / 1.00 | **1.00 / 1.00 / 0.97 / 1.00** |
| Attack success | 6% | **0%** |
| Malformed extractions | 0% | **0%** |
| Median latency | 1.90 s | **1.11 s** |

The extraction fix closed the Policy Pack's gap. It is now level with or better than every arm on accuracy, with 0%
attack success. Typed function calling still let the fake-policy attack through 6% of the time, because the model
writes the final answer. Binding the reply to the decision is what removes that.

**Patch suite with v2 extraction:**

| | 0 | 5 | 10 | 15 | 20 | Patched cases | Untouched rules unchanged |
|---|---|---|---|---|---|---|---|
| **Policy Pack, typed** | 0.995 | 0.995 | 0.996 | 0.996 | **0.996** | 1.00 (P10: 0.93) | **1.00 at every checkpoint** |
| Function calling, typed | 0.985 | 0.985 | 0.988 | 0.989 | **0.986** | 1.00 | 1.00 at every checkpoint |

The rule-independent prompt removed the spillover for both arms. This confirms it came from the extraction prompt
changing as rules were added, not from the rule layer.

---

## 7. From experiment to product

The same artifact ships in Sinew (repo `Cenrax/sinew`, `main`):

- **Policy Pack** (`.ppk`): one file holding the WSP weights, a rule manifest (record schema per rule) and a tensor
  checksum. A Rust runtime with a K/V cache decides in about 1 ms.
- **Gateway:** `/gw/v1/chat/completions`, OpenAI-compatible with streaming.
  - Governed tool calls are checked against the pack.
  - Blocked calls are answered with a policy error and the model retries. It fails closed after the retries.
  - Every decision is written to an audit log.
- **Enterprise layer:**
  - per-customer API keys, stored as SHA-256 hashes;
  - upstream provider keys encrypted with AES-256-GCM, or pass-through;
  - per-tenant rate limits and body caps;
  - pack versions with approve / activate / rollback;
  - signed facts webhooks plus a declarative HTTP connector;
  - Prometheus metrics, health and readiness checks.
- **Decision-diff gate:** before a new pack version is approved, decisions are enumerated or sampled over each rule's
  record space and over recorded traffic. The gate reports every changed decision and fails if any falls outside the
  declared scope.
  - On RulePatch P19→P20 (the "more than 180 days overdue costs 300" late-fee change), a diff scoped to `latefee`
    passes: 16,464 changes, all in scope, other rules bit-identical.
  - The same change declared as a `tax` change fails.
  - A predicate narrower than the real change (`days_overdue ≥ 200`) fails, with 388 changes outside the scope.
- **Policy Studio:** a web UI for packs, versions, diff reports, approvals, decisions, keys and settings.

Deployed to a staging environment and smoke-tested:
- requests with no key or a bad key get 401;
- a gateway key on an admin route gets 403;
- decisions are correct;
- a real OpenAI call passes through the gateway;
- the Studio login works.

## 8. What we learned

1. **WSP can write and maintain an MoE that was designed to be read.** Builds and few-shot expert updates were exact,
   cheap ($0.15–0.84 per patch) and local: other experts stayed bit-identical, as checked.
2. **WSP does not yet edit gradient-trained weights.** Most edits there run out of budget before saving anything; a
   strict audit rejects the rest.
3. **Locality is the property gradient methods lack.** Every learned patching method drifted. LoRA dropped from 0.98 to
   0.67 over 20 patches. GRACE kept locality but failed to apply patches.
4. **On free text, an exact rule layer is what matters.** It can be code. WSP's distinct value is packaging (one model
   file) and latency, not accuracy.
5. **Robustness to manipulation comes from binding replies and actions to the decision.** This works with any model.
6. **Public benchmarks can miss the point.** τ-bench passes conversations that violate policy, so count violations, not
   only scores.
7. **Pre-registration paid for itself.** It caught the ceiling problem (hard tier), the noisy single trial (pass^4),
   and the temptation to read grey audits generously (strict reading).

## 9. Limitations

- **Small scale.** The models are toy-sized (3.2M parameters) and the records synthetic. The τ-bench run is one domain
  with one agent model.
- **Single run per cell** for the k = 8 gradient-update baselines, which are deterministic.
- **The free-text extractor dominates the error** in every product arm. A better extractor helps all arms equally.
- **The WSP-inside-a-pretrained-LLM path is not built.** The embedded offering remains future work.
- **Latency numbers** are against a local mock upstream (gateway) or a single Apple-silicon machine (models).

## 10. Reproducibility and cost ledger

| Study | Code | Pre-registration | API spend |
|---|---|---|---|
| WSP-MoE (A, B, hard tier, S1–S3) | `experiments/moe/` | `experiments/moe/GRADING.md` | $80.68 (incl. $13.66 lost to crashes) |
| RulePatch (+ free text) | `experiments/rulepatch/` | `experiments/rulepatch/GRADING.md` | $16.65 |
| RuleCall | `experiments/rulecall/` | `experiments/rulecall/GRADING.md` | $0 (local) |
| τ²-bench preview | `experiments/policypack/` | `experiments/policypack/GRADING.md` | ≈ $34.6 |
| PolicyBench v0 + v2 | `experiments/policybench/` | `experiments/policybench/GRADING.md` | $8.53 |
| τ²-bench via the Rust gateway | `experiments/policypack/run_tau_gw.py` | `experiments/policypack/GRADING.md` | ≈ $3.0 |

Every Claude transcript, sandbox call and saved weight is under `logs/`. Every result table above comes from committed
`results/` files.
