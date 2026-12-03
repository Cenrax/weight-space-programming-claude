# RulePatch: grading rules (pre-registered 2026-12-03, before any API call)

## Question

Can business rules be served by a Mixture-of-Experts model whose rule experts are written by weight-space
programming (WSP), and then hot-patched from a one-line spec + 8 examples, with (a) higher accuracy on the changed
behaviour and (b) less collateral change to other rules than open-LLM alternatives? Decides whether rule
hot-patching becomes a Sinew feature.

## Fixed setup

- Benchmark `rules.py`: 5 base rules (tax rate, volume discount, export screening, shipping eligibility, late fee)
  over fixed 8-symbol structured records, and 20 sequential patches P01-P20 (16 parameter changes: thresholds,
  list entries, tiers, caps, steps; 2 new rules added on T5, T6; 2 changes to those new rules). Each patch = the
  one-line spec in `PATCHES` + 8 examples (6 whose answer the patch changes + 2 random; 8 random for added rules).
- Held-out: 1000 general records per active tag (labelled by the current rule book) and up to 300 "affected" records
  per patch (answer differs before vs after; P15 has only 22). All disjoint from every few-shot example.
- Model (WSP and same-architecture gradient arms): `experiments/moe/model.py` unchanged (2 layers, D=256, 4 heads,
  12 expert slots, ~3.2M params).

## Metrics (after every patch)

- affected_acc: exact match on the patch's affected records (the patch worked).
- mean_acc: mean exact match over all active tags on the general records (whole rulebook correct now).
- locality: fraction of other tags' general-record predictions identical before vs after the patch (1.0 = no
  collateral change). For WSP also: changed tensors / expert slots, and whether any shared tensor changed.
- cost ($, turns) and wall time per patch.
- LLM arms are evaluated on the first 150 general records per tag and the first 100 affected records (compute);
  WSP and gradient arms report both full sets and these same subsets (`*_sub`); comparisons use the subsets.

## Arms

1. WSP (Claude Opus 5.5, effort high, numpy sandbox): build from the rulebook text + 8 examples per rule ($12 cap),
   then P01..P20 applied cumulatively by successive runs, each given the design document + all previous change
   notes ($4 cap each). A patch that saves no weights counts as failed (model unchanged) and the chain continues.
   2 independent chains (seeds 1, 2). The first build (seed 1) is the pilot: discarded only for a harness bug.
2. Python rule engine (`RuleBook`): exact by construction; the "just use code" reference. Not a competitor for the
   weights question, but the bar any model-based method is compared against for the product decision.
3. In-context LLM: MiniCPM5-2B (Llama architecture; strongest <=3B on arithmetic per Codex check), thinking off,
   greedy. System prompt = rulebook text + 8 examples per rule; a patch appends the amendment + its 8 examples.
   Every state 0..20.
4. In-context frontier reference: Claude Haiku 4.5, same prompt, states 0, 10, 20, 100 general records per tag
   (budget), if the cap allows.
5. Fine-tuned LLM: MiniCPM5-2B + LoRA trained on 4096 records per base rule (the "trained rule model"); each patch
   = continued LoRA training on its 8 examples + 8 replay records per other active tag; lr chosen on P01 with an
   oracle validation set (advantage the WSP arm does not get).
6. Lifelong editing: GRACE (own implementation following Hartvigsen et al. 2023: codebook adaptor on one MLP layer
   with deferral radius) applied on top of the trained rule model, edits = the 8 patch examples; WISE via EasyEdit
   if it installs and runs on MPS/CPU (otherwise reported as not run, with the error). AlphaEdit, MEMOIR, ELDER,
   RLEdit not run (CUDA-only releases or fact-triple formats; documented).
7. Same-architecture gradient (`grad.py`): MoE trained on 4096 records per base rule (also the capacity check), then
   sequential fine-tuning per patch (all params | MoE params only), lr tuned on P01 with oracle validation.

## Rules for Claude and audit

As stated in the prompt (run.py RULES): no gradient descent/autograd; no least squares / pinv / regression on
example inputs, outputs or activations; no statistics of activations written into weights; no loop that tries
several values and keeps the best-scoring. Linear algebra on weight matrices alone is allowed; testing and fixing by
reasoning is allowed. Every successful run is audited (keyword scan + reading of the code path to the saved
weights, cross-checked by Codex). Grey cases are scored by the strict reading (as decided in the MoE study); raw
scores shown alongside.

## Decision rule (Sinew go / no-go), fixed now

GO if, averaged over the 2 WSP chains: mean affected_acc over P01-P20 >= 0.95; locality == 1.0 on >= 19 of 20
patches; final mean_acc (after P20) >= 0.95; patches pass the audit; and WSP beats every LLM arm (3-6) on both mean
affected_acc and final mean_acc. Otherwise NO-GO, reported with the reasons. Median cost per patch is reported; a
GO also needs median cost <= $2 per patch to be viable as a product feature.

## Budget

Separate $75 cap for this study (run.py enforces it). If the cap is reached mid-chain, the chain stops and is
reported as incomplete; no extra spend without asking the user.

## Change log
- 2026-12-03, before any free-text run: added RulePatch-NL (idea #1: rules applied to free-text requests), `nl.py`
  + `nl_eval.py`. Requests are rendered from the same records (gold exact); 12 phrasing templates per rule, 0-5 for
  everything shown to any method, 6-11 only for test. 100 general requests per active tag + 60 affected per patch.
  Arms: (a) MiniCPM5-2B in-context with the rulebook (free-text examples), states 0-20; (b) MiniCPM5-2B extractor
  (rule-independent few-shot prompt, run once) -> WSP chain weights at each state; (c) same extractor -> Python
  RuleBook; (d) Claude Haiku 4.5 in-context, states 0/10/20, 40 general + 30 affected (spend counted against the
  $75 cap). Questions, no pass thresholds: does (a) misapply/drift; do (b),(c) fix it; is (b) == (c), i.e. does the
  rule layer need to be WSP weights at all. A market scan (Codex) is saved as results/market_scan_codex.txt.
- 2026-12-03 harness fixes during the runs (no result affected): GRACE answer() recursed into itself (relaunched
  after the fix, no partial results kept); Haiku call used an unsupported `temperature` kwarg (relaunched). Outcome:
  see RESULTS.md. Pre-registered decision: GO.
