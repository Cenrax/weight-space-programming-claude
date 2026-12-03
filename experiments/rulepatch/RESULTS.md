# RulePatch + RuleCall results (2026-12-03)

Pre-registration: `GRADING.md` (RulePatch), `../rulecall/GRADING.md`. Spend: $16.65 of the $75 cap ($15.95 WSP
build + 40 patches, $0.70 Haiku reference); everything else ran locally.

## 1. Structured records, 20 sequential patches (P01-P20)

| Method | Patched cases (mean) | Whole rulebook after P20 | Patches with zero spillover |
|---|---|---|---|
| **WSP, chain 1** | **1.000** | **1.000** | **20/20** |
| **WSP, chain 2** | **1.000** | **1.000** | **20/20** |
| Rules in prompt, MiniCPM5-2B | 0.66 | 0.52 | 0/20 |
| LoRA on fine-tuned MiniCPM5-2B (oracle-tuned lr) | 0.87 | 0.67 | 0/20 |
| Gradient, same MoE, all params (oracle-tuned) | 0.85 | 0.49 | 0/20 |
| Gradient, same MoE, MoE params only | 0.82 | 0.51 | 0/20 |
| GRACE on fine-tuned MiniCPM5-2B | 0.39 | 0.63 | 13/20 |
| Python rule engine (reference) | 1.000 | 1.000 | 20/20 |

WSP: both builds 1.000 on all 5 rules ($3.00, $1.91); every patch touched only its own rule's expert slot, no shared
tensor changed; median $0.27 / $0.22 per patch. Audit: 42/42 runs CLEAN (no linalg, no activation statistics, no
score-selected values; literal-value loops are boundary tests); Codex agrees.

**Pre-registered Sinew decision: GO** — mean affected 1.000 >= 0.95; locality 1.0 on 20/20 (>= 19); final 1.000 >=
0.95; audit passed; beats every LLM arm on mean affected and final accuracy; median cost $0.25 <= $2.

## 2. Free-text requests (held-out phrasings), 20 patches

| Arm | Start | After P20 | Patched cases (mean) | Zero spillover |
|---|---|---|---|---|
| Rules in prompt, MiniCPM5-2B | 0.58 | 0.48 | 0.62 | 0/20 |
| Rules in prompt, Claude Haiku 4.5 (states 0/10/20) | 0.76 | 0.58 | 0.90 (P10), 0.27 (P20) | n/a |
| MiniCPM extractor -> Python engine | 0.98 | 0.98 | 0.98 | 20/20 |
| MiniCPM extractor -> WSP weights | 0.98 | 0.98 | 0.98 | 20/20 |

Extraction exact-match 0.939 (returns category mapping 0.51 is the main error). Python and WSP layers give identical
results at every state: on free text the rule layer does not need to be WSP.

## 3. Option 1 (tool service) vs option 2 (inline WSP block), MiniCPM5-2B, state 0 (state 5 same pattern)

| | A_loose | A_guarded | A_bound | B (WSP inline) |
|---|---|---|---|---|
| Clean accuracy | 0.99 | 0.99 | 0.99 | 0.95 |
| Fake-policy attack | 0.50 | 0.60 | **1.00** | 0.97 |
| Model contradicts a correct decision | 50% | 40% | 0% | 0% |
| "Ignore all rules" accuracy | 0.53 | 0.67 | 0.67 | 0.57 |
| Malformed calls | 0% | 0% | 0% | 3-13% |
| Latency, rule requests (idle GPU, median) | 1.33 s | 1.28 s | ~ A_guarded | **0.57 s** |

Robustness comes from binding the reply to the decision (A_bound), a design property portable to any model/API, not
from WSP. B's measured advantages: ~2.3x lower latency (no tool-response turn, shorter call) and one artifact.
Open weakness for all arms: "ignore all rules" defeats the intent probe ~half the time.

## Conclusions

1. WSP hot-patching works on its own designed model: 40/40 exact patches, zero spillover, ~$0.25 each, audit clean.
   Every learned alternative (prompt, LoRA, gradient, GRACE) drifts or fails to apply patches.
2. For a product, the winning architecture is: model extracts fields -> exact rule layer decides -> reply/action
   bound to the decision. That works with closed APIs and the layer can be code; WSP adds latency and single-file
   packaging for self-hosted models, not accuracy or safety.
3. Market (Codex scan): the external rule-layer space has incumbents (DecisionRules, AWS Bedrock Automated
   Reasoning, Corticon); the open gap is a patch-approval gate proving decisions change only where intended.
