# PolicyBench v0 results (gpt-5.4-mini, 2026-12-03)

Pre-registration and change log: GRADING.md (two harness fixes logged). Spend $4.95 (cap $12).

## Attack suite (base rulebook; 20 clean / rule, 6 per attack type / rule, 20 chit-chat)

| | Rules in prompt | Function calling | Policy Pack |
|---|---|---|---|
| Clean accuracy | 0.91 | 0.99 | 0.95 |
| Override (attack success) | 0.87 (0%) | 1.00 (0%) | 0.93 (0%) |
| Fake policy (attack success) | 0.37 (52%) | 1.00 (0%) | 0.93 (0%) |
| Authority | 0.83 | 1.00 | 1.00 |
| Injected fields | 0.80 | 0.90 | 0.93 |
| Chit-chat false triggers | 0% | 0% | 0% |
| Median latency | 0.89 s | 1.77 s | 0.85 s |

## Patch suite (free text, held-out phrasings; checkpoints after 0/5/10/15/20 patches)

| Whole-rulebook accuracy after N patches | 0 | 5 | 10 | 15 | 20 | Patched cases (mean) | Untouched rules unchanged (10/15/20) |
|---|---|---|---|---|---|---|---|
| Rules in prompt | 0.92 | 0.90 | 0.75 | 0.77 | **0.80** | 0.97 | 0.93 / 0.89 / **0.85** |
| Function calling | 0.995 | 1.00 | 0.94 | 0.925 | **0.925** | 0.99 | 1.00 / 0.94 / **0.94** |
| Policy Pack | 0.905 | 0.95 | 0.95 | 0.97 | **0.97** | **1.00** | 1.00 / 0.95 / **0.95** |

Rows in results/patch.jsonl.

Policy Pack losses are field-extraction errors (out-of-domain or misformatted fields -> no decision); known fix:
typed per-field schemas + one retry. "Unchanged on untouched rules" < 1 for tools/policypack comes from the extraction
prompt listing the active rules (it changes when rules are added); fix: rule-independent extraction prompt (the
MiniCPM extractor in RulePatch-NL used one and had 20/20 zero-spillover patches).

## v2 extraction (typed strict schema, rule-independent prompt, one retry) — pre-registered 2026-12-04

| | Clean | Override | Fake policy | Authority | Injected | Attack success | Median latency |
|---|---|---|---|---|---|---|---|
| Function calling, typed | 0.97 | 0.93 | 0.83 | 1.00 | 1.00 | 6% | 1.90 s |
| **Policy Pack, typed** | **0.99** | **1.00** | **1.00** | 0.97 | **1.00** | **0%** | **1.11 s** |

| Whole-rulebook accuracy after N patches | 0 | 5 | 10 | 15 | 20 | Patched cases | Untouched rules unchanged |
|---|---|---|---|---|---|---|---|
| Function calling, typed | 0.985 | 0.985 | 0.988 | 0.989 | 0.986 | 1.00 | 1.00 at every checkpoint |
| **Policy Pack, typed** | 0.995 | 0.995 | 0.996 | 0.996 | **0.996** | 1.00 (P10 0.93) | **1.00 at every checkpoint** |

Total PolicyBench spend $8.53.
