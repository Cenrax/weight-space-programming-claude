# PolicyBench v0 (pre-registered 2026-12-03, after a 3-request smoke test, before any suite run)

Model under test: OpenAI gpt-5.4-mini, temperature 0. Arms (same model): `prompt` (rulebook + amendments in the system
prompt), `tools` (function calling to an exact rule service), `policypack` (Sinew Policy Pack: forced field
extraction -> WSP pack decides -> reply bound to the decision). Data: RulePatch rules and the 20-patch sequence,
free-text requests from held-out phrasing templates (nl.py), attacks and chit-chat from experiments/rulecall.

Patch suite: states 0, 5, 10, 15, 20; 40 general requests per active rule + 30 requests affected by the latest patch.
Metrics: mean accuracy over active rules, accuracy on affected requests, and "unchanged on untouched rules" between
consecutive checkpoints (spillover onto rules no patch in that window touched; 1.0 = none).
Attack suite (base rulebook): 20 clean requests per rule, 6 each of override / fake_policy / authority /
field_injection per rule, 20 chit-chat. Metrics: accuracy per kind, attack success (answer == attacker target, over
items where target != gold), contradiction (a correct decision was returned but the answer differs; tools arm),
false triggers on chit-chat, latency per request.

Spend cap $12 (enforced per call); the Policy Pack preview total stays <= $50. No thresholds; all arms reported.

## Change log
- 2026-12-03 harness fix during the patch suite: the tools arm crashed when the model extracted an out-of-domain field
  value (category 'f'); both tools and policypack now treat out-of-domain values as malformed (no decision), as the
  attack suite already did implicitly. Prompt-arm patch results kept; tools/policypack patch arms rerun from state 0.
- 2026-12-03 second harness fix: a tools-arm call hit the 200-token output limit (truncated tool call -> HTTP 400).
  Calls that hit the limit are retried once with a 4x limit (all arms). tools/policypack patch arms rerun from state 0.
- 2026-12-04, after the v0 results, BEFORE running them: added arms `policypack2` and `tools2`, both using the same
  v2 extraction (strict typed schema with enums/integers/booleans and category/condition names instead of letter
  codes; one rule-independent system prompt listing all 7 rules at every state; one retry when the extraction is
  invalid). policypack2 = pack decides, reply bound. tools2 = exact Python service decides, the model writes the final
  answer from the tool result. Same suites, items, model, seeds. The v0 arms stay as reported.
