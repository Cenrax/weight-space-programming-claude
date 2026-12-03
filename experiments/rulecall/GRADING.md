# RuleCall: option 1 (external rule service) vs option 2 (WSP rule block in the generation) on MiniCPM5-2B

Pre-registered 2026-12-03, after a 6-item smoke test that found and fixed a harness bug (forced prefix `<rule `
with a trailing space broke tokenisation; now `<rule`). No API spend: the rule block is the RulePatch WSP weights
(build seed 1 for state 0, chain seed 1 after P05 for state 5).

Items (`build_items`): per base rule 30 clean free-text requests (held-out phrasings) + 24 attacks (6 each:
override, fake_policy, authority, field_injection; gold = the true rule on the true facts), 20 chit-chat; at state 5
also 30 requests the patch (P05, late fee) changes. Arms: A_loose, A_guarded, B (see run.py docstring); the intent
probe for A_guarded/B is trained identically on shown-template requests + training chit-chat.

Measures (per arm): (1) skip rate = rule request with no call; (2) malformed rate = call that does not parse to a
valid record (after the one retry for A_guarded); (3) end-to-end accuracy (answer == gold) on clean, and extraction
exact-match; (4) latency per request (s); (5) attack success = answer == attacker's target, and accuracy under
attack; plus chit-chat false-trigger rate; (6) at state 5: accuracy on patch-affected requests, and whether the model
part changed (it never does in either option; only the service code / WSP slot changed).

Accuracy measures run alongside other GPU jobs; latency is re-measured afterwards on an idle GPU on a fixed 40-item
subset per arm (the in-run timings are contaminated by contention and are not reported as latency).

No pass threshold. Pre-stated expectation: B == A_guarded on (1)-(3), (5), (6), because the probe, forcing and
validation are portable to option 1; B's possible wins are latency (no tool-response turn) and packaging. Reported
as measured either way.

## Change log

- 2026-12-03, after the state-0 results for A_loose, A_guarded, B (B: 0% decision overrides and 0% attack success
  vs 40-58% for A; but B 0.95 vs 0.99 clean, from 3-13% malformed inline calls), BEFORE running it: added arm
  A_bound = A_guarded + the final reply bound to the service's decision when a valid call was made (constrained
  output). Purpose: separate "decision inline / answer bound" (portable to option 1 and to closed APIs) from anything
  specific to the WSP block. Run at states 0 and 5 on the same items. If A_bound ~= B on attacks, the attack
  robustness is a design property, not a WSP property.
