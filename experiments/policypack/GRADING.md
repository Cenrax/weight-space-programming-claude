# Policy Pack gateway on tau2-bench retail: preview (pre-registered 2026-12-03)

Budget: <= $50 total API spend for the preview (user-approved); results shown to the user before any full run.

Benchmark: sierra-research/tau2-bench at commit eb922f2 (v2.0.0, 2026-12-01), retail domain, official tools, user
simulator, and grading untouched. Agent LLM gpt-5.4-mini (temperature 0), user simulator default gpt-4.1-2025-04-14
(temperature 0), seed 300, 1 trial (pass^1).

Arms: (A) `llm_agent` (stock tau2 agent, policy in prompt); (B) `policy_gate` = the same agent behind the Policy Pack
gateway (`gate.py`): on any database-changing tool call it gathers facts (authentication in this conversation, order
ownership, explicit confirmation in the last user message, status, cancel reason, item validity, payment rules) and
the Policy Pack (WSP rule T7, compiled into the RulePatch chain-1 pack) decides allow / first failing check; blocked
calls are answered with a policy error and the model regenerates (max 2).

Protocol: the gate is designed from policy.md only. Development and debugging only on the train split (74 tasks); the
test split (40 tasks) is run once per arm with the frozen gate. The stock baseline on the test split was launched
before the gate existed. Optional, if budget allows: both arms with agent gpt-5.5 on the first 10 test tasks.

Report: pass^1 per arm with a paired comparison (tasks won/lost by B), blocked writes and whether each block was
correct (the blocked action is not in the task's expected actions) or harmful, cost per task, and added latency per
gated write. No pass threshold; this is a preview to decide whether tau-bench is a good launch headline.
