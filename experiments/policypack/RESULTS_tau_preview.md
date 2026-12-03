# Policy Pack gateway on tau2-bench retail: preview results (2026-12-03)

tau2-bench v2.0.0 (eb922f2), retail test split (40 tasks), agent gpt-5.4-mini, user simulator gpt-4.1, official
grading. pass^4 run: 4 fresh trials per task per arm (160 conversations each). Pre-registration: GRADING.md.

| | Stock agent | Behind Policy Pack gateway | Difference (95% CI) |
|---|---|---|---|
| pass^1 | 0.500 [0.38, 0.62] | 0.537 [0.42, 0.65] | +0.037 [-0.05, +0.12] |
| pass^4 | 0.225 [0.10, 0.35] | 0.275 [0.15, 0.43] | +0.050 [-0.08, +0.18] |
| Conversations with a policy violation | 20 / 160 (12.5%) | 0 / 160 | |
| - acted before authenticating the user | 10 | 0 | |
| - acted without explicit user confirmation | 10 | 0 | |
| Violating conversations scored as SUCCESS by tau-bench | 16 (20% of its 80 passes) | 0 | |
| Cost per conversation | $0.082 | $0.080 | |

Gateway: 218 write attempts checked, 72 blocked (items 20, confirmation 19, status 12, authentication 11, payment 10);
the model recovered after blocks. Policy Pack gate rule (WSP, rule T7) exact on all 896 inputs, $0.27 to compile.
Earlier single-trial run (0.625 vs 0.525) was run-to-run variance; superseded by this run. Total preview spend
~$34.6 of the $50 cap.

## End-to-end through the shipped Rust gateway (2026-12-04)

Sinew `policy-gateway` branch, single-pack mode, stock tau2 `llm_agent` pointed at `http://127.0.0.1:8787/gw/v1`
(Chat Completions via LiteLLM's OpenAI-compatible provider — the gateway does not yet implement the Responses API,
which LiteLLM uses by default for GPT-5-family models; logged as a product gap), facts webhook = read-only lookups on
the conversation's environment keyed by `X-Sinew-Session`. Retail test split, 40 tasks, 1 trial, gpt-5.4-mini.

pass^1 0.550 (stock-agent single-trial runs 0.500-0.625); policy-violating conversations 0/40; 43 governed writes
checked, 11 blocked (auth 3, confirmation 3, status 2, payment 2, item 1); facts webhook 43/43 ok; pack decide p50
2.2 ms / p95 4.0 ms on a busy machine. Cost ~$3.0.
