"""Logged calls to non-Anthropic models (Together AI, OpenAI) with the same run-log contract as claude_client.ask:
logs/<exp_id>/<run_id>/{prompt.md, transcript.jsonl, response.md, thinking.md, result.json}.

Budgets are per provider and separate from the Claude cap: every result.json written here carries
`provider`, and claude_client.total_spend counts only provider == "anthropic" (or no provider field).

    ask_any(prompt, model="together:zai-org/GLM-5.3", exp_id=..., ...)   # dispatches; "claude-..." goes to Claude
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

from harness.logging_utils import LOGS_DIR, append_jsonl, new_run_id, now_iso, run_dir, write_result

PROVIDER_CAPS_USD = {"together": 80.0, "openai": 150.0}  # author, 2026-11-23
BASE_URL = {"together": "https://api.together.xyz/v1", "openai": None}
KEY_ENV = {"together": "TOGETHER_API_KEY", "openai": "OPENAI_API_KEY"}
# $ per 1M tokens (input, output). Together: from its /v1/models listing (2026-11-23). OpenAI: official pricing page
# (gpt-6-astra, prompts <= 272k tokens).
PRICES = {
    "together:moonshotai/Kimi-K3.1-Pro": (2.0, 10.0),
    "together:zai-org/GLM-5.3": (1.4, 4.4),
    "together:deepseek-ai/DeepSeek-V4-Pro-0813": (1.32, 3.96),
    "together:openai/gpt-oss-120b": (0.15, 0.6),
    "openai:gpt-6-astra": (10.0, 50.0),
}
if os.environ.get("WSP_PRICE") and os.environ.get("WSP_MODEL") and os.environ["WSP_MODEL"] not in PRICES:
    # USD per million input, output tokens for a model without an entry above (audit_bench.py --price IN,OUT)
    PRICES[os.environ["WSP_MODEL"]] = tuple(float(x) for x in os.environ["WSP_PRICE"].split(","))
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


class ProviderBudgetExhausted(RuntimeError):
    pass


def provider_of(model: str) -> str:
    return model.split(":", 1)[0] if ":" in model else "anthropic"


def provider_spend(provider: str, logs_root: Path | str = LOGS_DIR) -> float:
    tot = 0.0
    for p in Path(logs_root).glob("*/*/result.json"):
        try:
            r = json.loads(p.read_text())
        except (ValueError, OSError):
            continue
        if r.get("provider") == provider:
            tot += float(r.get("cost_usd") or 0)
    return tot


def check_provider_budget(provider: str) -> float:
    # audit_bench.py sets WSP_PROVIDER_CAP_USD so that logs shipped with the paper do not count against a new run
    cap = float(os.environ.get("WSP_PROVIDER_CAP_USD", PROVIDER_CAPS_USD[provider]))
    s = provider_spend(provider)
    if s >= cap:
        raise ProviderBudgetExhausted(f"{provider} spend ${s:.2f} reached the ${cap:.0f} cap")
    return cap - s


def _client(provider: str):
    from openai import OpenAI
    from harness.claude_client import load_env
    load_env()
    return OpenAI(api_key=os.environ[KEY_ENV[provider]], base_url=BASE_URL[provider], max_retries=2,
                  timeout=1800.0, default_headers={"User-Agent": "wsp-stress/1.0"})


def ask_oai(prompt: str, *, model: str, exp_id: str, run_id: str | None = None, max_tokens: int = 64000,
            effort: str | None = "high", condition: str | None = None, extra: dict | None = None,
            max_attempts: int = 6, **_ignored: Any):
    """Single-turn call (no tools). Returns an object with .text, .thinking, .usage, .cost_usd, .stop_reason,
    .log_dir, .run_id, .tokens_in, .n_turns (mirrors claude_client.AskResult for the fields the runners use)."""
    provider = provider_of(model)
    name = model.split(":", 1)[1]
    check_provider_budget(provider)
    run_id = run_id or new_run_id()
    d = run_dir(exp_id, run_id)
    (d / "prompt.md").write_text(prompt)
    tpath = d / "transcript.jsonl"
    tpath.write_text("")
    kw: dict[str, Any] = {"model": name, "messages": [{"role": "user", "content": prompt}]}
    if provider == "openai":
        kw["max_completion_tokens"] = max_tokens
        if effort:
            kw["reasoning_effort"] = effort
    else:
        kw["max_tokens"] = max_tokens
    append_jsonl(tpath, {"event": "request_config", "time": now_iso(), "provider": provider,
                         **{k: v for k, v in kw.items() if k != "messages"}})
    write_result(d, exp_id=exp_id, run_id=run_id, model=model, provider=provider, condition=condition,
                 status="running", **(extra or {}))
    client = _client(provider)
    err = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = client.chat.completions.create(**kw)
            break
        except Exception as e:  # retry transient errors; record each
            err = e
            append_jsonl(tpath, {"event": "retry", "attempt": attempt, "error": f"{type(e).__name__}: {e}"[:500]})
            if attempt == max_attempts:
                write_result(d, status="error", error=f"{type(e).__name__}: {e}"[:500])
                raise
            time.sleep(min(120.0, 5.0 * 2 ** (attempt - 1)) * (0.75 + 0.5 * random.random()))
    ch = resp.choices[0]
    raw = ch.message.content or ""
    reasoning = getattr(ch.message, "reasoning_content", None) or getattr(ch.message, "reasoning", None) or ""
    think = "\n\n".join([reasoning] + [m.group(0) for m in _THINK.finditer(raw)]).strip()
    text = _THINK.sub("", raw).strip()
    u = resp.usage
    tin, tout = int(getattr(u, "prompt_tokens", 0) or 0), int(getattr(u, "completion_tokens", 0) or 0)
    pin, pout = PRICES[model]
    cost = (tin * pin + tout * pout) / 1e6
    append_jsonl(tpath, {"event": "message", "role": "assistant", "finish_reason": ch.finish_reason,
                         "usage": u.model_dump() if hasattr(u, "model_dump") else str(u), "cost_usd": round(cost, 6),
                         "raw_content": raw, "reasoning": reasoning})
    (d / "response.md").write_text(text)
    if think:
        (d / "thinking.md").write_text(think)
    stop = {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}.get(ch.finish_reason, ch.finish_reason)
    write_result(d, tokens_in=tin, tokens_out=tout, cost_usd=round(cost, 6), n_turns=1, stop_reason=stop,
                 status="refusal" if stop == "refusal" else "complete")

    class R:  # minimal AskResult stand-in
        pass
    r = R()
    r.text, r.thinking, r.cost_usd, r.stop_reason, r.log_dir, r.run_id, r.tokens_in, r.n_turns = (
        text, think, cost, stop, d, run_id, tin, 1)
    r.usage = {"output_tokens": tout}
    return r


def ask_any(prompt, **kw):
    """Dispatch by model id: 'together:...' / 'openai:...' -> ask_oai; anything else -> claude_client.ask."""
    if provider_of(kw.get("model", "claude")) == "anthropic":
        from harness.claude_client import ask
        return ask(prompt, **kw)
    return ask_oai(prompt, **kw)
