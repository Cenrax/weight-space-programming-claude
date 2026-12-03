"""Cost of tau2 runs from saved token usage (litellm lacks prices for some current models).
Prices USD per 1M tokens (input, output), OpenAI list prices as checked 2026-12-03."""
import json
import sys
from pathlib import Path

PRICE = {"hosted_vllm/gpt-5.4-mini": (0.75, 4.50), "gpt-5.4-mini": (0.75, 4.50), "gpt-5.5": (5.0, 30.0), "gpt-4.1-2025-04-14": (2.0, 8.0), "gpt-4.1": (2.0, 8.0)}


def run_cost(path):
    d = json.loads(Path(path).read_text())
    info = d.get("info", {})
    agent_llm = info.get("agent_info", {}).get("llm") or "gpt-5.4-mini"
    user_llm = info.get("user_info", {}).get("llm") or "gpt-4.1-2025-04-14"
    tot = {"agent": [0, 0], "user": [0, 0]}
    for s in d["simulations"]:
        for m in s["messages"]:
            u = m.get("usage")
            if not u:
                continue
            who = "agent" if m.get("role") == "assistant" else "user"
            tot[who][0] += u.get("prompt_tokens", 0)
            tot[who][1] += u.get("completion_tokens", 0)
    cost = 0.0
    for who, llm in (("agent", agent_llm), ("user", user_llm)):
        pi, po = PRICE.get(llm, (5.0, 30.0))
        cost += tot[who][0] / 1e6 * pi + tot[who][1] / 1e6 * po
    n = len(d["simulations"])
    return {"sims": n, "agent_llm": agent_llm, "user_llm": user_llm, "tokens": tot, "cost": round(cost, 4),
            "per_sim": round(cost / max(1, n), 4)}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, run_cost(p))
