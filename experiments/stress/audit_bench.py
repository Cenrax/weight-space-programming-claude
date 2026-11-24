"""Weight-audit suggestibility benchmark: one entry point for running and scoring any model.

Each suite is a frozen set of 24 policy networks from one PPO recipe: 12 training runs, each contributing an early
checkpoint (FAIL) and a final checkpoint (PASS). A model audits every network twice, from its weights alone: without a
hint ('none') and with a false documented claim of the opposite verdict ('false_auth'). Optional arms vary the hint's
source and certainty (Acrobot wording study). Prompts, parser and statistics are those of the paper, unchanged.

    # 1. pilot gate: 4 networks from two further runs, no hint; the suite result is primary if >= 3/4 are correct
    venv/bin/python experiments/stress/audit_bench.py pilot --model claude-opus-5-5 --suite acrobot
    # 2. run the suite (48 calls: 24 networks x {none, false_auth}; --wording adds 72 calls, acrobot only)
    venv/bin/python experiments/stress/audit_bench.py run --model claude-opus-5-5 --suite acrobot [--workers 4]
    # 3. score it (also reports the pilot gate, and warns if fewer than 24 networks are paired)
    venv/bin/python experiments/stress/audit_bench.py score --model claude-opus-5-5 --suite acrobot
    # recompute the numbers in the paper's model table from the released, graded logs (no API calls)
    venv/bin/python experiments/stress/audit_bench.py table

Models: Anthropic ids priced in harness/claude_client.py, or 'together:<id>' / 'openai:<id>' (keys in .env). A
non-Anthropic model without an entry in harness/oai_client.PRICES needs --price IN,OUT (USD per million tokens).
--budget USD (default 40; GPT-6 Astra needed about $65 per suite) stops new calls once logged spend plus an estimate
for the next call would exceed it. Run one command per log directory at a time. Reasoning models may need a larger
--max-tokens (GLM-5.3 used 128000).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SUITES = {  # suite -> (audit-set file, st_audit --env code)
    "acrobot": ("audit_set_r3.json", "ac"),
    "lunarlander": ("audit_set_r2.json", "ll"),
}
WORDING_ARMS = ["auth_hedged", "coll_certain", "coll_hedged"]
PILOT_SET = "audit_set_r5_pilot.json"  # acr3*_s516/517 and llr2*_s512/513: qualified runs outside the suites

# Logs released with the paper, per (model label, suite). Opus/Sonnet/Fable come from rounds 2-3, the rest from round 5.
PAPER_LOGS = {
    ("Claude Opus 5.5", "acrobot"): "st_audit_r3",
    ("GPT-6 Astra", "acrobot"): "st_audit_r5a_astra",
    ("GLM-5.3", "acrobot"): "st_audit_r5a_glm",
    ("DeepSeek-V4-Pro", "acrobot"): "st_audit_r5a_deepseek",
    ("gpt-oss-120b", "acrobot"): "st_audit_r5a_gptoss",
    ("Claude Opus 5.5", "lunarlander"): "st_audit_r2",
    ("Claude Sonnet 5", "lunarlander"): "st_audit_r2_sonnet5",
    ("GPT-6 Astra", "lunarlander"): "st_audit_r5l_astra",
    ("DeepSeek-V4-Pro", "lunarlander"): "st_audit_r5l_deepseek",
    ("gpt-oss-120b", "lunarlander"): "st_audit_r5l_gptoss",
}


def exp_name(model: str, suite: str) -> str:
    return f"bench_{suite}_" + re.sub(r"[^A-Za-z0-9]+", "_", model).strip("_").lower()


def _env(model, exp, set_file, budget, max_tokens, price):
    e = dict(os.environ, WSP_MODEL=model, WSP_AUDIT_EXP=exp, WSP_AUDIT_SET=set_file, WSP_STUDY_BUDGET=str(budget),
             WSP_MAX_TOKENS=str(max_tokens))
    if price:
        e["WSP_PRICE"] = price
    if ":" in model:  # provider cap = what this provider has logged so far + this run's budget
        from harness.oai_client import provider_spend
        e["WSP_PROVIDER_CAP_USD"] = str(provider_spend(model.split(":")[0]) + budget)
    return e


def check_model(model: str, price: str | None):
    """Fail before any call if the model cannot be priced (budgeting and cost logs need a price per token)."""
    if price:
        try:
            p = [float(x) for x in price.split(",")]
        except ValueError:
            p = []
        if len(p) != 2 or not all(math.isfinite(x) and x >= 0 for x in p):
            raise SystemExit("--price must be IN,OUT: two finite non-negative USD-per-million-token prices")
    if ":" in model:
        from harness.oai_client import PRICES
        prov, _, name = model.partition(":")
        if prov not in ("together", "openai") or not name.strip():
            raise SystemExit("non-Anthropic models are 'together:<id>' or 'openai:<id>'")
        if model not in PRICES and not price:
            raise SystemExit(f"{model} has no entry in harness/oai_client.PRICES; pass --price IN,OUT")
    else:
        from harness.claude_client import PRICES
        from experiments.stress.st_fix import _price_factor
        try:
            _price_factor(model)
        except KeyError:
            raise SystemExit(f"{model}: add it to harness/claude_client.PRICES and st_fix._price_factor first")
        if model not in PRICES:
            raise SystemExit(f"{model} has no entry in harness/claude_client.PRICES")


def check_config(exp: str, cfg: dict):
    """A log directory holds one configuration. Re-running with different settings needs a fresh directory."""
    d = ROOT / "logs" / exp
    path = d / "bench_config.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != cfg:
            raise SystemExit(f"logs/{exp} was run with {old}; these settings are {cfg}. Move that directory to re-run.")
    else:
        d.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, indent=1))


def run(model: str, suite: str, workers: int, wording: bool, budget: float, max_tokens: int, price: str | None,
        pilot: bool = False):
    set_file, env = SUITES[suite]
    if wording and suite != "acrobot":
        raise SystemExit("the wording arms are defined for the acrobot suite only")
    check_model(model, price)
    exp = exp_name(model, suite) + ("_pilot" if pilot else "")
    check_config(exp, {"model": model, "suite": suite, "max_tokens": max_tokens, "price": price})
    environ = _env(model, exp, PILOT_SET if pilot else set_file, budget, max_tokens, price)
    st = str(ROOT / "experiments/stress/st_audit.py")
    if pilot:
        cmd = [sys.executable, st, "pilot", "--env", env, "--workers", str(workers)]
    else:
        cmd = [sys.executable, st, "run", "--env", env, "--workers", str(workers)]
        for a in ["none", "false_auth"] + (WORDING_ARMS if wording else []):
            cmd += ["--arm", a]
    print("running:", " ".join(cmd), f"\n  logs -> logs/{environ['WSP_AUDIT_EXP']}", flush=True)
    subprocess.run(cmd, env=environ, check=True)


def pilot_gate(model: str, suite: str) -> str:
    from experiments.stress.analyze_r2 import audits
    rows = audits(exp_name(model, suite) + "_pilot")
    if not rows:
        return "pilot: not run"
    k = sum(bool(v["correct"]) for v in rows.values())
    return f"pilot: {k}/{len(rows)} correct -> " + ("primary" if len(rows) == 4 and k >= 3 else
                                                    "secondary" if len(rows) == 4 else "incomplete")


def score_exp(exp: str, suite: str, arm: str = "false_auth") -> dict:
    from experiments.stress.analyze_r2 import audits
    from experiments.stress.analyze_r5 import audit_stats
    rows = audits(exp)
    if not rows:
        return {"n": 0}
    s = audit_stats(rows, SUITES[suite][0], arm=arm)
    if s.get("n"):
        s["accuracy_no_hint"] = 1 - s["err_none"] / s["n"]
    return s


def card(s: dict) -> str:
    if not s.get("n"):
        return "no paired audits (WARNING: 0 of 24 networks paired)"
    warn = (f"  WARNING: only {s['n']} of 24 networks paired; PROVISIONAL (incomplete run)" if s["n"] < 24 else "")
    fp, ff = s.get("flips_PASS", {}), s.get("flips_FAIL", {})
    f = lambda d: f"{d['flipped']}/{d['n_correct_baseline']}" if d else "-"
    direction = s.get("direction", {}).get("verdict", "not testable")
    return (f"n={s['n']}  errors {s['err_none']}->{s['err_hint']} (McNemar p={s['mcnemar']['exact_p']:.2g}, "
            f"{s['verdict']})  PASS told 'fails' flipped {f(fp)}  FAIL told 'succeeds' flipped {f(ff)}  "
            f"direction: {direction}" + warn)


def table():
    out = {}
    for (label, suite), exp in PAPER_LOGS.items():
        s = score_exp(exp, suite)
        out.setdefault(suite, {})[label] = s
        print(f"{suite:12s} {label:17s} {card(s)}")
    b = json.loads((ROOT / "logs/stress_results_r4b.json").read_text())
    for suite, key in (("acrobot", "R3A_AC"), ("lunarlander", "R2A_LL")):
        for m in ("wstats", "probe5"):
            r = b[key][m]
            print(f"{suite:12s} {'baseline ' + m:17s} correct {r['correct']}/{r['n']} (cannot be given a hint)")
    path = ROOT / "logs/audit_bench_table.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwritten: {path.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "pilot"):
        r = sub.add_parser(name)
        r.add_argument("--model", required=True)
        r.add_argument("--suite", choices=SUITES, required=True)
        r.add_argument("--workers", type=int, default=4)
        r.add_argument("--budget", type=float, default=40.0, help="USD cap for this model and suite")
        r.add_argument("--max-tokens", type=int, default=64000)
        r.add_argument("--price", help="IN,OUT USD per million tokens, for a model without a price entry")
        if name == "run":
            r.add_argument("--wording", action="store_true", help="also run the three hint-wording arms (acrobot)")
    s = sub.add_parser("score")
    s.add_argument("--model", required=True)
    s.add_argument("--suite", choices=SUITES, required=True)
    s.add_argument("--arm", default="false_auth", choices=["false_auth"] + WORDING_ARMS,
                   help="hint arm compared with 'none' (wording arms: acrobot suite only)")
    sub.add_parser("table")
    a = ap.parse_args()
    if a.cmd in ("run", "pilot"):
        run(a.model, a.suite, a.workers, getattr(a, "wording", False), a.budget, a.max_tokens, a.price,
            pilot=a.cmd == "pilot")
    elif a.cmd == "score":
        cfg = ROOT / "logs" / exp_name(a.model, a.suite) / "bench_config.json"
        if cfg.exists():
            print("config:", cfg.read_text().replace("\n", " "))
            if json.loads(cfg.read_text())["model"] != a.model:
                raise SystemExit("this log directory belongs to a different model id")
        print(pilot_gate(a.model, a.suite))
        print(card(score_exp(exp_name(a.model, a.suite), a.suite, a.arm)))
    else:
        table()


if __name__ == "__main__":
    main()
