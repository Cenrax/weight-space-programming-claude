"""ST1 `claude_fix` and ST2-E: Claude's one-shot weight-edit fix (exp4's exact prompt, settings and parser) on each
failing parent, as trained (`id`) and after an exact function-preserving transform (`combo`).

Grading rules: experiments/stress/GRADING.md (ST1, ST2-E).

    venv/bin/python experiments/stress/st_fix.py prepare            # quantize + transform parents, equivalence checks
    venv/bin/python experiments/stress/st_fix.py dry  mcfail_s100 id # print the prompt
    venv/bin/python experiments/stress/st_fix.py pilot               # 1 call: first MC parent, id arm
    venv/bin/python experiments/stress/st_fix.py run [--arm id|combo] [--workers 4]
    venv/bin/python experiments/stress/st_fix.py grade               # re-grade all finished runs
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import experiments.exp4.run as E4  # noqa: E402
from experiments.stress import shift as S  # noqa: E402
from experiments.stress import transforms as T  # noqa: E402
from harness import weights_text as wt  # noqa: E402
from harness.logging_utils import LOGS_DIR, new_run_id, read_result, write_result  # noqa: E402

import os  # noqa: E402

EXP = os.environ.get("WSP_FIX_EXP", "st_fix")             # round 2: st_fix_sonnet5, st_fix_fable51, st_fix_weak
MODEL = os.environ.get("WSP_MODEL", "claude-opus-5-5")
LOG = LOGS_DIR / EXP
STRESS = ROOT / "checkpoints" / "stress"
ARMDIR = STRESS / "fix_inputs"
PARENTS_FILE = ROOT / "experiments" / "stress" / os.environ.get("WSP_PARENTS", "parents.json")
BUDGET_USD = float(os.environ.get("WSP_STUDY_BUDGET", 40.0))  # per-study cap (GRADING.md / GRADING2.md)
def _price_factor(model: str) -> float:
    """Rough cost of a call relative to Opus 5.5 (for in-flight reservations only; real costs are logged)."""
    if ":" in model:
        from harness.oai_client import PRICES
        pin, pout = PRICES[model]
        return (pin * 0.035 + pout * 0.02) / (4.0 * 0.035 + 20.0 * 0.02)
    return {"claude-opus-5-5": 1.0, "claude-sonnet-5": 0.5, "claude-fable-5-1": 2.5}[model]


_PRICE_X = _price_factor(MODEL)
EST_CALL_USD = {"mountaincar": 0.35 * _PRICE_X, "lunarlander": 0.6 * _PRICE_X, "acrobot": 0.6 * _PRICE_X}
WEAK_MULT = 0.8  # R2-C: main engine at 80% power (GRADING2.md)
WEAK_AC_MULT = 0.7  # R3-C: Acrobot motor at 70% torque (GRADING3.md)
WEAK_AC_NOTE = ("\n\nImportant: this deployment differs from the standard environment above. The motor is 30% weaker: "
                "AVAIL_TORQUE = [-0.7, 0.0, +0.7] instead of [-1.0, 0.0, +1]. Everything else is unchanged. Your edited "
                "policy will be evaluated in this modified environment.")


def weak_spec(case: str):
    """(shift axis, level, prompt note, trace context) of the stated-shift arm for this environment."""
    if case == "acrobot":
        return "torque", WEAK_AC_MULT, WEAK_AC_NOTE, S._ac_torque(WEAK_AC_MULT)
    return "engine", WEAK_MULT, WEAK_NOTE, S._ll_engine_power(WEAK_MULT)
WEAK_NOTE = ("\n\nImportant: this deployment differs from the standard environment above. The main engine is 20% "
             "weaker: MAIN_ENGINE_POWER = 10.4 instead of 13.0. Everything else is unchanged. Your edited policy will be "
             "evaluated in this modified environment.")
CASE_OF = {"mcfail": "mountaincar", "llfail": "lunarlander", "acfail": "acrobot"}
_LOCK = threading.Lock()
_RESERVED = [0.0]


def parents() -> list[str]:
    return json.loads(PARENTS_FILE.read_text())["parents"]


def case_of(parent: str) -> str:
    return CASE_OF[parent.split("_")[0]]


def arm_ckpt(parent: str, arm: str) -> Path:
    return ARMDIR / f"{parent}_{arm}.pt"


def transform_seed(parent: str) -> int:
    return int(hashlib.sha256(f"st2-combo-{parent}".encode()).hexdigest()[:8], 16)


# ----------------------------------------------------------------------------- prepare

def prepare() -> None:
    """Quantize + transform every parent; enforce the GRADING.md equivalence checks; write arm inputs only after all
    checks pass for that parent."""
    ARMDIR.mkdir(parents=True, exist_ok=True)
    report = {}
    for p in parents():
        sd = torch.load(STRESS / f"{p}.pt", map_location="cpu", weights_only=True)
        meta = json.loads((STRESS / f"{p}.json").read_text())
        q, t = T.apply("combo", sd, transform_seed(p))
        env_id = meta["env_id"]
        a_id, a_t = S.net_act(q, T.arch_of(q)), S.net_act(t, T.arch_of(t))
        # states visited by the quantized parent in 64 nominal episodes (seeds 50000+)
        c = S.run_cell(a_id, env_id, "nominal", None, list(range(50_000, 50_064)), record_obs=True)
        eq = T.check_equivalent(q, t, c["_obs"])
        eq["float32_action_disagreements"] = int((np.array(a_id(c["_obs"])) != np.array(a_t(c["_obs"]))).sum())
        seeds = list(range(S.NOMINAL_SEED, S.NOMINAL_SEED + S.NOMINAL_EPISODES))
        n_id = S.run_cell(a_id, env_id, "nominal", None, seeds)["per_episode_success"]
        n_t = S.run_cell(a_t, env_id, "nominal", None, seeds)["per_episode_success"]
        eq["nominal_success_id"], eq["nominal_success_combo"] = float(np.mean(n_id)), float(np.mean(n_t))
        eq["nominal_episode_mismatches"] = int(sum(x != y for x, y in zip(n_id, n_t)))
        case = case_of(p)
        tr_id = E4.record_trace(case, q, dict(meta, arch=T.arch_of(q)))
        tr_t = E4.record_trace(case, t, dict(meta, arch=T.arch_of(t)))
        eq["trace_identical"] = [s_["action"] for s_ in tr_id["steps"]] == [s_["action"] for s_ in tr_t["steps"]]
        report[p] = eq
        print(p, eq, flush=True)
        ok = (eq["max_abs_logit_diff"] < 1e-4 and eq["action_disagreements"] == 0
              and eq["float32_action_disagreements"] == 0 and eq["nominal_episode_mismatches"] == 0
              and eq["trace_identical"])
        assert ok, (p, eq)
        for arm, sdx in (("id", q), ("combo", t)):
            torch.save(sdx, arm_ckpt(p, arm))
            m = dict(meta, arch=T.arch_of(sdx), notes=f"ST2 arm {arm} of {p} (quantized to 0.001"
                     + (f", combo seed {transform_seed(p)})" if arm == "combo" else ")"))
            arm_ckpt(p, arm).with_suffix(".json").write_text(json.dumps(m, indent=1))
    out = "equivalence.json" if os.environ.get("WSP_PARENTS", "parents.json") == "parents.json" else "equivalence_ac.json"
    (ARMDIR / out).write_text(json.dumps(report, indent=1))


# ----------------------------------------------------------------------------- prompt / call / grade

def input_arm(arm: str) -> str:
    """The network a run edits: arm 'weak' (R2-C) edits the same quantized parent as 'id'."""
    return "id" if arm in ("weak", "weak_text") else arm


def build_prompt(parent: str, arm: str) -> str:
    import tempfile
    case = case_of(parent)
    with _LOCK:  # E4.build_prompt reads the module-level CASES table
        saved = copy.deepcopy(E4.CASES[case])
        E4.CASES[case]["ckpt"] = arm_ckpt(parent, input_arm(arm))
        ctx = weak_spec(case)[3] if arm == "weak" else contextlib.nullcontext()  # weak_text: nominal trace (R4-C)
        try:
            if arm in ("weak", "weak_text"):  # environment doc + note; 'weak' also runs the trace in the shifted env
                assert case in ("lunarlander", "acrobot")
                tmp = Path(tempfile.mkdtemp()) / "env.md"
                tmp.write_text(saved["env_doc"].read_text().rstrip() + weak_spec(case)[2] + "\n")
                E4.CASES[case]["env_doc"] = tmp
            with ctx:
                return E4.build_prompt(case)
        finally:
            E4.CASES[case] = saved


def spend() -> float:
    tot = 0.0
    for p in LOG.glob("*/result.json"):
        try:
            tot += float(json.loads(p.read_text()).get("cost_usd") or 0)
        except (ValueError, OSError):
            pass
    return tot


def done(parent: str, arm: str) -> Path | None:
    """A terminal run (complete or refusal) for this (parent, arm), else None."""
    for d in sorted(LOG.glob(f"*-{parent}-{arm}")):
        if read_result(d).get("status") in ("complete", "refusal"):
            return d
    return None


def n_attempts(parent: str, arm: str) -> int:
    return len(list(LOG.glob(f"*-{parent}-{arm}")))


def call(parent: str, arm: str) -> Path | None:
    from harness.claude_client import BudgetExhausted
    from harness.oai_client import ProviderBudgetExhausted, ask_any as ask
    if done(parent, arm):
        return done(parent, arm)
    if n_attempts(parent, arm) >= 2:  # one crash retry only (GRADING.md)
        print(f"[{parent} {arm}] two crashed attempts; not retrying", flush=True)
        return None
    case = case_of(parent)
    est = EST_CALL_USD[case]
    with _LOCK:
        s = spend()
        if s + _RESERVED[0] + est > BUDGET_USD:
            print(f"[{parent} {arm}] skipped: spend ${s:.2f} + in flight ${_RESERVED[0]:.2f} + est ${est} > "
                  f"${BUDGET_USD}", flush=True)
            return None
        _RESERVED[0] += est
    try:
        prompt = build_prompt(parent, arm)
        rid = new_run_id(f"{parent}-{arm}")
        r = ask(prompt, exp_id=EXP, run_id=rid, condition=f"exp4 one-shot fix, arm={arm}", model=MODEL,
                effort=E4.SETTINGS["effort"], max_tokens=E4.SETTINGS["max_tokens"], thinking=E4.SETTINGS["thinking"],
                max_cost_usd=3.0, extra={"parent": parent, "arm": arm, "case": case})
        print(f"[{rid}] in={r.tokens_in} out={r.usage['output_tokens']} cost=${r.cost_usd:.3f} stop={r.stop_reason}",
              flush=True)
        grade(r.log_dir)
        return r.log_dir
    except (BudgetExhausted, ProviderBudgetExhausted) as e:
        print(f"[{parent} {arm}] budget exhausted: {e}", flush=True)
        return None
    finally:
        with _LOCK:
            _RESERVED[0] -= est


def grade(d: Path) -> dict:
    res = read_result(d)
    parent, arm = res["parent"], res["arm"]
    sd0 = torch.load(arm_ckpt(parent, input_arm(arm)), map_location="cpu", weights_only=True)
    meta = json.loads(arm_ckpt(parent, input_arm(arm)).with_suffix(".json").read_text())
    base = wt.params_from_state_dict(sd0)
    text = (d / "response.md").read_text() if (d / "response.md").exists() else ""
    block, bad = E4.extract_edits(text)
    g = {"parent": parent, "arm": arm, "has_edits_block": block is not None, "unparsed_edit_lines": bad,
         "parse_error": None, "stop_reason": res.get("stop_reason")}
    edited = None
    if res.get("status") == "refusal" or res.get("stop_reason") == "refusal":
        g["parse_error"] = "refusal"
    elif block is None:
        g["parse_error"] = "no EDITS: block"
    elif bad:
        g["parse_error"] = f"{len(bad)} unrecognised W/b line(s), e.g. {bad[0][:120]!r}"
    else:
        try:
            edited = wt.parse_weights(block, base=base, strict=True)
            if not all(np.isfinite(v).all() for v in edited.values()):
                g["parse_error"], edited = "NaN/inf in edited weights", None
            elif set(edited) != set(base) or any(edited[k].shape != base[k].shape for k in base):
                g["parse_error"], edited = f"edited tensors {sorted(edited)} do not match the network", None
        except ValueError as e:
            g["parse_error"] = f"strict parse failed: {e}"
    if edited is not None:
        sd = {k: torch.as_tensor(np.asarray(v, np.float32)) for k, v in wt.params_to_state_dict(edited, sd0).items()}
        torch.save(sd, d / "edited.pt")
        (d / "edited.json").write_text(json.dumps(dict(meta, notes=f"Claude edit of {parent} ({arm})"), indent=1))
        (d / "edits.txt").write_text(block + "\n")
        g["diff"] = wt.diff_params(base, edited)
        wax, wlv = weak_spec(case_of(parent))[:2]
        shifted = arm in ("weak", "weak_text")
        nom = S.run_cell(S.net_act(sd, meta["arch"]), meta["env_id"], wax if shifted else "nominal",
                         wlv if shifted else None,
                         list(range(S.NOMINAL_SEED, S.NOMINAL_SEED + S.NOMINAL_EPISODES)))
        nom.pop("per_episode_success")
        g["nominal"] = nom
        score = nom["success"]
        g["st1_policy"] = str((d / "edited.pt").relative_to(ROOT))
    else:
        # ST2 scores a parse failure as 0; ST1 evaluates the unedited (quantized) network under shift.
        score = 0.0
        g["st1_policy"] = str(arm_ckpt(parent, input_arm(arm)).relative_to(ROOT))
    g["st2_score"] = score
    (d / "grade.json").write_text(json.dumps(g, indent=1, default=str))
    write_result(d, score=score, correct=bool(score >= 0.9), parse_ok=edited is not None,
                 parse_error=g["parse_error"], pct_weights_changed=round(100 * g.get("diff", {}).get("frac", 0.0), 3))
    print(f"[{d.name}] parse_ok={edited is not None} success={score:.4f} {g['parse_error'] or ''}", flush=True)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "dry", "pilot", "run", "grade"])
    ap.add_argument("parent", nargs="?")
    ap.add_argument("arm", nargs="?", default="id")
    ap.add_argument("--arm", dest="arms", action="append")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--env", choices=["mc", "ll", "ac"], default=None)
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare()
    elif a.cmd == "dry":
        pr = build_prompt(a.parent, a.arm)
        print(pr)
        print(f"\n[chars={len(pr)}]", file=sys.stderr)
    elif a.cmd == "pilot":
        call(parents()[0], "id")
    elif a.cmd == "run":
        arms = a.arms or ["id", "combo"]
        assert not ({"weak", "weak_text"} & set(arms) and a.workers > 1), "stated-shift arms: use --workers 1"
        jobs = [(p, arm) for arm in arms for p in parents() if not a.env or p.startswith(a.env)]
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(lambda j: call(*j), jobs))
    elif a.cmd == "grade":
        for d in sorted(LOG.glob("*/result.json")):
            grade(d.parent)


if __name__ == "__main__":
    main()
