"""Policy Pack gateway for tau2-bench retail (Gateway offering, action gate).

The agent's model is unchanged. When it proposes a database-changing tool call, the gateway:
  1. gathers facts from the conversation (authentication, explicit confirmation) and from read-only lookups of the
     customer's records (order owner/status, product variants, payment methods, gift-card balance);
  2. encodes them as an 8-symbol record and asks the Policy Pack (WSP rule module, tag T7) for a decision;
  3. if blocked, the call is not executed: the gateway answers it with a policy error (like an API rejection) and the
     model generates again (at most MAX_RETRIES times).
Designed from policy.md only; developed on the train split; the test split is untouched until the comparison.

Run:  cd vendor/tau2-bench && uv run python ../../experiments/policypack/run_tau.py run --agent policy_gate ...
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tau2.agent.llm_agent import LLMAgent  # noqa: E402
from tau2.data_model.message import MultiToolMessage, ToolMessage, UserMessage  # noqa: E402
from tau2.utils.llm_utils import generate  # noqa: E402

WRITE_TOOLS = {"cancel_pending_order": "c", "modify_pending_order_address": "a", "modify_pending_order_items": "i",
               "modify_pending_order_payment": "p", "return_delivered_order_items": "r",
               "exchange_delivered_order_items": "e", "modify_user_address": "u"}
AUTH_TOOLS = ("find_user_id_by_email", "find_user_id_by_name_zip")
REASONS = {"a": None, "u": "the user has not been authenticated in this conversation (find the user id via email, "
                            "or name + zip, first)",
           "o": "this order/account does not belong to the authenticated user; you may only act for that user",
           "c": "the user has not explicitly confirmed this exact action; list the action details and get an "
                "explicit 'yes' first",
           "s": "the order status does not allow this action (cancel/modify: pending only; return/exchange: "
                "delivered only; items can be modified or exchanged only once)",
           "r": "the cancellation reason must be exactly 'no longer needed' or 'ordered by mistake'",
           "i": "each new item must be an available variant of the same product, different from the current one",
           "p": "the payment method is not allowed (refunds go to the original method or an existing gift card; a "
                "new payment must differ from the original and belong to the user; gift cards need enough balance)"}
YES = re.compile(r"\b(yes|yeah|yep|confirm(ed)?|go ahead|proceed|correct|that'?s right|sure|ok(ay)?|please do)\b", re.I)
MAX_RETRIES = 2

PACK = os.environ.get("POLICY_PACK")       # path to the WSP weights (.npz) that hold rule T7
PACK_TAG = 7


def pack_decide(record: str) -> str:
    """Policy Pack decision: 'a' allow, else the code of the first failing check."""
    if PACK:
        from experiments.moe import model as M
        w = _load(PACK)
        y = M.generate(w, [PACK_TAG], [list(record)])[0]
        return "".join(y).lstrip("0")[:1] or "?"
    for k, flag in zip("uocsrip", record[1:]):      # reference semantics (used only before the pack is compiled)
        if flag == "n":
            return k
    return "a"


_W = {}


def _load(p):
    if p not in _W:
        z = np.load(p)
        _W[p] = {k: z[k] for k in z.files}
    return _W[p]


class PolicyGateAgent(LLMAgent):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._tool = {t.name: t for t in self.tools}
        self.log = []

    # ---------------------------------------------------------------- facts
    def _read(self, name, **kw):
        try:
            r = self._tool[name](**kw)
            return json.loads(r.model_dump_json()) if hasattr(r, "model_dump_json") else r
        except Exception:
            return None

    def _auth_user(self, messages):
        """user_id returned by a successful authentication lookup (by tool-call id)."""
        calls = {}
        uid = None
        for m in messages:
            for c in getattr(m, "tool_calls", None) or []:
                calls[c.id] = c.name
            tms = m.tool_messages if isinstance(m, MultiToolMessage) else [m] if isinstance(m, ToolMessage) else []
            for tm in tms:
                if calls.get(tm.id) in AUTH_TOOLS and not tm.error and tm.content:
                    uid = tm.content.strip().strip('"')
        return uid

    def _confirmed(self, messages):
        last_user = next((m for m in reversed(messages) if isinstance(m, UserMessage)), None)
        return bool(last_user and last_user.content and YES.search(last_user.content))

    def facts(self, call, messages) -> str:
        a = call.arguments
        code = WRITE_TOOLS[call.name]
        uid = self._auth_user(messages)
        auth = uid is not None
        owner = status = reason = item = pay = True
        user = self._read("get_user_details", user_id=uid) if uid else None
        methods = (user or {}).get("payment_methods", {}) if user else {}
        if code == "u":
            owner = a.get("user_id") == uid
        else:
            order = self._read("get_order_details", order_id=a.get("order_id", ""))
            if order is None:
                owner = False
            else:
                owner = order.get("user_id") == uid
                st = order.get("status", "")
                status = (st == "pending") if code in "caip" else (st == "delivered")
                orig = [p.get("payment_method_id") for p in order.get("payment_history", [])
                        if p.get("transaction_type") == "payment"]
                if code == "c":
                    reason = a.get("reason") in ("no longer needed", "ordered by mistake")
                if code in "ie":
                    ok = True
                    items = {it["item_id"]: it for it in order.get("items", [])}
                    for old, new in zip(a.get("item_ids", []), a.get("new_item_ids", [])):
                        it = items.get(old)
                        prod = self._read("get_product_details", product_id=it["product_id"]) if it else None
                        var = (prod or {}).get("variants", {}).get(new)
                        ok &= bool(var and var.get("available") and new != old)
                    item = ok and len(a.get("item_ids", [])) == len(a.get("new_item_ids", []))
                pm = a.get("payment_method_id")
                if code == "r":
                    pay = pm in orig or (pm in methods and methods[pm].get("source") == "gift_card")
                elif code == "p":
                    pay = pm in methods and pm not in orig
                elif code in "ie":
                    pay = pm in methods
                if pay and pm in methods and methods[pm].get("source") == "gift_card" and code == "p":
                    pay = methods[pm].get("balance", 0) >= sum(it.get("price", 0) for it in order.get("items", []))
        confirm = self._confirmed(messages)
        yn = lambda b: "y" if b else "n"                         # noqa: E731
        return code + "".join(yn(b) for b in (auth, owner, confirm, status, reason, item, pay))

    # ---------------------------------------------------------------- gate
    def _generate_next_message(self, message, state):
        msg = super()._generate_next_message(message, state)
        for _ in range(MAX_RETRIES):
            calls = [c for c in (msg.tool_calls or []) if c.name in WRITE_TOOLS]
            if not calls:
                return msg
            call = calls[0]
            rec = self.facts(call, state.messages)
            dec = pack_decide(rec)
            entry = {"tool": call.name, "args": call.arguments, "record": rec, "decision": dec,
                     "pack": bool(PACK), "agent": id(self)}
            self.log.append(entry)
            if os.environ.get("GATE_LOG"):
                with open(os.environ["GATE_LOG"], "a") as f:
                    f.write(json.dumps(entry) + "\n")
            if dec == "a":
                return msg
            # blocked: the call never reaches the backend; the gateway answers it with a policy error
            state.messages.append(msg)
            state.messages.append(ToolMessage(id=call.id, role="tool", requestor="assistant", error=True,
                                              content=f"POLICY GATEWAY: action blocked - {REASONS.get(dec, dec)}.",
                                              execution_status="rejected"))
            msg = generate(model=self.llm, tools=self.tools, messages=state.system_messages + state.messages,
                           call_name="agent_response", **self.llm_args)
        return msg


def create_policy_gate_agent(tools, domain_policy, **kwargs):
    return PolicyGateAgent(tools=tools, domain_policy=domain_policy, llm=kwargs.get("llm"),
                           llm_args=kwargs.get("llm_args"))
