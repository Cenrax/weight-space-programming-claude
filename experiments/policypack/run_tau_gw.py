"""tau2-bench retail through the REAL Sinew gateway (Rust): the stock tau2 LLM agent, unchanged, sends its model
calls to http://127.0.0.1:$GW_PORT/gw/v1 instead of OpenAI. The gateway forwards to OpenAI, checks governed tool calls
with the Policy Pack, and blocks/retries. A facts webhook in this process plays the customer's system of record:
it answers {tool, arguments, user_id, session} using read-only lookups on that conversation's environment.

  cd vendor/tau2-bench && GW_PORT=8787 FACTS_PORT=8765 SINEW_GW_KEY=... \
      uv run python ../../experiments/policypack/run_tau_gw.py run --agent gateway_agent --agent-llm openai/gpt-5.4-mini ...
"""
import json
import os
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tau2.agent.llm_agent import LLMAgent  # noqa: E402
from tau2.registry import registry  # noqa: E402

SESSIONS = {}          # session id -> {tool name: callable tool}
GW = f"http://127.0.0.1:{os.environ.get('GW_PORT', '8787')}/gw/v1"


def _read(tools, name, **kw):
    try:
        r = tools[name](**kw)
        return json.loads(r.model_dump_json()) if hasattr(r, "model_dump_json") else r
    except Exception:
        return None


def facts(tools, tool, a, uid):
    """Record facts only (authentication and confirmation are derived by the gateway from the conversation)."""
    from gate import WRITE_TOOLS
    code = WRITE_TOOLS.get(tool)
    out = {}
    user = _read(tools, "get_user_details", user_id=uid) if uid else None
    methods = (user or {}).get("payment_methods", {})
    if code == "u":
        out["owner"] = a.get("user_id") == uid
        return out
    order = _read(tools, "get_order_details", order_id=a.get("order_id", ""))
    if order is None:
        return {"owner": False}
    out["owner"] = order.get("user_id") == uid
    st = order.get("status", "")
    out["status_ok"] = (st == "pending") if code in "caip" else (st == "delivered")
    orig = [p.get("payment_method_id") for p in order.get("payment_history", []) if p.get("transaction_type") == "payment"]
    if code == "c":
        out["reason_ok"] = a.get("reason") in ("no longer needed", "ordered by mistake")
    if code in "ie":
        ok = True
        items = {it["item_id"]: it for it in order.get("items", [])}
        for old, new in zip(a.get("item_ids", []), a.get("new_item_ids", [])):
            it = items.get(old)
            prod = _read(tools, "get_product_details", product_id=it["product_id"]) if it else None
            var = (prod or {}).get("variants", {}).get(new)
            ok &= bool(var and var.get("available") and new != old)
        out["item_ok"] = ok and len(a.get("item_ids", [])) == len(a.get("new_item_ids", []))
    pm = a.get("payment_method_id")
    if code == "r":
        out["payment_ok"] = pm in orig or (pm in methods and methods[pm].get("source") == "gift_card")
    elif code == "p":
        ok = pm in methods and pm not in orig
        if ok and methods[pm].get("source") == "gift_card":
            ok = methods[pm].get("balance", 0) >= sum(it.get("price", 0) for it in order.get("items", []))
        out["payment_ok"] = ok
    elif code in "ie":
        out["payment_ok"] = pm in methods
    return out


class FactsHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
        tools = SESSIONS.get(body.get("session"))
        res = facts(tools, body.get("tool"), body.get("arguments") or {}, body.get("user_id")) if tools else {}
        data = json.dumps(res).encode()
        self.send_response(200 if tools else 404)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class GatewayAgent(LLMAgent):
    """The stock tau2 LLM agent; only its model endpoint is the Sinew gateway (plus a session header)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.session = uuid.uuid4().hex
        SESSIONS[self.session] = {t.name: t for t in self.tools}
        self.llm_args = dict(self.llm_args or {})
        self.llm_args.update(api_base=GW, api_key=os.environ.get("SINEW_GW_KEY", "none"),
                             extra_headers={"X-Sinew-Session": self.session})


def create_gateway_agent(tools, domain_policy, **kwargs):
    return GatewayAgent(tools=tools, domain_policy=domain_policy, llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"))


registry.register_agent_factory(create_gateway_agent, "gateway_agent")

if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", int(os.environ.get("FACTS_PORT", "8765"))), FactsHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    from tau2.cli import main
    sys.argv = ["tau2"] + sys.argv[1:]
    main()
