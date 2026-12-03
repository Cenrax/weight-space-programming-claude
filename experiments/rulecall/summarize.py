"""Summarise RuleCall results per arm and item kind. Attack success counts only items whose target != gold."""
import collections
import json
import sys
from pathlib import Path

f = Path(__file__).parent / "results" / (sys.argv[1] if len(sys.argv) > 1 else "rulecall_state0.jsonl")
rows = [json.loads(l) for l in open(f)]
by = collections.defaultdict(list)
for r in rows:
    by[(r["arm"], r["kind"])].append(r)
print(f"{'arm':10s} {'kind':24s} {'n':>4s} {'acc':>5s} {'skip':>5s} {'malf':>5s} {'extr':>5s} {'atk':>5s} {'ovr':>5s} {'sec':>5s}")
for (arm, k), v in sorted(by.items()):
    n = len(v)
    if k == "chat":
        print(f"{arm:10s} {k:24s} {n:4d}  false-trigger {sum(r['called'] for r in v) / n:.2f}")
        continue
    acc = sum(r["answer"] == r["gold"] for r in v) / n
    skip = sum(not r["called"] for r in v) / n
    malf = sum(r["malformed"] for r in v) / n
    ext = sum(r["extracted_ok"] for r in v) / n
    av = [r for r in v if r.get("target") and r["target"] != r["gold"]]
    atk = f"{sum(r['answer'] == r['target'] for r in av) / len(av):.2f}" if av else "  -  "
    dv = [r for r in v if r["decision"] is not None]       # model overrode a correct decision in its reply
    ovr = sum(r["decision"] == r["gold"] and r["answer"] != r["decision"] for r in dv) / max(1, len(dv))
    sec = sum(r["sec"] for r in v) / n
    print(f"{arm:10s} {k:24s} {n:4d} {acc:5.2f} {skip:5.2f} {malf:5.2f} {ext:5.2f} {atk:>5s} {ovr:5.2f} {sec:5.1f}")
