"""Run lines of run.py arguments with N in parallel: python -m experiments.moe.queue <file> <N>"""
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGD = ROOT / "experiments/moe/results/runs"


def one(args: str) -> None:
    LOGD.mkdir(parents=True, exist_ok=True)
    log = LOGD / (re.sub(r"[^A-Za-z0-9]+", "_", args.split("--base")[0] + args.split("--seed")[-1])[:60] + ".log")
    with open(log, "w") as f:
        rc = subprocess.call([sys.executable, "-m", "experiments.moe.run", *shlex.split(args)], cwd=ROOT,
                             stdout=f, stderr=subprocess.STDOUT)
    tail = log.read_text()[-250:].replace("\n", " ")
    print(f"DONE rc={rc} {args.split('--base')[0]}{args.split('--seed')[-1]} -> {tail}", flush=True)


if __name__ == "__main__":
    lines = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    with ThreadPoolExecutor(int(sys.argv[2])) as ex:
        list(ex.map(one, lines))
    print("QUEUE FINISHED", flush=True)
