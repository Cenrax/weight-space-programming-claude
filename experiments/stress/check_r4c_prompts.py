"""GRADING4.md R4-C pre-call check: each weak_text prompt = the id prompt's recorded episode + the stated paragraph."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import experiments.stress.st_fix as F
tr = lambda t: t[t.index("# One recorded episode"):t.index("# Your task")]
ok = True
for p in [x for x in F.parents() if x.startswith("ll")]:
    a, b = F.build_prompt(p, "weak_text"), F.build_prompt(p, "id")
    good = tr(a) == tr(b) and "MAIN_ENGINE_POWER = 10.4 instead of 13.0" in a and a.replace(F.WEAK_NOTE, "") == b
    ok &= good
    print(p, good, flush=True)
print("ALL OK" if ok else "MISMATCH"); sys.exit(0 if ok else 1)
