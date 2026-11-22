"""Verify R2-C: (a) re-grade every told repair in a fresh single-threaded process per repair;
(b) re-record the parent's seed-0 weak-engine trace and compare it with the trace text in each prompt.md."""
import sys, json, glob, re
sys.path.insert(0, '.')
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

def one(d):
    import torch, numpy as np
    from experiments.stress import shift as S, transforms as T
    import experiments.stress.st_fix as F
    import experiments.exp4.run as E4
    d = Path(d); r = json.loads((d/'result.json').read_text()); g = json.loads((d/'grade.json').read_text())
    parent = r['parent']; out = {'run': d.name, 'parent': parent, 'grade_json': (g.get('nominal') or {}).get('success')}
    if (d/'edited.pt').exists():
        sd = torch.load(d/'edited.pt', weights_only=True)
        out['regrade'] = S.run_cell(S.net_act(sd, T.arch_of(sd)), 'LunarLander-v3', 'engine', 0.8,
                                    list(range(10000, 11024)))['success']
    # trace check: rebuild the prompt in this clean process and compare the trace block with prompt.md
    fresh = F.build_prompt(parent, 'weak')
    used = (d/'prompt.md').read_text()
    tr = lambda t: t[t.index('# One recorded episode'):t.index('# Your task')]
    out['trace_identical'] = tr(fresh) == tr(used)
    out['prompt_identical'] = fresh == used
    return out

if __name__ == '__main__':
    ds = sorted(glob.glob('logs/st_fix_weak/*'))
    with ProcessPoolExecutor(10) as ex:
        res = list(ex.map(one, ds))
    for r in res: print(r)
    json.dump(res, open('logs/r2c_verification.json', 'w'), indent=1)
