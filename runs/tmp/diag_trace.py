import sys, json, glob
sys.path.insert(0,'.')
from pathlib import Path
import experiments.stress.st_fix as F, experiments.exp4.run as E4
from experiments.stress import shift as S
from gymnasium.envs.box2d import lunar_lander as ll
tr = lambda t: t[t.index('# One recorded episode'):t.index('# Your task')]
base = ll.MAIN_ENGINE_POWER
for d in sorted(glob.glob('logs/st_fix_weak/*')):
    parent = json.load(open(d+'/result.json'))['parent']
    used = tr(Path(d,'prompt.md').read_text())
    hits = []
    for mult in (1.0, 0.8, 0.64, 0.512):
        ll.MAIN_ENGINE_POWER = base * mult
        saved = dict(E4.CASES['lunarlander']); E4.CASES['lunarlander']['ckpt'] = F.arm_ckpt(parent, 'id')
        try:
            t = tr(E4.build_prompt('lunarlander'))
        finally:
            E4.CASES['lunarlander'] = saved; ll.MAIN_ENGINE_POWER = base
        if t == used: hits.append(mult)
    print(Path(d).name[-22:], 'trace engine multiplier:', hits)
