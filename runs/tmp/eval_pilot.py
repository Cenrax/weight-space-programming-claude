import sys, json; sys.path.insert(0,'.')
import torch
from experiments.stress import shift as S, transforms as T
from concurrent.futures import ProcessPoolExecutor
seeds=list(range(30000,30512))  # calibration seeds (same as inclusion); disjoint from eval seeds
def ev(it):
    p,e=it; sd=torch.load(p,weights_only=True); return p, S.run_cell(S.net_act(sd,T.arch_of(sd)),e,'nominal',None,seeds)['success']
if __name__=='__main__':
    items=[(a, 'Acrobot-v1' if 'acfail' in a else ('MountainCar-v0' if 'mc' in a else 'LunarLander-v3')) for a in sys.argv[1:]]
    with ProcessPoolExecutor(10) as ex:
        for p,s in ex.map(ev,items): print(p.split('/')[-1], s, flush=True)
