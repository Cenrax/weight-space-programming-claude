import sys, json, glob
sys.path.insert(0,'.')
import numpy as np, torch
from concurrent.futures import ProcessPoolExecutor
from experiments.stress import shift as S, transforms as T
from experiments.stress.analyze import paired
def ev(d):
    import os
    p = json.load(open(d+'/result.json'))['parent']
    if not os.path.exists(d+'/edited.pt'): return p, 0.0
    sd = torch.load(d+'/edited.pt', weights_only=True)
    return p, S.run_cell(S.net_act(sd, T.arch_of(sd)), 'LunarLander-v3', 'engine', 0.8, list(range(10000,11024)))['success']
if __name__ == '__main__':
    with ProcessPoolExecutor(9) as ex: cont = dict(ex.map(ev, sorted(glob.glob('logs/_contaminated_r2c/*'))))
    r = json.load(open('logs/stress_results_r2.json'))['R2C']['per_parent']
    ps = sorted(r)
    orig = np.array([cont.get(p, r[p]['told']) for p in ps]); u = np.array([r[p]['untold'] for p in ps])
    s = paired(orig, u)
    print('contaminated-session scores', {k: round(v,3) for k,v in cont.items()})
    print('original 20 sessions: told mean', round(orig.mean(),4), 'diff', round(s['mean_diff'],4), [round(x,4) for x in s['ci95']], s['wilcoxon_p'])
    json.dump({'contaminated_sessions': cont, 'original20_told_mean': float(orig.mean()), 'C1_original20': s},
              open('logs/stress_results_r2c_sensitivity.json','w'), indent=1, default=float)
