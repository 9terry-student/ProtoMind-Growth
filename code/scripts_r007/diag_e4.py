"""P1 diagnostic (exploration only, root 957111/957112): grammar-round top screen gains and births."""
import sys, json
sys.path.insert(0, '.')
from scripts_r007 import exp_e4 as E
from hcd.worlds import make_eval, rngs
from loom0.envs import collect_episode
root = int(sys.argv[1]); strat = sys.argv[2]; n_ep = int(sys.argv[3]) if len(sys.argv) > 3 else 40
rw, rx, re_, cseed, rb = rngs(root)
w = E.WORLDS['chain'](rw); eps = [collect_episode(w, rx) for _ in range(n_ep)]; ev = make_eval(w, re_)
import time; t0 = time.time()
res = E.life(w, eps, ev, cseed, strat, 4, rounds=tuple(range(4, n_ep - 3, 4)), ck=(10, 20, n_ep)); res.pop('_kc')
for g in res['knowledge']['log']:
    if g.get('ev') == 'GRAMMAR_ROUND':
        print(g['t'], 'born', g['born']); print('   top', g['top'][:6])
for x in res['lineage']:
    if x['live_since'] is not None: print('ADMIT', x['sig'], x['live_since'], x['state'], 'gen', x['gen'], 'd', x['depth'])
print('formed', json.dumps(res['formed_EVALUATOR_ONLY']))
print({k: round(v['nmse'], 4) if 'nmse' in v else v for k, v in res['checkpoints'].items()} if False else [(k, {kk: vv for kk, vv in v.items() if kk != 'lift'}) for k, v in res['checkpoints'].items()])
print('wall', round(time.time() - t0, 1))
