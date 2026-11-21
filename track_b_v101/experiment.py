"""Evaluator and resumable local CPU driver. Truth never enters learner/planner."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from track_b_origin.persistence import load_checkpoint, save_checkpoint, write_json
from track_b_origin.representation import advance, initial
from track_b_origin.world_model import WorldModel
from track_b_v10.experiment import body_hash
from track_b_v10.learner import Learner as LegacyLearner
from .learner import Learner
from .planner import choose
from .worlds import BlindWorld, BlindWorldSpec, collect_blind, sequences

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ('v10_growth','v101_growth','growth','neural','all_pairs','no_preserve','no_cond_fit',
              'no_chain_rollout','no_plan_use','no_relations','no_learned_hinge')
SCHEDULE = (('old',16),('A',32),('B',32),('C',32),('ABC',16),('old',16))
ZERO_SHOT, POST = 112, 128


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_files():
    paths = []
    for folder in ROOT.glob('track_b*'):
        paths += [p for p in folder.rglob('*.py') if 'tests' not in p.parts]
    return sorted(paths) + [ROOT/'track_b_v101/protocol.json']


def code_digest():
    d = hashlib.sha256()
    for p in code_files():
        d.update(p.relative_to(ROOT).as_posix().encode())
        d.update(p.read_bytes().replace(b'\r\n', b'\n'))
    return d.hexdigest()


def make(condition, index, seed):
    state = load_checkpoint(ROOT/'evidence/v09/checkpoints'/f'model{index}.pt','cpu')
    model = WorldModel('cpu')
    model.restore(state['model'])
    cells = tuple(state['bank'].live.values())
    edges = state['graph'].approved(cells)
    if condition == 'v10_growth':
        return LegacyLearner('growth', model, cells, edges, seed)
    return Learner(condition, model, cells, edges, seed)


def terminal(world, start, seq):
    obs = np.repeat(start[None,:6],len(seq),axis=0)
    prev = np.full(len(seq),-1)
    for a in seq.T:
        obs = world.transition(obs,a,prev)
        prev = a
    return obs


def nearest(values, goals):
    v = np.sort(values)
    ix = np.clip(np.searchsorted(v, goals), 0, len(v)-1)
    return np.minimum(np.abs(v[ix]-goals), np.abs(v[np.maximum(ix-1,0)]-goals))


@lru_cache(maxsize=32)
def suite(seed):
    sp = BlindWorldSpec(seed)
    _,_,z,u1,u2,z2 = sp.axes
    definitions = (
        ('chain2',4,z,('A','B')),
        ('chain3',5,z2,('A','B_mid','C')),
        ('branch',4,z2,('A','B_branch')),
        ('converge',5,z,('A','B','D_conv')),
    )
    rows = []
    for j,(tag,h,axis,req) in enumerate(definitions):
        # Fixed start count. No replacement of an unsuccessful environment.
        for instance in range(2):
            reset_seed = seed+800000+j*1009+instance*73
            disabled = tuple(name for name in sp.relations if name not in ('old',)+req)
            env = BlindWorld('ABC',reset_seed,sp,disable=disabled)
            start = initial(env.reset())
            # Both signs are fixed in advance; no replacement or favorable-start search.
            start[sp.axes[0]] = -.75 if instance == 0 else .75
            seq = sequences(h)
            end = terminal(env,start,seq)[:,axis]
            candidates = np.unique(np.quantile(end,np.linspace(0,1,65)))
            cfs = {name: terminal(BlindWorld('ABC',reset_seed,sp,disable=disabled+(name,)),start,seq)[:,axis] for name in req}
            separation = np.min(np.stack([nearest(v,candidates) for v in cfs.values()]),axis=0)
            goal = float(candidates[int(np.argmax(separation))])
            best = float(np.min(np.abs(end-goal)))
            cf_best = {name:float(np.min(np.abs(v-goal))) for name,v in cfs.items()}
            fraction = float(np.mean(np.abs(end-goal)<=.12))
            eligible = best <= .12 and all(v>.16 for v in cf_best.values()) and fraction <= .1
            rows.append(dict(tag=tag,instance=instance,horizon=h,axis=axis,goal=goal,tolerance=.12,
                             reset_seed=reset_seed,start=start,oracle_best=best,cf_best=cf_best,
                             oracle_fraction=fraction,eligible=bool(eligible),required=list(req),disabled=list(disabled)))
    # Guaranteed unreachable numerical negative control, retained for every world.
    env = BlindWorld('ABC',seed+999991,sp)
    start = initial(env.reset())
    end = terminal(env,start,sequences(4))[:,z]
    rows.append(dict(tag='unreachable',instance=0,horizon=4,axis=z,goal=float(end.max()+.5),tolerance=.12,
                     reset_seed=seed+999991,start=start,oracle_best=.5,cf_best={},oracle_fraction=0.,eligible=False,required=[],disabled=[]))
    return rows


def execute(learner, seed, task):
    env = BlindWorld('ABC',task['reset_seed'],BlindWorldSpec(seed),disable=task['disabled'])
    env.reset()
    env.obs=np.array(task['start'][:6],copy=True)
    history = np.array(task['start'],copy=True)
    source, actions, actuals, predictions = -1, [], [], []
    for remaining in range(task['horizon'],0,-1):
        action = choose(learner,history,remaining,task['axis'],task['goal'],source)
        pred,target = learner.predict(history[None],np.array([action]),np.array([source]),planning=True)
        actual = env.step(action)
        actions.append(action)
        predictions.append(pred[0].tolist())
        actuals.append(actual.tolist())
        history = advance(history,action,actual)
        source = int(target[0])
    error = float(abs(actual[task['axis']]-task['goal']))
    return dict(**{k:v for k,v in task.items() if k!='start'}, start=task['start'].tolist(),
                success=error<=task['tolerance'],error=error,regret=max(0.,error-task['oracle_best']),
                actions=actions,outcomes=actuals,predictions=predictions)


def prediction(learner, seed):
    rows = []
    sp = BlindWorldSpec(seed)
    for j,kind in enumerate(('old','A','B','C','ABC')):
        ep = collect_blind(kind,seed+600000+j*119, f'eval/{kind}',sp,length=48)
        x,a = ep.histories(),ep.actions
        _,targets=learner.predict(x,a,np.full(len(a),-1))
        source=np.roll(targets,1)
        source[0]=-1
        p,_=learner.predict(x,a,source)
        rows.append(dict(kind=kind,mse=float(np.mean((p-ep.outcomes)**2)),mae=float(np.mean(np.abs(p-ep.outcomes))),
                         within_012=float(np.mean(np.abs(p-ep.outcomes)<=.12)),rows=len(a)))
    return rows


def is_match(s, truth):
    return bool(s is not None and s['k']==truth['k'] and s['d']==truth['d'] and s['s_dir']==truth['s_dir']
                and abs(s['th']-truth['th']) <= .12 and np.sign(s['c'])==np.sign(truth['c'])
                and abs(s['c']-truth['c']) <= .25*abs(truth['c']))


def discovery(learner, seed):
    truth = {r['slot']:r for r in BlindWorldSpec(seed).relations.values()}
    specs = getattr(learner,'discovered_specs',{})
    ever_found = set(getattr(learner,'discovered',{}))
    found = {s for s in ever_found if str(s) in getattr(learner.net,'blocks',{}) and float(learner.net.blocks[str(s)].detach().norm())>1e-6}
    matched = [s for s in found if s in truth and is_match(specs.get(s),truth[s])]
    approved = [e for e in learner.events if e.get('approved')]
    bad = [e for e in approved if e['slot'] not in truth or not is_match(e.get('spec'),truth[e['slot']])]
    false_slot = [e for e in approved if e['slot'] not in truth]
    null_candidates = [e for e in learner.events if e['slot'] not in truth]
    return dict(slot_precision=len(found&set(truth))/len(found) if found else None,
                slot_recall=len(found&set(truth))/len(truth), precision=len(matched)/len(found) if found else None,
                recall=len(matched)/len(truth), matched=matched,discovered=sorted(found),specs=specs,
                approvals=len(approved),wrong_approvals=len(bad),wrong_approval_rate=len(bad)/len(approved) if approved else None,
                false_slot_approval_rate=len(false_slot)/len(approved) if approved else None,
                null_candidate_false_positive_rate=len(false_slot)/len(null_candidates) if null_candidates else None,
                truth=truth,ever_discovered=sorted(ever_found))


def save(path,state):
    path.parent.mkdir(parents=True,exist_ok=True)
    save_checkpoint(path,state,'cpu')
    write_json(path.with_suffix('.sha256.json'),dict(sha256=file_hash(path),bytes=path.stat().st_size))


def restore(path):
    assert file_hash(path)==json.loads(path.with_suffix('.sha256.json').read_text())['sha256'], 'checkpoint digest mismatch'
    return load_checkpoint(path,'cpu')


def run(condition, seed, index, out, limit=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out=Path(out)
    label=f's{seed}_{condition}'
    ckpt=out/'checkpoints'/f'{label}.pt'
    result=out/'runs'/f'{label}.json'
    lock=dict(code_sha256=code_digest(),seed=seed,bootstrap=index,condition=condition,
              bootstrap_sha256=file_hash(ROOT/'evidence/v09/checkpoints'/f'model{index}.pt'),
              protocol=json.loads((ROOT/'track_b_v101/protocol.json').read_text()))
    if result.exists():
        existing=json.loads(result.read_text())
        if existing['lock'] != lock:
            raise ValueError('result lock mismatch')
        if existing['done']==sum(n for _,n in SCHEDULE):
            return dict(label=label,cached=True)
    if ckpt.exists():
        state=restore(ckpt)
        if state['lock'] != lock:
            raise ValueError('resume lock mismatch')
    else:
        learner=make(condition,index,seed+7)
        state=dict(lock=lock,learner=learner,done=0,evaluations=[],raw=[],body_sha256=body_hash(learner.base.model))
        state['evaluations'].append(dict(at=0,prediction=prediction(learner,seed),discovery=discovery(learner,seed)))
    learner=state['learner']
    sp=BlindWorldSpec(seed)
    flat=[kind for kind,n in SCHEDULE for _ in range(n)]
    began=perf_counter()
    for n in range(state['done'],len(flat)):
        if limit is not None and n>=limit:
            break
        ep=collect_blind(flat[n],seed+1000+n*53,n,sp,length=16)
        learner.observe(ep)
        state['raw'].append(ep)
        state['done']=n+1
        if n+1 in (16,48,80,ZERO_SHOT,POST,len(flat)):
            evaluation=dict(at=n+1,prediction=prediction(learner,seed),discovery=discovery(learner,seed))
            if n+1 in (ZERO_SHOT,POST):
                evaluation['plans']=[execute(learner,seed,t) for t in suite(seed)]
                if condition=='growth' and n+1==ZERO_SHOT:
                    # Exact trained learner, intervention on its learned relation memory only.
                    evaluation['negative_controls']={}
                    for mode in ('remove','shuffle'):
                        control=deepcopy(learner)
                        keys=[k for k in control.net.blocks if int(k)>=5]
                        weights={k:control.net.blocks[k].detach().clone() for k in keys}
                        for k in keys:
                            control.net.blocks[k].data.zero_()
                        if mode=='shuffle' and keys:
                            slots=[s for s in range(5,30) if (s-5)//5 != (s-5)%5]
                            destinations=np.random.default_rng(seed+391).permutation(slots)
                            for k,dest in zip(keys,destinations):
                                control.net.add(int(dest))
                                control.net.blocks[str(dest)].data.copy_(weights[k])
                        evaluation['negative_controls'][mode]=[execute(control,seed,t) for t in suite(seed)]
            state['evaluations'].append(evaluation)
            if n+1 in (ZERO_SHOT,POST):
                save(out/'checkpoints'/f'{label}_ep{n+1}.pt',state)
        assert body_hash(learner.base.model)==state['body_sha256'], 'inherited backbone changed'
        if state['done']%16==0:
            save(ckpt,state)
    save(ckpt,state)
    raw=state['raw']
    out.mkdir(parents=True,exist_ok=True)
    rawpath=out/f'experience_s{seed}.npz'
    # Identical experience is stored once per environment; verify every condition.
    rawhash=hashlib.sha256(b''.join(e.history.tobytes()+e.actions.tobytes()+e.outcomes.tobytes() for e in raw)).hexdigest()
    if len(raw)==len(flat):
        if not rawpath.exists():
            temp=out/f'experience_s{seed}_{condition}.npz'
            np.savez_compressed(temp,history=np.stack([e.history for e in raw]),actions=np.stack([e.actions for e in raw]),outcomes=np.stack([e.outcomes for e in raw]))
            temp.replace(rawpath)
        with np.load(rawpath) as d:
            check=hashlib.sha256(b''.join(h.tobytes()+a.tobytes()+y.tobytes() for h,a,y in zip(d['history'],d['actions'],d['outcomes']))).hexdigest()
        assert rawhash==check, 'conditions received different experience'
    row=dict(lock=lock,done=state['done'],evaluations=state['evaluations'],events=learner.events,curves=learner.curves,
             budget=learner.budget(),body_sha256=state['body_sha256'],experience_sha256=rawhash,
             gamma=getattr(learner,'gamma',[]),driver_axis=getattr(learner,'driver_axis',[]),
             wall_seconds=perf_counter()-began,checkpoint_sha256=file_hash(ckpt),python=platform.python_version(),torch=torch.__version__)
    result.parent.mkdir(parents=True,exist_ok=True)
    write_json(result,row)
    return dict(label=label,done=state['done'],seconds=row['wall_seconds'])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--seeds',type=int,nargs='+')
    p.add_argument('--seed-file')
    p.add_argument('--freeze-file',default='docs/v102_confirmation_freeze.json')
    p.add_argument('--conditions',nargs='+',default=list(CONDITIONS),choices=CONDITIONS)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    seeds=args.seeds
    if args.seed_file:
        seed_data=json.loads(Path(args.seed_file).read_text())
        freeze_path=ROOT/args.freeze_file
        freeze=json.loads(freeze_path.read_text())
        assert seed_data['frozen_code_sha256']==freeze['code_sha256']==code_digest(), 'confirmation source changed'
        assert seed_data['freeze_sha256']==file_hash(freeze_path)
        seeds=seed_data['seeds']
    if not seeds:
        p.error('provide seeds or seed-file')
    jobs=[(c,seed,i%5,args.out,args.limit) for i,seed in enumerate(seeds) for c in args.conditions]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run,*job) for job in jobs]
        for f in as_completed(futures):
            print(json.dumps(f.result()),flush=True)


if __name__=='__main__':
    main()
