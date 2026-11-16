"""CPU-only frozen-protocol experiment driver. Simulator/oracle stay in this evaluator."""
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
from track_b_origin.world_model import WorldModel
from track_b_origin.representation import advance
from .learner import Learner, CONDITIONS
from .planner import choose
from .worlds import World, KINDS, SCHEDULE, collect, tasks, tasks_v09, multi_instance_compositions, oracle

ROOT = Path(__file__).resolve().parents[1]
OFFSETS = {'pilot': 21000000, 'development': 31000000, 'confirmation': 71000000, 'test': 91000000}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def body_hash(model):
    d = hashlib.sha256()
    for v in model.net.state_dict().values():
        d.update(v.detach().numpy().tobytes())
    return d.hexdigest()


def code_digest():
    d = hashlib.sha256()
    for directory in ('track_b_origin', 'track_b_v02', 'track_b_v03', 'track_b_v04', 'track_b_v05', 'track_b_v09', 'track_b_v10'):
        for p in sorted((ROOT / directory).rglob('*.py')):
            if 'tests' not in p.parts:
                d.update(p.relative_to(ROOT).as_posix().encode())
                d.update(p.read_bytes().replace(b'\r\n', b'\n'))
    d.update((ROOT / 'track_b_v10/protocol.json').read_bytes().replace(b'\r\n', b'\n'))
    return d.hexdigest()


def make(condition, index, seed):
    path = ROOT / 'evidence/v09/checkpoints' / f'model{index}.pt'
    state = load_checkpoint(path, 'cpu')
    model = WorldModel('cpu')
    model.restore(state['model'])
    cells = tuple(state['bank'].live.values())
    edges = state['graph'].approved(cells)
    return Learner(condition, model, cells, edges, seed)


@lru_cache(maxsize=256)
def cases(kind, seed):
    return [
        (env, start, h, axis, goal, tol, stratum, oracle(env, start, h, axis, goal))
        for env, start, h, axis, goal, tol, stratum in tasks(kind, seed)
    ]


@lru_cache(maxsize=256)
def cases_v09(kind, seed):
    return [
        (env, start, h, axis, goal, tol, oracle(env, start, h, axis, goal))
        for env, start, h, axis, goal, tol in tasks_v09(kind, seed)
    ]


@lru_cache(maxsize=128)
def multi_cases(seed):
    return tuple(multi_instance_compositions(seed, instances=3))


@lru_cache(maxsize=256)
def prediction_set(kind, seed):
    return tuple(collect(kind, seed + i * 113, f'test-{kind}-{i}') for i in range(8))


def execute_plan(learner, original, start, h, axis, goal, tol, truth, extra=None):
    env = deepcopy(original)
    history = start.copy()
    source = -1
    actions = []
    correction_hits = 0
    for remaining in range(h, 0, -1):
        action = choose(learner, history, remaining, axis, goal, source)
        expected, target = learner.predict(history[None], np.array([action]), np.array([source]), planning=True)
        base, _, _ = learner.base.predict(history[None], np.array([action]), np.array([source]))
        correction_hits += int(np.any(np.abs(expected - base) > 1e-7))
        actual = env.step(action)
        actions.append(action)
        history = advance(history, action, actual)
        source = int(target[0])
    error = float(abs(actual[axis] - goal))
    rec = dict(
        reset_seed=original.seed,
        horizon=h,
        axis=axis,
        goal=goal,
        tolerance=tol,
        oracle_best=truth['best'],
        oracle_fraction=truth['fraction'],
        reachable=truth['best'] <= tol,
        success=error <= tol,
        error=error,
        regret=max(0., error - truth['best']),
        actions=actions,
        correction_steps=correction_hits,
    )
    if extra:
        rec.update(extra)
    return rec


def assess(learner, kind, seed, snapshot, plans=True):
    began = perf_counter()
    pred_rows = []
    for ep in prediction_set(kind, seed + 800000):
        x = ep.histories()
        a = ep.actions
        _, targets = learner.predict(x, a, np.full(len(a), -1))
        s = np.roll(targets, 1)
        s[0] = -1
        pred, _ = learner.predict(x, a, s)
        pred_rows.append(float(np.square(pred - ep.outcomes).mean()))
    records = []
    records_v09 = []
    if plans:
        for j, (original, start, h, axis, goal, tol, stratum, truth) in enumerate(cases(kind, seed)):
            records.append(execute_plan(learner, original, start, h, axis, goal, tol, truth, dict(task=j, stratum=stratum)))
        if (snapshot, kind) in ((24, 'shift'), (40, 'A'), (56, 'B'), (72, 'AB'), (88, 'reverse')):
            for j, (original, start, h, axis, goal, tol, truth) in enumerate(cases_v09(kind, seed)):
                records_v09.append(execute_plan(learner, original, start, h, axis, goal, tol, truth, dict(task=j)))
    return dict(
        kind=kind,
        snapshot=snapshot,
        prediction_mse=float(np.mean(pred_rows)),
        prediction_rows=96,
        plans=records,
        plans_v09=records_v09,
        seconds=perf_counter() - began,
    )


def assess_compositions(learner, seed, snapshot):
    rows = []
    for kind, tag, inst, original, start, h, axis, goal, tol, truth in multi_cases(seed):
        rows.append(execute_plan(
            learner, original, start, h, axis, goal, tol, truth,
            dict(snapshot=snapshot, kind=kind, tag=tag, instance=inst),
        ))
    return rows


def save(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(path, state, 'cpu')
    write_json(path.with_suffix('.sha256.json'), dict(sha256=file_hash(path), bytes=path.stat().st_size))


def restore(path):
    assert file_hash(path) == json.loads(path.with_suffix('.sha256.json').read_text())['sha256'], 'checkpoint digest mismatch'
    return load_checkpoint(path, 'cpu')


def run(condition, index, stage, out, limit=None, resume=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(out)
    protocol = json.loads((ROOT / 'track_b_v10/protocol.json').read_text())
    seed = OFFSETS[stage] + index * 10000
    label = f'm{index}_{condition}'
    ckpt = out / 'checkpoints' / f'{label}.pt'
    result = out / 'runs' / f'{label}.json'
    lock = dict(
        code_sha256=code_digest(),
        stage=stage,
        model=index,
        condition=condition,
        protocol=protocol,
        bootstrap_sha256=file_hash(ROOT / 'evidence/v09/checkpoints' / f'model{index}.pt'),
    )
    if resume and ckpt.exists():
        state = restore(ckpt)
        if state['lock'] != lock:
            raise ValueError('Resume lock mismatch')
        learner = state['learner']
        done = state['done']
        evaluations = state['evaluations']
        compositional_probes = state.get('compositional_probes', [])
        initial_hash = state['initial_hash']
        raw = state['raw']
    else:
        if ckpt.exists():
            raise FileExistsError(ckpt)
        learner = make(condition, index, seed + 7)
        done = 0
        evaluations = []
        compositional_probes = []
        initial_hash = body_hash(learner.base.model)
        raw = []
    flat = [(phase, kind) for phase, (kind, count) in enumerate(SCHEDULE) for _ in range(count)]
    boundaries = np.cumsum([count for _, count in SCHEDULE]).tolist()

    def evaluation(snapshot, current):
        learner.snapshot(snapshot)
        planned = {'old', 'AB', current}
        for kind in KINDS:
            evaluations.append(assess(learner, kind, seed + 500000, snapshot, kind in planned))
        if snapshot in (56, 72):
            compositional_probes.extend(assess_compositions(learner, seed + 500000, snapshot))

    began = perf_counter()
    if done == 0 and not evaluations:
        evaluation(0, 'old')
    for n in range(done, len(flat)):
        if limit is not None and n >= limit:
            break
        phase, kind = flat[n]
        ep = collect(kind, seed + 1000 + n * 53, n)
        learner.observe(ep)
        raw.append(ep)
        done = n + 1
        assert body_hash(learner.base.model) == initial_hash, 'Inherited model changed'
        if done in boundaries:
            evaluation(done, kind)
        if done % 4 == 0 or done in boundaries:
            save(ckpt, dict(
                lock=lock, learner=learner, done=done, evaluations=evaluations,
                compositional_probes=compositional_probes, initial_hash=initial_hash, raw=raw,
            ))
    save(ckpt, dict(
        lock=lock, learner=learner, done=done, evaluations=evaluations,
        compositional_probes=compositional_probes, initial_hash=initial_hash, raw=raw,
    ))
    outrow = dict(
        lock=lock,
        done=done,
        evaluations=evaluations,
        compositional_probes=compositional_probes,
        curves=learner.curves,
        events=learner.events,
        budget=learner.budget(),
        knowledge=[k['metadata'] for k in learner.knowledge],
        body_sha256=initial_hash,
        wall_seconds=perf_counter() - began,
        experience_sha256=hashlib.sha256(b''.join(e.history.tobytes() + e.actions.tobytes() + e.outcomes.tobytes() for e in raw)).hexdigest(),
    )
    (out / 'runs').mkdir(parents=True, exist_ok=True)
    write_json(result, outrow)
    rawfile = out / f'experience_m{index}.npz'
    if not rawfile.exists():
        tmp_raw = out / f'experience_m{index}_{condition}.tmp.npz'
        np.savez_compressed(
            tmp_raw,
            history=np.stack([e.history for e in raw]),
            actions=np.stack([e.actions for e in raw]),
            outcomes=np.stack([e.outcomes for e in raw]),
        )
        try:
            tmp_raw.replace(rawfile)
        except OSError:
            tmp_raw.unlink(missing_ok=True)
    testfile = out / f'held_observations_m{index}.npz'
    if not testfile.exists():
        held = {}
        for kind in KINDS:
            eps = prediction_set(kind, seed + 1300000)
            held[kind + '_history'] = np.stack([e.history for e in eps])
            held[kind + '_actions'] = np.stack([e.actions for e in eps])
            held[kind + '_outcomes'] = np.stack([e.outcomes for e in eps])
        tmp_test = out / f'held_observations_m{index}_{condition}.tmp.npz'
        np.savez_compressed(tmp_test, **held)
        try:
            tmp_test.replace(testfile)
        except OSError:
            tmp_test.unlink(missing_ok=True)
    print(json.dumps(dict(stage=stage, model=index, condition=condition, done=done, budget=outrow['budget'])), flush=True)
    return outrow


def protocol_models():
    return [0, 1, 2, 3, 4]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=OFFSETS, required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--models', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    p.add_argument('--conditions', nargs='+', choices=CONDITIONS, default=CONDITIONS)
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lock = dict(
        stage=args.stage,
        models=args.models,
        conditions=list(args.conditions),
        limit=args.limit,
        code_sha256=code_digest(),
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        device='local CPU PowerShell',
    )
    if args.stage == 'confirmation':
        freeze = json.loads((ROOT / 'docs/v10_confirmation_freeze.json').read_text())
        if freeze['code_sha256'] != lock['code_sha256']:
            raise ValueError('Runtime not frozen for confirmation')
        if freeze['models_sha256'] != file_hash(ROOT / 'evidence/v09/models.json'):
            raise ValueError('Bootstrap registry not frozen')
        if args.models != protocol_models() or tuple(args.conditions) != CONDITIONS:
            raise ValueError('Confirmation must run every frozen model and condition')
        if args.limit is not None:
            raise ValueError('Confirmation cannot truncate protocol')
    file = out / 'execution_lock.json'
    if file.exists():
        if not args.resume or json.loads(file.read_text()) != lock:
            raise ValueError('Existing output lock differs')
    else:
        write_json(file, lock)
    todo = []
    for index in args.models:
        for condition in args.conditions:
            result = out / 'runs' / f'm{index}_{condition}.json'
            if args.resume and result.exists() and json.loads(result.read_text())['done'] == sum(n for _, n in SCHEDULE):
                continue
            todo.append((condition, index))
    if args.workers <= 1:
        for condition, index in todo:
            run(condition, index, args.stage, out, args.limit, args.resume)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(run, condition, index, args.stage, str(out), args.limit, args.resume) for condition, index in todo]
            for fut in as_completed(futs):
                fut.result()


if __name__ == '__main__':
    main()
