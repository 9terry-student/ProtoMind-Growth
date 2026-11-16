"""Secondary legacy probes: original numeric v0.8 goals, tolerances and horizons."""
import argparse
from copy import deepcopy
from itertools import product
from pathlib import Path
import numpy as np
import torch
from track_b_origin.persistence import write_json
from track_b_origin.representation import initial, advance
from track_b_v05.environment import simulator, execute
from track_b_v10.experiment import restore, OFFSETS
from track_b_v10.planner import choose


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    a = p.parse_args()
    out = Path(a.out)
    torch.set_num_threads(1)
    records = []
    cache = {}
    for path in sorted((out / 'checkpoints').glob('*.pt')):
        state = restore(path)
        base = state['learner']
        model = state['lock']['model']
        stage = state['lock']['stage']
        if model not in cache:
            cases = []
            for k, kind in enumerate(('E5', 'E5-Null', 'E5-Shift', 'E5-Changed')):
                for i in range(6):
                    h = (2, 3, 4)[i % 3]
                    goal = .65 if i % 2 == 0 else -.25
                    env = simulator(kind, OFFSETS[stage] + model * 10000 + 900000 + k * 100 + i * 17)
                    start = initial(env.reset())
                    best = min(abs(execute(env, start, s)[-1, 2] - goal) for s in product(range(5), repeat=h))
                    cases.append((kind, i, env, start, h, goal, float(best)))
            cache[model] = cases
        for snap in base.knowledge:
            step = snap['metadata']['step']
            if step not in (0, 88, 104):
                continue
            learner = deepcopy(base)
            if not learner.neural:
                learner.net.blocks = torch.nn.ParameterDict({
                    k: v for k, v in learner.net.blocks.items() if 'blocks.' + k in snap['weights']
                })
            learner.net.load_state_dict(snap['weights'])
            if 'slot_gate' in snap:
                learner.slot_gate = dict(snap['slot_gate'])
            if 'gamma' in snap:
                learner.gamma = snap['gamma'].copy()
            if 'use_outcome_node' in snap:
                learner.use_outcome_node = bool(snap['use_outcome_node'])
            if 'node_bank_x' in snap:
                learner.node_bank_x = {k: v.copy() for k, v in snap['node_bank_x'].items()}
                learner.node_bank_r = {k: v.copy() for k, v in snap['node_bank_r'].items()}
                learner.node_lut = learner._compile_node_lut(learner.node_bank_x, learner.node_bank_r)
            for kind, i, original, start, h, goal, best in cache[model]:
                env = deepcopy(original)
                history = start.copy()
                source = -1
                actions = []
                for remaining in range(h, 0, -1):
                    action = choose(learner, history, remaining, 2, goal, source)
                    _, target = learner.predict(history[None], np.array([action]), np.array([source]), planning=True)
                    actual = env.step(action)
                    history = advance(history, action, actual)
                    source = int(target[0])
                    actions.append(action)
                error = float(abs(actual[2] - goal))
                records.append(dict(
                    model=model, condition=learner.condition, snapshot=step, kind=kind, case=i, horizon=h, goal=goal,
                    tolerance=.24, oracle_best=best, reachable=best <= .24, success=error <= .24,
                    error=error, regret=max(0., error - best), actions=actions,
                ))
    write_json(out / 'legacy_regression.json', dict(
        note='secondary original-target probes; all original six v0.8 schedule sources/data remain preserved at baseline',
        rows=records,
    ))
    print(f'{len(records)} legacy probe outcomes')


if __name__ == '__main__':
    main()
