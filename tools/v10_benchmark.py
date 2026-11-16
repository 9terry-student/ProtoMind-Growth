"""Matched 1024-row inference microbenchmark; excludes evaluator/oracle/cache work."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from track_b_origin.persistence import write_json
from track_b_v10.experiment import restore


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    a = p.parse_args()
    out = Path(a.out)
    torch.set_num_threads(1)
    rows = []
    for path in sorted((out / 'checkpoints').glob('*.pt')):
        state = restore(path)
        l = state['learner']
        eps = state['raw']
        x = np.concatenate([e.histories() for e in eps])[:1024]
        acts = np.concatenate([e.actions for e in eps])[:1024]
        _, _, target = l.base.nodes(x, acts)
        source = np.roll(target, 1)
        source[0] = -1
        for _ in range(3):
            l.predict(x, acts, source)
        times = []
        for _ in range(7):
            began = perf_counter()
            l.predict(x, acts, source)
            times.append(perf_counter() - began)
        rows.append(dict(
            model=state['lock']['model'],
            condition=l.condition,
            rows=1024,
            median_seconds=float(np.median(times)),
            min_seconds=float(min(times)),
        ))
    write_json(out / 'inference_benchmark.json', dict(
        device='CPU, one Torch thread',
        warmup=3,
        repeats=7,
        rows=rows,
    ))
    print(f'{len(rows)} microbenchmarks complete')


if __name__ == '__main__':
    main()
