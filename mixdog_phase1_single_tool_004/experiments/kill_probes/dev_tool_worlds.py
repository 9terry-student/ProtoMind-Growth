"""Lead-authored DEV smoke worlds for KILL-CR (code-path checks only; never a verdict input).

Even seeds: ops are random words over 3 hidden monotone primitives ("chain").
Odd seeds: 8 unrelated monotone maps ("independent").
"""
import numpy as np


def _primitive(rng):
    kind = rng.integers(3)
    if kind == 0:
        g = rng.uniform(0.4, 2.5)
        return lambda x: x ** g
    if kind == 1:
        b = rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 4.0)
        return lambda x: np.expm1(b * x) / np.expm1(b)
    a = rng.uniform(-0.9, 0.9)
    return lambda x: x + a * np.sin(2 * np.pi * x) / (2 * np.pi)


def _word(prims, idx):
    def f(x):
        for i in idx:
            x = prims[i](x)
        return np.clip(x, 0.0, 1.0)
    return f


def make_lifetime(seed):
    rng = np.random.default_rng(seed)
    if seed % 2 == 0:
        prims = [_primitive(rng) for _ in range(3)]
        old = [_word(prims, rng.integers(3, size=rng.integers(1, 3))) for _ in range(4)]
        new = [_word(prims, rng.integers(3, size=rng.integers(2, 4))) for _ in range(4)]
        return {"old": old, "new": new, "family": "dev_chain"}
    ops = [_word([_primitive(rng)], [0]) for _ in range(8)]
    return {"old": ops[:4], "new": ops[4:], "family": "dev_independent"}
