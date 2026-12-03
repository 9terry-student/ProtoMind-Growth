"""Unsealed development worlds for the two-input exact-tool interface."""
import numpy as np


def make_lifetime(seed):
    rng = np.random.default_rng(seed)
    family = int(rng.integers(4))
    names = ("warped_product", "moving_ridge", "hinge", "shifted_bump")
    shared = rng.uniform(0.7, 1.3, 3)
    operations = []
    for _ in range(10):
        p = rng.uniform(0.2, 0.8, 3)
        if family == 0:
            def op(x, p=p, s=shared):
                x = np.asarray(x)
                a = x[:, 0] ** (s[0] + p[0])
                b = x[:, 1] ** (s[1] + p[1])
                return 0.08 + 0.84 * (a * b) ** (0.7 + p[2])
        elif family == 1:
            def op(x, p=p, s=shared):
                x = np.asarray(x)
                v = (x[:, 0] + s[0] * x[:, 1] - p[0]) * (2.0 + p[1])
                return 0.1 + 0.8 / (1.0 + np.exp(-v))
        elif family == 2:
            def op(x, p=p, s=shared):
                x = np.asarray(x)
                v = (x[:, 0] + s[0] * x[:, 1]) / (1.0 + s[0])
                weight = 0.5 + 0.3 * p[1]
                return 0.08 + 0.7 * (weight * v + (1 - weight) * np.maximum(v - p[0], 0))
        else:
            def op(x, p=p, s=shared):
                x = np.asarray(x)
                width = 0.12 * s[0]
                d2 = (x[:, 0] - p[0]) ** 2 + (x[:, 1] - p[1]) ** 2
                return 0.12 + 0.76 * np.exp(-d2 / (2.0 * width * width))
        operations.append(op)
    return {"old": operations[:6], "new": operations[6:], "family": names[family]}
