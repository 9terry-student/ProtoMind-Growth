"""DEV-only stream world for KILL-REC: the four unsealed v4 blind mechanisms extended to 22 i.i.d. operations.

Lead-built and non-binding (docs/05 §8.2); never used for a verdict.
"""
import numpy as np

N_OPS = 22
NAMES = ("sigmoid", "radial", "power_product", "hinge")


def make_lifetime(seed):
    rng = np.random.default_rng(seed)
    fam = int(rng.integers(4))
    if fam == 0:
        w, slope = rng.uniform(0.2, 0.5), rng.uniform(3.0, 4.5)

        def make():
            shift = rng.uniform(0.35, 0.65)
            return lambda x: 1.0 / (1.0 + np.exp(-slope * ((1.0 - w) * x[:, 0] + w * x[:, 1] - shift)))
    elif fam == 1:
        w, eps = rng.uniform(0.3, 0.8), rng.uniform(0.02, 0.08)
        scale = np.sqrt(1.4 ** 2 * (1.0 + w) + eps)

        def make():
            c = rng.uniform(-0.4, -0.1, size=2)
            return lambda x: np.sqrt((x[:, 0] - c[0]) ** 2 + w * (x[:, 1] - c[1]) ** 2 + eps) / scale
    elif fam == 2:
        w, ey = rng.uniform(0.3, 0.6), rng.uniform(0.8, 1.3)

        def make():
            ex = rng.uniform(0.7, 1.4)
            return lambda x: x[:, 0] ** ex * (1.0 - w + w * x[:, 1] ** ey)
    else:
        w, e = rng.uniform(0.25, 0.5), rng.uniform(1.2, 1.8)

        def make():
            t = rng.uniform(0.25, 0.65)
            return lambda x: (1.0 - w) * x[:, 0] ** e + w * np.maximum(x[:, 1] - t, 0.0)
    return {"ops": [make() for _ in range(N_OPS)], "family": NAMES[fam]}
