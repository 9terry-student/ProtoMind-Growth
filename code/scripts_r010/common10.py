"""R010 runner-side helpers (NOT Core): episodes, code hashes, run metadata."""
import os, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)


def episodes(W, rng, n, policy="uniform"):
    from loom0.envs import collect_episode
    eps = [collect_episode(W, rng, policy=policy) for _ in range(n)]
    return np.stack([e["O"] for e in eps]), np.stack([e["A"] for e in eps])


def code_hash(files):
    h = hashlib.sha256()
    for f in files:
        h.update(open(os.path.join(CODE, f), "rb").read())
    return h.hexdigest()[:16]


def geo(v):
    v = np.asarray(list(v), float)
    return float(np.exp(np.mean(np.log(np.maximum(v, 1e-12)))))
