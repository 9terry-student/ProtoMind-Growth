"""Result loading and paired statistics (CPU only)."""
import json
import math
from pathlib import Path

import numpy as np


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (min(max(c - h, 0.0), p), max(min(c + h, 1.0), p))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar (binomial) p-value for discordant counts b (A right, B wrong) and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(x, y, B=10000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def holm(pvals):
    """pvals: dict name -> p. Returns dict name -> Holm-adjusted p."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def load_run(run_dir):
    run_dir = Path(run_dir)
    res = {}
    for s in sorted(run_dir.glob("*.summary.json")):
        summ = json.load(open(s, encoding="utf-8"))
        rows = [json.loads(l) for l in open(s.with_name(s.name.replace(".summary.json", ".jsonl")), encoding="utf-8")]
        res[(summ["id"], summ["split"])] = {"summary": summ, "rows": rows}
    return res


def by_K(rows, K):
    return {r["example_id"]: r for r in rows if r["K"] == K}


def compare(rows_a, Ka, rows_b, Kb):
    """Paired comparison of condition A at Ka vs B at Kb on their common examples."""
    a, b = by_K(rows_a, Ka), by_K(rows_b, Kb)
    assert a and set(a) == set(b), "paired comparison needs the same non-empty example set"
    ids = sorted(a)
    xa = np.array([a[i]["correct"] for i in ids], float)
    xb = np.array([b[i]["correct"] for i in ids], float)
    n10 = int(((xa == 1) & (xb == 0)).sum())
    n01 = int(((xa == 0) & (xb == 1)).sum())
    diff, ci = paired_bootstrap(xa, xb)
    return {"n": len(ids), "acc_a": float(xa.mean()), "acc_b": float(xb.mean()), "diff": diff, "ci95": ci,
            "a_only": n10, "b_only": n01, "p_mcnemar": mcnemar_exact(n10, n01),
            "cohens_h": 2 * math.asin(math.sqrt(xa.mean())) - 2 * math.asin(math.sqrt(xb.mean()))}


def acc_ci(rows, K):
    r = list(by_K(rows, K).values())
    k = sum(x["correct"] for x in r)
    return k / max(len(r), 1), wilson(k, len(r)), len(r)


def breakdown(rows, K, data_rows, key):
    meta = {d["example_id"]: d for d in data_rows}
    groups = {}
    for r in by_K(rows, K).values():
        v = meta[r["example_id"]][key]
        v = tuple(v) if isinstance(v, list) else v
        groups.setdefault(v, []).append(r["correct"])
    return {str(k): (float(np.mean(v)), len(v)) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}
