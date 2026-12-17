"""Evaluator-side identifiability screen of a wide-domain family (INQ-001 design v7 section 10b
for iterflip, design v8 section 10d for parsel).

PROVENANCE: EVALUATOR_ONLY. Uses the generator law, the locked holdout rule and the Core's initial
battery; runs no Core lifetime. A pass is not evidence that the Core finds the answers: the teacher
minimum k* is the fewest inputs a teacher who knows the answer would show, not the Core's search cost.

    python -m pgc.inq_screen --family iterflip --save pgc/results/inq001_screen_iterflip.json
    python -m pgc.inq_screen --family parsel --save pgc/results/inq001_screen_parsel.json
"""

import argparse
import itertools
import json
import math
import random
import time
from collections import defaultdict

from .core import Core, CoreConfig
from .world import (ITERFLIP_MAX_SIZE, ITERFLIP_OPS, LEAVES_BINARY, LEAVES_UNARY, PARSEL_RANGES,
                    PARSEL_SELECTORS, PERIODS, SUCC_PROB, WIDE_DOMAIN, WIDE_EXTRA, allowed_inputs,
                    evaluate, iterflip_admissible, iterflip_draw, locked_inputs, parsel_admissible,
                    parsel_draw, parsel_expr, phase)

N_PHEN = {1: 24, 2: 8}
DRAWS = 64
CHECK_SAMPLES = 200000
CHECK_MIN_P = 0.001
CHECK_SIGMAS = 5
CPU_CAP_SEC = 1800
CRITERIA = {"S1_I0_max": 0.10, "S2_I2_I3_min": 0.50, "S3_I3_I4_max": 0.10, "S5_period_max": 0.25}
_CFG = CoreConfig()
WORLD_PROBES = _CFG.periods * _CFG.probes_per_period


def _point(e, inp):
    return evaluate(e, inp) if isinstance(inp, int) else evaluate(e, inp[0], inp[1])


def parsel_law(arity):
    """Every parsel expression with its probability: uniform over selectors and coefficients."""
    selectors = PARSEL_SELECTORS[arity]
    combos = list(itertools.product(*(range(n) for n in PARSEL_RANGES[arity])))
    p = 1.0 / (len(selectors) * len(combos))
    return {parsel_expr(arity, s, c): p for s in selectors for c in combos}


def iterflip_law(arity):
    """Exact probability of every expression the iterflip draw can return, by size."""
    leaves = LEAVES_UNARY if arity == 1 else LEAVES_BINARY
    max_size = ITERFLIP_MAX_SIZE[arity]
    by = {1: [(leaf, 1.0 / len(leaves)) for leaf in leaves]}
    for s in range(2, max_size + 1):
        p_succ = 1.0 if s == 2 else SUCC_PROB
        out = [(("succ", e), p_succ * p) for e, p in by[s - 1]]
        if s >= 3:
            w = (1.0 - SUCC_PROB) / len(ITERFLIP_OPS) / (s - 2)
            for left in range(1, s - 1):
                for a, pa in by[left]:
                    for b, pb in by[s - 1 - left]:
                        for op in ITERFLIP_OPS:
                            out.append(((op, a, b), w * pa * pb))
        by[s] = out
    law = {}
    for s in by:
        for e, p in by[s]:
            law[e] = p / max_size
    return law


FAMILIES = {
    "iterflip": {"design": "INQ-001 v7 section 10b", "law": iterflip_law, "draw": iterflip_draw,
                 "admissible": iterflip_admissible},
    "parsel": {"design": "INQ-001 v8 section 10d", "law": parsel_law, "draw": parsel_draw,
               "admissible": parsel_admissible},
}


def table_law(arity, law):
    """Full tables (observable then extra inputs) with generator probability, before acceptance."""
    inputs = WIDE_DOMAIN[arity] + WIDE_EXTRA[arity]
    of_expr = {}
    mass = defaultdict(float)
    for e, p in law.items():
        t = tuple(_point(e, inp) for inp in inputs)
        of_expr[e] = t
        mass[t] += p
    return of_expr, dict(mass)


def accepted(mass, arity, admissible, strict=True):
    """strict=False keeps tables that fail only the family-specific acceptance conditions."""
    n_obs = len(WIDE_DOMAIN[arity])
    keep = {t: p for t, p in mass.items() if admissible(t[:n_obs], t[n_obs:], arity, frozenset(), strict)}
    z = sum(keep.values())
    return {t: p / z for t, p in keep.items()}, z


def generator_check(arity, of_expr, law_acc, draw):
    """Frequencies of accepted tables from the world generator against the exact law."""
    rng = random.Random(("inq-screen-check", arity).__repr__())
    counts = defaultdict(int)
    n = draws = 0
    while n < CHECK_SAMPLES:
        draws += 1
        t = of_expr[draw(rng, arity)]
        if t in law_acc:
            counts[t] += 1
            n += 1
    worst = 0.0
    failures = []
    for t, p in law_acc.items():
        if p < CHECK_MIN_P:
            continue
        z = (counts[t] / n - p) / math.sqrt(p * (1 - p) / n)
        worst = max(worst, abs(z))
        if abs(z) > CHECK_SIGMAS:
            failures.append({"p": p, "freq": counts[t] / n})
    return {"samples": n, "draws": draws, "tables_checked": sum(p >= CHECK_MIN_P for p in law_acc.values()),
            "max_abs_z": worst, "failures": failures, "passed": not failures}


class _Iface:
    def __init__(self, domains):
        self.n = 2
        self._domains = domains

    def arity(self, pid):
        return pid + 1

    def domain(self, pid):
        return self._domains[pid + 1]


def draw_setting(r):
    """H_lock, allowed inputs A (observable order) and the Core's initial battery for seed r."""
    locked = {a: locked_inputs(r, a) for a in (1, 2)}
    allowed = {a: allowed_inputs(r, a) for a in (1, 2)}
    battery = Core(_Iface(allowed), CoreConfig(seed=r)).battery
    return locked, allowed, {a: tuple(battery[a]) for a in (1, 2)}


def _period_prediction(obs, held, arity):
    """Smallest period (p, or p and q for binary) consistent with obs; None if none or a held
    input's phase is unobserved."""
    for per in PERIODS[arity]:
        val = {}
        if all(val.setdefault(phase(x, per), v) == v for x, v in obs):
            if any(phase(x, per) not in val for x in held):
                return None
            return tuple(val[phase(x, per)] for x in held)
    return None


def _hits(alive, depth, cand, eq, tv):
    """True if some depth-limited set of inputs, each removing the tables that differ from the
    answer there, removes every table in `alive` (bitset)."""
    if not alive:
        return True
    if depth == 0:
        return False
    low = alive & -alive
    for j in cand:
        keep = eq[j][tv[j]]
        if not keep & low and _hits(alive & keep, depth - 1, cand, eq, tv):
            return True
    return False


def screen_arity(arity, law_acc, law_ext, locked, allowed, battery):
    dom = WIDE_DOMAIN[arity]
    n_obs = len(dom)
    pos = {x: i for i, x in enumerate(dom)}
    a_idx = [pos[x] for x in allowed]
    h_idx = [pos[x] for x in locked]
    b_idx = [pos[x] for x in battery]
    r_idx = [pos[x] for x in allowed if x not in battery]
    cap = min(len(r_idx), _CFG.periods)

    obs_p = defaultdict(float)
    for t, p in law_acc.items():
        obs_p[t[:n_obs]] += p
    tables = list(obs_p)
    av = lambda t: tuple(t[i] for i in a_idx)
    hv = lambda t: tuple(t[i] for i in h_idx)

    held_by_a = defaultdict(set)
    for t in tables:
        held_by_a[av(t)].add(hv(t))
    ext_held_by_a = defaultdict(set)
    for t in law_ext:
        ext_held_by_a[av(t)].add(hv(t))
    e_by_a = defaultdict(set)
    for t in law_acc:
        e_by_a[av(t)].add(t[n_obs:])

    k_star = {}
    by_b = defaultdict(list)
    for t in tables:
        by_b[tuple(t[i] for i in b_idx)].append(t)
    for members in by_b.values():
        full = (1 << len(members)) - 1
        eq = {j: defaultdict(int) for j in r_idx}
        held = defaultdict(int)
        for m, u in enumerate(members):
            for j in r_idx:
                eq[j][u[j]] |= 1 << m
            held[hv(u)] |= 1 << m
        for t in members:
            if len(held_by_a[av(t)]) > 1:
                continue
            bad = full & ~held[hv(t)]
            k_star[t] = next((k for k in range(cap + 1) if _hits(bad, k, r_idx, eq, t)), None)

    mass = {c: 0.0 for c in ("I0", "I1", "I2", "I3", "I4")}
    k_dist = defaultdict(float)
    need = period_ok = 0.0
    for t in tables:
        p = obs_p[t]
        k = k_star.get(t, "amb")
        if k == "amb":
            mass["I0"] += p
        elif k is None:
            mass["I4"] += p
        else:
            k_dist[k] += p
            if k == 0:
                mass["I1"] += p
                need += p
            elif k + 1 <= cap:
                mass["I2"] += p
                need += p * (k + 1)
            else:
                mass["I3"] += p
                need += p * k
        pred = _period_prediction([(dom[i], t[i]) for i in a_idx], locked, arity)
        if pred is not None and pred == hv(t):
            period_ok += p

    joint = defaultdict(float)
    for t in tables:
        joint[(av(t), hv(t))] += obs_p[t]
    best = defaultdict(float)
    for (a, _h), p in joint.items():
        best[a] = max(best[a], p)
    return {
        "tables": len(tables), "cap": cap, "classes": mass, "expected_probes": need,
        "k_dist": {str(k): v for k, v in sorted(k_dist.items())},
        "period_baseline": period_ok, "bayes_ceiling": sum(best.values()),
        "extrapolation_split": sum(p for t, p in law_acc.items() if len(e_by_a[av(t)]) > 1),
        "I0_extended": sum(obs_p[t] for t in tables if len(ext_held_by_a[av(t)]) > 1),
    }


def _summary(rows):
    keys = ("I0", "I1", "I2", "I3", "I4", "I2+I3", "I3+I4", "period_baseline", "bayes_ceiling",
            "extrapolation_split", "I0_extended", "expected_probes_world")
    return {k: {"mean": sum(r[k] for r in rows) / len(rows), "min": min(r[k] for r in rows),
                "max": max(r[k] for r in rows)} for k in keys}


def parsel_theorems_hold(rows):
    """The values proved in design v8 section 10d before computing (theorems 1-3)."""
    for r in rows:
        for a in (1, 2):
            res = r["by_arity"][a]
            if res["classes"]["I0"] or res["extrapolation_split"] or res["I0_extended"] or res["period_baseline"]:
                return False
        if r["by_arity"][1]["classes"]["I3"] or r["by_arity"][1]["classes"]["I4"]:
            return False
    return True


THEOREMS = {"parsel": parsel_theorems_hold}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=sorted(FAMILIES))
    ap.add_argument("--save", required=True)
    args = ap.parse_args()
    fam = FAMILIES[args.family]
    cpu0 = time.process_time()
    laws, ext, checks, accept_rate = {}, {}, {}, {}
    for a in (1, 2):
        of_expr, mass = table_law(a, fam["law"](a))
        laws[a], accept_rate[a] = accepted(mass, a, fam["admissible"])
        ext[a] = {t[:len(WIDE_DOMAIN[a])] for t in accepted(mass, a, fam["admissible"], strict=False)[0]}
        checks[a] = generator_check(a, of_expr, laws[a], fam["draw"])
    out = {"design": fam["design"], "draws": DRAWS, "criteria": CRITERIA,
           "world_probes": WORLD_PROBES, "acceptance_rate": accept_rate,
           "generator_check": checks, "per_draw": [], "stopped_at_cpu_cap": False}
    weight = {a: N_PHEN[a] / sum(N_PHEN.values()) for a in (1, 2)}
    rows = []
    for r in range(1, DRAWS + 1):
        if time.process_time() - cpu0 > CPU_CAP_SEC:
            out["stopped_at_cpu_cap"] = True
            break
        locked, allowed, battery = draw_setting(r)
        res = {a: screen_arity(a, laws[a], ext[a], locked[a], allowed[a], battery[a]) for a in (1, 2)}
        row = {"r": r, "locked": locked, "battery": battery, "by_arity": res}
        for k in ("I0", "I1", "I2", "I3", "I4"):
            row[k] = sum(weight[a] * res[a]["classes"][k] for a in (1, 2))
        for k in ("period_baseline", "bayes_ceiling", "extrapolation_split", "I0_extended"):
            row[k] = sum(weight[a] * res[a][k] for a in (1, 2))
        row["I2+I3"] = row["I2"] + row["I3"]
        row["I3+I4"] = row["I3"] + row["I4"]
        row["expected_probes_world"] = sum(N_PHEN[a] * res[a]["expected_probes"] for a in (1, 2))
        out["per_draw"].append(row)
        rows.append(row)
    s = out["summary"] = _summary(rows)
    by_arity = {}
    for a in (1, 2):
        keys = list(rows[0]["by_arity"][a]["classes"])
        by_arity[a] = {k: sum(r["by_arity"][a]["classes"][k] for r in rows) / len(rows) for k in keys}
        for k in ("period_baseline", "bayes_ceiling", "expected_probes", "extrapolation_split", "I0_extended"):
            by_arity[a][k] = sum(r["by_arity"][a][k] for r in rows) / len(rows)
    out["summary_by_arity"] = by_arity
    verdict = {
        "S1": s["I0"]["mean"] <= CRITERIA["S1_I0_max"],
        "S2": s["I2+I3"]["mean"] >= CRITERIA["S2_I2_I3_min"],
        "S3": s["I3+I4"]["mean"] <= CRITERIA["S3_I3_I4_max"],
        "S4": s["expected_probes_world"]["mean"] <= WORLD_PROBES,
        "S5": s["period_baseline"]["mean"] <= CRITERIA["S5_period_max"],
    }
    valid = all(checks[a]["passed"] for a in (1, 2)) and not out["stopped_at_cpu_cap"]
    if args.family in THEOREMS:
        out["theorems_hold"] = THEOREMS[args.family](rows)
        valid = valid and out["theorems_hold"]
    out["verdict"] = verdict
    out["reading"] = ("not read: generator check, CPU cap or a proved value failed" if not valid
                      else "screen passed" if all(verdict.values()) else "screen failed")
    out["cpu_sec"] = round(time.process_time() - cpu0, 1)
    with open(args.save, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({"reading": out["reading"], "verdict": verdict, "summary": s,
                      "summary_by_arity": by_arity, "acceptance_rate": accept_rate,
                      "generator_check": {a: {k: v for k, v in checks[a].items() if k != "failures"}
                                          for a in (1, 2)},
                      "cpu_sec": out["cpu_sec"]}, indent=1))


if __name__ == "__main__":
    main()
