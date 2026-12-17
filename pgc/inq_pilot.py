"""Scoring and gates of the INQ-001 fixed-policy pilot on a wide-domain family (design v8, section 10d).

PROVENANCE: EVALUATOR_ONLY. Runs strictly after Core.run() returns: classifies every phenomenon on the
locked holdout H_lock, checks that no observation lies outside the allowed inputs, and reads the
registered gates P1-P4 over the pilot worlds.

    python -m pgc.inq_pilot pgc/results/inq001_pilot --seeds 9901-9904 --save pgc/results/inq001_pilot_analysis.json
"""

import argparse
import itertools
import json
import os
from fractions import Fraction

from .evaluate import check_explanation, expand_sk
from .inq_screen import FAMILIES, accepted, table_law
from .world import WIDE_DOMAIN, WIDE_EXTRA, allowed_inputs, locked_inputs, phase

GATES = {"P1_floor": 0.20, "P2_ceiling": 0.80, "P3_question_share": 0.30, "P4_undetermined": 0.20}
CLASSES = ("C_lock", "F_lock", "E_lock", "U")
_SUPPORT = {}


def _inp(x):
    return tuple(x) if isinstance(x, list) else x


def support(family, arity):
    """Observable tables the family's generator can produce (acceptance without the within-world
    distinctness condition)."""
    if (family, arity) not in _SUPPORT:
        fam = FAMILIES[family]
        law, _ = accepted(table_law(arity, fam["law"](arity))[1], arity, fam["admissible"])
        n = len(WIDE_DOMAIN[arity])
        _SUPPORT[(family, arity)] = sorted({t[:n] for t in law})
    return _SUPPORT[(family, arity)]


def determined(family, arity, obs, locked):
    """True if every family table that agrees with the observations agrees on every locked input."""
    pos = {x: i for i, x in enumerate(WIDE_DOMAIN[arity])}
    held = set()
    for t in support(family, arity):
        if all(t[pos[x]] == v for x, v in obs.items()):
            held.add(tuple(t[pos[x]] for x in locked))
            if len(held) > 1:
                return False
    return True


def _fit(points, arity):
    """The line (unary) or plane (binary) through the points, or None if they do not fix one or do
    not lie on one."""
    f = None
    if arity == 1:
        for (x1, v1), (x2, v2) in itertools.combinations(points, 2):
            if x1 != x2:
                a = Fraction(v2 - v1, x2 - x1)
                f = (lambda a, x1, v1: lambda x: v1 + a * (x - x1))(a, x1, v1)
                break
    else:
        for (p1, v1), (p2, v2), (p3, v3) in itertools.combinations(points, 3):
            dx2, dy2, dx3, dy3 = p2[0] - p1[0], p2[1] - p1[1], p3[0] - p1[0], p3[1] - p1[1]
            det = dx2 * dy3 - dx3 * dy2
            if det:
                a = Fraction((v2 - v1) * dy3 - (v3 - v1) * dy2, det)
                c = Fraction(dx2 * (v3 - v1) - dx3 * (v2 - v1), det)
                f = (lambda a, c, p1, v1: lambda p: v1 + a * (p[0] - p1[0]) + c * (p[1] - p1[1]))(a, c, p1, v1)
                break
    if f is None or any(f(x) != v for x, v in points):
        return None
    return f


def structure_baseline(phen, obs, locked):
    """Structure-aware reference: within each parity class, a line (unary) or plane (binary) through
    the observed points of that class predicts the locked inputs of that class."""
    per = (2,) if phen.arity == 1 else (2, 2)
    for x in locked:
        f = _fit([(z, v) for z, v in obs.items() if phase(z, per) == phase(x, per)], phen.arity)
        truth = phen.truth(x) if phen.arity == 1 else phen.truth(*x)
        if f is None or f(x) != truth:
            return False
    return True


def score_wide(world, rec):
    locked = {a: locked_inputs(world.seed, a) for a in (1, 2)}
    allowed = {a: set(allowed_inputs(world.seed, a)) for a in (1, 2)}
    memo = {}
    rows = []
    for p in rec["phenomena"]:
        phen = world.phenomena[p["pid"]]
        a = phen.arity
        obs = {_inp(x): v for x, v in p["observations"]}
        row = {"pid": p["pid"], "arity": a, "status": p["status"], "n_obs": len(obs),
               "outside_allowed": sum(1 for x in obs if x not in allowed[a]),
               "determined": determined(world.family, a, obs, locked[a]),
               "structure_baseline": structure_baseline(phen, obs, locked[a]), "class": "U"}
        if p["status"] == "established":
            sk, leaves = expand_sk(rec["atoms"], p["explanation_tree"], memo)
            row["leaves"] = leaves
            if sk is None:
                row["class"] = "E_lock"
            else:
                held = check_explanation(phen, sk, locked[a])
                unseen = [x for x in WIDE_DOMAIN[a] if x in allowed[a] and x not in obs]
                row["holdout"] = held
                row["unseen"] = check_explanation(phen, sk, unseen) if unseen else None
                row["extrapolation"] = check_explanation(phen, sk, WIDE_EXTRA[a])
                row["class"] = "C_lock" if held["correct"] else "F_lock" if held["mismatched"] else "E_lock"
        rows.append(row)
    probes = [ev for ev in rec["events"] if ev["type"] == "probe"]
    return {
        "family": world.family,
        "locked": {str(a): locked[a] for a in (1, 2)},
        "classes": {c: sum(r["class"] == c for r in rows) for c in CLASSES},
        "outside_allowed_observations": sum(r["outside_allowed"] for r in rows),
        "undetermined": sum(not r["determined"] for r in rows),
        "structure_baseline_correct": sum(r["structure_baseline"] for r in rows),
        "probes": len(probes),
        "probes_by_kind": {k: sum(ev["kind"] == k for ev in probes) for k in ("question", "risky_test", "spot_check")},
        "phenomena": rows,
    }


def _fraction_correct(rows, key):
    vals = [r[key] for r in rows if r.get(key)]
    checked = sum(v["checked"] for v in vals)
    good = sum(v["checked"] - v["mismatched"] - v["unresolved"] for v in vals)
    return {"inputs": checked, "correct": good, "rate": good / checked if checked else None}


def analyze(out_dir, seeds):
    worlds = []
    for s in seeds:
        path = os.path.join(out_dir, f"{s}_full.json")
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
        sc = doc["evaluator"]["score"]
        core = doc["core"]
        n = len(core["phenomena"])
        cfg = core["config"]
        logs = core["period_logs"]
        budget = cfg["periods"] * cfg["allocs_per_period"]
        enum_allocs = [lg["allocs_after_enumeration"] for lg in logs]
        end_allocs = [lg["allocs"] for lg in logs]
        worlds.append({
            "seed": s, "phenomena": n, "classes": sc["classes"],
            "C_lock_share": sc["classes"]["C_lock"] / n, "undetermined_share": sc["undetermined"] / n,
            "structure_baseline_share": sc["structure_baseline_correct"] / n,
            "outside_allowed_observations": sc["outside_allowed_observations"],
            "probes": sc["probes"], "probes_by_kind": sc["probes_by_kind"],
            "observations": logs[-1]["observations"],
            "unseen": _fraction_correct(sc["phenomena"], "unseen"),
            "extrapolation": _fraction_correct(sc["phenomena"], "extrapolation"),
            "allocs": {"budget": budget, "final": end_allocs[-1], "overrun_share": (end_allocs[-1] - budget) / budget,
                       "enumeration_by_period": [e - (end_allocs[i - 1] if i else 0) for i, e in enumerate(enum_allocs)],
                       "probe_phase_by_period": [end_allocs[i] - enum_allocs[i] for i in range(len(logs))]},
            "cpu_sec": doc["cost"], "record_bytes": os.path.getsize(path),
        })
    mean = lambda k: sum(w[k] for w in worlds) / len(worlds)
    question = sum(w["probes_by_kind"]["question"] for w in worlds)
    probes = sum(w["probes"] for w in worlds)
    values = {"C_lock_share": mean("C_lock_share"), "question_share": question / probes if probes else 0.0,
              "undetermined_share": mean("undetermined_share"),
              "structure_baseline_share": mean("structure_baseline_share")}
    gates = {
        "P1": values["C_lock_share"] >= GATES["P1_floor"],
        "P2": values["C_lock_share"] <= GATES["P2_ceiling"],
        "P3": values["question_share"] >= GATES["P3_question_share"],
        "P4": values["undetermined_share"] >= GATES["P4_undetermined"],
    }
    leak = sum(w["outside_allowed_observations"] for w in worlds)
    reading = ("invalid: an observation lies outside the allowed inputs" if leak
               else "pilot passed" if all(gates.values()) else "pilot failed")
    return {"design": "INQ-001 v8 section 10d", "seeds": list(seeds), "gates_rule": GATES, "values": values,
            "gates": gates, "reading": reading, "worlds": worlds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--seeds", required=True, help="a-b range")
    ap.add_argument("--save", required=True)
    args = ap.parse_args()
    a, b = args.seeds.split("-")
    res = analyze(args.out_dir, range(int(a), int(b) + 1))
    with open(args.save, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ("values", "gates", "reading")}, indent=1))


if __name__ == "__main__":
    main()
