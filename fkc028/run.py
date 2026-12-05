"""Run the registered opportunity assay, freezing native draws before direct census."""
import argparse
import json
from pathlib import Path
from time import get_clock_info

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc016.learner import measure
from fkc022.packed import control
from fkc027.terms import Exact

from .condition import accepts, construct, inductive, permit
from .source import SPEC, sources


def math_table():
    return make_prims(SPEC["world"])[1][0][2]


def primitive():
    return Exact(SPEC["world"], SPEC["rank"])


def acquire(path):
    path.mkdir(parents=True, exist_ok=False)
    clock = {}
    cohorts = measure(clock, "authenticate_select_sources", lambda: list(sources()))
    table = math_table()
    records = []
    for cohort in cohorts:
        timing = {}
        base = primitive()
        literal = measure(timing, "materialize_literal", lambda: sorted({
            base.evaluate(term) for term in cohort["terms"]
        }))
        cold_source = primitive()
        roles = []
        for role in cohort["cases"]:
            local = {}
            cond = measure(local, "recover_condition", lambda: permit(base, role))
            gaps = measure(local, "certify_induction", lambda: inductive(cond, table))
            cold = measure(local, "cold_recompile", lambda: permit(cold_source, role))
            if cold != cond:
                raise ValueError("Cold open-context reconstruction changed the condition")
            s = cohort["seed"] * 1000003 + role["event"]
            ledgers, counters = {}, {}
            names = ("certified", "literal_direct") if len(roles) % 2 == 0 else ("literal_direct", "certified")
            for mode in names:
                engine = primitive()
                ledgers[mode] = measure(local, mode, lambda: construct(
                    engine, cond, literal, s, mode == "certified" and not gaps))
                counters[mode] = {"primitive_calls": engine.calls, "primitive_hits": engine.hits}
            arms = list(ledgers.values())
            if any(arms[0][key] != arms[1][key] for key in ("seeds", "new", "trace")):
                raise ValueError("Certification and exact checking disagree")
            roles.append({"source": role, "condition": cond, "local_obstructions": gaps,
                          "arms": ledgers, "work": counters, "timing": local})
        records.append({"seed": cohort["seed"], "source_roles": cohort["roles_available"],
                        "observed_subterms": len(cohort["terms"]), "literal": literal,
                        "contexts": roles, "timing": timing, "native_calls": base.calls,
                        "native_hits": base.hits, "cold_context_calls": cold_source.calls,
                        "cold_context_hits": cold_source.hits})
    clocks = {name: vars(get_clock_info(name)) for name in ("process_time", "perf_counter")}
    dump(path / "native.json", {"cohorts": records, "timing": clock, "clocks": clocks})


def bool_bitmap(condition, catalogue):
    return sum(1 << i for i, values in enumerate(catalogue) if accepts(condition, values))


def all_direct(path):
    native = json.loads((path / "native.json").read_bytes())["cohorts"]
    base = primitive()
    timing = {}
    catalog, paid, status = measure(timing, "complete_direct", lambda: control(
        base.roots, base.op, SPEC["direct_pair_cap"], SPEC["direct_state_cap"]))
    if status != "complete":
        raise ValueError("Registered same-rank direct enumeration did not finish")
    catalog = sorted(catalog)
    output = []
    for cohort in native:
        time = {}
        ids = {tuple(v): i for i, v in enumerate(catalog)}
        literal_bm = sum(1 << ids[tuple(v)] for v in cohort["literal"])
        fields = {}
        for item in cohort["contexts"]:
            no = item["source"]["event"]
            fields[no] = measure(time, f"census_{no}", lambda: bool_bitmap(item["condition"], catalog))
        eligible = [item for item in cohort["contexts"] if not item["local_obstructions"]]
        intersections = []
        for i, left in enumerate(eligible):
            a = left["source"]["event"]
            for right in eligible[:i]:
                b = right["source"]["event"]
                if fields[a] == fields[b]:
                    continue
                label = f"compose_{b}_{a}"
                cond = measure(time, label + "_condition", lambda: tuple(
                    x & y for x, y in zip(left["condition"], right["condition"], strict=True)))
                bare = measure(time, label + "_bitmap", lambda: fields[a] & fields[b])
                both = measure(time, label + "_condition_census", lambda: bool_bitmap(cond, catalog))
                if bare != both:
                    raise ValueError("Joint certificate changed the semantic family")
                intersections.append({"parents": [b, a], "condition": cond, "bitmap": format(both, "x"),
                                      "unseen": (both & ~literal_bm).bit_count()})
        output.append({"seed": cohort["seed"], "literal_bitmap": format(literal_bm, "x"),
                       "families": {k: format(v, "x") for k, v in fields.items()},
                       "intersections": intersections, "timing": time})
    dump(path / "direct.json", {"catalogue": catalog, "applications": paid, "cohorts": output, "timing": timing})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("learn", "direct"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    {"learn": acquire, "direct": all_direct}[args.phase](args.out)
