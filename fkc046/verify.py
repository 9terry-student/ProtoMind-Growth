"""Independent replay of continuations, provenance, and bounded reconstruction."""
import argparse
from collections import Counter
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

from fkc045 import verify as V
from protomind_core.core import AccessibilityGate
from protomind_core.verifier import (VerifyStatus, classify_law_weak_vs_ext, expand_dag_to_sk,
                                     verify_open_equiv_db, verify_sk_dag_nodes)

HERE = Path(__file__).parent
P45 = json.loads((HERE.parent / "fkc045/registry/PROTOCOL.json").read_bytes())
V.configure(P45)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def raw_key(l, r):
    return V.key(V.T(l), V.T(r))


def canonical(l, r):
    def renamed(a, b):
        names = {}

        def walk(t):
            if V.is_var(t):
                return ("V", names.setdefault(t[1], len(names)))
            if V.is_app(t):
                return tuple(walk(x) for x in t)
            return t

        return V.key(walk(a), walk(b))

    return min(renamed(l, r), renamed(r, l))


def ck(key):
    return canonical(*V.parse_key(key))


def norm(law):
    return canonical(V.T(law["lhs"]), V.T(law["rhs"]))


def make_dag(checkpoint, targets):
    ids = set()
    to_visit = list(targets)
    while to_visit:
        i = to_visit.pop()
        if i < 2 or i in ids:
            continue
        ids.add(i)
        parents = checkpoint["id_pair"][i]
        require(parents is not None and all(0 <= k < i for k in parents), "tool ancestry")
        to_visit.extend(parents)
    return {str(i): {"left": checkpoint["id_pair"][i][0], "right": checkpoint["id_pair"][i][1],
                     "key": checkpoint["id_key"][i]} for i in sorted(ids)}


def ledger_for(dag, ids):
    found, refuted, invalid, unresolved = verify_sk_dag_nodes(dag)
    require(not (refuted or invalid or unresolved), "tool reproof")
    return [found[i] for i in ids]


def verified_justifications(cycle, rev, a, period):
    out = {}
    for decision in rev["decision_log"]:
        if decision["action"] in V.EXP_ACTIONS:
            out[raw_key(decision["orig_lhs"], decision["orig_rhs"])] = [period, decision["action"]]
    if cycle["flags"]["experience"]:
        rel = [tuple(V.T(x) for x in e) for e in cycle["experience"]]
        g = {"list": rel, "set": set(rel)}
        for records, red in ((cycle["base_gate"], cycle["base_gate_pool_red"]),
                             (cycle["expansion"]["gate"]["experience_decisions"], cycle["expansion_pool_red"])):
            selected = [x for x in records if x["class"] == "U"]
            if selected:
                pool = V.Pool([tuple(V.T(x) for x in e) for e in red], [], cycle["base_keys"], a["rw_steps"])
                # Class S can use balanced premises. The embedded proof is checked against all eligible
                # active keys using the historical independent evaluator's Pool.
                allowed = (cycle["carried_in_keys"] if records is cycle["base_gate"] else cycle["expansion_input_keys"])
                balanced = [V.parse_key(k) for k in allowed if V.size(V.parse_key(k)[0]) == V.size(V.parse_key(k)[1])]
                if balanced:
                    pool = V.Pool(pool.red_list, balanced, cycle["base_keys"], a["rw_steps"])
            for x in selected:
                l, r = V.T(x["lhs"]), V.T(x["rhs"])
                ok, why = V.replay_gate_witness(l, r, "U", x["witness"], pool, cycle["dormant_in_keys"], a, g)
                require(ok, f"invalid native U proof: {why}")
                out[V.key(l, r)] = [period, "U"]
    return out


def scope(probe, cycle, previous_cycle, seen, past_raw, tag):
    b = probe["basis"]
    active = set(previous_cycle["active_out_keys"])
    expected_red = set(cycle["expansion_input_keys"]) - {raw_key(*row) for row in b["bal"]}
    require({raw_key(*r[:2]) for r in b["red"]} == expected_red, "raw reducing input mismatch")
    require(set(b["active_red"]) == {k for k in active if V.size(V.parse_key(k)[0]) > V.size(V.parse_key(k)[1])},
            "carried reducing scope mismatch")
    require(b["justified"] == tag and set(b["predates"]) == seen and set(b["earlier_raw"]) == past_raw,
            "prior-only experience ledger mismatch")
    require(b["tools"] == cycle["tool_eids"] and b["experience"] == cycle["experience"], "unmatched native input")
    require(probe["operational_digest_pair"][0] == probe["operational_digest_pair"][1], "shadow mutated live core")
    require(probe["repeat_raw"] == probe["full"]["raw"] and
            probe["repeat_minimal"] == probe["full"]["minimal"], "unmodified replay disagrees")
    require(sorted(probe["full"]["minimal"]) == sorted(raw_key(x["lhs"], x["rhs"]) for x in cycle["expansion"]["new_min"]),
            "actual full output inconsistent")

    available = {raw_key(*r[:2]): r[2:] for r in b["red"] if raw_key(*r[:2]) in active}
    treat = sorted(k for k in available if k in tag)
    controls = set(available) - tag.keys()
    buckets = [set("==".join(k) for k in b[n]) for n in ("processed", "base")]
    expected = []
    for target in treat:
        if not controls:
            break
        penalties = lambda k: [int((k in v) != (target in v)) for v in buckets] + [
            sum(abs(x - y) for x, y in zip(available[k], available[target], strict=True))]
        comp = sorted(controls, key=lambda k: (*penalties(k), k))[0]
        expected.append([target, comp, [bool(x) for x in penalties(comp)[:2]] + penalties(comp)[2:]])
        controls.remove(comp)
    require(probe["pairs"] == expected, "wrong matched exclusion")
    for i, arm in enumerate(("withdraw", "matched")):
        kept = [raw_key(*r[:2]) for r in b["red"] if raw_key(*r[:2]) not in {row[i] for row in expected}]
        require(probe[arm]["input_red"] == kept, "intervention changed nonselected inputs")
    return set(row[0] for row in expected)


def assess_probe(probe, cycle, removed, db):
    b = probe["basis"]
    survivors = set(probe["withdraw"]["input_red"])
    base_keys = {tuple(row) for row in b["base"]}
    bal_laws = [{"lhs": a, "rhs": z, "lhs_size": V.size(V.T(a)), "rhs_size": V.size(V.T(z))} for a, z in b["bal"]]
    red_laws = [{"lhs": a, "rhs": z, "lhs_size": l, "rhs_size": r}
                for a, z, l, r in b["red"] if raw_key(a, z) in survivors]
    gate = AccessibilityGate(red_laws, bal_laws, **b["acc"], base_keys=base_keys)
    pool = V.Pool([(V.T(law["lhs"]), V.T(law["rhs"])) for law in red_laws],
                  [(V.T(law["lhs"]), V.T(law["rhs"])) for law in bal_laws],
                  {"==".join(k) for k in base_keys}, b["acc"]["rw_steps"])
    outputs = {}
    for name in ("full", "withdraw", "matched"):
        allowed = {(raw_key(*r[:2])) for r in b["red"]} if name == "full" else set(probe[name]["input_red"])
        allowed.update(raw_key(*e) for e in b["bal"])
        outputs[name] = {}
        for k, law in probe[name]["raw"].items():
            require(k == raw_key(law["lhs"], law["rhs"]) and
                    {raw_key(*t) for t in law["parent_laws"]} <= allowed, "unavailable construction parent")
            status, reason = verify_open_equiv_db(law["lhs"], law["rhs"], db, **V.BUDGETS["law_reproof"])
            require(status == VerifyStatus.PROVED, f"failed beta-eta certificate: {reason}")
            outputs[name].setdefault(norm(law), []).append((k, law))
    f, w, m = (set(outputs[n]) for n in ("full", "withdraw", "matched"))
    prior = {ck(k) for k in set(b["predates"]) | set(b["earlier_raw"]) | set(cycle["base_keys"]) |
             set(cycle["expansion_input_keys"])}
    active = {ck(k) for k in cycle["active_out_keys"]}
    minimum = {ck(k) for k in probe["full"]["minimal"]}
    retained = (f & m & active & minimum) - w - prior
    strong = []
    independent = expand_dag_to_sk(b["dag"], b["tools"])
    for label in sorted(retained):
        for name, law in outputs["full"][label]:
            parents = sorted({raw_key(*e) for e in law["parent_laws"]} & removed)
            if not parents:
                continue
            l, r = law["lhs"], law["rhs"]
            cls, witness = gate.classify(l, r, with_witness=True)
            ok, reason = V.replay_gate_witness(V.T(l), V.T(r), cls, witness, pool, set(), b["acc"])
            require(ok, f"bounded certificate: {reason}")
            weak = None
            if all(x is not None for x in independent):
                weak = classify_law_weak_vs_ext(l, r, independent)
            strong.append({"key": label, "equation": [l, r], "source": law["source"],
                           "withheld_parents": parents, "bounded_remaining": cls, "witness": witness,
                           "weak_sk_check": weak})
            break
    return {"removed": len(removed), "raw": {n: len(x) for n, x in outputs.items()},
            "lost_withdraw": len(f - w), "added_withdraw": len(w - f), "lost_matched": len(f - m),
            "added_matched": len(m - f), "reconstructed_or_reemitted": len(f & prior),
            "candidates": strong}


def assess(record, plan):
    results = {}
    for arm, run in record["arms"].items():
        ckpt = run["final_checkpoint"]
        require(ckpt["core_version"] == "1.9.0" and ckpt["completed_periods"] == plan["periods"] and
                ckpt["config"]["seed"] == record["seed"] and
                ckpt["config"]["coherent_retention"] == ("experience" if arm == "ERE" else "logical"),
                "checkpoint provenance")
        prior, raw, tags, counts, rows = set(), set(), {}, Counter(), {}
        previous = None
        for p in range(4, plan["periods"] + 1, 4):
            stored = run["audit"][str(p)]
            cycle, revision = stored["cycle"], stored["revision"]
            teids = cycle["tool_eids"]
            dag = make_dag(ckpt, teids)
            db = ledger_for(dag, teids)
            cfg = ckpt["config"]
            acc = V.acc_of(P45)
            e = cycle["experience"]
            rr = V.replay_revision(revision, {"acc": acc, "base": set(cycle["base_keys"]),
                "arm": {"phase2": True, "order": "largest_first"},
                "experience": None if e is None else [tuple(map(V.T, g)) for g in e], "ldb": db, "teids": teids,
                "hit_free": False, "max_cands": cfg["online_revision_phase2_max_cands"]})
            require(rr["exact"] and not rr["failures"] and not rr["leaked"] and rr["action_counts_match"] and
                    rr["deleted_match"] and rr["mods"]["dag_fail"] == 0, f"revision replay {arm} P{p}: {rr['failures'][:4]}")
            counts.update(rr["log_counts"])
            if arm == "ERE" and p in plan["probe_periods"]:
                probe = run["probes"][str(p)]
                require(probe["basis"]["dag"] == dag, "fork tool definition mismatch")
                removed = scope(probe, cycle, previous, prior, raw, tags)
                rows[str(p)] = assess_probe(probe, cycle, removed, db)
                require(set(probe["full"]["raw"]) == set(run["raw_history"][str(p)]), "raw-history key mismatch")
            previous = cycle
            prior.update(cycle["active_out_keys"])
            prior.update(cycle["dormant_out_keys"])
            prior.update(raw_key(row["lhs"], row["rhs"]) for row in cycle["expansion"]["new_min"])
            raw.update(run["raw_history"][str(p)])
            tags.update(verified_justifications(cycle, revision, acc, p))
        require(set(run["probes"]) == set(rows), "incorrect fork schedule")
        for period, result in rows.items():
            later = {ck(k) for t, a in run["audit"].items() if int(t) > int(period)
                     for k in a["cycle"]["active_out_keys"]}
            for candidate in result["candidates"]:
                candidate["active_at_later_refresh"] = candidate["key"] in later
                candidate["later_refresh_exists"] = int(period) < plan["periods"]
        last = run["sizes"][str(plan["periods"])]
        size = lambda v: len(json.dumps(v, sort_keys=True, separators=(",", ":")).encode())
        require(last["checkpoint_bytes"] == size(ckpt) and
                last["component_bytes"] == {k: size(v) for k, v in ckpt.items()}, "checkpoint accounting")
        results[arm] = {"actions": dict(counts), "probes": rows,
                        "state": [{"period": int(p), "bytes": s["checkpoint_bytes"],
                                   "endo": s["component_bytes"]["online_endo_state"],
                                   "theory": s["component_bytes"]["online_theory"],
                                   "app_cache": s["component_bytes"]["app_cache"], "active": s["active"]}
                                  for p, s in run["sizes"].items()]}
    return {"seed": record["seed"], "arms": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("pilot", "confirmatory"))
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--negative-controls", action="store_true")
    a = p.parse_args()
    plan = json.loads((HERE / "registry" / (a.mode.upper() + ".json")).read_bytes())
    cpu, wall = process_time(), perf_counter()
    for k, d in plan.get("code_sha256", {}).items():
        require(sha256((HERE.parent / k).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == d, f"locked text hash: {k}")
    result = []
    data = None
    for seed in plan["seeds"]:
        data = json.loads(gzip.decompress((a.folder / f"seed_{seed}.json.gz").read_bytes()))
        require(data["seed"] == seed and data["mode"] == a.mode, "ineligible experiment")
        result.append(assess(data, plan))
    if a.negative_controls:
        for kind in ("digest", "repeat", "removed", "future"):
            specimen = deepcopy(data)
            trial = specimen["arms"]["ERE"]["probes"][str(plan["probe_periods"][0])]
            if kind == "digest":
                trial["operational_digest_pair"][1] = "invalid"
            elif kind == "repeat":
                trial["repeat_minimal"].append("invalid")
            elif kind == "removed":
                trial["withdraw"]["input_red"].append("invalid")
            else:
                trial["basis"]["justified"]["invalid"] = [999, "U"]
            try:
                assess(specimen, plan)
            except ValueError:
                pass
            else:
                raise ValueError(f"negative control passed: {kind}")
    total = {"results": result, "negative_controls": a.negative_controls,
             "timing": {"cpu_s": process_time() - cpu, "wall_s": perf_counter() - wall}}
    if a.out:
        with a.out.open("xb") as f:
            f.write(json.dumps(total, sort_keys=True, separators=(",", ":")).encode() + b"\n")
    print([(row["seed"], [(p, len(x["candidates"])) for p, x in row["arms"]["ERE"]["probes"].items()])
           for row in result])


if __name__ == "__main__":
    main()
