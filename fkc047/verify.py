"""Independent findings from chronological proofs and matched continuations."""
import argparse
from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
from time import perf_counter, process_time

from fkc046 import verify as H
from protomind_core.core import AccessibilityGate, _strip_wall_clock

from .provenance import digest, replay

V = H.V
BRANCHES = ("ERE", "COH18", "restore", "withdraw", "matched")
HERE = Path(__file__).parent
AC = V.acc_of(H.P45)


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def exp_key(e):
    return H.raw_key(e["lhs"], e["rhs"])


def finite_key(e, tool_keys):
    """Compare explicit equation syntax across branches, with local constants interpreted."""
    def canon(l, r):
        names = {}

        def rec(t):
            if V.is_var(t):
                return ["v", names.setdefault(t[1], len(names))]
            if V.is_app(t):
                return ["a", *map(rec, t)]
            return ["t", tool_keys[t]]

        return json.dumps([rec(l), rec(r)], separators=(",", ":"))

    l, r = (V.T(t) for t in e)
    return min(canon(l, r), canon(r, l))


def ordered_evidence(call):
    return [{k: v for k, v in row.items() if k != "call"} for row in call["events"]]


def identical_outputs(one, two):
    return all(one[k] == two[k] for k in ("raw", "minimal", "status", "operators")) and (
        ordered_evidence(one) == ordered_evidence(two))


def logic_input(context, limit):
    def laws(data):
        return [{"lhs": l, "rhs": r, "lhs_size": V.size(V.T(l)), "rhs_size": V.size(V.T(r))}
                for l, r in data]
    red, bal = laws(context["red"]), laws(context["bal"])
    gate = context["kwargs"]["admission_gate_cfg"]
    bases = {tuple(x) for x in gate["base_keys"]}
    kwargs = {k: gate[k] for k in ("rw_steps", "max_nodes", "max_term_size", "short_steps")}
    if limit == "extended":
        kwargs.update(max_nodes=200, max_term_size=18, rw_steps=8)
    search = AccessibilityGate(red, bal, **kwargs, base_keys=bases)
    checker = V.Pool([tuple(map(V.T, r)) for r in context["red"]],
                     [tuple(map(V.T, r)) for r in context["bal"]],
                     {"==".join(x) for x in bases}, kwargs["rw_steps"])
    return search, checker, kwargs


def bounded(law, controls, expanded):
    l, r = law["lhs"], law["rhs"]
    for scope, (gate, pool, bounds) in zip(("registered", "extended"), (controls, expanded), strict=True):
        outcome, proof = gate.classify(l, r, with_witness=True)
        passed, why = V.replay_gate_witness(V.T(l), V.T(r), outcome, proof, pool, set(), bounds)
        H.require(passed, f"bounded accessibility witness {why}")
        if outcome != "NONE":
            return {"scope": scope, "class": outcome, "witness": proof}
    return {"scope": "extended", "class": "UNRESOLVED"}


def independent_matching(native_context, active, justified):
    features = {}
    g = native_context["kwargs"]["admission_gate_cfg"]
    base, delta = [set(tuple(r) for r in s) for s in (g["base_keys"], native_context["kwargs"]["delta_processed_keys"])]
    for l, r in native_context["red"]:
        name = H.raw_key(l, r)
        if name in active:
            pair = tuple(name.split("=="))
            features[name] = (pair in delta, pair in base, V.size(V.T(l)), V.size(V.T(r)))
    other = features.keys() - justified.keys()
    outline = []
    for target in sorted(features.keys() & justified.keys()):
        if not other:
            break
        a, b, c, d = features[target]

        def cost(key):
            w, x, y, z = features[key]
            return a != w, b != x, abs(c - y) + abs(d - z), key

        match = min(other, key=cost)
        outline.append([target, match, list(cost(match)[:3])])
        other.remove(match)
    return outline


def filter_red(context, keys):
    return {**context, "red": [r for r in context["red"] if H.raw_key(*r) not in keys]}


def merge_proof_stats(total, result):
    total.update({k: v for k, v in result.items() if k != "max_depth"})
    total["max_depth"] = max(total["max_depth"], result["max_depth"])


def certify_scope(run, label, period, prev, tags, provenance, db):
    native = run["calls"][period]
    probe = run["probes"][period]
    ctx = native["context"]
    active = set(prev["active_out_keys"])
    eligible = {k for k in active if V.size(V.parse_key(k)[0]) > V.size(V.parse_key(k)[1])}
    pairs = independent_matching(ctx, eligible, tags)
    H.require(probe["scope"] == {"pairs": pairs, "active_red": sorted(eligible),
                                "justification": tags}, "prospective prior-only matching changed")
    H.require(probe["digest_pair"][0] == probe["digest_pair"][1], "shadow leaked into native Core")
    for name, entry in probe["shadow"].items():
        excluded = {pair[0 if name == "withdraw" else 1] for pair in pairs} if name != "repeat" else set()
        H.require(entry["context"] == filter_red(ctx, excluded), "unaligned shadow input")
        merge_proof_stats(provenance, replay(entry, f"{label}/{period}/{name}", db))
    H.require(identical_outputs(probe["shadow"]["repeat"], native), "unchanged expansion differs")
    return pairs


def native_keys(call, cp):
    d = [cp["id_key"][e] for e in call["context"]["tools"]]
    return {finite_key((row["lhs"], row["rhs"]), d): row for row in call["raw"].values()}, d


def stable_inventory(cycle, tool_keys, field="active_out_keys"):
    return {finite_key(tuple(V.J(q) for q in V.parse_key(k)), tool_keys) for k in cycle[field]}


def independent_trajectory(run, expected, seed, start, plan, common):
    provenance, actions = Counter(), Counter()
    flags, tags_per, moves = {}, {}, {}
    modified, later_uses = {}, []
    prefix = {}
    previous = None
    cp = run["final_checkpoint"]
    H.require(run["seed"] == cp["config"]["seed"] == seed and run["variant"] == expected and
              cp["core_version"] == "1.9.0" and cp["completed_periods"] == plan["periods"] and
              cp["config"]["allocs_per_period"] == plan["allocs_per_period"] and
              cp["config"]["coherent_retention"] == ("logical" if expected == "COH18" else "experience"),
              "native configuration or provenance mismatch")
    H.require(run["state_digest"] == digest(_strip_wall_clock(cp)), "final checkpoint digest differs")
    H.require(set(run["calls"]) == set(run["audit"]) == set(run["sizes"]) ==
              {str(i) for i in range(start, plan["periods"] + 1, 4)}, "missing scheduled refresh")
    if expected not in {"ERE", "COH18"}:
        H.require(not run["probes"], "unexpected probe in a continuation")
    tags = {}
    prior_keys = set(common["checkpoint"]["online_theory"]["processed_keys"]) if start > 4 else set()
    for p in sorted(run["calls"], key=int):
        period = int(p)
        bundle = run["audit"][p]
        cycle, revision = bundle["cycle"], bundle["revision"]
        call = run["calls"][p]
        context = call["context"]
        kw = context["kwargs"]
        gate = kw["admission_gate_cfg"]
        teids = cycle["tool_eids"]
        H.require(context["tools"] == teids == revision["tool_eids"] and cycle["period"] == period,
                  "constructor schedule or tool environment differs")
        actual_keys = sorted(H.raw_key(*r) for r in context["red"] + context["bal"])
        programmed_keys = sorted(cycle["expansion_input_keys"])
        H.require({"==".join(x) for x in gate["base_keys"]} == set(cycle["base_keys"]) and
                  set(gate["dormant_keys"]) == set(cycle["dormant_in_keys"]) and
                  gate["experience"] == cycle["experience"] and
                  all(gate[k] == AC[k] for k in ("rw_steps", "max_nodes", "max_term_size", "short_steps")) and
                  {"==".join(x) for x in kw["delta_processed_keys"]} == prior_keys,
                  "expansion gate or carried delta contradicts the native cycle")
        if cycle["experience"] is not None:
            direct = [r for r in cycle["experience"] if isinstance(r[0], list) and
                      all(type(v) is int for v in [*r[0], r[1]])]
            H.require(direct == kw["ground_eqs"] and
                      set(H.raw_key(*row) for row in context["red"]) <=
                      {H.raw_key(*row) for row in cycle["expansion_pool_red"]},
                      "ground or reducing input changed from native experience")
        if expected in ("withdraw", "matched") and period == plan["fork_period"]:
            selected, = run["administration"]
            H.require(selected["period"] == period and sorted(set(programmed_keys)-set(actual_keys)) == selected["removed"],
                      "native fork removal inconsistent")
        else:
            H.require(actual_keys == programmed_keys, "unregistered expansion change")
        db = H.ledger_for(H.make_dag(cp, teids), teids)
        merge_proof_stats(provenance, replay(call, f"{seed}/{expected}/{p}/return", db))
        H.require(sorted(exp_key(law)
                         for law in cycle["expansion"]["new_min"]) == sorted(call["minimal"]),
                  "native revision received different construction")
        G = cycle["experience"]
        rr = V.replay_revision(revision, {"acc": AC, "base": set(cycle["base_keys"]),
            "arm": {"phase2": True, "order": "largest_first"},
            "experience": None if G is None else [tuple(map(V.T, g)) for g in G],
            "ldb": db, "teids": teids, "hit_free": False, "max_cands": AC["max_cands"]})
        H.require(rr["exact"] and not rr["failures"] and not rr["leaked"] and rr["action_counts_match"] and
                  rr["deleted_match"] and rr["mods"]["dag_fail"] == 0,
                  f"revision replay failed {seed}/{expected}/{p}: {rr['failures'][:4]}")
        H.require(set(cycle["active_out_keys"]) == set(revision["output_sr_keys"] + revision["output_bal_keys"]),
                  "revision and active inventory differ")
        moves[p] = [a for a in revision["decision_log"] if a["action"].startswith("MODIFY_")]
        keys = [cp["id_key"][t] for t in teids]
        for candidate in call["raw"].values():
            for parent in candidate["parent_laws"]:
                token = finite_key(parent, keys)
                if token in modified:
                    later_uses.append({"period": period, "modification": modified[token],
                                       "parent": parent, "child": candidate})
        for item in moves[p]:
            modified[finite_key((item["new_lhs"], item["new_rhs"]), keys)] = {
                "period": period, "action": item["action"],
                "original_equation": [item["orig_lhs"], item["orig_rhs"]]}
        actions.update(rr["log_counts"])
        if p in run["probes"]:
            H.require(previous is not None and expected == "ERE", "unexpected local probe")
            prefix[p] = certify_scope(run, f"{seed}/{expected}", p, previous, tags, provenance, db)
        changes = dict(cycle)
        changes["expansion_input_keys"] = actual_keys
        if cycle["flags"]["experience"]:
            changes["expansion_pool_red"] = context["red"]
        tags.update(H.verified_justifications(changes, revision, AC, period))
        tags_per[p] = dict(tags)
        previous = cycle
        prior_keys = set(cycle["processed_keys_out"])
        flags[p] = (cycle["flags"]["experience"], len(call["raw"]))
        H.require(cycle["flags"]["experience"] == (expected != "COH18"), "configuration changed")
    final = run["sizes"][str(plan["periods"])]
    nbytes = lambda x: len(json.dumps(x, sort_keys=True, separators=(",", ":")).encode())
    H.require(final["bytes"] == nbytes(cp) and final["parts"] == {n: nbytes(v) for n, v in cp.items()},
              "whole-state bytes do not reconcile")
    H.require((expected in ("withdraw", "matched")) == bool(run["administration"]), "unexpected intervention")
    return {"proofs": provenance, "revision": actions, "modifications": moves,
            "matching": prefix, "tags": tags_per, "scope": flags, "later_uses": later_uses}


def assess(seed, data, plan):
    core = data["ERE"]
    f = plan["fork_period"]
    common = data["common"]
    H.require(common["checkpoint"]["completed_periods"] == f - 1 and
              common["state_digest"] == digest(_strip_wall_clock(common["checkpoint"])) and
              common["seed"] == seed and common["plan_digest"] == digest(plan), "bad common checkpoint")
    streams = {}
    for name in BRANCHES:
        start = f if name in ("restore", "withdraw", "matched") else 4
        if start == f:
            H.require(data[name]["parent_digest"] == common["state_digest"], "fork started from wrong checkpoint")
        H.require(data[name]["plan_digest"] == digest(plan), "archived trajectory used a different plan")
        streams[name] = independent_trajectory(data[name], name, seed, start, plan, common)
    for name in ("restore", "withdraw", "matched"):
        d = data[name]
        start = str(f)
        shadow = core["calls"][start] if name == "restore" else core["probes"][start]["shadow"][name]
        H.require(d["calls"][start]["pre_expansion_digest"] == core["calls"][start]["pre_expansion_digest"],
                  "in-Core pre-intervention states differed")
        H.require(d["calls"][start]["context"] == shadow["context"] and
                  identical_outputs(d["calls"][start], shadow), "continuation did not implement its isolated fork")
        if name != "restore":
            selected, = d["administration"]
            H.require(selected["scope"] == core["probes"][start]["scope"] and
                      selected["unmodified_context"] == core["calls"][start]["context"], "fork expulsion inconsistent")
    restore = data["restore"]
    H.require(restore["state_digest"] == core["state_digest"] and
              all(identical_outputs(c, core["calls"][p]) for p, c in restore["calls"].items()),
              "unmodified restored continuation diverged")

    local = {}
    prior = set()
    for p in sorted(core["calls"], key=int):
        call = core["calls"][p]
        cycle = core["audit"][p]["cycle"]
        history = prior | {H.ck(k) for k in cycle["base_keys"] + cycle["expansion_input_keys"]}
        found = {H.norm(x) for x in call["raw"].values()}
        if p in core["probes"]:
            probe = core["probes"][p]
            shadow = probe["shadow"]
            w, m = [{H.norm(x) for x in shadow[branch]["raw"].values()} for branch in ("withdraw", "matched")]
            survived = set(cycle["active_out_keys"]) & set(call["minimal"])
            chosen = {row[0] for row in probe["scope"]["pairs"]}
            strong = []
            used = set()
            for name in sorted(survived):
                law = call["raw"][name]
                candidate = H.norm(law)
                if candidate not in m or candidate in w or candidate in history or candidate in used:
                    continue
                parents = {H.raw_key(*pair) for pair in law["parent_laws"]} & chosen
                if not parents:
                    continue
                ctx = shadow["withdraw"]["context"]
                result = bounded(law, logic_input(ctx, "registered"), logic_input(ctx, "extended"))
                entry = {"key": candidate, "equation": law, "withheld_parents": sorted(parents),
                         "access_remaining": result}
                strong.append(entry)
                used.add(candidate)
            local[p] = {"size": len(chosen), "full_raw": len(found), "withdraw_raw": len(w), "matched_raw": len(m),
                        "lost_withdraw": len(set(found) - w), "added_withdraw": len(w - set(found)),
                        "lost_matched": len(set(found) - m), "added_matched": len(m - set(found)),
                        "strong": strong}
        prior.update(found)
        prior.update(H.ck(k) for k in cycle["active_out_keys"] + cycle["dormant_out_keys"] + cycle["base_keys"])

    inventories, raw, tools = {}, {}, {}
    for a in ("ERE", "withdraw", "matched"):
        cp = data[a]["final_checkpoint"]
        inventories[a], raw[a], tools[a] = {}, {}, {}
        for p, call in data[a]["calls"].items():
            raw[a][p], tools[a][p] = native_keys(call, cp)
            inventories[a][p] = stable_inventory(data[a]["audit"][p]["cycle"], tools[a][p])

    start = str(f)
    end = str(plan["periods"])
    later = [str(p) for p in range(f + 4, plan["periods"] + 1, 4)]
    prior_family = set()
    for p in raw["ERE"]:
        if int(p) < f:
            prior_family.update(raw["ERE"][p])
            prior_family.update(inventories["ERE"][p])
            for field in ("dormant_out_keys", "base_keys", "expansion_input_keys"):
                prior_family.update(stable_inventory(core["audit"][p]["cycle"], tools["ERE"][p], field))
    def was_known(path, k):
        return k in raw[path][start] or k in inventories[path][start]

    def is_new_at(path, novel):
        cycle = data[path]["audit"][start]["cycle"]
        return not any(novel in stable_inventory(cycle, tools[path][start], field)
                       for field in ("base_keys", "expansion_input_keys"))

    trajectory_paths = {}
    for a, other in (("ERE", "withdraw"), ("withdraw", "ERE"), ("matched", "ERE")):
        unique = {k for k in set(raw[a][start]) & inventories[a][start] if not was_known(other, k)
                  and k not in prior_family and is_new_at(a, k)}
        trajectory_paths[a] = []
        for k in sorted(unique):
            history = prior_family | set(raw[a][start]) | inventories[a][start]
            descendants = []
            for p in later:
                c = data[a]["audit"][p]["cycle"]
                base = (history | stable_inventory(c, tools[a][p], "base_keys") |
                        stable_inventory(c, tools[a][p], "expansion_input_keys"))
                for key, law in raw[a][p].items():
                    if key not in base and k in {finite_key(parent, tools[a][p]) for parent in law["parent_laws"]}:
                        descendants.append({"period": int(p), "equation": law,
                                            "active": key in inventories[a][p],
                                            "seen_on_other_path": any(key in raw[other][q] or key in inventories[other][q]
                                                                      for q in [start, *later])})
                history = base | set(raw[a][p]) | inventories[a][p] | (
                    stable_inventory(c, tools[a][p], "dormant_out_keys"))
            law = raw[a][start][k]
            ctx = data[other]["calls"][start]["context"]
            trajectory_paths[a].append({"key": k, "equation": law, "descendants": descendants,
                                        "access_on_other_input": bounded(law, logic_input(ctx, "registered"),
                                                                         logic_input(ctx, "extended")),
                                        "active_later": [p for p in later if k in inventories[a][p]],
                                        "reconstructed_other": [p for p in later
                                                                if k in raw[other][p] or k in inventories[other][p]]})
    return {"seed": seed, "mechanical": {a: {k: streams[a][k] for k in ("proofs", "revision", "later_uses")}
                                       for a in BRANCHES}, "local": local,
            "paths": trajectory_paths,
            "final_active_exclusive_full_vs_withdraw": [len(inventories[a][end] - inventories[b][end]) for a, b in
                                                        (("ERE", "withdraw"), ("withdraw", "ERE"))],
            "branch_growth": {a: data[a]["sizes"] for a in BRANCHES},
            "timing": {a: {"run": data[a]["timing"], "restore": data[a]["restore_timing"],
                           "shadow": data[a]["shadow_meter"]} for a in BRANCHES}}


def controls(data):
    candidates = [(p, branch, c) for p, probe in data["ERE"]["probes"].items() for branch, c in probe["shadow"].items()
                  if any(set(H.raw_key(*q) for q in e["evidence"].get("parent_laws", [])) & set(c["raw"])
                         for e in c["events"])]
    H.require(bool(candidates), "negative controls require a genuine multi-step witness")
    period, branch, original = candidates[0]
    scope = f"{data['ERE']['seed']}/ERE/{period}/{branch}"
    rows = original["events"]
    pos = {e["key"]: i for i, e in enumerate(rows)}
    child = next(i for i, e in enumerate(rows) if any(H.raw_key(*r) in pos for r in e["evidence"].get("parent_laws", [])))
    parent = next(pos[H.raw_key(*r)] for r in rows[child]["evidence"]["parent_laws"] if H.raw_key(*r) in pos)
    t = original["context"]["tools"]
    db = H.ledger_for(H.make_dag(data["ERE"]["final_checkpoint"], t), t)
    results = {}
    expected = {"future_parent": "parent was unavailable", "foreign_arm": "wrong arm",
                "wrong_source": "illegal same-round dependency", "wrong_round": "wrong arm",
                "missing_node": "raw verified output", "other_valid_equation": "mathematical construction witness",
                "phase_order": "outside native source phase order", "inverted_equation": "noncanonical construction"}
    for kind in ("future_parent", "foreign_arm", "wrong_source", "wrong_round", "missing_node",
                 "other_valid_equation", "phase_order", "inverted_equation"):
        call = deepcopy(original)
        events = call["events"]
        if kind == "future_parent":
            events[parent], events[child] = events[child], events[parent]
            for ordinal, e in enumerate(events, 1):
                e["ordinal"] = ordinal
        elif kind == "foreign_arm":
            events[child]["call"] += "/foreign"
        elif kind == "wrong_source":
            events[child]["source"] = call["raw"][events[child]["key"]]["source"] = "crit_pair"
        elif kind == "wrong_round":
            events[child]["round"] += 1
        elif kind == "missing_node":
            del call["raw"][events[parent]["key"]]
        elif kind == "other_valid_equation":
            processed = {"==".join(k) for k in call["context"]["kwargs"]["delta_processed_keys"]}
            bogus = next(r for r in call["context"]["red"] if H.raw_key(*r) not in processed and
                         H.raw_key(*r) == "((14,6),v0)==6")
            events[child]["evidence"]["parent_laws"] = [bogus]
            call["raw"][events[child]["key"]]["parent_laws"] = [bogus]
        elif kind == "phase_order":
            i = next(i for i, e in enumerate(events) if e["source"] != "erase_lift")
            events.insert(0, events.pop(i))
            for ordinal, e in enumerate(events, 1):
                e["ordinal"] = ordinal
        else:
            e = events[child]
            row = call["raw"].pop(e["key"])
            e["lhs"], e["rhs"] = e["rhs"], e["lhs"]
            row["lhs"], row["rhs"] = e["lhs"], e["rhs"]
            e["key"] = H.raw_key(e["lhs"], e["rhs"])
            call["raw"][e["key"]] = row
        try:
            replay(call, scope, db)
        except ValueError as e:
            H.require(expected[kind] in str(e), f"{kind} failed at the wrong check: {e}")
            results[kind] = str(e)
        else:
            raise ValueError(f"Accepted malformed provenance: {kind}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "confirmatory"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((HERE / "registry" / (args.mode.upper() + ".json")).read_bytes())
    from hashlib import sha256
    for path, wanted in plan.get("code_sha256", {}).items():
        H.require(sha256((HERE.parent / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == wanted,
                  f"locked code differs {path}")
    observations = []
    cpu, wall = process_time(), perf_counter()
    for seed in plan["seeds"]:
        data = {a: read(args.folder / str(seed) / f"{a}.json.gz") for a in (*BRANCHES, "common")}
        H.require(all(data[a]["mode"] == args.mode for a in BRANCHES), "wrong experimental cohort")
        row = assess(seed, data, plan)
        if seed == plan.get("historical_regression_seed"):
            row["negative_controls"] = controls(data)
        observations.append(row)
        print(seed, {p: len(n["strong"]) for p, n in row["local"].items()},
              {a: len(lines) for a, lines in row["paths"].items()}, flush=True)
    payload = {"integrity": "PASSED", "cohort": args.mode, "seed_results": observations,
               "timing": {"cpu_s": process_time()-cpu, "wall_s": perf_counter()-wall}}
    if args.mode == "confirmatory":
        supporting = sum(any(case["strong"] for case in row["local"].values()) for row in observations)
        payload["registered_local_existence"] = {
            "supporting_seeds": supporting, "minimum_seeds": plan["minimum_local_lineages"],
            "verdict": "SUPPORTED" if supporting >= plan["minimum_local_lineages"] else "NOT_SUPPORTED",
        }
    with args.out.open("xb") as file:
        file.write(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode() + b"\n")


if __name__ == "__main__":
    main()
