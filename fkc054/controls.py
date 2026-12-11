"""Pre-lock parity, falsification and synthetic pure-S/K decision tests (offline only)."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

from fkc046.run import blob, config
from fkc047.observe import digest
from fkc047.run import load
from fkc046 import verify as H
from fkc053 import lambda_check as L
from fkc053.live import key
from protomind_core import core as C
from protomind_core.verifier import DB_K, DB_S, db_normalize, db_to_level_key
from .live import Side
from .policy import Scheduled, classify, component, proof_footprint
from .run import acquire, plan_for
from . import verify as V

KEYS = ("active_reducing", "active_balanced", "dormant_reducing", "dormant_balanced")


def fixtures(result):
    n = {"max_rw_steps": 6, "phase2_max_nodes": 18, "phase2_max_term_size": 14}
    k = {"base_keys": set(), "hit_counts": {}, "observed_terms": [], "experience": [],
         "short_entail_steps": 2, "verify_max_steps": 6000, "verify_max_depth": 512, "verify_max_ops": 500000, **n}
    vals = {0: DB_K, 1: DB_S}
    dag = {}
    for i, (a, b) in enumerate([(1, 0), (2, 0), (2, 1)], 2):
        _, val = db_normalize(("a", vals[a], vals[b]))
        vals[i] = val
        dag[str(i)] = {"left": a, "right": b, "key": db_to_level_key(val)}
    k["tool_eids"] = [3, 4]
    db = [vals[i] for i in k["tool_eids"]]
    x = ["V", 0]

    def law(l, r):
        return {"lhs": l, "rhs": r, "lhs_size": C._psize(l), "rhs_size": C._psize(r), "nvars": 1, "status": "PROVED"}

    i0, mod, redundant = law([0, x], x), law([1, [0, x]], x), law([0, [0, x]], x)
    for idx in (0, 2):
        for r, wanted in ((mod, "MODIFY"), (redundant, "DELETE_JOIN")):
            g = [[i0], [], [], []]
            g[idx].append(r)
            V.need(classify(key(r), g, k, db, None, {})[0] == wanted, "active or dormant lost an action")
    result["active_dormant_modify_delete"] = "PASSED"

    g = [[i0, mod, redundant], [], [], []]
    old = [[1, [1, x]], x]
    fake = SimpleNamespace(completed_periods=3, online_theory=SimpleNamespace(active_red=g[0].copy(), active_bal=[]),
                           _online_endo_state=None, export_minimal_dag=lambda _: dag)
    fake.revise_knowledge_state = lambda sr, bal, **kw: (dict(zip(KEYS, [p.copy() for p in g]), examined_keys=[]), b"{}", {})
    side = Side(fake)
    side.birth("fixture", "synthetic", [mod["lhs"], x], [old, [i0["lhs"], x]], {})
    side.birth("fixture", "synthetic", [redundant["lhs"], x], [[mod["lhs"], x]], {})
    side.changes = [["DELETE_JOINABLE", C.eq_key_str(*old), None]]
    seen = {}
    fn = Scheduled(fake, side, "relational", {"review_stride": 4, "visits": 1}, seen.__setitem__)
    fn(g[0], [], **k, dormant_sr=[], dormant_bal=[])
    V.need(seen[4]["waves"] and seen[4]["last_debt"] and set(seen[4]["last_debt"]) <= set(side.debt)
           and Side(fake, side.checkpoint()).checkpoint() == side.checkpoint(), "recursive debt/checkpoint lost")
    result["synthetic_recursive_assess_not_delete_and_debt_restore"] = "PASSED"
    fake.completed_periods = 4
    try:
        fn(g[0], [], **k, dormant_sr=[], dormant_bal=[])
    except RuntimeError as e:
        V.need("off-schedule" in str(e), "bad schedule check")
    else:
        raise ValueError("unscheduled reconsideration ran")
    chain = {(str(j+1), (str(j),)) for j in range(101)}
    individuals = {str(j) for j in range(102)}
    V.need(len(component(chain, ["0"], individuals, individuals)) == 102, "artificial closure cutoff")
    V.need(component(chain, ["0"], individuals-{"51"}, individuals-{"51"}) == sorted(str(j) for j in range(51)),
           "retired endpoint still connects unrelated law groups")
    result["off_schedule_and_retired_path"] = "PASSED"

    # A disjoint headed rule is excluded; a reachable bridge and wildcards change the hash.
    a, b = [0, x], x
    initially = [[[1, x], [2, x]]]
    h = proof_footprint(a, b, [], [], n)
    V.need(proof_footprint(a, b, initially, [], n) == h, "disjoint rule invalidated deterministic failure")
    bridge = [[[0, x], [1, x]]]
    V.need(proof_footprint(a, b, bridge, [], n) != proof_footprint(a, b, bridge+initially, [], n), "transitive dependency omitted")
    V.need(proof_footprint(a, b, [[[x, 1], [2, x]]], [], n) != h, "wildcard dependency omitted")
    result["footprint_disjoint_bridge_wildcard"] = "PASSED"
    # Testing the dependency abstraction is separate from training and cohort selection.
    rng = Random(541940)
    def gen(depth):
        return rng.choice([0, 1, 2, 3, 4, x]) if depth == 0 or rng.random() < .37 else [gen(depth-1), gen(depth-1)]

    checks, changed = 0, 0
    for _ in range(180):
        a, b = gen(3), gen(3)
        red, bal = [[gen(2), x] for _ in range(3)], [[gen(2), gen(2)] for _ in range(2)]
        red = [(p, q) for p, q in red if C.pat_vars(q) <= C.pat_vars(p)]
        bal = [(p, q) for p, q in bal if C.pat_vars(q) <= C.pat_vars(p)]
        outsider = [[[9, x], x]]
        s0, s1 = proof_footprint(a, b, red, bal, n), proof_footprint(a, b, red+outsider, bal, n)
        if s0 == s1:
            def v(sr, ba):
                return C.check_equational_entailment(a, b, sr, ba, max_nodes=n["phase2_max_nodes"],
                    max_term_size=n["phase2_max_term_size"], fwd_rewrite_steps=n["max_rw_steps"])
            u0, u1 = v(red, bal), v(red+outsider, bal)
            V.need(u0["status"] == u1["status"] and u0.get("nodes_explored_left") == u1.get("nodes_explored_left")
                   and u0.get("nodes_explored_right") == u1.get("nodes_explored_right"), "scope omitted relevant search")
            checks += 1
            changed += u0["status"] == "UNESTABLISHED_WITHIN_BUDGET"
    result["proof_scope_synthetic_status_controls"] = {"matched": checks, "unresolved": changed}


def negative_checks(root, plan, s, result):
    ident = {"cohort": "pilot", "seed": s, "plan_digest": digest(plan)}
    (_, _, tape), prefix, prlog = V.block(root, plan, ident, "prefix", None, {}, plan["boundary"])
    n = plan["blocks"][0]
    def fetch(arm):
        stem = f"{arm}-P{n}"
        return [load(root/(stem+a+".json.gz")) for a in (".checkpoint", ".trace")]
    branch, trace = fetch("relational")
    tick = str(plan["boundary"]+4)
    p = branch["final_checkpoint"]
    t, call = trace["relations"][tick], trace["calls"][tick]
    rev, cy = [trace["audit"][tick][k] for k in ("revision", "cycle")]
    prior = prefix["side_checkpoint"]
    tc = cy["tool_eids"]
    values = L.tool_terms(p, tc)
    db = H.ledger_for(H.make_dag(p, tc), tc)
    hold = {V.raw(r) for g in V.POOLS for r in prefix["final_checkpoint"]["online_theory"][g]}
    exam = prefix["final_checkpoint"]["online_theory"]["examined_keys"]

    def reject(name, mutate, contains=None):
        q = deepcopy(t)
        mutate(q)
        ext = V.FullExtractor(p, prefix, tape)
        try:
            V.replay_policy(q, prior, hold, exam, call, rev, cy, trace["scopes"][tick], db, values, ext, "relational", plan["visits"])
        except (ValueError, KeyError, AssertionError) as e:
            V.need(contains is None or contains in str(e), f"rejected {name} for wrong reason: {e}")
            result[name] = "REJECTED"
        else:
            raise ValueError("malformed artifact passed: "+name)

    def joint(q):
        p = next(z for z in q["events"] if z["lane"] == "expand" and len(set(z["parents"])) >= 2)
        p["parents"] = p["parents"][1:]
    def second(q):
        x = next(z for z in q["events"] if "threshold_roles" in z["typed"])
        x["typed"]["threshold_roles"][0][1].append("0==1")
    def false_success(q):
        u = next(u for u in q["visits"] if u["action"] == "UNRESOLVED")
        u["action"] = "MAINTAIN_SHORTCUT"
    def wrong_slot(q):
        refs = q["terminal"]["refs"]
        refs[0][1][0] = (refs[0][1][0]+2)
    def fake_mask(q):
        q["reset_mask"] = [q["roots"][0]]
    def fake_reuse(q):
        u = next(u for u in q["visits"] if u["action"] == "UNRESOLVED")
        u["reused_proof_failure"] = True
    def false_debt(q):
        q["terminal"]["debt"] += [q["visits"][0]["target"]]
    reject("split_joint_receipt", joint, "native construction")
    reject("forged_ground_participant", second, "wrong live ground")
    reject("valid_integer_wrong_ground_reference", wrong_slot, "ordered construction participants")
    reject("forced_maintenance", false_success)
    reject("discretionary_flag_reset_in_relation_only", fake_mask, "incorrectly timed")
    reject("uncertainty_mislabeled_as_debt", false_debt, "debt/uncertainty")
    reject("bogus_cache_hit", fake_reuse, "invalid proof cache context")


def parity(root, plan, s, result):
    n = plan["periods"]
    bare = C.ProtoMindCore(config(plan, s, "ERE"))
    for _ in range(n):
        bare.step_period()
    cp = load(root/f"native-P{n}.checkpoint.json.gz")
    V.need(cp["state_digest"] == bare.state_digest(), "untouched native trajectory mismatch")
    result["bare_uninterrupted_native_equivalence"] = "MATCHED"
    pr = load(root/f"prefix-P{plan['boundary']:02d}.checkpoint.json.gz")
    for arm in ("relational", "combined"):
        resumed = load(root/f"{arm}-P{n}.checkpoint.json.gz")
        uninterrupted, trace = acquire(C.ProtoMindCore.from_checkpoint(pr["final_checkpoint"]), pr["side_checkpoint"],
                                        pr["identity"], plan, arm, n)
        V.need(uninterrupted["side_digest"] == resumed["side_digest"]
               and uninterrupted["state_digest"] == resumed["state_digest"], "checkpoint changes knowledge growth")
        reference = load(root/f"{arm}-P{n}.trace.json.gz")
        for k, a in reference["relations"].items():
            b = json.loads(blob(trace["relations"][int(k)]))
            for f in ["events", "terminal", "held_out", "reset_mask", "roots", "waves", "last_debt"]:
                V.need(a[f] == b[f], "checkpoint changes chronological assessment")
        result[f"{arm}_uninterrupted_checkpoint_parity"] = "MATCHED"
        if arm == "relational":
            for k, a in trace["relations"].items():
                keep = next((u for u in a["visits"] if u["action"] == "MAINTAIN_EXPERIENCE"), None)
                if keep:
                    q = a["evidence"].copy()
                    q["base_keys"] = {tuple(k) for k in q["base_keys"]}
                    cap = H.ledger_for(H.make_dag(uninterrupted["final_checkpoint"], q["tool_eids"]), q["tool_eids"])
                    groups = a["first_output"]
                    target = keep["target"]
                    law = next((r for g in groups for r in g if key(r) == target), None)
                    if not law:
                        continue
                    actions = []
                    for i in (0, 2):
                        g = [[r for r in p if key(r) != target] for p in groups]
                        g[i].append(law)
                        actions.append(classify(target, g, q, cap, None, {})[0])
                    if actions == ["MAINTAIN_EXPERIENCE"] * 2:
                        result["active_dormant_maintain"] = "PASSED"
                        break
            V.need(result.get("active_dormant_maintain") == "PASSED", "no independent positive maintenance fixture")


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("folder", type=Path); a.add_argument("out", type=Path)
    x = a.parse_args()
    plan = plan_for("pilot")
    seed = plan["seeds"][0]
    root = x.folder/str(seed)
    result = {}
    fixtures(result)
    negative_checks(root, plan, seed, result)
    parity(root, plan, seed, result)
    with x.out.open("xb") as f:
        f.write(blob(result)+b"\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
