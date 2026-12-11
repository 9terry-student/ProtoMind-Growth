"""Sealed offline verification; not imported or consulted by acquisition.

Full chronological native extraction replay, separate term/λ mathematics,
independent proof-footprint closure and fresh proof checks even on cached failures.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter, process_time

from fkc044.verify import touched_by
from fkc045 import verify as V
from fkc046 import verify as H
from fkc046.run import blob
from fkc047.observe import digest
from fkc047.provenance import replay
from fkc047.run import load
from fkc047.verify import AC, finite_key
from fkc049.verify import audit_groups, exposure_ok, state_ok, validate_revision
from fkc053 import lambda_check as L
from fkc053 import verify as E
from .run import ARMS, checksum, plan_for, validate_checkpoint

BOUNDS = ["max_rw_steps", "phase2_max_nodes", "phase2_max_term_size",
          "verify_max_steps", "verify_max_depth", "verify_max_ops"]
FACTORS = {"prefix": (False, False), "native": (False, False), "reset": (False, True),
           "relational": (True, False), "combined": (True, True)}
POOLS = ["active_red", "active_bal", "dormant_red", "dormant_bal"]
CONTRASTS = [("native", "reset"), ("native", "relational"), ("reset", "combined"), ("relational", "combined")]
need, eq, seq, raw = E.need, E.equation, E.seq, E.raw


class ObserveProofs(dict):
    def __init__(self, ext, tape):
        super().__init__(ext.proved)
        self.tape = tape

    def __setitem__(self, k, row):
        if k not in self:
            parent = sys._getframe(1).f_locals["pk"] if row[3] == "iter_lift" else None
            self.tape.append(("==".join(k), "==".join(parent) if parent else None))
        super().__setitem__(k, row)


class FullExtractor(E.Extract):
    def __init__(self, cp, prior, inputs):
        super().__init__(cp, {"final_checkpoint": prior["final_checkpoint"],
                             "side_checkpoint": {"inputs": inputs}} if prior else None)
        self.tape = []
        self.ext.proved = ObserveProofs(self.ext, self.tape)

    def step(self, n, tools, events):
        self.tape.clear()
        super().step(n, tools, events)
        need(self.tape == [(z["child"], z["parents"][0] if z["source"] == "iter_lift" else None) for z in events],
             "ordered native extractor births / exact iterative parent do not agree")


def decoded_refs(ext, observed, refs):
    """Compare an independently decoded compact image with a full native input tape."""
    # The native v2 candidate table keeps rare older proved keys without support metadata.
    names = ["==".join(k) for k in sorted(ext.cand_eq)
             if k not in ext.verified_cache or (k in ext.proved and k not in ext.verified_sup_meta)]
    ground = ["==".join(x) for x in sorted(ext.gk_pair)]
    direct = ["shared_abs", "erase_abs"]
    indexed = {}
    last = -1
    for slot, values in refs:
        need(type(slot) is int and last < slot < len(names) and values
             and all(type(x) is int and x >= 0 for x in values), "noncanonical indexes in compact tape")
        indexed[names[slot]] = values
        last = slot
    exact = {}
    for k, registrations in observed.items():
        ck = tuple(k.split("=="))
        src = ext.cand_src[ck]
        first_native = E.kpair(ext.cand_witnesses[ck][0])
        suffix = indexed.pop(k, [])
        if src == "plotkin_lgg":
            n = ext.lgg_pair_sup[ck]
            need(len(suffix) == 2*n-1 and max(suffix) < len(ground), "missing ordered LGG input")
            selected = [[src, [first_native, ground[suffix[0]]]]]
            selected += [[src, [ground[a], ground[b]]] for a, b in zip(suffix[1::2], suffix[2::2])]
            expected = [x for x in registrations if x[0] == src]
        else:
            n = ext.cand_sup[ck]
            need(len(suffix) == n-1 and all(x//2 < len(ground) for x in suffix), "missing direct support input")
            selected = [[src, [first_native]]] + [[direct[x & 1], [ground[x//2]]] for x in suffix]
            expected = [x for x in registrations if x[0] in direct]
        need(selected == expected and selected[0] == registrations[0], "ordered construction participants altered")
        exact[k] = expected
    need(not indexed, "compact references to a settled or unknown candidate")
    need(set(observed) == {"==".join(k) for k in ext.cand_eq if k not in ext.verified_cache},
         "full native tape missing live candidate")
    return {"legacy_full": len(blob(observed)), "same_roles_verbose": len(blob(exact)),
            "compact": len(blob(refs)), "native_pending": len(observed), "nonredundant_rows": len(refs)}


def vertex_closure(edges, roots, domain, held):
    all_sets = [{child, *(set(parents) & domain)} for child, parents in edges
                if child in domain and set(parents) & domain]
    visiting = set(roots)
    hit = set()
    while True:
        nex = set().union(*(e for e in all_sets if e & visiting))
        if nex == hit:
            return sorted(hit & held)
        hit = nex
        visiting |= nex


def make_edges(events):
    return {(z["child"], tuple(z["parents"])) for z in events if z["parents"]}


def footprint(target, pools, e):
    # Algebraic fixed point, using independent syntax and a simultaneous union.
    a, b = V.parse_key(target)

    def atoms(t):
        if type(t) is int:
            return {t}
        if V.is_var(t):
            return set()
        return atoms(t[0]) | atoms(t[1])

    def head(t):
        while V.is_app(t):
            t = t[0]
        return t if type(t) is int else None

    types = [[V.parse_key(k) for k in g if k != target] for g in pools[:2]]
    universe = atoms(a) | atoms(b)

    def enabled(pair, symmetric):
        l, r = pair
        return (pair == (a, b) or pair == (b, a) or head(l) is None or head(l) in universe
                or symmetric and (head(r) is None or head(r) in universe))

    while True:
        group = [[p for p in g if enabled(p, bool(i))] for i, g in enumerate(types)]
        additions = set().union(*(atoms(l) | atoms(r) for g in group for l, r in g))
        if additions <= universe:
            return digest([V.J(a), V.J(b), [[list(map(V.J, p)) for p in g] for g in group],
                           [e[x] for x in BOUNDS[:3]]])
        universe |= additions


def replay_policy(t, prior, old_hold, exam_in, call, rev, cy, scope, db, values, extractor, arm, budget):
    use, reset = FACTORS[arm]
    E.context_evidence(t, cy, scope)
    need(t["factors"] == [use, reset] and not (t["visits"] and not use), "invalid ablation factor")
    ex = [z for z in t["events"] if z["lane"] == "extract"]
    native, changes = E.native_events(call, rev)
    n = len(ex) + len(native)
    need(t["events"][:n] == ex + native and t["native_changes"] == changes, "forged or missing native construction/change")
    extractor.step(scope["application_count"], cy["tool_eids"], ex)
    for z in ex + native:
        need(L.opens(eq(z["child"]), values), "new equation fails independent lambda normalization")
    edges = {(c, tuple(ps)) for c, ps in prior["edges"]} | make_edges(ex + native)
    need(t["entry_edges"] == [[c, list(ps)] for c, ps in sorted(edges)], "incorrect live edge / lost joint order")
    p = [[raw(r) for r in g] for g in t["first_output"]]
    need(list(map(sorted, p)) == audit_groups(rev, False), "wrong post-native pool")
    native_exam = set(rev["examined_keys_out"])
    need(t["initial_examined"] == sorted(native_exam) and rev["examined_keys_in"] == exam_in,
         "wrong predecessor examined-state input")
    roots = seq(v for _, a, b in changes for v in (a, b) if v is not None)
    held = old_hold | set().union(*audit_groups(rev, True))
    live = set().union(*p)
    domain = held | live | set(roots)
    reach = vertex_closure(edges, roots, domain, live)
    mask = native_exam & set(reach) if reset else set()
    need(t["reset_mask"] == sorted(mask) and t["reached"] == reach and t["roots"] == roots
         and t["held_pre"] == sorted(held), "unrooted or incorrectly timed assessment/invalidation")
    states = {k: v.copy() for k, v in prior["uncertain"].items()}
    q = seq(k for k in prior["debt"] + reach + sorted(states) if k in live) if use else []
    need(t["start_q"] == q and t["incoming_debt"] == prior["debt"] and
         t["incoming_uncertain"] == sorted(states), "unfair or ungrounded queue")
    e = t["evidence"]
    base = {"==".join(x) for x in e["base_keys"]}
    found, losses = set(), set()
    new_events, wave_log, full = [], [], []
    counts = Counter()
    pos = epoch = 0
    while q and pos < budget:
        k = q.pop(0)
        if k not in live or (epoch, k) in found:
            continue
        found.add((epoch, k))
        sig = digest([
            [[eq(a) for a in g] for g in p], e["tool_eids"], [e[x] for x in BOUNDS]])
        before = states.get(k, [None, None])
        if before[0] == sig:
            full.append([epoch, k])
            # Recompute the failure offline even when the learner skipped the entire classification.
            E.prove_decision(k, "UNRESOLVED", {"status": "UNESTABLISHED_WITHIN_BUDGET"}, p, e, db)
            continue
        need(pos < len(t["visits"]), "missing assessment after accounting for cache")
        u = t["visits"][pos]
        pos += 1
        i = next(j for j, g in enumerate(p) if k in g)
        need(u["target"] == k and u["epoch"] == epoch and u["pool"] == i and u["context"] == sig,
             "wrong action target, evidence or order")
        a = u["action"]
        counts[a] += 1
        new = E.prove_decision(k, a, u["witness"], p, e, db)
        if a == "UNRESOLVED":
            fp = footprint(k, p, e)
            need(u["scope"] == fp and u["reused_proof_failure"] == (fp == before[1]), "invalid proof cache context")
            need(("entailment" in u["operations"]) != bool(u["reused_proof_failure"]), "two paths billed as one")
            counts["cached_proof"] += int(u["reused_proof_failure"])
            states[k] = [sig, fp]
            continue
        need(u["scope"] is None and not u["reused_proof_failure"], "cache used as positive mathematical evidence")
        states.pop(k, None)
        if not (a.startswith("DELETE") or a in ("MODIFY", "DEACTIVATE")):
            need(a in ("MAINTAIN_DORMANT", "MAINTAIN_EXPERIENCE", "MAINTAIN_SHORTCUT"), "unknown decision")
            continue
        p[i].remove(k)
        targets = [k]
        losses.add(k)
        if a == "MODIFY":
            need(L.opens(eq(new), values), "new form fails independent lambda normalization")
            l, r = V.parse_key(new)
            j = (2 if i >= 2 else 0) + int(V.size(l) == V.size(r))
            p[j].append(new)
            z = {"lane": "revision", "source": "FOCUSED_MODIFY", "child": new, "parents":
                 list(map(E.kpair, u["witness"]["parents"])), "typed": {}}
            new_events.append(z)
            edges |= make_edges([z])
            targets.append(new)
        elif a == "DEACTIVATE":
            p[i+2].append(k)
        p = [sorted(g, key=lambda a: V.sort_key(*V.parse_key(a), base)) for g in p]
        live = set().union(*p)
        domain.update(targets)
        epoch += 1
        added = vertex_closure(edges, targets, domain, live)
        wave_log.append({"after": pos, "changed": targets, "eligible": added})
        q = seq(q + added)

    need(pos == len(t["visits"]) and t["events"][n:] == new_events and t["waves"] == wave_log
         and t["cached_full"] == full and t["domain"] == sorted(domain) and t["held_out"] == p,
         "wrong terminal scope, wave propagation, or cached-boundary evidence")
    debt = seq(k for k in q if k in live and (epoch, k) not in found)
    states = {k: v for k, v in states.items() if k in live}
    end_edges = sorted({(c, pr) for c, ps in edges if c in live and (pr := tuple(x for x in ps if x in live))})
    terminal = t["terminal"]
    need(terminal["debt"] == debt == t["last_debt"] and terminal["uncertain"] == states
         and t["uncertain_keys"] == sorted(states) and terminal["edges"] == [[c, list(ps)] for c, ps in end_edges],
         "debt/uncertainty conflated or retired operational edges not pruned")
    prov = decoded_refs(extractor.ext, extractor.inputs, terminal["refs"])
    action_loss = native_exam - (set(p[0]+p[1]) - losses)
    end_exam = native_exam - mask - action_loss
    need(t["action_pruned"] == sorted(action_loss) and t["examined_after_policy"] == sorted(end_exam),
         "explicit invalidation misattributed")
    active = set(p[0] + p[1])
    entering = [eq(k) for k in sorted(active - set(cy["carried_in_keys"]))]
    reactivated = [eq(k) for k in sorted(set(cy["revision_ledger"]["reactivated_keys"]) & active)]
    earlier = [(k, *eq(k)) for k in end_exam & set(exam_in)]
    current = [(k, *eq(k)) for k in end_exam - set(exam_in)]
    touched = touched_by(earlier, entering) | touched_by(current, reactivated)
    need(cy["touched_reset_keys"] == sorted(touched) and cy["examined_keys_out"] == sorted(end_exam - touched),
         "later native flag touch misattributed")
    need(cy["active_out_keys"] == sorted(active) and cy["dormant_out_keys"] == sorted(set(p[2]+p[3])),
         "phase and core inventories disagree")
    by = t["cost_bytes"]
    need({k: by[k] for k in ["side", "refs", "edges", "uncertain", "debt"]} ==
         {"side": len(blob(terminal)), **{k: len(blob(terminal[k])) for k in ["refs", "edges", "uncertain", "debt"]}},
         "miscounted operational bytes")

    prior_edges = [(c, ps) for c, ps in prior["edges"] if c in domain and set(ps) & domain]
    requested = {u["target"] for u in t["visits"]} - set(prior["debt"]) - set(prior["uncertain"])
    direct = []
    for tr in roots:
        for c, ps in prior_edges:
            neighbors = set(ps) & domain
            if tr == c:
                pairs = {(j, "derived_to_parent") for j in neighbors}
            elif tr in neighbors:
                pairs = {(c, "parent_to_derived"), *((j, "co_parent") for j in neighbors - {tr})}
            else:
                pairs = set()
            direct.extend([tr, j, d, c, ps] for j, d in sorted(pairs) if tr != j and j in requested and j in reach)
    counts["cached_full"] = len(full)
    counts["deferred"] = len(debt)
    counts["last_unresolved"] = len(states)
    counts["deferred_with_older_uncertainty"] = len(set(debt) & set(states))
    counts["native_changes"] = len(changes)
    counts["native_bounded_unknown"] = sum("UNESTABLISHED" in v["action"] or "NOT_PROVED" in v["action"]
                                            for v in rev["decision_log"])
    counts["waves"] = len(t["waves"])
    counts["mask"] = len(mask)
    counts["mask_persisted_with_same_key"] = len(mask & active - action_loss)
    counts["action_pruned"] = len(action_loss)
    counts["live_edges"] = len(end_edges)
    counts["verified_any_expansion"] = len(call["events"])
    counts["joint_expansion"] = sum(len(set(z["parents"])) >= 2 for z in native if z["lane"] == "expand")
    return {"counts": dict(counts), "provenance": prov, "bytes": by,
            "fresh_prior_direct": direct, "inventory": [len(call["raw"]), len(active), len(live-active)]}, terminal, p


def audit_gate(previous, extractor, cy, call):
    ordinary = extractor.ordinary
    old = set(previous[0]+previous[1])
    dorm = set(previous[2]+previous[3])
    base = set(ordinary[0]+ordinary[1])
    need(base == set(cy["base_keys"]) and dorm == set(cy["dormant_in_keys"]), "unexpected base/dormant candidates")
    g = {E.kpair((x["lhs"], x["rhs"])): x for x in cy["base_gate"]}
    need(set(g) == base-old and len(g) == len(cy["base_gate"]), "base admission concealed a candidate")
    red, bal = [[V.parse_key(k) for k in group] for group in previous[:2]]
    experience = [tuple(map(V.T, p)) for p in cy["experience"]]
    pool = V.Pool(red, bal, base, AC["rw_steps"])
    for k, e in g.items():
        ok, why = V.replay_gate_witness(*V.parse_key(k), e["class"], e["witness"], pool, dorm, AC,
                                        {"list": experience, "set": set(experience)})
        need(ok, "unwitnessed base gate: " + str(why))
    accept = old | {k for k, z in g.items() if z["class"] not in {"MEMBER", "DORMANT_MEMBER", "J", "EQ", "S"}}
    ordered = [[k for k in group if k in accept] for group in ordinary]
    included = set(ordered[0]+ordered[1])
    for i in range(2):
        for k in previous[i]:
            if k not in included:
                ordered[i].append(k)
                included.add(k)
    need(ordered == [[E.kpair(p) for p in call["context"][n]] for n in ("red", "bal")]
         and accept == set(cy["expansion_input_keys"]), "actual constructor scope/order has changed")


def block(folder, plan, ident, name, previous, prev_full_tape, end):
    stem = folder / f"{name}-P{end:02d}"
    path, trace_path = Path(str(stem)+".checkpoint.json.gz"), Path(str(stem)+".trace.json.gz")
    cp, log = load(path), load(trace_path)
    start = previous["end_period"] if previous else 0
    validate_checkpoint(cp, ident, name, start, end)
    need(checksum(trace_path) == cp["trace_sha256"], "sealed trace bytes changed")
    return check(cp, log, plan, ident, name, previous, prev_full_tape), cp, log


def check(cp, log, plan, ident, name, previous, prior_inputs):
    native = cp["final_checkpoint"]
    start, end = cp["start_period"], cp["end_period"]
    row = {**log, "final_checkpoint": native}
    prev = previous["final_checkpoint"] if previous else None
    op = previous["side_checkpoint"] if previous else {"edges": [], "refs": [], "debt": [], "uncertain": {}}
    if previous:
        need(log["begin"] == log["setup"]["previous_state"] == previous["state_digest"]
             and log["setup"]["pre_core"] == digest(prev) and log["setup"]["pre_side"] == digest(op),
             "mismatched checkpoint seam")
    ticks = [str(p) for p in range(start+4, end+1, 4)]
    state_ok(row, plan, ident["seed"], name, start+4, end)
    exposure_ok(row, previous, None)
    need(set(log["relations"]) == set(ticks) and not log["administration"] and not log["probes"],
         "off-schedule intervention or hidden learning control")
    extractor = FullExtractor(native, previous, prior_inputs)
    old = [[raw(l) for l in prev["online_theory"][k]] for k in POOLS] if prev else [[], [], [], []]
    exam = prev["online_theory"]["examined_keys"] if prev else []
    metrics, sets = {}, {}
    for p in ticks:
        try:
            cycle, rev = log["audit"][p]["cycle"], log["audit"][p]["revision"]
            call, t = log["calls"][p], log["relations"][p]
            scope = log["scopes"][p]
            tools = cycle["tool_eids"]
            need(cycle["period"] == int(p) and tools == call["context"]["tools"] and
                 set(cycle["carried_in_keys"]) == set(old[0]+old[1]), "branch temporal scope changed")
            db = H.ledger_for(H.make_dag(native, tools), tools)
            values = L.tool_terms(native, tools)
            replay(call, f"{ident['seed']}/{name}/{p}/return", db)
            need(all(L.opens(pair, values) for pair in call["context"]["red"] + call["context"]["bal"]),
                 "unproved constructor premise")
            validate_revision(rev, cycle, scope, db, AC["max_cands"])
            metrics[p], op, next_old = replay_policy(t, op, set().union(*old), exam, call, rev, cycle, scope,
                                                    db, values, extractor, name, plan["visits"])
            audit_gate(old, extractor, cycle, call)
            old, exam = next_old, cycle["examined_keys_out"]
            keys = [native["id_key"][v] for v in tools]
            sets[p] = [{finite_key(eq(k), keys): k for k in group}
                       for group in (call["raw"], cycle["active_out_keys"], cycle["dormant_out_keys"])]
        except Exception as ex:
            raise ValueError(f"{ident['seed']}/{name}/P{p}: {ex}") from ex
    need(op == cp["side_checkpoint"] and exam == native["online_theory"]["examined_keys"]
         and old == [[raw(l) for l in native["online_theory"][k]] for k in POOLS],
         "native or sidecar checkpoint is inconsistent with verified history")
    need(extractor.ext.to_dict() == native["online_endo_state"], "chronological extraction differs from native checkpoint")
    return metrics, sets, extractor.inputs


def developmental_history(logs, cp, cut):
    """Observe real later uses and re-formations; never an intervention or causal estimate."""
    earlier, receipts = {}, {}
    post = {"extract": 0, "expand": 0, "revision": 0, "first": 0, "alternative_receipt_keys": set(),
            "reformed_after_explicit_delete": set(), "prior_maintained_parent_children": set(),
            "prior_modified_parent_children": set(), "prior_supplemental_maintenance_parent_children": set(),
            "prior_supplemental_modification_parent_children": set(), "reformed_after_supplemental_delete": set(),
            "example_later_constructions": []}
    retained, modded, deleted = {}, {}, {}
    extra_keep, extra_mod, extra_del = {}, {}, {}
    for log in logs:
        for pn, r in sorted(log["relations"].items(), key=lambda x: int(x[0])):
            p = int(pn)
            changes = [(a, b, z) for a, b, z in r["native_changes"]]
            targets_pre = [(u["action"], u["target"], E.kpair(u["witness"]["new"])
                            if u["action"] == "MODIFY" else None) for u in r["visits"]]
            for e in r["events"]:
                k = e["child"]
                sig = digest([e["source"], e["parents"], e["typed"]])
                named = receipts.setdefault(k, set())
                if p > cut:
                    post[e["lane"]] += 1
                    if k not in earlier:
                        post["first"] += 1
                    if k in extra_del and extra_del[k] < p:
                        post["reformed_after_supplemental_delete"].add(k)
                    if any(extra_keep.get(j, p) < p for j in e["parents"]):
                        post["prior_supplemental_maintenance_parent_children"].add(k)
                    if any(extra_mod.get(j, p) < p for j in e["parents"]):
                        post["prior_supplemental_modification_parent_children"].add(k)
                    if named and sig not in named:
                        post["alternative_receipt_keys"].add(k)
                    if k in deleted and deleted[k] < p:
                        post["reformed_after_explicit_delete"].add(k)
                    ma = [j for j in e["parents"] if retained.get(j, p) < p]
                    mo = [j for j in e["parents"] if modded.get(j, p) < p]
                    if ma:
                        post["prior_maintained_parent_children"].add(k)
                    if mo:
                        post["prior_modified_parent_children"].add(k)
                    if (ma or mo or k in deleted and deleted[k] < p) and len(post["example_later_constructions"]) < 8:
                        post["example_later_constructions"].append({"period": p, **e, "maintained": ma, "modified": mo,
                            "last_explicit_delete": deleted.get(k)})
                earlier.setdefault(k, p)
                named.add(sig)
            for a, k, new in changes + targets_pre:
                if a.startswith("DELETE") or a == "DORMANT_DELETE_NOW_SHORT":
                    deleted[k] = p
                if new is not None:
                    modded.setdefault(new, p)
            for a, k, new in targets_pre:
                if a.startswith("MAINTAIN"):
                    retained.setdefault(k, p)
                    extra_keep.setdefault(k, p)
                if a.startswith("DELETE"):
                    extra_del[k] = p
                if new is not None:
                    extra_mod.setdefault(new, p)
            for d in log["audit"][pn]["revision"]["decision_log"]:
                a = d["action"]
                if a in ("MAINTAIN_ENTAILED_SHORTCUT", "MAINTAIN_EXECUTABLE_EXPERIENCE", "DORMANT_KEEP"):
                    retained.setdefault(E.kpair((d["orig_lhs"], d["orig_rhs"])), p)
    for k, v in list(post.items()):
        if isinstance(v, set):
            post[k] = sorted(v)
    return post


def summarize_cost(logs):
    step, audit = Counter(), Counter()
    peak_rss = 0
    for log in logs:
        peak_rss = max(peak_rss, log["maxrss_process_kib"])
        step.update({"acquire_cpu_s": log["acquisition"]["cpu_s"], "acquire_wall_s": log["acquisition"]["wall_s"],
                     "step_cpu_s": sum(x["cpu_s"] for x in log["step_times"].values()),
                     "step_wall_s": sum(x["wall_s"] for x in log["step_times"].values()),
                     "native_checkpoint_cpu_s": sum(x["snapshot"]["cpu_s"] for x in log["sizes"].values())})
        for p, t in log["relations"].items():
            for k, v in t["time"].items():
                if v is None: continue
                if isinstance(v, dict):
                    step[k + "_cpu_s"] += v["cpu_s"]
                else:
                    step[k.replace("_ns", "_s")] += v / 1e9
            for u in t["visits"]:
                step["assessment_cpu_s"] += u["cost"]["cpu_s"]
                for k, v in u["operations"].items():
                    step[k+"_cpu_s"] += v["cpu_s"]
            for k in ("entry_edge_proxy", "event_proxy", "side"):
                audit[k] = max(audit[k], t["cost_bytes"][k])
            step["native_constructor_cpu_s"] += log["calls"][p]["timing"]["cpu_s"]
            step["native_constructor_verifications"] += log["calls"][p]["cost"]["verifier_calls_total"]
    return {**step, "max_rss_process_kib_upper_bound": peak_rss, "peak_boundary_proxies_bytes": dict(audit)}


def assess_seed(folder, cohort, s):
    plan = plan_for(cohort)
    ident = {"cohort": cohort, "seed": s, "plan_digest": digest(plan)}
    (prefix, _, inputs), start, prelog = block(folder / str(s), plan, ident, "prefix", None, {}, plan["boundary"])
    rows, compare, first_input = {}, {}, []
    for name in ARMS:
        previous, tape, logs, metrics, sets = start, inputs, [], {}, {}
        for n in plan["blocks"]:
            (m, st, tape), previous, log = block(folder / str(s), plan, ident, name, previous, tape, n)
            logs.append(log); metrics.update(m); sets.update(st)
        first = str(plan["boundary"]+4)
        first_input.append([logs[0]["calls"][first]["context"], logs[0]["audit"][first]["revision"]["examined_keys_out"],
                            logs[0]["relations"][first]["reset_mask"]])
        history = developmental_history([prelog, *logs], previous, plan.get("assessment_after", 24))
        rows[name] = {"cycles": metrics, "history": history, "cost": summarize_cost(logs),
                      "terminal_core_bytes": logs[-1]["sizes"][str(plan["periods"])]["bytes"]}
        compare[name] = sets
    need(all(r[:2] == first_input[0][:2] for r in first_input) and first_input[1][2] == first_input[3][2],
         "early native input or eligible reset masks differ across exact forks")
    contrasts = {}
    for l, r in CONTRASTS:
        ct = {}
        for p, set_a in compare[l].items():
            set_b = compare[r][p]
            ct[p] = {"symmetric": [len(a.keys() ^ b.keys()) for a, b in zip(set_a, set_b)],
                     "raw_only_left": [set_a[0][k] for k in sorted(set_a[0].keys()-set_b[0].keys())],
                     "raw_only_right": [set_b[0][k] for k in sorted(set_b[0].keys()-set_a[0].keys())]}
        contrasts[l + ":" + r] = ct
    return {"seed": s, "prefix": prefix, "arms": rows, "contrasts": contrasts}


def summarize(z, plan):
    diffs = {}
    for l, r in CONTRASTS:
        name = l + ":" + r
        diffs[name] = {"different_lineages": [v["seed"] for v in z if any(any(x["symmetric"]) for x in v["contrasts"][name].values())],
                       "different_raw_lineages": [v["seed"] for v in z if any(x["symmetric"][0] for x in v["contrasts"][name].values())],
                       "different_reviews": sum(any(x["symmetric"]) for v in z for x in v["contrasts"][name].values()),
                       "different_raw_reviews": sum(bool(x["symmetric"][0]) for v in z for x in v["contrasts"][name].values())}
    if len(z) == len(plan["seeds"]):
        mid = str(plan.get("assessment_after", 24)); end = str(plan["periods"])
        min_save = min(1 - d["compact"]/max(d["same_roles_verbose"], 1) for v in z for a in v["arms"].values()
                       for p in [mid, end] for d in [a["cycles"][p]["provenance"]])
        sample = {"complete": True, "min_saving_vs_same_role_verbose_at_mid_and_terminal": min_save,
                  "meets_half_reduction": min_save >= 0.5}
    else:
        sample = {"complete": False}
    return {"integrity": "PASSED", "cohort": plan["cohort"], "coverage": sample, "contrasts": diffs, "lineages": z}


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("cohort"); a.add_argument("folder", type=Path); a.add_argument("out", type=Path)
    a.add_argument("seeds", nargs="*", type=int)
    x = a.parse_args(); c, w = process_time(), perf_counter()
    plan = plan_for(x.cohort)
    selected = x.seeds or plan["seeds"]
    if len(set(selected)) != len(selected) or not set(selected) <= set(plan["seeds"]):
        raise ValueError("assessor seeds outside registration")
    rows = []
    for s in selected:
        rows.append(assess_seed(x.folder, x.cohort, s))
        print("Independently replayed", s, flush=True)
    report = summarize(rows, plan)
    report["assessor"] = {"cpu_s": process_time()-c, "wall_s": perf_counter()-w}
    with x.out.open("xb") as f:
        f.write(blob(report) + b"\n")
    print(report["integrity"], report["coverage"], report["contrasts"], flush=True)


if __name__ == "__main__":
    main()
