"""Operational four-period reconsideration, called by OnlineTheory itself.

This module receives no external policy, callback, target list or hypotheses.
Current referrals use only earlier successful construction edges and live
membership. The complete ordered formation history lives in FormationMemory.
"""
from collections import defaultdict, deque, Counter
from time import process_time_ns, process_time, perf_counter
import json
from . import core as C
from .verifier import VerifyStatus, verify_open_equiv_db, verify_sk_dag_nodes
from .formation import canonical as blob, checksum as digest, pkey

BUDGET = 96


def key(law):
    return C.eq_key_str(law["lhs"], law["rhs"])


def pair(law):
    return [law["lhs"], law["rhs"]]


def pop(pools):
    return {key(r): (i, r) for i, group in enumerate(pools) for r in group}


def uniq(xs):
    return list(dict.fromkeys(xs))


def elapsed(job):
    cpu, wall = process_time(), perf_counter()
    outcome = job()
    return outcome, {"cpu_s": process_time()-cpu, "wall_s": perf_counter()-wall}


BOUNDS = ("max_rw_steps", "phase2_max_nodes", "phase2_max_term_size",
          "verify_max_steps", "verify_max_depth", "verify_max_ops")


def edge_view(edges, domain):
    return sorted({(c, p) for c, ps in edges if c in domain and
                   (p := tuple(x for x in ps if x in domain))})


def component(edges,roots,domain,held):
    inc=defaultdict(list)
    for c,ps in edge_view(edges,domain):
        hop=(c,*ps)
        for n in set(hop):
            inc[n].append(hop)
    front=deque(roots);seen=set(roots)
    while front:
        n=front.popleft()
        for e in inc.get(n,()):
            for a in e:
                if a not in seen:
                    seen.add(a);front.append(a)
    return sorted(n for n in seen if n in held and inc.get(n))


class Index:
    """One current index per invocation; retained only within a scheduled review."""
    def __init__(self):
        self.table = None
        self.identity = None
        self.relations = None
        self.counts = Counter(active=0, dormant=0, queries=0, builds=0, shared=0,
                              indexed_observations=0, max_rules=0, max_observations=0)
        self.target = None
        self.active_count = 0

    def bind(self, target, pools):
        self.target = target
        self.active_count = len(pools[0])

    def _get(self, pairs, relations, max_steps):
        ident = (tuple(pkey(z) for z in pairs), max_steps)
        if self.table is None or self.identity != ident or relations is not self.relations:
            self.table = C._ExperienceCoverage(pairs, relations, max_steps)
            self.identity, self.relations = ident, relations
            self.counts["builds"] += 1
            self.counts["indexed_observations"] += len(relations)
            self.counts["max_rules"] = max(len(pairs), self.counts["max_rules"])
            self.counts["max_observations"] = max(len(relations), self.counts["max_observations"])
        else:
            self.counts["shared"] += 1
        return self.table

    def factory(self, full, relations, steps):
        current, expected = self.active_count, self.target

        class Query:
            def contributes_remove(_, i):
                if pkey(full[i]) != expected or len(full) not in (current, current + 1):
                    raise ValueError("coverage query does not match the live target/pool")
                self.counts["queries"] += 1
                if len(full) == current:
                    self.counts["active"] += 1
                    return self._get(full, relations, steps).contributes_remove(i)
                self.counts["dormant"] += 1
                base = full[:i] + full[i+1:]
                answer = self._get(base, relations, steps).contributes_add(*full[i], prio=i)
                if answer is None:
                    return None
                # Insertion and deletion compare the same two deterministic paths in
                # opposite directions. FKC-054 records the with-rule paths as base.
                return {**answer, "kind": "EXPERIENCE_REMOVE",
                        "without_left_nf": answer["base_left_nf"], "without_right_nf": answer["base_right_nf"],
                        "base_left_nf": answer["left_nf"], "base_right_nf": answer["right_nf"]}

        return Query()


def symbols(t):
    if isinstance(t, int):
        return {t}
    if t[0] == "V":
        return set()
    return symbols(t[0]) | symbols(t[1])


def proof_footprint(a, b, red, bal, kw):
    """Conservative sufficient input to a *failed* finite S/K rewrite search.

    A fixed headed rule cannot match any subterm without that tool. Substitution
    only copies tools already present; only RHS constants can add symbols. Include
    all wildcards, both balanced orientations (even ineligible ones), and literal
    matches. Excluded rules cannot change an enumerated successor or its order.
    This is a cache test, not the learned relation graph or a proposal procedure.
    """
    focus = symbols(a) | symbols(b)
    rows = []
    for i, group in enumerate((red, bal)):
        for p in group:
            l, r = p
            literal = (l == a and r == b) or (l == b and r == a)
            heads = (C._leftmost_head(l), C._leftmost_head(r)) if i else (C._leftmost_head(l),)
            rows.append((i, p, heads, literal, symbols(l) | symbols(r)))
    selected = [False] * len(rows)
    while True:
        size = len(focus)
        for j, (_, _, heads, literal, tools) in enumerate(rows):
            if not selected[j] and (literal or any(h is None or h[1] in focus for h in heads)):
                selected[j] = True
                focus.update(tools)
        if len(focus) == size:
            break
    return digest([a, b, [[p for (i, p, *_), yes in zip(rows, selected) if i == g and yes] for g in range(2)],
                   [kw[x] for x in BOUNDS[:3]]])


def full_context(pools, kw):
    # On an UNRESOLVED path the classifier never consults hit/experience/sort flags.
    pairs = [[[l["lhs"], l["rhs"]] for l in g] for g in pools]
    return digest([pairs, kw["tool_eids"], [kw[x] for x in BOUNDS]])


def classify(k, pools, kw, db, previous, costs, index):
    """Assessment with a memoizable *failed* entailment subcall."""
    def timed(name, f):
        result, costs[name] = elapsed(f)
        return result

    m = pop(pools)
    i, r = m[k]
    old = pair(r)
    sr = [pair(v) for v in pools[0] if key(v) != k]
    bal = [pair(v) for v in pools[1] if key(v) != k]
    a, b = old
    n = kw["max_rw_steps"]
    (an, at), (bn, bt) = timed("normalize", lambda: (C.rewrite_with_trace(a, sr, max_steps=n),
                                                     C.rewrite_with_trace(b, sr, max_steps=n)))
    left = C._embed_rewrite_steps(a, at, sr)
    right = C._embed_rewrite_steps(b, bt, sr)
    proof = {"left": left, "right": right}
    if at or bt:
        if an == bn:
            return "DELETE_JOIN", None, proof, None, False
        o = C._orient_law(an, bn)
        if o and not any(C.pat_has_primitive_ks(q, kw["tool_eids"]) for q in o[:2]) and pkey(o[:2]) != k:
            if pkey(o[:2]) in m and m[pkey(o[:2])][0] < 2:
                return "DELETE_EQUIVALENT", None, {**proof, "other": pkey(o[:2])}, None, False
            st, _ = timed("modified_proof", lambda: verify_open_equiv_db(
                *o[:2], db, max_steps=kw["verify_max_steps"], max_depth=kw["verify_max_depth"],
                max_ops=kw["verify_max_ops"]))
            if st is VerifyStatus.PROVED and pkey(o[:2]) not in m:
                l, h, nv = o
                parents, named = [old], {k}
                for step in left + right:
                    p = [step["rule_lhs"], step["rule_rhs"]]
                    if pkey(p) not in named:
                        named.add(pkey(p))
                        parents.append(p)
                ls, rs = C._psize(l), C._psize(h)
                nr = {**r, "lhs": l, "rhs": h, "nvars": nv, "lhs_size": ls, "rhs_size": rs, "revised": True,
                      "tier": "unified_reducing" if ls > rs else "unified_balanced", "status": st.value,
                      "revision_parents": parents, "parent_laws": parents, "all_vars_retained": C.pat_vars(l) == C.pat_vars(h),
                      "is_nonlinear": C._is_nonlinear(l), "var_headed_lhs": C._leftmost_head(l) is None}
                return "MODIFY", nr, {**proof, "new": pair(nr), "parents": parents, "verification": st.value}, None, False

    sig = timed("footprint", lambda: proof_footprint(a, b, sr, bal, kw))
    if previous == sig:
        return "UNRESOLVED", None, {"status": "UNESTABLISHED_WITHIN_BUDGET"}, sig, True
    en = timed("entailment", lambda: C.check_equational_entailment(
        a, b, sr, bal, lemma_db=db, max_nodes=kw["phase2_max_nodes"],
        max_term_size=kw["phase2_max_term_size"], fwd_rewrite_steps=n,
        allow_expanding_steps=False, enable_countermodel=False))
    if en["status"] != "ENTAILED_VERIFIED":
        if en["status"] != "UNESTABLISHED_WITHIN_BUDGET":
            raise RuntimeError("unregistered epistemic decision")
        return "UNRESOLVED", None, {"status": en["status"]}, sig, False
    left = C._embed_entail_steps(en["left_steps"], sr + bal)
    right = C._embed_entail_steps(en["right_steps"], sr + bal)
    w = {"left": left, "right": right, "meeting": en["meeting_term"], "steps": len(left) + len(right)}
    hits = kw["hit_counts"].get(k, 0)
    if hits:
        return "MAINTAIN_SHORTCUT", None, {**w, "hits": hits}, None, False
    if r["lhs_size"] > r["rhs_size"]:
        others = [v for v in pools[0] if key(v) != k]
        ordered = sorted(others + [r], key=lambda d: C._revision_law_sort_key(d, kw["base_keys"]))
        slot = next(j for j, e in enumerate(ordered) if key(e) == k)
        wit = timed("coverage", lambda: index.factory(
            [pair(d) for d in ordered], kw["experience"], n).contributes_remove(slot))
        if wit is not None:
            return "MAINTAIN_EXPERIENCE", None, {**w, "experience": wit}, None, False
    if w["steps"] <= kw["short_entail_steps"]:
        return "DELETE_SHORT", None, w, None, False
    return ("DEACTIVATE" if i < 2 else "MAINTAIN_DORMANT"), None, w, None, False


def periodic(core, sr, bal, **kw):
    p = core.completed_periods + 1
    side = core.formation
    if p != side.due or p % 4:
        raise ValueError("not the next four-period review")
    (state, audit, ledger), native_time = elapsed(lambda: core.revise_knowledge_state(sr, bal, **kw))
    decisions = json.loads(audit)["decision_log"]
    side.native_revision(decisions)
    index = Index()
    pools = tuple(state[k] for k in ("active_reducing", "active_balanced", "dormant_reducing", "dormant_balanced"))

    initial = [g.copy() for g in pools]
    m = pop(pools)
    roots = uniq(y for _, x, z in side.changes for y in (x, z) if y is not None)
    held_pre = {key(r) for g in (core.online_theory.active_red, core.online_theory.active_bal,
                               sr, bal, kw["dormant_sr"], kw["dormant_bal"]) for r in g}
    domain = held_pre | set(m) | set(roots)
    entry_edges = [[c, list(ps)] for c, ps in sorted(side.edges)]
    t0 = process_time_ns()
    reached = component(side.edges, roots, domain, m) if roots else []
    walk_ns = process_time_ns() - t0
    initial_examined = sorted(state["examined_keys"])
    reset_mask = []
    incoming_debt, incoming_uncertain = side.debt.copy(), sorted(side.uncertain)
    start_q = uniq(k for k in incoming_debt + reached + incoming_uncertain if k in m)
    q = deque(start_q)
    queued = set(q)
    seen = set()
    epoch = spent = 0
    visits, cached, waves = [], [], []
    stamp = db = db_time = None
    stamp_ns = 0
    loss = set()

    def prepare():
        tools = kw["tool_eids"]
        by_id, refuted, invalid, unknown = verify_sk_dag_nodes(core.export_minimal_dag(tools))
        if refuted or invalid or unknown or any(t not in by_id for t in tools):
            raise RuntimeError("native tool graph failed verification")
        return [by_id[t] for t in tools]

    while q and spent < BUDGET:
        k = q.popleft()
        queued.discard(k)
        if k not in m or (epoch, k) in seen:
            continue
        seen.add((epoch, k))
        if stamp is None:
            t0 = process_time_ns()
            stamp = full_context(pools, kw)
            stamp_ns += process_time_ns() - t0
        old = side.uncertain.get(k, (None, None))
        if old[0] == stamp:
            cached.append([epoch, k])
            continue
        if db is None:
            db, db_time = elapsed(prepare)
        spent += 1
        index.bind(k, pools)
        work = {}
        (action, replacement, witness, fp, reuse), cost = elapsed(
            lambda: classify(k, pools, kw, db, old[1], work, index))
        i, law = m[k]
        visits.append({"target": k, "pool": i, "epoch": epoch, "action": action,
                       "witness": witness, "scope": fp, "reused_proof_failure": reuse,
                       "context": stamp, "cost": cost, "operations": work})
        if action == "UNRESOLVED":
            side.uncertain[k] = (stamp, fp)
            continue
        side.uncertain.pop(k, None)
        if not (action.startswith("DELETE") or action in ("MODIFY", "DEACTIVATE")):
            continue
        pools[i].remove(law)
        loss.add(k)
        targets = [k]
        if action == "MODIFY":
            j = (2 if i >= 2 else 0) + int(replacement["lhs_size"] == replacement["rhs_size"])
            pools[j].append(replacement)
            targets.append(key(replacement))
            side.birth("revision", "FOCUSED_MODIFY", pair(replacement), replacement["revision_parents"], {})
        elif action == "DEACTIVATE":
            pools[i+2].append(law)
        for group in pools:
            group.sort(key=lambda x: C._revision_law_sort_key(x, kw["base_keys"]))
        epoch += 1
        stamp = None
        m = pop(pools)
        domain.update(targets)
        t0 = process_time_ns()
        found = component(side.edges, targets, domain, m)
        walk_ns += process_time_ns() - t0
        waves.append({"after": spent, "changed": targets, "eligible": found})
        for j in found:
            if j not in queued:
                q.append(j)
                queued.add(j)

    side.debt = uniq(x for x in q if x in m and (epoch, x) not in seen)
    final_active = {key(l) for group in pools[:2] for l in group}
    # State repair after a substantive action != discretionary examined invalidation.
    action_pruned = sorted(set(initial_examined) - (final_active - loss))
    state["examined_keys"] = sorted(set(initial_examined) - set(action_pruned) - set(reset_mask))
    t0 = process_time_ns()
    side.compact(set(m))
    prune_ns = process_time_ns() - t0
    snap, project_time = elapsed(side.routing)
    record = {
        "roots": roots, "native_changes": side.changes.copy(),
        "events": side.events.copy(), "entry_edges": entry_edges, "held_pre": sorted(held_pre),
        "first_output": initial, "reached": reached, "start_q": start_q,
        "initial_examined": initial_examined, "reset_mask": reset_mask, "action_pruned": action_pruned,
        "examined_after_policy": state["examined_keys"], "domain": sorted(domain),
        "incoming_debt": incoming_debt, "incoming_uncertain": incoming_uncertain, "cached_full": cached,
        "visits": visits, "waves": waves, "last_debt": side.debt.copy(),
        "uncertain_keys": sorted(side.uncertain), "terminal": snap,
        "held_out": [[key(l) for l in g] for g in pools],
        "coverage_index": dict(index.counts),
        "resources": {"native_revision": native_time, "traversal_ns": walk_ns, "context_ns": stamp_ns,
                      "prepare": db_time, "compact_ns": prune_ns, "routing_export": project_time}
    }
    side.finish(p, record, decisions)
    return state, audit, ledger
