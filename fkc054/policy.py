"""Fixed-schedule assessment in a 2×2 with explicit examined-only invalidation."""
from collections import defaultdict, deque
from time import process_time_ns

from fkc046.run import blob, elapsed
from fkc047.observe import digest, serial
from fkc049.intervention import state_pools
from fkc053.live import key, pkey, uniq
from fkc053.policy import pop, pair
from protomind_core import core as C
from protomind_core.verifier import VerifyStatus, verify_open_equiv_db, verify_sk_dag_nodes

FACTORS = {"prefix": (False, False), "native": (False, False), "reset": (False, True),
           "relational": (True, False), "combined": (True, True)}
BOUNDS = ("max_rw_steps", "phase2_max_nodes", "phase2_max_term_size",
          "verify_max_steps", "verify_max_depth", "verify_max_ops")


def edge_view(edges, domain):
    return sorted({(c, p) for c, ps in edges if c in domain and
                   (p := tuple(x for x in ps if x in domain))})


def component(edges, roots, domain, held):
    incidence = defaultdict(list)
    for c, ps in edge_view(edges, domain):
        joint = (c, *ps)
        for x in set(joint):
            incidence[x].append(joint)
    found = set(roots)
    q = deque(roots)
    while q:
        x = q.popleft()
        for edge in incidence[x]:
            for k in edge:
                if k not in found:
                    found.add(k)
                    q.append(k)
    return sorted(x for x in found if x in held and x in incidence)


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


def classify(k, pools, kw, db, previous, costs):
    """The FKC-053 assessment body with a memoizable *failed* entailment subcall."""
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
        wit = timed("coverage", lambda: C._ExperienceCoverage(
            [pair(d) for d in ordered], kw["experience"], n).contributes_remove(slot))
        if wit is not None:
            return "MAINTAIN_EXPERIENCE", None, {**w, "experience": wit}, None, False
    if w["steps"] <= kw["short_entail_steps"]:
        return "DELETE_SHORT", None, w, None, False
    return ("DEACTIVATE" if i < 2 else "MAINTAIN_DORMANT"), None, w, None, False


class Scheduled:
    def __init__(self, core, side, arm, plan, sink):
        self.core, self.side, self.arm, self.plan, self.sink = core, side, arm, plan, sink
        self.original = core.revise_knowledge_state

    def __call__(self, sr, bal, **kw):
        p = self.core.completed_periods + 1
        if p % self.plan["review_stride"]:
            raise RuntimeError("off-schedule supplemental review")
        (state, audit, ledger), native_time = elapsed(lambda: self.original(sr, bal, **kw))
        side = self.side
        review, reset = FACTORS[self.arm]
        pools = state_pools(state)
        initial = [g.copy() for g in pools]
        m = pop(pools)
        roots = uniq(y for _, x, z in side.changes for y in (x, z) if y is not None)
        held_pre = {key(r) for g in (self.core.online_theory.active_red, self.core.online_theory.active_bal,
                                   sr, bal, kw["dormant_sr"], kw["dormant_bal"]) for r in g}
        domain = held_pre | set(m) | set(roots)
        entry_edges = [[c, list(ps)] for c, ps in sorted(side.edges)]
        t0 = process_time_ns()
        # The comparator is recorded in every arm; it cannot reset flags in Native or R-only.
        reached = component(side.edges, roots, domain, m) if roots else []
        walk_ns = process_time_ns() - t0
        initial_examined = sorted(state["examined_keys"])
        reset_mask = sorted(set(initial_examined) & set(reached)) if reset else []
        incoming_debt, incoming_uncertain = side.debt.copy(), sorted(side.uncertain)
        start_q = uniq(k for k in incoming_debt + reached + incoming_uncertain if k in m) if review else []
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
            by_id, refuted, invalid, unknown = verify_sk_dag_nodes(self.core.export_minimal_dag(tools))
            if refuted or invalid or unknown or any(t not in by_id for t in tools):
                raise RuntimeError("native tool graph failed verification")
            return [by_id[t] for t in tools]

        while q and spent < self.plan["visits"]:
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
            work = {}
            (action, replacement, witness, fp, reuse), cost = elapsed(
                lambda: classify(k, pools, kw, db, old[1], work))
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
        snap, project_time = elapsed(side.checkpoint)
        cost_bytes = {"side": len(blob(snap)), "refs": len(blob(snap["refs"])), "edges": len(blob(snap["edges"])),
                      "uncertain": len(blob(snap["uncertain"])), "debt": len(blob(snap["debt"])),
                      "entry_edge_proxy": len(blob(entry_edges)), "event_proxy": len(blob(side.events))}
        scope = {n: serial(v) for n, v in kw.items()
                 if n not in {"examined_keys", "phase2_max_cands", "dormant_sr", "dormant_bal"}}
        self.sink(p, {
            "factors": [review, reset], "roots": roots, "native_changes": side.changes.copy(),
            "events": side.events.copy(), "entry_edges": entry_edges, "held_pre": sorted(held_pre),
            "first_output": initial, "evidence": scope, "reached": reached, "start_q": start_q,
            "initial_examined": initial_examined, "reset_mask": reset_mask, "action_pruned": action_pruned,
            "examined_after_policy": state["examined_keys"], "domain": sorted(domain),
            "incoming_debt": incoming_debt, "incoming_uncertain": incoming_uncertain, "cached_full": cached,
            "visits": visits, "waves": waves, "last_debt": side.debt.copy(),
            "uncertain_keys": sorted(side.uncertain), "terminal": snap,
            "held_out": [[key(l) for l in g] for g in pools], "cost_bytes": cost_bytes,
            "time": {"native_revision": native_time, "form_cpu_ns": side.form_ns, "capture_cpu_ns": side.reg_ns,
                     "traversal_cpu_ns": walk_ns, "compact_cpu_ns": prune_ns, "global_context_cpu_ns": stamp_ns,
                     "tool_reconstruction": db_time, "side_snapshot": project_time}})
        side.changes.clear()
        side.events.clear()
        side.form_ns = side.reg_ns = 0
        return state, audit, ledger
