"""Replay native construction in chronological order using a separate term algebra."""
from collections import Counter
from hashlib import sha256
from itertools import chain
import json

from fkc046.verify import V, canonical, norm, raw_key, require
from protomind_core.verifier import VerifyStatus, verify_open_equiv_db

SOURCE_PHASE = {k: i for i, k in enumerate(("erase_lift", "law_lgg", "crit_pair",
                                         "ground_law_overlap_reduce", "refutation_spec"))}
def node_pairs(term, path=()):
    if V.is_var(term):
        return
    yield path, term
    if V.is_app(term):
        yield from node_pairs(term[0], path + (0,))
        yield from node_pairs(term[1], path + (1,))


def replace(t, path, by):
    if not path:
        return by
    return (t[0], replace(t[1], path[1:], by)) if path[0] else (replace(t[0], path[1:], by), t[1])


def transform(t, fn):
    if V.is_var(t):
        return fn(t)
    if V.is_app(t):
        return tuple(transform(x, fn) for x in t)
    return t


def unify(lhs, rhs):
    assignments = {}

    def apply(t):
        return transform(t, lambda x: apply(assignments[x]) if x in assignments else x)

    todo = [(lhs, rhs)]
    while todo:
        l, r = map(apply, todo.pop())
        if l == r:
            continue
        if V.is_var(r) and not V.is_var(l):
            l, r = r, l
        if V.is_var(l):
            if l[1] in V.tvars(r):
                return None
            assignments[l] = r
        elif V.is_app(l) and V.is_app(r):
            todo.extend(zip(l, r, strict=True))
        else:
            return None
    return apply


def overlap(inner, outer, candidate):
    left, right = inner
    l, r = outer
    offset = 1 + max(V.tvars(left) | V.tvars(right), default=-1)
    l, r = (transform(x, lambda v: ("V", v[1] + offset)) for x in (l, r))
    for path, sub in node_pairs(l):
        bind = unify(left, sub)
        if bind is not None and canonical(bind(r), bind(replace(l, path, right))) == candidate:
            return True
    return False


def ground_overlap(ground, law, candidate):
    gp, gr = ground
    for target, other in (law, law[::-1]):
        for path, sub in node_pairs(target):
            if not V.is_app(sub):
                continue
            bind = unify(gp, sub)
            if bind is not None and canonical(bind(replace(target, path, gr)), bind(other)) == candidate:
                return True
    return False


def lgg(a, b):
    pairs = {}

    def imitate(x, y):
        if x == y:
            return x
        if V.is_app(x) and V.is_app(y):
            return tuple(imitate(u, v) for u, v in zip(x, y, strict=True))
        return ("V", pairs.setdefault((x, y), len(pairs)))

    return tuple(imitate(x, y) for x, y in zip(a, b, strict=True))


def shape_ok(event, parents, kw, tools, ground_keys, ref_pool):
    tag, v = event["source"], norm(event)
    evidence = event["evidence"]
    if tag == "erase_lift" and len(parents) == 1:
        l, r = parents[0]
        fresh = ("V", 1 + max(V.tvars(l) | V.tvars(r), default=-1))
        return any(canonical(replace(l, path, fresh), r) == v
                   for path, ground in node_pairs(l) if not V.tvars(ground))
    if tag == "law_lgg" and len(parents) == 2:
        return canonical(*lgg(*parents)) == v
    if tag == "crit_pair" and len(parents) == 2:
        return overlap(*parents, v)
    if tag == "ground_law_overlap_reduce" and len(parents) == 1:
        g = tuple(map(V.T, evidence["parent_ground"]))
        ground_key = V.key(*g)
        seen_ground = {"==".join(p) for p in kw["delta_processed_ground_keys"]}
        law = V.key(*parents[0])
        processed = {"==".join(p) for p in kw["delta_processed_keys"]}
        return ground_key in ground_keys and (ground_key not in seen_ground or law not in processed) and (
            ground_overlap(g, parents[0], v))
    if tag == "refutation_spec" and not parents:
        r = tuple(map(V.T, evidence["parent_refuted"]))
        k = V.key(*r)
        i = evidence["spec_tool_idx"]
        if (k, evidence["parent_refuted_support"]) not in ref_pool or not (0 <= i < len(tools)):
            return False
        if k in {"==".join(p) for p in kw["delta_processed_ref_keys"]} and i < kw["delta_processed_n_tools"]:
            return False
        s = (i, ("V", 0))
        return canonical(*(transform(t, lambda v: s if v[1] == 0 else ("V", v[1]+1)) for t in r)) == v
    return False


def digest(ctx):
    return sha256(json.dumps(ctx, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def replay(call, label, db):
    ctx = call["context"]
    require(call["call"] == f"{label}/{digest(ctx)}", "call context or arm binding changed")
    kw = ctx["kwargs"]
    require(kw["max_rounds"] == 1 and not kw["accumulate_ledger"], "unexpected expansion scope")
    initial = {raw_key(*p) for p in chain(ctx["red"], ctx["bal"])}
    upstream_ground = {raw_key(*p) for p in kw["ground_eqs"]}
    ref_pool = {(raw_key(x["lhs"], x["rhs"]), x["support"]) for x in kw["refuted_cands"]}
    processed = {"==".join(p) for p in kw["delta_processed_keys"]}
    known = {}
    stats = Counter({"events": 0, "internal_edges": 0, "max_depth": 0})
    last_phase, erase_depth = -1, 0
    for i, event in enumerate(call["events"], 1):
        require(event["call"] == call["call"] and event["round"] == 1 and event["ordinal"] == i,
                "wrong arm, round or event order")
        k = event["key"]
        require(k == raw_key(event["lhs"], event["rhs"]) and k not in known and k not in initial and
                event["status"] == "PROVED", "event identity or proof status")
        lhs, rhs = V.T(event["lhs"]), V.T(event["rhs"])
        oriented = V.orient(lhs, rhs)
        require(oriented is not None and oriented[:2] == (lhs, rhs), "noncanonical construction orientation")
        witness = call["raw"].get(k)
        require(witness is not None and (witness["lhs"], witness["rhs"], witness["source"],
                witness["round_discovered"]) == (event["lhs"], event["rhs"], event["source"], event["round"]),
                "raw verified output and chronological certificate differ")
        tier = "unified_reducing" if V.size(lhs) > V.size(rhs) else "unified_balanced"
        require(witness["tier"] == tier, "forged construction tier")
        opts = event["evidence"]
        require(all(witness[field] == opts.get(field, [] if field == "parent_laws" else None)
                    for field in witness if field.startswith("parent_")), "raw parent evidence changed")
        parents = [tuple(map(V.T, pair)) for pair in opts.get("parent_laws", [])]
        parent_keys = {V.key(*p) for p in parents}
        internal = parent_keys - initial
        require(internal <= known.keys(), "parent was unavailable at this chronological event")
        if internal:
            require(event["source"] == "erase_lift" and len(parents) == 1 and
                    all(known[a][0] == "erase_lift" for a in internal), "illegal same-round dependency")
        if event["source"] in {"erase_lift", "law_lgg", "crit_pair"}:
            require(internal or bool(parent_keys - processed), "invalid delta construction source")
        require(shape_ok(event, parents, kw, ctx["tools"], upstream_ground, ref_pool),
                f"mathematical construction witness mismatch {event['source']} {k}")
        status, reason = verify_open_equiv_db(event["lhs"], event["rhs"], db, **V.BUDGETS["law_reproof"])
        require(status == VerifyStatus.PROVED and not V.has_prim_ks(V.T(event["lhs"]), ctx["tools"]) and
                not V.has_prim_ks(V.T(event["rhs"]), ctx["tools"]), f"semantic reproof {reason}")
        depth = 1 + max((known[a][1] for a in internal), default=0)
        phase = SOURCE_PHASE[event["source"]]
        require(phase >= last_phase, "events are outside native source phase order")
        last_phase = phase
        if event["source"] == "erase_lift":
            require(depth >= erase_depth, "erase frontier is out of breadth order")
            erase_depth = depth
        known[k] = event["source"], depth
        stats["internal_edges"] += len(internal)
        stats["max_depth"] = max(depth, stats["max_depth"])
        stats[event["source"]] += 1
        stats["events"] += 1
    require(set(known) == set(call["raw"]) and set(call["minimal"]) <= set(known) and
            stats["events"] == call["status"]["proved"], "lost or fabricated raw construction events")
    return dict(stats)
