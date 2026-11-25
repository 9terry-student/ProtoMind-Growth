"""Executable AST DSL ({x_i, const, not, and, if, call}), true Plotkin cross-world anti-unification,
strict creation-time provenance, non-equivalent operator versioning, cache-free inline/sham execution,
and operator+program-level non-equivalent causal interventions for H-B-INQUIRY-022.

HUMAN_SPECIFIED_PRIOR:
  - Minimal primitives: ("x", i), ("arg", s), ("const", 0|1), ("not", e), ("and", e1, e2), ("if", c, t, f), ("call", op_id, args)
  - NO domain operators (XOR, OR, MAJ, MUX, IMP, PARITY) are pre-installed in Core!
PROTOMIND_CORE_GENERATED:
  - Experience-grounded reusable operators (single-world extraction, cross-world anti-unification, multi-layer calls),
    strictly non-equivalent versioned revisions, and independently verified promotions.
"""
from copy import deepcopy
import itertools
import json

ALL64 = (1 << 64) - 1
X_MASKS = tuple(
    sum((1 << x) for x in range(64) if ((x >> i) & 1))
    for i in range(6)
)


def ast_to_tuple(node):
    if isinstance(node, list):
        return tuple(ast_to_tuple(x) for x in node)
    if isinstance(node, tuple):
        return tuple(ast_to_tuple(x) for x in node)
    return node


def ast_to_list(node):
    if isinstance(node, (tuple, list)):
        return [ast_to_list(x) for x in node]
    return node


def _resolve_op_entry(lib, op_id, version_pins=None):
    if hasattr(lib, "get_version") and version_pins and op_id in version_pins:
        return lib.get_version(op_id, version_pins[op_id])
    if hasattr(lib, "get_active"):
        return lib.get_active(op_id)
    return lib[op_id]


def eval_mask64(ast, lib=None, arg_masks=None, version_pins=None, counter=None):
    """Exact 64-context bitmask evaluation with optional version pinning and execution accounting."""
    if counter is not None:
        counter["ast_execs"] = counter.get("ast_execs", 0) + 1
    op = ast[0]
    if op == "x":
        return X_MASKS[ast[1]]
    if op == "arg":
        return arg_masks[ast[1]]
    if op == "const":
        return ALL64 if ast[1] else 0
    if op == "not":
        return ALL64 ^ eval_mask64(ast[1], lib, arg_masks, version_pins, counter)
    if op == "and":
        return (
            eval_mask64(ast[1], lib, arg_masks, version_pins, counter)
            & eval_mask64(ast[2], lib, arg_masks, version_pins, counter)
        )
    if op == "if":
        mc = eval_mask64(ast[1], lib, arg_masks, version_pins, counter)
        mt = eval_mask64(ast[2], lib, arg_masks, version_pins, counter)
        mf = eval_mask64(ast[3], lib, arg_masks, version_pins, counter)
        return (mc & mt) | ((ALL64 ^ mc) & mf)
    if op == "call":
        if counter is not None:
            counter["call_ops"] = counter.get("call_ops", 0) + 1
        op_id, args = ast[1], ast[2]
        entry = _resolve_op_entry(lib, op_id, version_pins)
        sub_masks = tuple(eval_mask64(a, lib, arg_masks, version_pins, counter) for a in args)
        return eval_mask64(entry["ast"], lib, sub_masks, entry.get("parent_version_pins"), counter)
    raise ValueError(f"unknown AST op: {op}")


def ast_nodes(ast):
    op = ast[0]
    if op in ("x", "arg", "const"):
        return 1
    if op == "not":
        return 1 + ast_nodes(ast[1])
    if op == "and":
        return 1 + ast_nodes(ast[1]) + ast_nodes(ast[2])
    if op == "if":
        return 1 + ast_nodes(ast[1]) + ast_nodes(ast[2]) + ast_nodes(ast[3])
    if op == "call":
        return 1 + sum(ast_nodes(a) for a in ast[2])
    raise ValueError(op)


def ast_depth(ast):
    op = ast[0]
    if op in ("x", "arg", "const"):
        return 0
    if op == "not":
        return 1 + ast_depth(ast[1])
    if op == "and":
        return 1 + max(ast_depth(ast[1]), ast_depth(ast[2]))
    if op == "if":
        return 1 + max(ast_depth(ast[1]), ast_depth(ast[2]), ast_depth(ast[3]))
    if op == "call":
        return 1 + max((ast_depth(a) for a in ast[2]), default=0)
    raise ValueError(op)


def ast_called_ops(ast):
    out = set()
    def _walk(n):
        op = n[0]
        if op == "not":
            _walk(n[1])
        elif op == "and":
            _walk(n[1]); _walk(n[2])
        elif op == "if":
            _walk(n[1]); _walk(n[2]); _walk(n[3])
        elif op == "call":
            out.add(n[1])
            for a in n[2]:
                _walk(a)
    _walk(ast)
    return sorted(out)


def ast_free_vars(ast):
    out = set()
    def _walk(n):
        op = n[0]
        if op == "x":
            out.add(n[1])
        elif op == "not":
            _walk(n[1])
        elif op == "and":
            _walk(n[1]); _walk(n[2])
        elif op == "if":
            _walk(n[1]); _walk(n[2]); _walk(n[3])
        elif op == "call":
            for a in n[2]:
                _walk(a)
    _walk(ast)
    return sorted(out)


def ast_arg_indices(ast):
    out = set()
    def _walk(n):
        op = n[0]
        if op == "arg":
            out.add(n[1])
        elif op == "not":
            _walk(n[1])
        elif op == "and":
            _walk(n[1]); _walk(n[2])
        elif op == "if":
            _walk(n[1]); _walk(n[2]); _walk(n[3])
        elif op == "call":
            for a in n[2]:
                _walk(a)
    _walk(ast)
    return sorted(out)


def substitute_args(ast, arg_asts):
    op = ast[0]
    if op == "arg":
        return arg_asts[ast[1]]
    if op in ("x", "const"):
        return ast
    if op == "not":
        return ("not", substitute_args(ast[1], arg_asts))
    if op == "and":
        return ("and", substitute_args(ast[1], arg_asts), substitute_args(ast[2], arg_asts))
    if op == "if":
        return (
            "if",
            substitute_args(ast[1], arg_asts),
            substitute_args(ast[2], arg_asts),
            substitute_args(ast[3], arg_asts),
        )
    if op == "call":
        return ("call", ast[1], tuple(substitute_args(a, arg_asts) for a in ast[2]))
    raise ValueError(op)


def inline_ast(ast, lib, version_pins=None, counter=None):
    """Recursively expand ALL ("call", op_id, args) into pure {x, const, not, and, if} primitives."""
    op = ast[0]
    if op in ("x", "arg", "const"):
        return ast
    if op == "not":
        return ("not", inline_ast(ast[1], lib, version_pins, counter))
    if op == "and":
        return ("and", inline_ast(ast[1], lib, version_pins, counter), inline_ast(ast[2], lib, version_pins, counter))
    if op == "if":
        return (
            "if",
            inline_ast(ast[1], lib, version_pins, counter),
            inline_ast(ast[2], lib, version_pins, counter),
            inline_ast(ast[3], lib, version_pins, counter),
        )
    if op == "call":
        if counter is not None:
            counter["inline_ops"] = counter.get("inline_ops", 0) + 1
        op_id, args = ast[1], ast[2]
        entry = _resolve_op_entry(lib, op_id, version_pins)
        inlined_args = tuple(inline_ast(a, lib, version_pins, counter) for a in args)
        expanded = substitute_args(entry["ast"], inlined_args)
        return inline_ast(expanded, lib, entry.get("parent_version_pins"), counter)
    raise ValueError(op)


def eval_inlined_independently(ast, lib, version_pins=None, counter=None):
    """Audit Item 8 fix: ALWAYS expand to pure primitives and execute from scratch with lib=None (NO cached mask!)."""
    inlined = inline_ast(ast, lib, version_pins=version_pins, counter=counter)
    if ast_called_ops(inlined):
        raise AssertionError(f"inlined AST still contains calls: {ast_called_ops(inlined)}")
    m64 = eval_mask64(inlined, lib=None, counter=counter)
    return inlined, m64


def op_truth_table_int(op_ast, arity, lib, version_pins=None):
    canon_masks = tuple(X_MASKS[i] for i in range(arity))
    m64 = eval_mask64(op_ast, lib, canon_masks, version_pins=version_pins)
    tt = 0
    for idx in range(1 << arity):
        if (m64 >> idx) & 1:
            tt |= (1 << idx)
    return tt


def op_is_symmetric(tt, arity):
    """Return True if operator truth table is invariant under all input permutations."""
    for perm in itertools.permutations(range(arity)):
        mapped = 0
        for idx in range(1 << arity):
            src_idx = 0
            for j in range(arity):
                if (idx >> perm[j]) & 1:
                    src_idx |= (1 << j)
            if (tt >> src_idx) & 1:
                mapped |= (1 << idx)
        if mapped != tt:
            return False
    return True


def op_is_equivalent_up_to_perm_and_neg(tt1, tt2, arity):
    all_tt = (1 << (1 << arity)) - 1
    for perm in itertools.permutations(range(arity)):
        mapped = 0
        for idx in range(1 << arity):
            src_idx = 0
            for j in range(arity):
                if (idx >> perm[j]) & 1:
                    src_idx |= (1 << j)
            if (tt2 >> src_idx) & 1:
                mapped |= (1 << idx)
        if mapped == tt1 or (all_tt ^ mapped) == tt1:
            return True
    return False


def is_trivial_truth_table(tt, arity):
    """Reject constants, single-variable projections, and raw 2-input AND/NAND (already 1-op primitive)."""
    all_tt = (1 << (1 << arity)) - 1
    if tt == 0 or tt == all_tt:
        return True
    for j in range(arity):
        proj = sum((1 << idx) for idx in range(1 << arity) if ((idx >> j) & 1))
        if tt == proj or tt == (all_tt ^ proj):
            return True
    if arity == 2:
        and_tt = 1 << 3  # a & b only; NOTE: a & ~b (imp/and-not), OR, XOR are ALL non-primitive and allowed!
        if tt == and_tt or tt == (all_tt ^ and_tt):
            return True
    # Also ensure every argument is genuinely depended upon (no dummy arguments!)
    for j in range(arity):
        dep = False
        for idx in range(1 << arity):
            if ((tt >> idx) & 1) != ((tt >> (idx ^ (1 << j))) & 1):
                dep = True
                break
        if not dep:
            return True
    return False


def collect_subexpressions(ast, min_nodes=3, max_nodes=13):
    subs = []
    def _walk(n):
        sz = ast_nodes(n)
        if min_nodes <= sz <= max_nodes:
            subs.append(n)
        op = n[0]
        if op == "not":
            _walk(n[1])
        elif op == "and":
            _walk(n[1]); _walk(n[2])
        elif op == "if":
            _walk(n[1]); _walk(n[2]); _walk(n[3])
        elif op == "call":
            for a in n[2]:
                _walk(a)
    _walk(ast)
    return subs


def abstract_ast_to_operator(ast, lib):
    """Single-world parameterization: map free variables ("x", i) -> ("arg", 0..k-1)."""
    fvars = ast_free_vars(ast)
    arity = len(fvars)
    if arity not in (2, 3):
        return None
    vmap = {v: idx for idx, v in enumerate(fvars)}
    def _param(n):
        op = n[0]
        if op == "x":
            return ("arg", vmap[n[1]])
        if op in ("arg", "const"):
            return n
        if op == "not":
            return ("not", _param(n[1]))
        if op == "and":
            return ("and", _param(n[1]), _param(n[2]))
        if op == "if":
            return ("if", _param(n[1]), _param(n[2]), _param(n[3]))
        if op == "call":
            return ("call", n[1], tuple(_param(a) for a in n[2]))
        raise ValueError(op)
    body = _param(ast)
    tt = op_truth_table_int(body, arity, lib)
    if is_trivial_truth_table(tt, arity):
        return None
    return body, arity, tt, fvars


def anti_unify_pair(e1, e2):
    """True Plotkin syntactic anti-unification (Least General Generalization) of two ASTs from DISTINCT worlds.

    Every pair of sensor variables `(("x", i), ("x", j))` is generalized to a shared hole `("arg", k)`,
    preserving repeated variable co-occurrence (e.g., `if(x0, not(x1), x1)` + `if(x3, not(x4), x4)`
    -> `if(arg0, not(arg1), arg1)`). Supports commutative alignment on `and`.
    """
    pair_to_arg = {}

    def _hole(a, b):
        key = (a, b)
        if key not in pair_to_arg:
            pair_to_arg[key] = len(pair_to_arg)
        return ("arg", pair_to_arg[key])

    def _lgg(a, b):
        if a[0] == "x" and b[0] == "x":
            return _hole(a, b)
        if a[0] != b[0]:
            return _hole(a, b)
        op = a[0]
        if op == "const":
            return a if a[1] == b[1] else _hole(a, b)
        if op == "not":
            return ("not", _lgg(a[1], b[1]))
        if op == "and":
            # Choose alignment with richer shared structure (commutative `and`)
            snap = dict(pair_to_arg)
            d1 = ("and", _lgg(a[1], b[1]), _lgg(a[2], b[2]))
            m1 = dict(pair_to_arg)
            pair_to_arg.clear(); pair_to_arg.update(snap)
            d2 = ("and", _lgg(a[1], b[2]), _lgg(a[2], b[1]))
            m2 = dict(pair_to_arg)
            # Prefer fewer holes / deeper preserved operators
            s1 = (ast_nodes(d1) - len(m1), -len(m1))
            s2 = (ast_nodes(d2) - len(m2), -len(m2))
            if s2 > s1:
                pair_to_arg.clear(); pair_to_arg.update(m2)
                return d2
            pair_to_arg.clear(); pair_to_arg.update(m1)
            return d1
        if op == "if":
            return ("if", _lgg(a[1], b[1]), _lgg(a[2], b[2]), _lgg(a[3], b[3]))
        if op == "call":
            if a[1] == b[1] and len(a[2]) == len(b[2]):
                return ("call", a[1], tuple(_lgg(x, y) for x, y in zip(a[2], b[2])))
            return _hole(a, b)
        return _hole(a, b)

    lgg_ast = _lgg(e1, e2)
    arity = len(pair_to_arg)
    return lgg_ast, arity, len(pair_to_arg)


def cross_world_anti_unify(ast1, ast2, lib):
    """Genuine cross-world anti-unification across subexpression pairs from two DISTINCT worlds' ASTs.

    Returns list of non-trivial anti-unified operator candidates `(body, arity, tt, sub1, sub2)`.
    """
    if ast1 is None or ast2 is None:
        return []
    subs1 = collect_subexpressions(ast1, min_nodes=3, max_nodes=13)
    subs2 = collect_subexpressions(ast2, min_nodes=3, max_nodes=13)
    found = []
    seen_tt = set()
    for s1 in subs1:
        for s2 in subs2:
            body, arity, _ = anti_unify_pair(s1, s2)
            if arity not in (2, 3):
                continue
            if ast_nodes(body) < 3 or ast_nodes(body) > 13:
                continue
            # Do not emit a bare wrapper `("call", oid, (arg0, arg1))`
            if body[0] == "call" and all(a[0] == "arg" for a in body[2]):
                continue
            if ast_free_vars(body):
                continue
            if ast_arg_indices(body) != list(range(arity)):
                continue
            tt = op_truth_table_int(body, arity, lib)
            if is_trivial_truth_table(tt, arity):
                continue
            key = (arity, tt)
            if key in seen_tt:
                continue
            seen_tt.add(key)
            found.append((body, arity, tt, s1, s2))
    found.sort(key=lambda z: (len(ast_called_ops(z[0])) > 0, ast_nodes(z[0])), reverse=True)
    return found


class OperatorLibrary:
    """Versioned executable operator library with creation-time provenance, independent validation records,
    strict non-equivalent versioning (rejecting same-AST re-registration!), and full storage accounting.
    """

    def __init__(self):
        self.active = {}       # op_id -> active entry dict
        self.snapshots = {}    # (op_id, version) -> frozen entry dict
        self.order = []        # creation order of op_ids
        self.seq = 1
        self.dedup_pruned = 0

    def copy(self):
        return deepcopy(self)

    def get_active(self, op_id):
        return self.active[op_id]

    def get_version(self, op_id, version):
        return self.snapshots[(op_id, version)]

    def current_version_pins(self):
        return {oid: e["version"] for oid, e in self.active.items()}

    def register(
        self,
        body_ast,
        arity,
        generator_path,
        world_idx,
        event_id,
        parent_event_ids=None,
        status="PROVISIONAL_OP",
        creation_obs=0,
        creation_eval_cost=0,
        validation_info=None,
        note="",
    ):
        if not event_id or not generator_path:
            raise ValueError("Creation-time event_id and generator_path are mandatory (no post-hoc classification!)")
        body_ast = ast_to_tuple(body_ast)
        tt = op_truth_table_int(body_ast, arity, self)
        if is_trivial_truth_table(tt, arity):
            self.dedup_pruned += 1
            return None, "trivial"
        for oid in self.order:
            ex = self.active[oid]
            if ex["arity"] == arity and op_is_equivalent_up_to_perm_and_neg(tt, ex["truth_table"], arity):
                self.dedup_pruned += 1
                if world_idx not in ex["reuse_worlds"]:
                    ex["reuse_worlds"].append(world_idx)
                ex["history"].append({
                    "event": "matched_existing",
                    "world": world_idx,
                    "generator_path": generator_path,
                    "event_id": event_id,
                })
                return oid, "duplicate_reused"
        parents = ast_called_ops(body_ast)
        parent_pins = {p: self.active[p]["version"] for p in parents}
        level = 1 + max((self.active[p]["level"] for p in parents), default=0)
        oid = f"OP_{self.seq}"
        self.seq += 1
        inl_ast = inline_ast(body_ast, self, version_pins=parent_pins)
        entry = {
            "id": oid,
            "version": 1,
            "arity": arity,
            "level": level,
            "symmetric": op_is_symmetric(tt, arity),
            "ast": body_ast,
            "parent_ops": parents,
            "parent_version_pins": parent_pins,
            "truth_table": tt,
            "ast_nodes": ast_nodes(body_ast),
            "inline_nodes": ast_nodes(inl_ast),
            "event_id": event_id,
            "generator_path": generator_path,
            "parent_event_ids": list(parent_event_ids or []),
            "creation_world": world_idx,
            "creation_obs": creation_obs,
            "creation_eval_cost": creation_eval_cost,
            "status": status,
            "reuse_worlds": [world_idx],
            "validation_records": [validation_info] if validation_info else [],
            "history": [{
                "event": "created",
                "version": 1,
                "world": world_idx,
                "event_id": event_id,
                "generator_path": generator_path,
                "note": note,
            }],
        }
        self.active[oid] = entry
        self.snapshots[(oid, 1)] = deepcopy(entry)
        self.order.append(oid)
        return oid, "created"

    def record_independent_validation(self, op_id, world_idx, val_gain_vs_null, val_gain_vs_non_op, n_val_obs, passed):
        if op_id not in self.active:
            return False
        ex = self.active[op_id]
        if world_idx not in ex["reuse_worlds"]:
            ex["reuse_worlds"].append(world_idx)
        rec = {
            "world": world_idx,
            "val_gain_vs_null": round(val_gain_vs_null, 5),
            "val_gain_vs_non_op": round(val_gain_vs_non_op, 5),
            "n_val_obs": int(n_val_obs),
            "passed": bool(passed),
        }
        ex["validation_records"].append(rec)
        if passed:
            ex["status"] = "VERIFIED_OP"
            ex["history"].append({"event": "promoted_verified_independent", **rec})
        else:
            ex["history"].append({"event": "validation_rejected", **rec})
        return bool(passed)

    def revise_operator(self, op_id, new_body_ast, world_idx, generator_path, event_id):
        """Audit Item 10 fix: Strictly require non-equivalent truth table before creating version v+1!
        Frozen snapshot (op_id, old_v) remains completely untouched for pinned historical programs.
        """
        ex = self.active[op_id]
        new_body = ast_to_tuple(new_body_ast)
        arity = ex["arity"]
        parents = ast_called_ops(new_body)
        parent_pins = {p: self.active[p]["version"] for p in parents}
        new_tt = op_truth_table_int(new_body, arity, self, version_pins=parent_pins)
        all_tt = (1 << (1 << arity)) - 1
        if new_tt == ex["truth_table"] or new_tt == (all_tt ^ ex["truth_table"]):
            return None, "equivalent_ast_rejected"
        if is_trivial_truth_table(new_tt, arity):
            return None, "trivial_ast_rejected"
        new_v = ex["version"] + 1
        inl_ast = inline_ast(new_body, self, version_pins=parent_pins)
        new_entry = {
            **deepcopy(ex),
            "version": new_v,
            "ast": new_body,
            "symmetric": op_is_symmetric(new_tt, arity),
            "parent_ops": parents,
            "parent_version_pins": parent_pins,
            "truth_table": new_tt,
            "ast_nodes": ast_nodes(new_body),
            "inline_nodes": ast_nodes(inl_ast),
            "status": "REVISED_OP",
            "revised_from_version": ex["version"],
            "revision_event_id": event_id,
            "revision_generator_path": generator_path,
        }
        new_entry["history"].append({
            "event": "revised_non_equivalent",
            "version": new_v,
            "world": world_idx,
            "event_id": event_id,
            "generator_path": generator_path,
            "old_tt": ex["truth_table"],
            "new_tt": new_tt,
        })
        self.active[op_id] = new_entry
        self.snapshots[(op_id, new_v)] = deepcopy(new_entry)
        return new_v, "revised"

    def active_ops(self, max_ops=6):
        return [self.active[oid] for oid in self.order[:max_ops]]

    def total_storage_bytes(self):
        """Audit Item 13 fix: Total active + snapshot + version + provenance storage bytes."""
        payload = {
            "active": [
                {
                    "id": e["id"],
                    "v": e["version"],
                    "arity": e["arity"],
                    "level": e["level"],
                    "ast": ast_to_list(e["ast"]),
                    "parents": e["parent_ops"],
                    "pins": e["parent_version_pins"],
                    "event_id": e["event_id"],
                    "path": e["generator_path"],
                    "status": e["status"],
                    "vals": e["validation_records"],
                }
                for e in self.active.values()
            ],
            "snapshots": [
                {"id": oid, "v": ver, "ast": ast_to_list(e["ast"]), "tt": e["truth_table"]}
                for (oid, ver), e in sorted(self.snapshots.items())
            ],
        }
        return len(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))

    def total_definition_nodes(self):
        """Sum of AST nodes across all active operator definitions."""
        return sum(e["ast_nodes"] for e in self.active.values())

    def provenance_integrity_ok(self):
        for e in self.active.values():
            if not e.get("event_id") or not e.get("generator_path"):
                return False
        return True

    def summary(self):
        return [
            {
                "id": e["id"],
                "version": e["version"],
                "arity": e["arity"],
                "level": e["level"],
                "symmetric": e["symmetric"],
                "parent_ops": e["parent_ops"],
                "ast_nodes": e["ast_nodes"],
                "inline_nodes": e["inline_nodes"],
                "event_id": e["event_id"],
                "generator_path": e["generator_path"],
                "creation_world": e["creation_world"],
                "status": e["status"],
                "reuse_worlds": list(e["reuse_worlds"]),
                "validation_records": list(e["validation_records"]),
            }
            for e in self.active.values()
        ]


def _all_2ary_candidate_asts():
    a0, a1 = ("arg", 0), ("arg", 1)
    return [
        ("and", a0, a1),
        ("and", a0, ("not", a1)),
        ("and", ("not", a0), a1),
        ("and", ("not", a0), ("not", a1)),
        ("not", ("and", ("not", a0), ("not", a1))),  # OR
        ("if", a0, ("not", a1), a1),                 # XOR
        ("if", a0, a1, ("const", 1)),                # IMP
        ("if", a1, a0, ("const", 1)),                # rev-IMP
    ]


def _diverse_3ary_candidate_asts():
    a0, a1, a2 = ("arg", 0), ("arg", 1), ("arg", 2)
    return [
        ("and", ("and", a0, a1), a2),
        ("and", a0, ("not", ("and", a1, a2))),
        ("and", ("not", a0), ("and", a1, a2)),
        ("if", a0, a1, a2),
        ("if", a1, a0, a2),
        ("if", a2, a0, a1),
        ("if", a0, ("not", a1), a2),
        ("if", a0, ("if", a1, ("const", 1), a2), ("and", a1, a2)),  # MAJ3
        ("if", a0, ("if", a1, ("not", a2), a2), ("if", a1, a2, ("not", a2))),  # 3-parity
        ("not", ("and", ("not", ("and", a0, a1)), ("not", a2))),
        ("and", a0, ("if", a1, ("const", 1), ("not", a2))),
        ("if", ("and", a0, a1), ("const", 0), a2),
    ]


def build_non_equivalent_replacement(
    op_entry,
    lib,
    min_hamming=12,
    host_prog_ast=None,
    eval_xs=None,
    min_prog_diff=2,
):
    """Audit Item 9 & Section 9 fix:
    1) Guarantees operator-level non-equivalence (`hamming(orig, repl) >= min_hamming` and
       `hamming(~orig, repl) >= min_hamming`, non-equivalent under all input permutations).
    2) ALSO verifies program-level non-equivalence on the actual host program & evaluation contexts!
    """
    arity = op_entry["arity"]
    orig_tt = op_entry["truth_table"]
    canon_masks = tuple(X_MASKS[i] for i in range(arity))
    orig_m64 = eval_mask64(op_entry["ast"], lib, canon_masks)
    cands = _all_2ary_candidate_asts() if arity == 2 else _diverse_3ary_candidate_asts()

    orig_prog_m64 = eval_mask64(host_prog_ast, lib) if host_prog_ast is not None else None
    oid = op_entry["id"]

    best_op_only = None
    for cand in cands:
        cand_tt = op_truth_table_int(cand, arity, lib)
        if op_is_equivalent_up_to_perm_and_neg(orig_tt, cand_tt, arity):
            continue
        cm64 = eval_mask64(cand, lib, canon_masks)
        hd = (orig_m64 ^ cm64).bit_count()
        hd_neg = ((ALL64 ^ orig_m64) ^ cm64).bit_count()
        min_hd = min(hd, hd_neg)
        if min_hd < min_hamming:
            continue
        if best_op_only is None or min_hd > best_op_only[1]:
            best_op_only = (cand, min_hd)
        if host_prog_ast is not None and eval_xs is not None:
            lib_tmp = lib.copy()
            lib_tmp.active[oid]["ast"] = cand
            sub_prog_m64 = eval_mask64(host_prog_ast, lib_tmp)
            diff_pos = sum(1 for x in eval_xs if ((orig_prog_m64 >> x) & 1) != ((sub_prog_m64 >> x) & 1))
            diff_neg = len(eval_xs) - diff_pos
            eff_prog_diff = min(diff_pos, diff_neg)
            if eff_prog_diff >= min_prog_diff:
                return cand, int(min_hd), int(eff_prog_diff), True

    if best_op_only is not None:
        cand, min_hd = best_op_only
        eff_prog_diff = 0
        if host_prog_ast is not None and eval_xs is not None:
            lib_tmp = lib.copy()
            lib_tmp.active[oid]["ast"] = cand
            sub_prog_m64 = eval_mask64(host_prog_ast, lib_tmp)
            diff_pos = sum(1 for x in eval_xs if ((orig_prog_m64 >> x) & 1) != ((sub_prog_m64 >> x) & 1))
            eff_prog_diff = min(diff_pos, len(eval_xs) - diff_pos)
        return cand, int(min_hd), int(eff_prog_diff), bool(eff_prog_diff >= min_prog_diff)

    raise RuntimeError(f"Could not construct valid non-equivalent replacement for {oid} (arity={arity}, tt={orig_tt})")


def apply_sham_rewrite(op_entry):
    """Functionally identical sham rewrite: double negation not(not(body))."""
    return ("not", ("not", op_entry["ast"]))
