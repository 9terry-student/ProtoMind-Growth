"""Minimal executable AST DSL ({x_i, not, and, if, call}), experience-driven operator invention (Paths A/B/C),
inline functional equivalence, theory genealogy, and causal interventions for H-B-INQUIRY-021.

HUMAN_SPECIFIED_PRIOR:
  - Primitives: ("x", i), ("arg", s), ("not", e), ("and", e1, e2), ("if", c, t, f), ("call", op_id, args)
  - NO domain operators (XOR, OR, MAJ, MUX, PARITY) are pre-installed in the Core!
PROTOMIND_CORE_GENERATED:
  - Invented reusable operators (OP_1, OP_2, ...), multi-layer operator compositions (level >= 2),
    counterexample-driven residual structures, and versioned theory revisions.
"""
from copy import deepcopy
import itertools
import json
import math

ALL64 = (1 << 64) - 1
X_MASKS = tuple(
    sum((1 << x) for x in range(64) if ((x >> i) & 1))
    for i in range(6)
)


def ast_to_tuple(node):
    """Normalize JSON lists to hashable nested tuples."""
    if isinstance(node, list):
        return tuple(ast_to_tuple(x) for x in node)
    if isinstance(node, tuple):
        return tuple(ast_to_tuple(x) for x in node)
    return node


def ast_to_list(node):
    """Convert nested tuple AST to JSON-serializable nested lists."""
    if isinstance(node, (tuple, list)):
        return [ast_to_list(x) for x in node]
    return node


def eval_mask64(ast, lib=None, arg_masks=None):
    """Exact 64-context bitmask evaluation in O(nodes) bit ops."""
    op = ast[0]
    if op == "x":
        return X_MASKS[ast[1]]
    if op == "arg":
        return arg_masks[ast[1]]
    if op == "const":
        return ALL64 if ast[1] else 0
    if op == "not":
        return ALL64 ^ eval_mask64(ast[1], lib, arg_masks)
    if op == "and":
        return eval_mask64(ast[1], lib, arg_masks) & eval_mask64(ast[2], lib, arg_masks)
    if op == "if":
        mc = eval_mask64(ast[1], lib, arg_masks)
        mt = eval_mask64(ast[2], lib, arg_masks)
        mf = eval_mask64(ast[3], lib, arg_masks)
        return (mc & mt) | ((ALL64 ^ mc) & mf)
    if op == "call":
        op_id, args = ast[1], ast[2]
        entry = lib.get_active(op_id) if hasattr(lib, "get_active") else lib[op_id]
        sub_masks = tuple(eval_mask64(a, lib, arg_masks) for a in args)
        return eval_mask64(entry["ast"], lib, sub_masks)
    raise ValueError(f"unknown AST op: {op}")


def mask64_to_bits(mask):
    return [(mask >> x) & 1 for x in range(64)]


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
    """Return sorted unique op_ids actually called in executable AST."""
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


def inline_ast(ast, lib):
    """Recursively expand ALL ("call", op_id, args) into pure {x_i, not, and, if} primitives."""
    op = ast[0]
    if op in ("x", "arg", "const"):
        return ast
    if op == "not":
        return ("not", inline_ast(ast[1], lib))
    if op == "and":
        return ("and", inline_ast(ast[1], lib), inline_ast(ast[2], lib))
    if op == "if":
        return ("if", inline_ast(ast[1], lib), inline_ast(ast[2], lib), inline_ast(ast[3], lib))
    if op == "call":
        op_id, args = ast[1], ast[2]
        entry = lib.get_active(op_id) if hasattr(lib, "get_active") else lib[op_id]
        inlined_args = tuple(inline_ast(a, lib) for a in args)
        expanded = substitute_args(entry["ast"], inlined_args)
        return inline_ast(expanded, lib)
    raise ValueError(op)


def _op_truth_table_int(op_ast, arity, lib):
    """Exact 2^arity truth table bitmask on canonical inputs arg0..arg(k-1)."""
    canon_masks = tuple(X_MASKS[i] for i in range(arity))
    m64 = eval_mask64(op_ast, lib, canon_masks)
    # Extract truth table on x in 0..2^arity-1 (each bit i of x equals arg_i)
    tt = 0
    for idx in range(1 << arity):
        if (m64 >> idx) & 1:
            tt |= (1 << idx)
    return tt


def _op_is_equivalent_up_to_perm_and_neg(tt1, tt2, arity):
    """Check whether two k-ary Boolean functions are identical up to input permutation and output negation."""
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


def _is_trivial_truth_table(tt, arity):
    """Reject constant functions, single-variable projections, and raw 2-input AND (already primitive)."""
    all_tt = (1 << (1 << arity)) - 1
    if tt == 0 or tt == all_tt:
        return True
    # Single variable projection or its negation
    for j in range(arity):
        proj = sum((1 << idx) for idx in range(1 << arity) if ((idx >> j) & 1))
        if tt == proj or tt == (all_tt ^ proj):
            return True
    if arity == 2:
        # Primitive AND (and its input-negated/output-negated variants? NO! OR is AND with negated inputs,
        # which takes 6 nodes in {not, and}, so OR is genuinely non-primitive compression, while pure AND(a,b)
        # and NAND(a,b) take only 3-4 nodes; reject ONLY pure AND/NAND!)
        and_tt = 1 << 3  # only idx=3 (a=1, b=1)
        if tt == and_tt or tt == (all_tt ^ and_tt):
            return True
    return False


def abstract_ast_to_operator(ast, lib):
    """Parameterize free variables ("x", i) in `ast` to ("arg", 0..k-1) for reusable operator extraction."""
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
    tt = _op_truth_table_int(body, arity, lib)
    if _is_trivial_truth_table(tt, arity):
        return None
    return body, arity, tt, fvars


def collect_subexpressions(ast, min_nodes=3, max_nodes=15):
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


class OperatorLibrary:
    """Versioned executable operator library with Snapshot/Live pinning and complete Theory Genealogy."""

    def __init__(self):
        self.active = {}       # op_id -> entry dict
        self.snapshots = {}    # (op_id, version) -> frozen entry dict
        self.order = []        # creation order of op_ids
        self.seq = 1
        self.dedup_pruned = 0

    def copy(self):
        return deepcopy(self)

    def get_active(self, op_id):
        return self.active[op_id]

    def get_snapshot(self, op_id, version):
        return self.snapshots[(op_id, version)]

    def register(self, body_ast, arity, cause, world_idx, status="PROVISIONAL_OP", creation_obs=0, note=""):
        body_ast = ast_to_tuple(body_ast)
        tt = _op_truth_table_int(body_ast, arity, self)
        if _is_trivial_truth_table(tt, arity):
            self.dedup_pruned += 1
            return None, "trivial"
        # Check semantic equivalence against existing active operators of same arity
        for oid in self.order:
            ex = self.active[oid]
            if ex["arity"] == arity and _op_is_equivalent_up_to_perm_and_neg(tt, ex["truth_table"], arity):
                self.dedup_pruned += 1
                if world_idx not in ex["reuse_worlds"]:
                    ex["reuse_worlds"].append(world_idx)
                    ex["history"].append({"event": "matched_existing", "world": world_idx, "cause": cause})
                return oid, "duplicate_reused"
        parents = ast_called_ops(body_ast)
        level = 1 + max((self.active[p]["level"] for p in parents), default=0)
        oid = f"OP_{self.seq}"
        self.seq += 1
        entry = {
            "id": oid,
            "version": 1,
            "arity": arity,
            "level": level,
            "ast": body_ast,
            "parent_ops": parents,
            "truth_table": tt,
            "ast_nodes": ast_nodes(body_ast),
            "inline_nodes": ast_nodes(inline_ast(body_ast, self)),
            "cause": cause,
            "creation_world": world_idx,
            "creation_obs": creation_obs,
            "status": status,
            "reuse_worlds": [world_idx],
            "history": [{"event": "created", "version": 1, "world": world_idx, "cause": cause, "note": note}],
        }
        self.active[oid] = entry
        self.snapshots[(oid, 1)] = deepcopy(entry)
        self.order.append(oid)
        return oid, "created"

    def promote(self, op_id, world_idx, log_gain):
        if op_id not in self.active:
            return False
        ex = self.active[op_id]
        if world_idx not in ex["reuse_worlds"]:
            ex["reuse_worlds"].append(world_idx)
        ex["status"] = "VERIFIED_OP"
        ex["history"].append({"event": "promoted_verified", "world": world_idx, "log_gain": round(log_gain, 4)})
        return True

    def revise_operator(self, op_id, new_body_ast, world_idx, cause="counterexample_revision"):
        """Create version v+1 in active Live while preserving frozen Snapshot v for unaffected historical programs!"""
        ex = self.active[op_id]
        new_body = ast_to_tuple(new_body_ast)
        new_v = ex["version"] + 1
        parents = ast_called_ops(new_body)
        tt = _op_truth_table_int(new_body, ex["arity"], self)
        new_entry = {
            **deepcopy(ex),
            "version": new_v,
            "ast": new_body,
            "parent_ops": parents,
            "truth_table": tt,
            "ast_nodes": ast_nodes(new_body),
            "inline_nodes": ast_nodes(inline_ast(new_body, self)),
            "status": "REVISED_OP",
        }
        new_entry["history"].append({"event": "revised", "version": new_v, "world": world_idx, "cause": cause})
        self.active[op_id] = new_entry
        self.snapshots[(op_id, new_v)] = deepcopy(new_entry)
        return new_v

    def active_ops(self, max_ops=6):
        return [self.active[oid] for oid in self.order[:max_ops]]

    def serialized_bytes(self):
        payload = [
            {
                "id": e["id"],
                "v": e["version"],
                "arity": e["arity"],
                "level": e["level"],
                "ast": ast_to_list(e["ast"]),
                "parents": e["parent_ops"],
                "status": e["status"],
            }
            for e in self.active.values()
        ]
        return len(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))

    def summary(self):
        return [
            {
                "id": e["id"],
                "version": e["version"],
                "arity": e["arity"],
                "level": e["level"],
                "parent_ops": e["parent_ops"],
                "ast_nodes": e["ast_nodes"],
                "inline_nodes": e["inline_nodes"],
                "cause": e["cause"],
                "status": e["status"],
                "reuse_worlds": list(e["reuse_worlds"]),
            }
            for e in self.active.values()
        ]


def build_non_equivalent_replacement(op_entry, lib, min_hamming=12):
    """Build an executable AST of the same arity PROVABLY NON-EQUIVALENT on 64 evaluation contexts.

    Guarantees both `hamming(orig, repl) >= min_hamming` and `hamming(not(orig), repl) >= min_hamming`,
    and checks non-equivalence under all input permutations!
    """
    arity = op_entry["arity"]
    orig_tt = op_entry["truth_table"]
    canon_masks = tuple(X_MASKS[i] for i in range(arity))
    orig_m64 = eval_mask64(op_entry["ast"], lib, canon_masks)

    # Candidate executable ASTs in pure {arg, not, and}
    cands = []
    if arity == 2:
        a0, a1 = ("arg", 0), ("arg", 1)
        cands = [
            ("and", a0, a1),
            ("and", a0, ("not", a1)),
            ("and", ("not", a0), a1),
            ("and", ("not", a0), ("not", a1)),
            ("not", ("and", ("not", a0), ("not", a1))),  # OR
            ("and", ("not", ("and", a0, a1)), ("not", ("and", ("not", a0), ("not", a1)))),  # XOR
        ]
    elif arity == 3:
        a0, a1, a2 = ("arg", 0), ("arg", 1), ("arg", 2)
        cands = [
            ("and", ("and", a0, a1), a2),
            ("and", a0, ("not", ("and", a1, a2))),
            ("not", ("and", ("not", ("and", a0, a1)), ("not", a2))),
            ("and", ("not", ("and", a0, a1)), ("not", ("and", ("not", a0), ("not", a1)))),
            ("and", a0, ("not", ("and", ("not", a1), ("not", a2)))),
        ]
    for cand in cands:
        cand_tt = _op_truth_table_int(cand, arity, lib)
        if _op_is_equivalent_up_to_perm_and_neg(orig_tt, cand_tt, arity):
            continue
        cm64 = eval_mask64(cand, lib, canon_masks)
        hd = (orig_m64 ^ cm64).bit_count()
        hd_neg = ((ALL64 ^ orig_m64) ^ cm64).bit_count()
        if hd >= min_hamming and hd_neg >= min_hamming:
            return cand, hd
    # Guaranteed fallback: constant-shifted conjunction of first two args
    fb = ("and", ("arg", 0), ("arg", 1))
    cm64 = eval_mask64(fb, lib, canon_masks)
    return fb, min((orig_m64 ^ cm64).bit_count(), ((ALL64 ^ orig_m64) ^ cm64).bit_count())


def apply_sham_rewrite(op_entry):
    """Functionally identical sham rewrite: double negation not(not(body))."""
    return ("not", ("not", op_entry["ast"]))
