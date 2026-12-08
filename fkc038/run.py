"""FKC-038 confirmatory runner — Endogenous Knowledge Development (ProtoMindCore v1.2.0).

Pure {S, K} combinatory logic, CPU-only zero-gradient. Evaluator-only panels
and taxonomies live strictly here (never imported by protomind_core).
"""

import argparse
import ast
import hashlib
import math
import pathlib
import platform
import random
import statistics
import subprocess
import sys
import time
import zipfile
from collections import Counter

from protomind_core import (
    CoreConfig,
    ProtoMindCore,
    VerifyStatus,
    __version__ as CORE_VERSION,
    classify_law_weak_vs_ext,
    dumps_strict_json,
    expand_dag_to_sk,
    parse_strict_json,
    pat_has_primitive_ks,
    run_control_battery,
    run_external_solver,
    verify_ipc_lemma_library,
    verify_open_equiv_db,
    verify_rewrite_trace,
    verify_sk_dag_nodes,
)
from protomind_core.core import build_rule_index, rewrite_with_trace
from protomind_core.sk_engine import DEFAULT_LIMITS, eval_demand as core_eval_demand, key_to_json
from protomind_core.verifier import DB_K, DB_S, db_normalize, db_to_level_key

from fkc031.sk_core import eval_demand as ref_fkc031_eval_demand
from fkc034.sk_core import build_panels
from fkc035.ipc_stack import hm_infer_canon_key

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FKC_DIR = REPO_ROOT / "fkc038"
REG_DIR = FKC_DIR / "registry"
CORE_DIR = REPO_ROOT / "protomind_core"

CODE_FILES_TO_HASH = [
    "protomind_core/__init__.py",
    "protomind_core/__main__.py",
    "protomind_core/sk_engine.py",
    "protomind_core/verifier.py",
    "protomind_core/core.py",
    "fkc038/__init__.py",
    "fkc038/run.py",
    "fkc038/verify.py",
]

REGISTRY_FILES = [
    "E1_VERIFIER_V1_2_AND_REAUDIT.json",
    "E2_ENDOGENOUS_COLLISION_KNOWLEDGE.json",
    "E3_EXTENDED_32P_SATURATION.json",
    "E4_ONLINE_ENDOGENOUS_AND_TRANSFER.json",
]

CLOCK_KEYS = {
    "wall_sec",
    "policy_wall_sec",
    "verify_wall_sec",
    "theory_wall_sec",
    "rewrite_wall_sec",
    "total_wall_sec",
    "candidate_form_wall_sec",
    "prune_wall_sec",
    "weak_class_wall_sec",
    "endo_form_wall_sec",
    "endo_verify_wall_sec",
    "endo_weak_wall_sec",
    "endo_prune_wall_sec",
    "clocks_sec",
}

CLASSIC_REF_MAP = {
    (1, 0): "I",
    (2, 0): "K",
    (2, 1): "KI",
    (1, (0, 0)): "M",
    (1, ((0, 0), 0)): "M3",
    (2, (1, 0)): "T",
    (2, (1, (0, 1))): "O",
    (2, ((0, 1), 1)): "W",
    (2, (0, (0, 1))): "C2",
    (3, (0, (1, 2))): "B",
    (3, ((0, 2), 1)): "C",
    (3, ((0, 2), (1, 2))): "S",
    (3, (0, (1, (1, 2)))): "C2_lift",
    (3, (1, (0, 2))): "B_rev",
    (2, (0, (1, 1))): "W_arg",
    (2, ((0, 1), 0)): "L_xyx",
    (2, (1, (1, 0))): "T_dup",
    (3, (2, (0, 1))): "V_alt",
    (3, ((2, 0), 1)): "V",
    (4, (0, (1, (2, 3)))): "B2",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for ch in iter(lambda: fh.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def strip_clocks(obj):
    if isinstance(obj, dict):
        return {k: strip_clocks(v) for k, v in obj.items() if k not in CLOCK_KEYS}
    if isinstance(obj, list):
        return [strip_clocks(x) for x in obj]
    return obj


def _key_from_json(node):
    if isinstance(node, int):
        return node
    if isinstance(node, list) and len(node) == 3 and node[0] == "L":
        return ("L", int(node[1]), _key_from_json(node[2]))
    return (_key_from_json(node[0]), _key_from_json(node[1]))


def _git_info():
    def run_g(args):
        p = subprocess.run(
            ["git", "-C", str(REPO_ROOT)] + args,
            capture_output=True, text=True, check=False,
        )
        return p.stdout.strip() if p.returncode == 0 else None

    head = run_g(["rev-parse", "HEAD"])
    branch = run_g(["rev-parse", "--abbrev-ref", "HEAD"])
    st = run_g(["status", "--porcelain", "--", "protomind_core", "fkc038/registry", "fkc038/__init__.py", "fkc038/run.py", "fkc038/verify.py"])
    dirty = bool(st)
    return {"head": head, "branch": branch, "code_or_registry_dirty": dirty, "dirty_paths": st}


def wilcoxon_onesided_gt(diffs):
    """Exact one-sided Wilcoxon signed-rank p-value (zeros dropped, average rank for ties)."""
    nz = [float(x) for x in diffs if abs(float(x)) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    mags = sorted(abs(x) for x in nz)
    rk_map = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and mags[j + 1] == mags[i]:
            j += 1
        rk_map[mags[i]] = (i + j + 2) / 2.0
        i = j + 1
    rks = [rk_map[abs(x)] for x in nz]
    w_obs = sum(r for x, r in zip(nz, rks) if x > 0.0)
    ge_cnt = 0
    tot = 1 << n
    for mask in range(tot):
        s = 0.0
        for b in range(n):
            if (mask >> b) & 1:
                s += rks[b]
        if s + 1e-12 >= w_obs:
            ge_cnt += 1
    return ge_cnt / float(tot)


def paired_summary(xs, ys, label=None):
    diffs = [round(a - b, 6) if (isinstance(a, float) or isinstance(b, float)) else (a - b) for a, b in zip(xs, ys)]
    return {
        "label": label,
        "diffs": diffs,
        "median_diff": round(statistics.median(diffs), 6) if any(isinstance(d, float) for d in diffs) else statistics.median(diffs),
        "mean_diff": round(statistics.mean(diffs), 4),
        "n_gt_0": sum(1 for d in diffs if d > 0),
        "n_ge_0": sum(1 for d in diffs if d >= 0),
        "wilcoxon_p_gt": wilcoxon_onesided_gt(diffs),
    }


def _score_keys_posthoc(keys_set, sk_panels, u_hard_typ, u_hard_untyp):
    uh = keys_set & sk_panels["u_hard"]
    return {
        "raw_sk_7": len(keys_set & sk_panels["raw_sk_7"]),
        "beyond_sk7": len(keys_set - sk_panels["raw_sk_7"]),
        "u_core": len(keys_set & sk_panels["u_core"]),
        "u_ext": len(keys_set & sk_panels["u_ext"]),
        "u_hard": len(uh),
        "u_hard_typable": len(uh & u_hard_typ),
        "u_hard_untypable": len(uh & u_hard_untyp),
        "u5_a3": len(keys_set & sk_panels["u5_a3"]),
    }


def _format_canon_lambda(key):
    """Exact de Bruijn level lambda pretty-printer (m7 fix: inner binders use depth..depth+k-1)."""
    arity, body = key

    def fmt(node, depth):
        if isinstance(node, int):
            return f"x{node}"
        if isinstance(node, (tuple, list)) and len(node) == 3 and node[0] == "L":
            k = int(node[1])
            binders = " ".join(f"x{depth + i}" for i in range(k))
            return f"(lam {binders}. {fmt(node[2], depth + k)})"
        return f"({fmt(node[0], depth)} {fmt(node[1], depth)})"

    if arity == 0:
        return fmt(body, 0)
    vars_s = " ".join(f"x{i}" for i in range(arity))
    return f"lam {vars_s}. {fmt(body, arity)}"


def _has_var(var_lvl, term):
    if isinstance(term, int):
        return term == var_lvl
    if isinstance(term, str):
        return False
    return _has_var(var_lvl, term[0]) or _has_var(var_lvl, term[1])


def _bracket_abs(var_lvl, term):
    if isinstance(term, int):
        if term == var_lvl:
            return (("S", "K"), "K")
        return ("K", term)
    if isinstance(term, str):
        return ("K", term)
    if not _has_var(var_lvl, term):
        return ("K", term)
    return (("S", _bracket_abs(var_lvl, term[0])), _bracket_abs(var_lvl, term[1]))


def _lower_inner_lams(node, depth):
    """Eliminate inner ('L', k, body) nodes using exact de Bruijn level binders (m7 fix)."""
    if isinstance(node, int) or isinstance(node, str):
        return node
    if isinstance(node, (tuple, list)) and len(node) == 3 and node[0] == "L":
        k = int(node[1])
        cur = _lower_inner_lams(node[2], depth + k)
        for v in range(depth + k - 1, depth - 1, -1):
            cur = _bracket_abs(v, cur)
        return cur
    return (_lower_inner_lams(node[0], depth), _lower_inner_lams(node[1], depth))


def key_to_sk_term(key):
    arity, body = key
    cur = _lower_inner_lams(body, arity)
    for v in range(arity - 1, -1, -1):
        cur = _bracket_abs(v, cur)
    return cur


def _sk_to_db(term):
    if term == "K":
        return DB_K
    if term == "S":
        return DB_S
    return ("a", _sk_to_db(term[0]), _sk_to_db(term[1]))


def run_m7_inner_lambda_roundtrip():
    """Verify _format_canon_lambda and key_to_sk_term across 14 inner-lambda canonical keys."""
    cases = [
        ("I", (1, 0), "lam x0. x0"),
        ("K", (2, 0), "lam x0 x1. x0"),
        ("eid30_L0", (1, (0, ("L", 1, 0))), "lam x0. (x0 (lam x1. x0))"),
        ("eid1688_hub", (2, (1, ("L", 1, 0))), "lam x0 x1. (x1 (lam x2. x0))"),
        ("eid2463_hub_k2", (2, (1, ("L", 2, 0))), "lam x0 x1. (x1 (lam x2 x3. x0))"),
        ("eid1564_untyp", (1, (0, ("L", 1, (1, 1)))), "lam x0. (x0 (lam x1. (x1 x1)))"),
        ("inner_k2_use_both", (1, (0, ("L", 2, (2, 1)))), "lam x0. (x0 (lam x1 x2. (x2 x1)))"),
        ("inner_k3_proj", (1, (0, ("L", 3, (3, (1, 0))))), "lam x0. (x0 (lam x1 x2 x3. (x3 (x1 x0))))"),
        ("nested_L_1_1", (1, (0, ("L", 1, (1, ("L", 1, 0))))), "lam x0. (x0 (lam x1. (x1 (lam x2. x0))))"),
        ("nested_L_2_1", (1, (0, ("L", 2, (2, ("L", 1, (3, 1)))))), "lam x0. (x0 (lam x1 x2. (x2 (lam x3. (x3 x1)))))"),
        ("nested_L_1_2", (2, (0, ("L", 1, (2, ("L", 2, (4, 1)))))), "lam x0 x1. (x0 (lam x2. (x2 (lam x3 x4. (x4 x1)))))"),
        ("sibling_L", (1, ((0, ("L", 1, 0)), ("L", 2, 1))), "lam x0. ((x0 (lam x1. x0)) (lam x1 x2. x1))"),
        ("arity3_inner2", (3, ((0, 2), ("L", 2, (4, (3, 1))))), "lam x0 x1 x2. ((x0 x2) (lam x3 x4. (x4 (x3 x1))))"),
        ("nested_3deep", (1, (0, ("L", 1, (1, ("L", 1, (2, ("L", 1, 1))))))), "lam x0. (x0 (lam x1. (x1 (lam x2. (x2 (lam x3. x1))))))"),
    ]
    results = []
    failures = 0
    for name, key, exp_fmt in cases:
        got_fmt = _format_canon_lambda(key)
        sk = key_to_sk_term(key)
        st, nf = db_normalize(_sk_to_db(sk), max_steps=12000, max_ops=8000000)
        got_key = _key_from_json(db_to_level_key(nf)) if st == VerifyStatus.PROVED else None
        ok = (got_fmt == exp_fmt) and (st == VerifyStatus.PROVED) and (got_key == key)
        if not ok:
            failures += 1
        results.append({
            "name": name,
            "key": key_to_json(key),
            "expected_fmt": exp_fmt,
            "got_fmt": got_fmt,
            "sk_roundtrip_status": st.value,
            "sk_roundtrip_match": (got_key == key),
            "ok": ok,
        })
    return {"total": len(cases), "failures": failures, "cases": results}


def _inner_lam_depth(node):
    if isinstance(node, int):
        return 0
    if isinstance(node, tuple) and node[0] == "L":
        return 1 + _inner_lam_depth(node[2])
    return max(_inner_lam_depth(node[0]), _inner_lam_depth(node[1]))


def _classify_key_behavior(key):
    """EVALUATOR_ONLY intrinsic structural / linear-logic classification of a canonical key."""
    arity, body = key
    occ_order = []
    counts = [0] * arity
    higher_order = False
    has_inner_lam = False

    def walk(node, in_fn_pos):
        nonlocal higher_order, has_inner_lam
        if isinstance(node, int):
            if 0 <= node < arity:
                counts[node] += 1
                occ_order.append(node)
                if in_fn_pos:
                    higher_order = True
            return
        if isinstance(node, tuple) and node[0] == "L":
            has_inner_lam = True
            walk(node[2], False)
            return
        walk(node[0], True)
        walk(node[1], False)

    walk(body, False)
    relevant = all(c >= 1 for c in counts) if arity > 0 else True
    erasing = any(c == 0 for c in counts)
    duplicating = any(c >= 2 for c in counts)
    linear_bci = (arity > 0) and all(c == 1 for c in counts)
    first_seen = []
    seen = set()
    for v in occ_order:
        if v not in seen:
            seen.add(v)
            first_seen.append(v)
    permuting = any(first_seen[i] > first_seen[i + 1] for i in range(len(first_seen) - 1))
    return {
        "arity": arity,
        "inner_lam_depth": _inner_lam_depth(body),
        "relevant": relevant,
        "erasing": erasing,
        "duplicating": duplicating,
        "linear_bci": linear_bci,
        "permuting": permuting,
        "higher_order": higher_order,
        "has_inner_lam": has_inner_lam,
    }


def _bank_taxonomy_and_sigs(id_key, id_dl):
    tot = len(id_key)
    cnts = Counter()
    arity_hist = Counter()
    sigs = set()
    max_ilam = 0
    for k in id_key:
        b = _classify_key_behavior(k)
        arity_hist[min(6, b["arity"])] += 1
        if b["inner_lam_depth"] > max_ilam:
            max_ilam = b["inner_lam_depth"]
        for fld in ("relevant", "erasing", "duplicating", "linear_bci", "permuting", "higher_order", "has_inner_lam"):
            if b[fld]:
                cnts[fld] += 1
        sigs.add((b["arity"], b["inner_lam_depth"], b["linear_bci"], b["relevant"], b["erasing"], b["duplicating"], b["permuting"], b["higher_order"]))
    dls = sorted(id_dl)
    p90_idx = min(len(dls) - 1, int(0.90 * (len(dls) - 1)))
    return {
        "total": tot,
        "intrinsic_struct_sigs": len(sigs),
        "max_inner_lam_depth": int(max_ilam),
        "dl_median": statistics.median(dls) if dls else 0,
        "dl_p90": dls[p90_idx] if dls else 0,
        "dl_max": dls[-1] if dls else 0,
        "arity_hist": {str(i): int(arity_hist[i]) for i in range(7)},
        "fracs": {
            fld: round(cnts[fld] / tot, 6) if tot > 0 else 0.0
            for fld in ("relevant", "erasing", "duplicating", "linear_bci", "permuting", "higher_order", "has_inner_lam")
        },
    }


def _gini_and_entropy(counts):
    vals = [c for c in counts if c >= 0]
    n = len(vals)
    tot = sum(vals)
    if n <= 1 or tot == 0:
        return 0.0, 0.0
    sv = sorted(vals)
    num = sum((2 * (i + 1) - n - 1) * x for i, x in enumerate(sv))
    gini = num / (n * tot)
    h = 0.0
    for x in vals:
        if x > 0:
            p = x / tot
            h -= p * math.log(p)
    h_norm = h / math.log(n)
    return round(gini, 6), round(h_norm, 6)


def _is_batch_template(lhs, rhs):
    """EVALUATOR_ONLY check: does oriented (lhs, rhs) match FKC-037 discover_laws 6 templates?"""
    def is_v(p, i=None):
        return isinstance(p, list) and len(p) == 2 and p[0] == "V" and (i is None or p[1] == i)
    def is_t(p):
        return type(p) is int
    def is_app(p):
        return isinstance(p, list) and len(p) == 2 and p[0] != "V"

    def is_1var_side(p):
        if is_v(p, 0):
            return True
        if is_app(p) and is_t(p[0]) and is_v(p[1], 0):
            return True
        if is_app(p) and is_t(p[0]) and is_app(p[1]) and is_t(p[1][0]) and is_v(p[1][1], 0):
            return True
        return False

    if is_1var_side(lhs) and is_1var_side(rhs):
        return True

    def is_2var_rhs(p):
        if is_v(p):
            return p[1] in (0, 1)
        if is_app(p) and is_t(p[0]) and is_v(p[1]) and p[1][1] in (0, 1):
            return True
        if is_app(p) and is_app(p[0]) and is_t(p[0][0]) and is_v(p[0][1]) and is_v(p[1]):
            return {p[0][1][1], p[1][1]} == {0, 1}
        return False

    def is_2var_lhs(p):
        if (is_app(p) and is_app(p[0]) and is_t(p[0][0]) and is_v(p[0][1])
                and is_app(p[1]) and is_t(p[1][0]) and is_v(p[1][1])):
            return {p[0][1][1], p[1][1][1]} == {0, 1}
        if (is_app(p) and is_t(p[0]) and is_app(p[1]) and is_app(p[1][0])
                and is_t(p[1][0][0]) and is_v(p[1][0][1]) and is_v(p[1][1])):
            return {p[1][0][1][1], p[1][1][1]} == {0, 1}
        return False

    if is_2var_lhs(lhs) and is_2var_rhs(rhs):
        return True

    if (is_app(lhs) and is_app(lhs[0]) and is_t(lhs[0][0]) and is_app(lhs[0][1]) and is_app(lhs[0][1][0])
            and is_t(lhs[0][1][0][0]) and is_v(lhs[0][1][0][1]) and is_v(lhs[0][1][1]) and is_v(lhs[1])):
        if (is_app(rhs) and is_app(rhs[0]) and is_t(rhs[0][0]) and is_v(rhs[0][1])
                and is_app(rhs[1]) and is_app(rhs[1][0]) and is_t(rhs[1][0][0]) and is_v(rhs[1][0][1]) and is_v(rhs[1][1])):
            return True

    if (is_app(lhs) and is_app(lhs[0]) and is_app(lhs[0][0]) and is_t(lhs[0][0][0]) and is_app(lhs[0][0][1])
            and is_t(lhs[0][0][1][0]) and is_v(lhs[0][0][1][1]) and is_v(lhs[0][1]) and is_v(lhs[1])):
        if (is_app(rhs) and is_app(rhs[0]) and is_app(rhs[0][0]) and is_t(rhs[0][0][0])
                and is_v(rhs[0][0][1]) and is_v(rhs[0][1]) and is_v(rhs[1])):
            return True
    return False


def _format_pat(p):
    if type(p) is int:
        return f"L{p}"
    if isinstance(p, list) and len(p) == 2 and p[0] == "V":
        return f"x{p[1]}"
    return f"({_format_pat(p[0])} {_format_pat(p[1])})"


def _enum_sk_trees(n_leaves):
    if n_leaves == 1:
        yield "K"
        yield "S"
        return
    for i in range(1, n_leaves):
        for lt in _enum_sk_trees(i):
            for rt in _enum_sk_trees(n_leaves - i):
                yield (lt, rt)


def run_engine_equivalence(sk_panels, limits, derived_cases=500, rng_seed=38901):
    raw_trees = 0
    raw_mis = 0
    raw_keys = set()
    for nl in range(1, 8):
        for tr in _enum_sk_trees(nl):
            raw_trees += 1
            r1 = core_eval_demand(tr, need_raw=False, **limits)
            r2 = ref_fkc031_eval_demand(tr, need_raw=False, **limits)
            if (r1[0], r1[1], r1[2], r1[4], r1[7], r1[8]) != (r2[0], r2[1], r2[2], r2[4], r2[7], r2[8]):
                raw_mis += 1
            elif r1[0]:
                raw_keys.add((r1[2], r1[4]))

    u_ext_evals = 0
    u_ext_mis = 0
    for key in sorted(sk_panels["u_ext"], key=str):
        sk = key_to_sk_term(key)
        for need_raw in (False, True):
            u_ext_evals += 1
            r1 = core_eval_demand(sk, need_raw=need_raw, **limits)
            r2 = ref_fkc031_eval_demand(sk, need_raw=need_raw, **limits)
            if (r1[0], r1[1], r1[2], r1[3], r1[4], r1[7], r1[8]) != (r2[0], r2[1], r2[2], r2[3], r2[4], r2[7], r2[8]):
                u_ext_mis += 1

    # Build a small deterministic bank with multi-depth derived rules for need_raw=True/False
    rng = random.Random(rng_seed)
    c_tmp = ProtoMindCore(CoreConfig(seed=rng_seed, periods=3, allocs_per_period=12000, tool_add_schedule=[6, 4, 0], limits=dict(limits)))
    c_tmp.run_all_periods()
    rules = c_tmp.id_rules
    bn = len(rules)
    deriv_mis_false = 0
    deriv_mis_true = 0
    for _ in range(int(derived_cases)):
        a = rng.randrange(bn)
        b = rng.randrange(bn)
        ea = "K" if a == 0 else ("S" if a == 1 else ("D", a))
        eb = "K" if b == 0 else ("S" if b == 1 else ("D", b))
        expr = (ea, eb)
        r1f = core_eval_demand(expr, rules=rules, need_raw=False, **limits)
        r2f = ref_fkc031_eval_demand(expr, rules=rules, need_raw=False, **limits)
        if (r1f[0], r1f[1], r1f[2], r1f[4], r1f[7], r1f[8]) != (r2f[0], r2f[1], r2f[2], r2f[4], r2f[7], r2f[8]):
            deriv_mis_false += 1
        r1t = core_eval_demand(expr, rules=rules, need_raw=True, **limits)
        r2t = ref_fkc031_eval_demand(expr, rules=rules, need_raw=True, **limits)
        if (r1t[0], r1t[1], r1t[2], r1t[3], r1t[4], r1t[7], r1t[8]) != (r2t[0], r2t[1], r2t[2], r2t[3], r2t[4], r2t[7], r2t[8]):
            deriv_mis_true += 1

    tot_mis = raw_mis + u_ext_mis + deriv_mis_false + deriv_mis_true
    return {
        "raw_sk_7_trees": raw_trees,
        "raw_sk_7_keys": len(raw_keys),
        "raw_sk_7_mismatches": raw_mis,
        "u_ext_evals": u_ext_evals,
        "u_ext_mismatches": u_ext_mis,
        "derived_cases": int(derived_cases),
        "derived_mismatches_need_raw_false": deriv_mis_false,
        "derived_mismatches_need_raw_true": deriv_mis_true,
        "total_mismatches": tot_mis,
    }


def _indep_ground_sub_audit(core, laws, tool_eids, n_samples, rng_seed):
    """Independent verifier ground-sub audit with m5 fix (surfaces DAG ref/inv/unr)
    and m6 archive payload (`audit_dag` + `samples`) for live replay by verify.py.
    """
    if not laws or n_samples <= 0:
        return {
            "n_samples": 0,
            "proved": 0, "refuted": 0, "invalid_evidence": 0, "unresolved": 0,
            "dag_refuted": 0, "dag_invalid": 0, "dag_unresolved": 0,
            "audit_dag": {}, "samples": [],
        }
    rng = random.Random(rng_seed)
    bank_n = len(core.id_key)
    picks = []
    need_eids = set(tool_eids)
    for _ in range(int(n_samples)):
        lidx = rng.randrange(len(laws))
        lw = laws[lidx]
        veids = [rng.randrange(bank_n) for _ in range(lw["nvars"])]
        picks.append((lidx, veids))
        need_eids.update(veids)

    dag = core.export_minimal_dag(sorted(need_eids))
    db_map, dag_ref, dag_inv, dag_unr = verify_sk_dag_nodes(dag, max_steps=8000)
    ref_ids = {x[0] for x in dag_ref}
    inv_ids = {x[0] for x in dag_inv}
    unr_ids = {x[0] for x in dag_unr}

    def subst_ground(pat, veids, idx_map):
        if type(pat) is int:
            return idx_map[tool_eids[pat]]
        if isinstance(pat, list) and pat[0] == "V":
            return idx_map[veids[pat[1]]]
        return [subst_ground(pat[0], veids, idx_map), subst_ground(pat[1], veids, idx_map)]

    env_eids = sorted(e for e in need_eids if e in db_map)
    idx_map = {e: i for i, e in enumerate(env_eids)}
    env_db = [db_map[e] for e in env_eids]

    proved = refuted = invalid = unresolved = 0
    samples = []
    for lidx, veids in picks:
        needed = list(veids) + list(tool_eids)
        missing = [e for e in needed if e not in db_map]
        if missing:
            if any(e in ref_ids for e in missing):
                refuted += 1
                samples.append({"law_idx": lidx, "var_eids": veids, "status": "REFUTED", "reason": "dag_node_refuted"})
            elif any(e in inv_ids for e in missing):
                invalid += 1
                samples.append({"law_idx": lidx, "var_eids": veids, "status": "INVALID_EVIDENCE", "reason": "dag_node_invalid"})
            elif any(e in unr_ids for e in missing):
                unresolved += 1
                samples.append({"law_idx": lidx, "var_eids": veids, "status": "UNRESOLVED", "reason": "dag_node_unresolved"})
            else:
                invalid += 1
                samples.append({"law_idx": lidx, "var_eids": veids, "status": "INVALID_EVIDENCE", "reason": "dag_node_missing"})
            continue
        lw = laws[lidx]
        gl = subst_ground(lw["lhs"], veids, idx_map)
        gr = subst_ground(lw["rhs"], veids, idx_map)
        st, rsn = verify_open_equiv_db(gl, gr, env_db, max_steps=6000, max_ops=500000)
        if st == VerifyStatus.PROVED:
            proved += 1
        elif st == VerifyStatus.REFUTED:
            refuted += 1
        elif st == VerifyStatus.INVALID_EVIDENCE:
            invalid += 1
        else:
            unresolved += 1
        samples.append({"law_idx": lidx, "var_eids": veids, "status": st.value, "reason": rsn})

    return {
        "n_samples": len(samples),
        "proved": proved,
        "refuted": refuted,
        "invalid_evidence": invalid,
        "unresolved": unresolved,
        "dag_refuted": len(dag_ref),
        "dag_invalid": len(dag_inv),
        "dag_unresolved": len(dag_unr),
        "audit_dag": dag,
        "samples": samples,
    }


def _scale_schedule(sched, scale):
    if scale >= 1.0:
        return [int(x) for x in sched]
    out = []
    for x in sched:
        if x == 0:
            out.append(0)
        else:
            out.append(max(1, int(round(x * 0.5))))
    return out


def _build_knowledge_catalog(core, endo_res, sk_panels, u_hard_typ):
    parent_uses = Counter()
    for p in core.id_pair:
        if p is not None:
            parent_uses[p[0]] += 1
            parent_uses[p[1]] += 1
    prom_cat = []
    for i, m in enumerate(core.promoted_meta):
        eid = m["eid"]
        key = core.id_key[eid]
        prom_cat.append({
            "label": m["label"],
            "eid": int(eid),
            "period_added": int(m["period_added"]),
            "dl": int(m["dl"]),
            "prim_leaves": int(m["prim_leaves"]),
            "reuse_depth": int(m["reuse_depth"]),
            "push_count": int(core.action_push_counts[i + 2]),
            "dag_parent_uses": int(parent_uses[eid]),
            "classic_name": CLASSIC_REF_MAP.get(key),
            "in_raw_sk7": bool(key in sk_panels["raw_sk_7"]),
            "in_u_hard": bool(key in sk_panels["u_hard"]),
            "simply_typable": bool(hm_infer_canon_key(key) is not None),
            "key": key_to_json(key),
            "lambda_nf": _format_canon_lambda(key),
            "behavior": _classify_key_behavior(key),
        })
    non_panel_hubs = []
    for eid in range(2, len(core.id_key)):
        key = core.id_key[eid]
        if key not in sk_panels["raw_sk_7"] and key not in sk_panels["u_hard"] and parent_uses[eid] >= 15:
            non_panel_hubs.append((parent_uses[eid], eid))
    non_panel_hubs.sort(reverse=True)
    hub_cat = []
    for uses, eid in non_panel_hubs[:12]:
        key = core.id_key[eid]
        hub_cat.append({
            "eid": int(eid),
            "period": int(core.id_period[eid]),
            "dl": int(core.id_dl[eid]),
            "prim_leaves": int(core.id_leaves[eid]),
            "depth": int(core.id_depth[eid]),
            "dag_parent_uses": int(uses),
            "simply_typable": bool(hm_infer_canon_key(key) is not None),
            "key": key_to_json(key),
            "lambda_nf": _format_canon_lambda(key),
            "behavior": _classify_key_behavior(key),
        })
    rep_laws = []
    if endo_res is not None:
        pool = endo_res["tier2b_balanced_min"] + endo_res["tier2a_reducing_min"]
        scored = sorted(
            pool,
            key=lambda d: (
                0 if d["nvars"] >= 2 else 1,
                0 if d["is_nonlinear"] else 1,
                0 if d["tier"] == "tier2b_balanced" else 1,
                d["lhs_size"],
                str(d["lhs"]),
            ),
        )
        for d in scored[:20]:
            rep_laws.append({
                "tier": d["tier"],
                "source": d["source"],
                "nvars": d["nvars"],
                "weak_class": d["weak_class"],
                "is_nonlinear": d["is_nonlinear"],
                "all_vars_retained": d["all_vars_retained"],
                "support_count": d["support_count"],
                "outside_batch_templates": not _is_batch_template(d["lhs"], d["rhs"]),
                "pretty": f"{_format_pat(d['lhs'])} -> {_format_pat(d['rhs'])}",
                "lhs": d["lhs"],
                "rhs": d["rhs"],
                "witness_ground_eqs": d["witness_ground_eqs"][:2],
            })
    return {
        "promoted_count": len(prom_cat),
        "promoted_classic_count": sum(1 for x in prom_cat if x["classic_name"] is not None),
        "promoted_beyond_sk7_count": sum(1 for x in prom_cat if not x["in_raw_sk7"]),
        "promoted_untypable_count": sum(1 for x in prom_cat if not x["simply_typable"]),
        "promoted_tools": prom_cat,
        "top_non_panel_hubs": hub_cat,
        "representative_endogenous_laws": rep_laws,
    }


def run_e1(reg_e1, sk_panels, limits):
    t0 = time.perf_counter()
    print("[E1] Checking isolation, 26-control battery, engine equivalence, m7 round-trip, and FKC-037/036 re-audit...")
    fkc_viols = []
    for p in sorted(CORE_DIR.glob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith("fkc"):
                        fkc_viols.append(f"{p.name}:{a.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith("fkc"):
                    fkc_viols.append(f"{p.name}:{node.module}")

    ver_imports = []
    ver_tree = ast.parse((CORE_DIR / "verifier.py").read_text(encoding="utf-8"))
    allowed_stdlib = {"enum", "json"}
    ver_bad = []
    for node in ast.walk(ver_tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                ver_imports.append(a.name)
                if a.name.split(".")[0] not in allowed_stdlib:
                    ver_bad.append(a.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module or node.module.split(".")[0] not in allowed_stdlib:
                ver_bad.append(f"from {'.'*node.level}{node.module}")
            else:
                ver_imports.append(node.module)

    lazy_cmd = [
        sys.executable, "-B", "-c",
        "import sys; from protomind_core import verifier; "
        "bad=[m for m in ('protomind_core.core','protomind_core.sk_engine') if m in sys.modules]; "
        "print('OK' if not bad else 'BAD:'+','.join(bad))",
    ]
    lp = subprocess.run(lazy_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    lazy_ok = lp.stdout.strip() == "OK"

    bat = run_control_battery()
    eq = run_engine_equivalence(
        sk_panels, limits,
        derived_cases=int(reg_e1["engine_equivalence_check"]["derived_tool_cases"]),
        rng_seed=int(reg_e1["engine_equivalence_check"]["derived_tool_rng_seed"]),
    )
    m7_rt = run_m7_inner_lambda_roundtrip()

    # Separate read-only re-audit of frozen FKC-037 archive
    ra_cfg = reg_e1["fkc037_separate_reaudit"]
    p37 = REPO_ROOT / reg_e1["parent_archive_path_readonly"]
    sha37_before = sha256_file(p37)
    exp37 = ra_cfg["expected_run_zip_sha256"]
    dag_p = dag_r = dag_i = dag_u = 0
    law_p = law_r = law_i = law_u = law_ks = 0
    tr_p = tr_r = tr_i = tr_u = tr_weak = tr_eta = 0
    with zipfile.ZipFile(p37, "r") as zf:
        f37_e2 = parse_strict_json(zf.read("e2.json"))
        f37_e3 = parse_strict_json(zf.read("e3.json"))
        f37_e4 = parse_strict_json(zf.read("e4.json"))

    e3_dm_cache = {}
    for tag, arms_dict in (
        ("E2", f37_e2["arms"]),
        ("E3", f37_e3["arms"]),
        ("E4", f37_e4["online_law_feedback"]["arms"]),
    ):
        for aname, lst in arms_dict.items():
            for rec in lst:
                dm, rf, iv, un = verify_sk_dag_nodes(rec["promoted_dag"], max_steps=8000)
                dag_p += max(0, len(dm) - 2)
                dag_r += len(rf)
                dag_i += len(iv)
                dag_u += len(un)
                if tag == "E3":
                    e3_dm_cache[(aname, rec["seed"])] = (rec["promoted_dag"], dm)
                dm2, rf2, iv2, un2 = verify_sk_dag_nodes(rec["u_hard_dag"], max_steps=8000)
                dag_p += max(0, len(dm2) - 2)
                dag_r += len(rf2)
                dag_i += len(iv2)
                dag_u += len(un2)

    for arm, snaps in f37_e3["laws"].items():
        for skey in ("p8", "p16"):
            for lr in snaps.get(skey, []):
                dag, dm = e3_dm_cache[(arm, lr["seed"])]
                teids = lr["tool_eids"]
                ldb = [dm[e] for e in teids]
                for lw in lr["t_min_laws"]:
                    if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                        law_ks += 1
                    st, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=8000)
                    if st == VerifyStatus.PROVED:
                        law_p += 1
                    elif st == VerifyStatus.REFUTED:
                        law_r += 1
                    elif st == VerifyStatus.INVALID_EVIDENCE:
                        law_i += 1
                    else:
                        law_u += 1

    # Share single cache dicts across all traces to stress-test m8 content keying live!
    shared_lc = {}
    shared_wc = {}
    for aname, lst in f37_e4["online_law_feedback"]["arms"].items():
        for rec in lst:
            trs = rec["online_trace_records"]
            if not trs:
                continue
            dag = rec["promoted_dag"]
            dm, _, _, _ = verify_sk_dag_nodes(dag, max_steps=8000)
            snap_envs = []
            for snap in rec["online_law_snapshots"]:
                teids = snap["tool_eids"]
                ldb = [dm[e] for e in teids]
                lsk = expand_dag_to_sk(dag, teids, max_leaves=4096)
                snap_envs.append((snap["laws"], len(teids), ldb, lsk))
            for tr in trs:
                laws, nt, ldb, lsk = snap_envs[tr["snapshot_idx"]]
                st_s, rsn_s, _ = verify_rewrite_trace(
                    tr["orig"], tr["rewritten"], tr["trace"], laws, nt,
                    lemma_db=ldb, lemma_sk=lsk,
                    _law_cache=shared_lc, _weak_cache=shared_wc,
                )
                if st_s == VerifyStatus.PROVED:
                    tr_p += 1
                    if rsn_s == "proved_structural_weak":
                        tr_weak += 1
                    else:
                        tr_eta += 1
                elif st_s == VerifyStatus.REFUTED:
                    tr_r += 1
                elif st_s == VerifyStatus.INVALID_EVIDENCE:
                    tr_i += 1
                else:
                    tr_u += 1
    sha37_after = sha256_file(p37)

    # Separate read-only re-audit of frozen FKC-036 IPC(->) library
    p36 = REPO_ROOT / reg_e1["fkc036_archive_path_readonly"]
    sha36_before = sha256_file(p36)
    exp36 = reg_e1["fkc036_archive_sha256"]
    ipc_p = ipc_r = ipc_i = ipc_u = 0
    ipc_strict_p = 0
    with zipfile.ZipFile(p36, "r") as zf:
        f36_e3 = parse_strict_json(zf.read("e3.json"))
    for lst in f36_e3["arms"].values():
        for rec in lst:
            p, rf, iv, un = verify_ipc_lemma_library(rec["extracted_lemmas"], max_nodes=128, require_principal=False)
            ipc_p += p
            ipc_r += len(rf)
            ipc_i += len(iv)
            ipc_u += len(un)
            ps, _, _, _ = verify_ipc_lemma_library(rec["extracted_lemmas"], max_nodes=128, require_principal=True)
            ipc_strict_p += ps
    sha36_after = sha256_file(p36)

    dt = round(time.perf_counter() - t0, 4)
    print(f"[E1] Done in {dt:.2f}s | eq_mis={eq['total_mismatches']} m7_fail={m7_rt['failures']} fkc37_dag={dag_p} laws={law_p} tr={tr_p} ipc={ipc_p}")
    return {
        "study_id": reg_e1["study_id"],
        "core_version": CORE_VERSION,
        "isolation": {
            "core_fkc_import_violations": fkc_viols,
            "verifier_imports": sorted(set(ver_imports)),
            "verifier_non_stdlib_imports": ver_bad,
            "lazy_import_keeps_core_unloaded": lazy_ok,
        },
        "control_battery": bat,
        "engine_equivalence": eq,
        "m7_inner_lambda_roundtrip": m7_rt,
        "fkc037_reaudit": {
            "sha256_before": sha37_before,
            "sha256_after": sha37_after,
            "expected_sha256": exp37,
            "sha256_intact": (sha37_before == exp37 and sha37_after == exp37),
            "dag_nodes": {"proved": dag_p, "refuted": dag_r, "invalid_evidence": dag_i, "unresolved": dag_u},
            "e3_laws": {"proved": law_p, "refuted": law_r, "invalid_evidence": law_i, "unresolved": law_u, "prim_ks_violations": law_ks},
            "e4_online_traces": {"proved": tr_p, "refuted": tr_r, "invalid_evidence": tr_i, "unresolved": tr_u, "weak_beta": tr_weak, "beta_eta": tr_eta},
        },
        "fkc036_ipc_reaudit": {
            "sha256_before": sha36_before,
            "sha256_after": sha36_after,
            "expected_sha256": exp36,
            "sha256_intact": (sha36_before == exp36 and sha36_after == exp36),
            "ipc_lemmas": {"proved": ipc_p, "proved_strict_principal": ipc_strict_p, "refuted": ipc_r, "invalid_evidence": ipc_i, "unresolved": ipc_u},
        },
        "wall_sec": dt,
    }


def _bilateral_compare_endo_vs_batch(endo_res, batch_res):
    e_all = endo_res["tier2a_reducing_min"] + endo_res["tier2b_balanced_min"]
    b_all = batch_res["t_min_laws"]
    b_sr = [(d["lhs"], d["rhs"]) for d in b_all if d["rhs_size"] < d["lhs_size"]]
    b_idx = build_rule_index(b_sr) if b_sr else None
    b_exact = {(str(d["lhs"]), str(d["rhs"])) for d in b_all}

    e_out_tpl = 0
    e_not_sub = 0
    e_both_novel = 0
    for d in e_all:
        out_t = not _is_batch_template(d["lhs"], d["rhs"])
        if out_t:
            e_out_tpl += 1
        in_exact = (str(d["lhs"]), str(d["rhs"])) in b_exact
        if in_exact:
            joinable = True
        elif b_sr:
            rl, _ = rewrite_with_trace(d["lhs"], b_sr, max_steps=6, rule_index=b_idx)
            rr, _ = rewrite_with_trace(d["rhs"], b_sr, max_steps=6, rule_index=b_idx)
            joinable = (rl == rr)
        else:
            joinable = False
        if not joinable:
            e_not_sub += 1
            if out_t:
                e_both_novel += 1

    e_sr = [(d["lhs"], d["rhs"]) for d in endo_res["tier2a_reducing_min"]]
    e_idx = build_rule_index(e_sr) if e_sr else None
    e_exact = {(str(d["lhs"]), str(d["rhs"])) for d in e_all}
    b_not_sub = 0
    for d in b_all:
        if (str(d["lhs"]), str(d["rhs"])) in e_exact:
            continue
        if e_sr:
            rl, _ = rewrite_with_trace(d["lhs"], e_sr, max_steps=6, rule_index=e_idx)
            rr, _ = rewrite_with_trace(d["rhs"], e_sr, max_steps=6, rule_index=e_idx)
            if rl == rr:
                continue
        b_not_sub += 1

    return {
        "endo_total": len(e_all),
        "batch_total": len(b_all),
        "endo_outside_batch_templates": e_out_tpl,
        "endo_not_subsumed_by_batch": e_not_sub,
        "endo_outside_tpl_and_not_subsumed": e_both_novel,
        "batch_not_subsumed_by_endo": b_not_sub,
    }


def run_e2(reg_e2, sk_panels, u_hard_typ, u_hard_untyp, limits, scale):
    t0 = time.perf_counter()
    seeds = list(reg_e2["seeds"])
    rc = reg_e2["run_config"]
    ec = reg_e2["endogenous_extraction_config"]
    bc = reg_e2["batch_baseline_config"]
    periods = int(rc["periods"])
    alloc_p = int(rc["allocs_per_period"]) if scale >= 1.0 else max(4800, int(round(rc["allocs_per_period"] * scale)))
    stall = int(rc["max_consec_cached_eps"]) if scale >= 1.0 else max(500, int(round(rc["max_consec_cached_eps"] * scale)))
    sched = _scale_schedule(rc["tool_add_schedule"], scale)
    gs_n = int(ec["indep_ground_sub_audit_per_seed_p16"]) if scale >= 1.0 else 10
    gsamp_n = int(ec["verify_ground_sample_count"]) if scale >= 1.0 else 40
    mt2 = int(bc["max_tools_2var"]) if scale >= 1.0 else 8
    mt3 = int(bc["max_tools_3var"]) if scale >= 1.0 else 6

    print(f"[E2] Running {len(reg_e2['arms'])} arms x {len(seeds)} seeds ({periods}p, alloc_p={alloc_p})...")
    arms_out = {a["name"]: [] for a in reg_e2["arms"]}
    endo_snaps = {a["name"]: {"p8": [], "p16": []} for a in reg_e2["arms"]}
    batch_snaps = {a["name"]: {"p8": [], "p16": []} for a in reg_e2["arms"]}
    comparisons = {a["name"]: {"p8": [], "p16": []} for a in reg_e2["arms"]}
    ground_sub_audits = {a["name"]: [] for a in reg_e2["arms"]}
    p8_libraries = {}
    catalogs = {}

    for arm in reg_e2["arms"]:
        aname = arm["name"]
        for s in seeds:
            cfg = CoreConfig(
                seed=int(s),
                periods=periods,
                allocs_per_period=alloc_p,
                max_consec_cached_eps=stall,
                horizon=int(rc["horizon"]),
                policy_mode=arm["policy_mode"],
                policy_retain=bool(arm["policy_retain"]),
                policy_retain_decay=float(rc["policy_retain_decay"]),
                policy_prune_threshold=float(rc["policy_prune_threshold"]),
                flush_final_batch=bool(rc["flush_final_batch"]),
                expand=bool(arm["expand"]),
                extract_mode=arm["extract_mode"],
                tool_add_schedule=list(sched),
                limits=dict(limits),
            )
            core = ProtoMindCore(cfg)
            for p in range(1, periods + 1):
                core.step_period()
                if p in (8, 16):
                    skey = f"p{p}"
                    if p == 8 and aname == "SURVIVAL_RETAIN":
                        te8 = list(core.promoted_tool_eids)
                        p8_libraries[int(s)] = {
                            "tool_eids": te8,
                            "tool_dl": {int(e): int(core.id_dl[e]) for e in te8},
                            "dag": core.export_minimal_dag(te8),
                        }
                    eres = core.extract_endogenous_knowledge(
                        max_tree_leaves=int(ec["max_tree_leaves"]),
                        max_pat_size=int(ec["max_pat_size"]),
                        min_shared_support=int(ec["min_shared_support"]),
                        min_erase_support=int(ec["min_erase_support"]),
                        lgg_bucket_cap=int(ec["lgg_bucket_cap"]),
                        min_lgg_support=int(ec["min_lgg_support"]),
                        max_lift_vars=int(ec["max_lift_vars"]),
                        verify_max_steps=int(ec["verify_max_steps"]),
                        verify_max_ops=int(ec["verify_max_ops"]),
                        subsumption_max_steps=int(ec["subsumption_max_steps"]),
                        verify_direct_mult_all=(p == 16 and bool(ec["verify_direct_mult_all"])),
                        verify_ground_sample_count=(gsamp_n if p == 16 else 0),
                        classify_weak=True,
                        accumulate_ledger=False,
                    )
                    saved_ta = core.theory_allocs
                    tb0 = time.perf_counter()
                    bres = core.discover_laws(
                        rng_seed=92000 + int(s) * 10 + p,
                        max_tools_2var=mt2,
                        max_tools_3var=mt3,
                        rewrite_max_steps=int(bc["rewrite_max_steps"]),
                        ground_sub_samples=0,
                        run_shuffled_ctrl=False,
                    )
                    b_wall = round(time.perf_counter() - tb0, 4)
                    # Keep post-hoc read-only measurement separate from core's execution theory_allocs
                    core.theory_allocs = saved_ta

                    cmp = _bilateral_compare_endo_vs_batch(eres, bres)
                    cmp["seed"] = int(s)
                    cmp["period"] = p
                    comparisons[aname][skey].append(cmp)

                    b_repr_bytes = len(dumps_strict_json(bres["t_min_laws"], separators=(",", ":")).encode("utf-8"))
                    batch_snaps[aname][skey].append({
                        "seed": int(s),
                        "period": p,
                        "n_tools": bres["n_tools"],
                        "tool_eids": bres["tool_eids"],
                        "theory_allocs": bres["theory_allocs"],
                        "raw_candidates": bres["raw_candidates"],
                        "raw_refuted": bres["raw_refuted"],
                        "t_full_count": bres["t_full_count"],
                        "t_min_count": bres["t_min_count"],
                        "t_min_ge2var": bres["t_min_ge2var"],
                        "t_min_3var": bres["t_min_3var"],
                        "t_min_weak_beta": bres["t_min_weak_beta"],
                        "t_min_ext_beta_eta": bres["t_min_ext_beta_eta"],
                        "t_min_weak_unresolved": bres["t_min_weak_unresolved"],
                        "wall_sec": b_wall,
                        "representation_json_bytes": b_repr_bytes,
                        "t_min_laws": bres["t_min_laws"],
                    })

                    e_rec = dict(eres)
                    e_rec["seed"] = int(s)
                    e_rec["period"] = p
                    if p == 8:
                        # Archive full laws on P16; keep counts + sample on P8 to stay compact
                        e_rec["tier2a_reducing_min_sample"] = e_rec["tier2a_reducing_min"][:15]
                        e_rec["tier2b_balanced_min_sample"] = e_rec["tier2b_balanced_min"][:15]
                        del e_rec["tier2a_reducing_min"]
                        del e_rec["tier2b_balanced_min"]
                    endo_snaps[aname][skey].append(e_rec)

                    if p == 16:
                        all_u = eres["tier2a_reducing_min"] + eres["tier2b_balanced_min"]
                        ga = _indep_ground_sub_audit(core, all_u, eres["tool_eids"], gs_n, 71000 + int(s) * 10 + (0 if aname == "SURVIVAL_RETAIN" else 1))
                        ga["seed"] = int(s)
                        ground_sub_audits[aname].append(ga)
                        if s == seeds[0] and aname == "SURVIVAL_RETAIN":
                            catalogs[f"E2_SURVIVAL_RETAIN_P16_seed_{s}"] = _build_knowledge_catalog(core, eres, sk_panels, u_hard_typ)

            bset = set(core.id_key)
            sc = _score_keys_posthoc(bset, sk_panels, u_hard_typ, u_hard_untyp)
            uh_eids = [i for i, k in enumerate(core.id_key) if k in sk_panels["u_hard"]]
            arms_out[aname].append({
                "seed": int(s),
                "final": {
                    **sc,
                    "bank_size": len(core.id_key),
                    "exec_allocs": int(core.exec_allocs),
                    "unique_eval_calls": int(core.unique_eval_calls),
                    "cache_hits": int(core.cache_hits),
                    "alternative_constructions": int(core.alternative_constructions),
                    "abstains": int(core.abstains),
                    "dangling_or_cyclic_errors": int(core.dangling_or_cyclic_errors),
                    "promoted_tools": len(core.promoted_tool_eids),
                    "wall_sec": round(core.wall_sec, 4),
                },
                "cost_ledger": core.cost_ledger(),
                "promoted_tool_eids": [int(e) for e in core.promoted_tool_eids],
                "promoted_dag": core.export_minimal_dag(core.promoted_tool_eids),
                "u_hard_eids": uh_eids,
                "u_hard_dag": core.export_minimal_dag(uh_eids),
                "bank_keys": [key_to_json(k) for k in core.id_key],
            })
            print(f"  [E2/{aname}/s{s}] u_hard={sc['u_hard']} bSK7={sc['beyond_sk7']} gEq={endo_snaps[aname]['p16'][-1]['tier1_unique_ground_eqs']} uMin={endo_snaps[aname]['p16'][-1]['universal_min_total']} novel={comparisons[aname]['p16'][-1]['endo_outside_tpl_and_not_subsumed']} refFrac={endo_snaps[aname]['p16'][-1]['sup_ge_2_refuted_frac']}")

    dt = round(time.perf_counter() - t0, 4)
    return {
        "study_id": reg_e2["study_id"],
        "scale": scale,
        "arms": arms_out,
        "endogenous_snapshots": endo_snaps,
        "batch_snapshots": batch_snaps,
        "bilateral_comparisons": comparisons,
        "ground_sub_audits_p16": ground_sub_audits,
        "knowledge_catalogs": catalogs,
        "wall_sec": dt,
    }, p8_libraries


def _make_e3_cfg(arm, seed, ec, alloc_p, stall, limits, scale):
    periods = int(ec["periods"])
    sk = arm["schedule"]
    if sk == "fixed36":
        sched = _scale_schedule(ec["tool_schedule_fixed36"], scale)
    elif sk == "cont68":
        sched = _scale_schedule(ec["tool_schedule_cont68"], scale)
    else:
        sched = [0] * periods
    return CoreConfig(
        seed=int(seed),
        periods=periods,
        allocs_per_period=alloc_p,
        max_consec_cached_eps=stall,
        horizon=int(arm["horizon"]),
        policy_mode=arm["policy_mode"],
        policy_retain=bool(arm["policy_retain"]),
        policy_retain_decay=float(ec["policy_retain_decay"]),
        policy_prune_threshold=float(ec["policy_prune_threshold"]),
        flush_final_batch=bool(ec["flush_final_batch"]),
        expand=bool(arm["expand"]),
        extract_mode=arm["extract_mode"],
        tool_add_schedule=sched,
        limits=dict(limits),
    )


def _ckpt_digest_no_clock(core):
    raw = dumps_strict_json(strip_clocks(core.checkpoint()), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), len(raw)


def run_e3(reg_e3, reg_e2, sk_panels, u_hard_typ, u_hard_untyp, limits, scale):
    t0 = time.perf_counter()
    seeds = list(reg_e3["seeds"])
    ec = reg_e3["extended_config"]
    endo_cfg = reg_e2["endogenous_extraction_config"]
    tc = reg_e3["endogenous_trajectory_config"]
    periods = int(ec["periods"])
    splits = set(int(x) for x in ec["checkpoint_splits_after_periods"])
    alloc_p = int(ec["allocs_per_period"]) if scale >= 1.0 else max(4800, int(round(ec["allocs_per_period"] * scale)))
    stall = int(ec["max_consec_cached_eps"]) if scale >= 1.0 else max(500, int(round(ec["max_consec_cached_eps"] * scale)))
    gs_n = int(tc["indep_ground_sub_audit_per_seed_p32"]) if scale >= 1.0 else 10
    endo_arms = set(tc["arms"])
    endo_snap_ps = set(int(x) for x in tc["snapshots"])

    print(f"[E3] Running {len(reg_e3['arms'])} arms x {len(seeds)} seeds ({periods}p, live P8->P16->P24->P32 reload, alloc_p={alloc_p})...")
    arms_out = {a["name"]: [] for a in reg_e3["arms"]}
    endo_traj = {a: [] for a in tc["arms"]}
    endo_p32_laws = {a: [] for a in tc["arms"]}
    ground_sub_p32 = {a: [] for a in tc["arms"]}
    catalogs = {}
    ckpt_resumed_digests = {}
    keys_p32 = {s: {} for s in seeds}

    for arm in reg_e3["arms"]:
        aname = arm["name"]
        for s in seeds:
            cfg = _make_e3_cfg(arm, s, ec, alloc_p, stall, limits, scale)
            core = ProtoMindCore(cfg)
            per_period_panel = []
            block_snaps = {}
            seed_endo_traj = []
            ckpt_kb = {}
            for p in range(1, periods + 1):
                core.step_period()
                ks = set(core.id_key)
                sc = _score_keys_posthoc(ks, sk_panels, u_hard_typ, u_hard_untyp)
                per_period_panel.append({
                    "period": p,
                    "u_hard": sc["u_hard"],
                    "u_hard_typable": sc["u_hard_typable"],
                    "u_hard_untypable": sc["u_hard_untypable"],
                    "u5_a3": sc["u5_a3"],
                    "beyond_sk7": sc["beyond_sk7"],
                    "raw_sk_7": sc["raw_sk_7"],
                    "bank_size": len(core.id_key),
                    "unique_eval_calls": int(core.unique_eval_calls),
                    "cache_hits": int(core.cache_hits),
                    "alternative_constructions": int(core.alternative_constructions),
                    "abstains": int(core.abstains),
                    "exec_allocs": int(core.exec_allocs),
                    "promoted_tools": len(core.promoted_tool_eids),
                    "stop_reason": core.period_logs[-1]["stop_reason"],
                })
                if p in (8, 16, 24, 32):
                    tax = _bank_taxonomy_and_sigs(core.id_key, core.id_dl)
                    rds = [m["reuse_depth"] for m in core.promoted_meta]
                    lfs = [m["prim_leaves"] for m in core.promoted_meta]
                    gini, ent = _gini_and_entropy(core.action_push_counts[2:])
                    ev = core.unique_eval_calls
                    ch = core.cache_hits
                    ab = core.abstains
                    alt = core.alternative_constructions
                    block_snaps[f"p{p}"] = {
                        **sc,
                        "bank_size": len(core.id_key),
                        "promoted_tools": len(core.promoted_tool_eids),
                        "unique_eval_calls": int(ev),
                        "exec_allocs": int(core.exec_allocs),
                        "allocs_per_eval": round(core.exec_allocs / max(1, ev), 4),
                        "cache_hit_rate": round(ch / max(1, ch + ev), 6),
                        "abstain_rate": round(ab / max(1, ev), 6),
                        "collision_rate": round(alt / max(1, ev - ab), 6),
                        "max_reuse_depth": max(rds, default=0),
                        "mean_reuse_depth": round(sum(rds) / len(rds), 6) if rds else 0.0,
                        "median_prim_leaves": statistics.median(lfs) if lfs else 1,
                        "max_prim_leaves": max(lfs, default=1),
                        "push_gini": gini,
                        "push_entropy_norm": ent,
                        "taxonomy": tax,
                    }
                if aname in endo_arms and p in endo_snap_ps:
                    er = core.extract_endogenous_knowledge(
                        max_tree_leaves=int(endo_cfg["max_tree_leaves"]),
                        max_pat_size=int(endo_cfg["max_pat_size"]),
                        min_shared_support=int(endo_cfg["min_shared_support"]),
                        min_erase_support=int(endo_cfg["min_erase_support"]),
                        lgg_bucket_cap=int(endo_cfg["lgg_bucket_cap"]),
                        min_lgg_support=int(endo_cfg["min_lgg_support"]),
                        max_lift_vars=int(endo_cfg["max_lift_vars"]),
                        verify_max_steps=int(endo_cfg["verify_max_steps"]),
                        verify_max_ops=int(endo_cfg["verify_max_ops"]),
                        subsumption_max_steps=int(endo_cfg["subsumption_max_steps"]),
                        verify_direct_mult_all=(p == 32),
                        verify_ground_sample_count=0,
                        classify_weak=(p == 32),
                        accumulate_ledger=False,
                    )
                    seed_endo_traj.append({
                        "period": p,
                        "n_tools": er["n_tools"],
                        "tier1_unique_ground_eqs": er["tier1_unique_ground_eqs"],
                        "tier1_direct_mult_count": er["tier1_direct_mult_count"],
                        "conjectures_tested": er["conjectures_tested"],
                        "conjectures_proved": er["conjectures_proved"],
                        "conjectures_refuted": er["conjectures_refuted"],
                        "sup_ge_2_refuted_frac": er["sup_ge_2_refuted_frac"],
                        "tier2a_reducing_min_count": er["tier2a_reducing_min_count"],
                        "tier2b_balanced_min_count": er["tier2b_balanced_min_count"],
                        "universal_min_total": er["universal_min_total"],
                        "universal_min_by_nvars": er["universal_min_by_nvars"],
                        "cost_ledger": er["cost_ledger"],
                    })
                    if p == 32:
                        all_u = er["tier2a_reducing_min"] + er["tier2b_balanced_min"]
                        endo_p32_laws[aname].append({
                            "seed": int(s),
                            "n_tools": er["n_tools"],
                            "tool_eids": er["tool_eids"],
                            "tier1_unique_ground_eqs": er["tier1_unique_ground_eqs"],
                            "tier1_direct_mult_count": er["tier1_direct_mult_count"],
                            "tier1_direct_mult_verify": er["tier1_direct_mult_verify"],
                            "universal_min_weak_beta": er["universal_min_weak_beta"],
                            "universal_min_ext_beta_eta": er["universal_min_ext_beta_eta"],
                            "universal_min_weak_unresolved": er["universal_min_weak_unresolved"],
                            "tier2a_reducing_min": er["tier2a_reducing_min"],
                            "tier2b_balanced_min": er["tier2b_balanced_min"],
                        })
                        ga = _indep_ground_sub_audit(core, all_u, er["tool_eids"], gs_n, 73000 + int(s) * 10 + (0 if aname == "FIXED36_H9_SURV" else 1))
                        ga["seed"] = int(s)
                        ground_sub_p32[aname].append(ga)
                        if s == seeds[0]:
                            catalogs[f"E3_{aname}_P32_seed_{s}"] = _build_knowledge_catalog(core, er, sk_panels, u_hard_typ)

                # Live strict JSON checkpoint reload at P8, P16, P24
                if p in splits:
                    raw_js = dumps_strict_json(core.checkpoint())
                    _, n_bytes = _ckpt_digest_no_clock(core)
                    ckpt_kb[f"p{p}_kb"] = round(n_bytes / 1024.0, 2)
                    core = ProtoMindCore.from_checkpoint(parse_strict_json(raw_js))

            if aname in endo_arms:
                endo_traj[aname].append({"seed": int(s), "snapshots": seed_endo_traj})

            fin_sha, fin_bytes = _ckpt_digest_no_clock(core)
            ckpt_kb["p32_kb"] = round(fin_bytes / 1024.0, 2)
            pol_dig = core.policy_state_digest()
            if int(s) == int(reg_e3["checkpoint_continuation_parity"]["seed"]):
                ckpt_resumed_digests[aname] = {"final_ckpt_sha256": fin_sha, "policy_state_digest": pol_dig}

            bset = set(core.id_key)
            keys_p32[s][aname] = bset - sk_panels["raw_sk_7"]
            sc = _score_keys_posthoc(bset, sk_panels, u_hard_typ, u_hard_untyp)
            uh_eids = [i for i, k in enumerate(core.id_key) if k in sk_panels["u_hard"]]
            p8b, p16b, p24b, p32b = block_snaps["p8"], block_snaps["p16"], block_snaps["p24"], block_snaps["p32"]
            arms_out[aname].append({
                "seed": int(s),
                "final": {
                    **sc,
                    "bank_size": len(core.id_key),
                    "exec_allocs": int(core.exec_allocs),
                    "unique_eval_calls": int(core.unique_eval_calls),
                    "cache_hits": int(core.cache_hits),
                    "alternative_constructions": int(core.alternative_constructions),
                    "abstains": int(core.abstains),
                    "abstain_reasons": dict(core.abstain_reasons),
                    "stop_reasons": dict(Counter(pl["stop_reason"] for pl in core.period_logs)),
                    "dangling_or_cyclic_errors": int(core.dangling_or_cyclic_errors),
                    "promoted_tools": len(core.promoted_tool_eids),
                    "max_reuse_depth": p32b["max_reuse_depth"],
                    "mean_reuse_depth": p32b["mean_reuse_depth"],
                    "intrinsic_struct_sigs": p32b["taxonomy"]["intrinsic_struct_sigs"],
                    "p16_u_hard": p16b["u_hard"],
                    "p16_beyond_sk7": p16b["beyond_sk7"],
                    "p32_minus_p16_u_hard": p32b["u_hard"] - p16b["u_hard"],
                    "p32_minus_p16_beyond_sk7": p32b["beyond_sk7"] - p16b["beyond_sk7"],
                    "block_delta_u_hard": [p8b["u_hard"], p16b["u_hard"] - p8b["u_hard"], p24b["u_hard"] - p16b["u_hard"], p32b["u_hard"] - p24b["u_hard"]],
                    "block_delta_beyond_sk7": [p8b["beyond_sk7"], p16b["beyond_sk7"] - p8b["beyond_sk7"], p24b["beyond_sk7"] - p16b["beyond_sk7"], p32b["beyond_sk7"] - p24b["beyond_sk7"]],
                    "block_delta_sigs": [
                        p8b["taxonomy"]["intrinsic_struct_sigs"],
                        p16b["taxonomy"]["intrinsic_struct_sigs"] - p8b["taxonomy"]["intrinsic_struct_sigs"],
                        p24b["taxonomy"]["intrinsic_struct_sigs"] - p16b["taxonomy"]["intrinsic_struct_sigs"],
                        p32b["taxonomy"]["intrinsic_struct_sigs"] - p24b["taxonomy"]["intrinsic_struct_sigs"],
                    ],
                    "wall_sec": round(core.wall_sec, 4),
                },
                "checkpoint_sizes_kb": ckpt_kb,
                "block_snapshots": block_snaps,
                "per_period_panel": per_period_panel,
                "cost_ledger": core.cost_ledger(),
                "promoted_tool_eids": [int(e) for e in core.promoted_tool_eids],
                "promoted_dag": core.export_minimal_dag(core.promoted_tool_eids),
                "u_hard_eids": uh_eids,
                "u_hard_dag": core.export_minimal_dag(uh_eids),
                "bank_keys": [key_to_json(k) for k in core.id_key],
            })
            print(f"  [E3/{aname}/s{s}] P16->{p16b['u_hard']}/{p16b['beyond_sk7']} P32->{p32b['u_hard']}/{p32b['beyond_sk7']} sigs={p32b['taxonomy']['intrinsic_struct_sigs']} rd={p32b['mean_reuse_depth']:.2f} wall={core.wall_sec:.2f}s")

    # Uninterrupted vs multi-split P8->P16->P24->P32 parity on designated seed
    cp_cfg = reg_e3["checkpoint_continuation_parity"]
    cp_seed = int(cp_cfg["seed"])
    arm_by_name = {a["name"]: a for a in reg_e3["arms"]}
    parity = {}
    for aname in cp_cfg["arms_checked"]:
        cfg_u = _make_e3_cfg(arm_by_name[aname], cp_seed, ec, alloc_p, stall, limits, scale)
        cu = ProtoMindCore(cfg_u)
        cu.run_all_periods()
        u_sha, _ = _ckpt_digest_no_clock(cu)
        u_pol = cu.policy_state_digest()
        r_info = ckpt_resumed_digests[aname]
        parity[aname] = {
            "seed": cp_seed,
            "uninterrupted_sha256": u_sha,
            "resumed_sha256": r_info["final_ckpt_sha256"],
            "uninterrupted_policy_digest": u_pol,
            "resumed_policy_digest": r_info["policy_state_digest"],
            "exact_match": (u_sha == r_info["final_ckpt_sha256"] and u_pol == r_info["policy_state_digest"]),
        }

    # Per-seed exec_alloc spread across all 5 arms
    spread = {}
    for idx, s in enumerate(seeds):
        vals = {a["name"]: arms_out[a["name"]][idx]["final"]["exec_allocs"] for a in reg_e3["arms"]}
        spread[str(s)] = {"per_arm": vals, "spread": max(vals.values()) - min(vals.values())}

    # Pairwise beyond_SK7 Jaccard matrix at P32
    anames = [a["name"] for a in reg_e3["arms"]]
    j_per_seed = {}
    j_pairs = {}
    for s in seeds:
        row = {}
        for i in range(len(anames)):
            for j in range(i + 1, len(anames)):
                k = f"{anames[i]}__vs__{anames[j]}"
                sa, sb = keys_p32[s][anames[i]], keys_p32[s][anames[j]]
                val = round(len(sa & sb) / len(sa | sb), 6) if (sa or sb) else 1.0
                row[k] = val
                j_pairs.setdefault(k, []).append(val)
        j_per_seed[str(s)] = row
    j_med = {k: round(statistics.median(vs), 6) for k, vs in j_pairs.items()}

    def vf(arm_name, fld):
        return [r["final"][fld] for r in arms_out[arm_name]]

    paired = {
        "fixed36_p32_vs_p16_u_hard": paired_summary(vf("FIXED36_H9_SURV", "u_hard"), vf("FIXED36_H9_SURV", "p16_u_hard")),
        "fixed36_p32_vs_p16_beyond_sk7": paired_summary(vf("FIXED36_H9_SURV", "beyond_sk7"), vf("FIXED36_H9_SURV", "p16_beyond_sk7")),
        "fixed36_vs_unif_p32_u_hard": paired_summary(vf("FIXED36_H9_SURV", "u_hard"), vf("FIXED36_H9_UNIF", "u_hard")),
        "fixed36_vs_no_reuse_p32_u_hard": paired_summary(vf("FIXED36_H9_SURV", "u_hard"), vf("NO_REUSE_H21", "u_hard")),
        "cont68_vs_fixed36_p25_32_beyond_sk7": paired_summary(
            [r["final"]["block_delta_beyond_sk7"][3] for r in arms_out["CONT68_H9_SURV"]],
            [r["final"]["block_delta_beyond_sk7"][3] for r in arms_out["FIXED36_H9_SURV"]],
        ),
        "cont68_vs_fixed36_mean_reuse_depth": paired_summary(vf("CONT68_H9_SURV", "mean_reuse_depth"), vf("FIXED36_H9_SURV", "mean_reuse_depth")),
        "cont68_vs_fixed36_p32_u_hard_obs": paired_summary(vf("CONT68_H9_SURV", "u_hard"), vf("FIXED36_H9_SURV", "u_hard")),
        "cont68_vs_fixed36_p32_sigs_obs": paired_summary(vf("CONT68_H9_SURV", "intrinsic_struct_sigs"), vf("FIXED36_H9_SURV", "intrinsic_struct_sigs")),
        "h11_vs_h9_fixed36_p32_u_hard_obs": paired_summary(vf("FIXED36_H11_SURV", "u_hard"), vf("FIXED36_H9_SURV", "u_hard")),
        "h11_vs_h9_fixed36_p32_sigs_obs": paired_summary(vf("FIXED36_H11_SURV", "intrinsic_struct_sigs"), vf("FIXED36_H9_SURV", "intrinsic_struct_sigs")),
    }

    dt = round(time.perf_counter() - t0, 4)
    return {
        "study_id": reg_e3["study_id"],
        "scale": scale,
        "arms": arms_out,
        "checkpoint_continuation_parity": parity,
        "per_seed_alloc_spread": spread,
        "jaccard_beyond_sk7_p32": {"per_seed": j_per_seed, "median": j_med},
        "endogenous_trajectory": endo_traj,
        "endogenous_p32_laws": endo_p32_laws,
        "ground_sub_audits_p32": ground_sub_p32,
        "knowledge_catalogs": catalogs,
        "paired_stats": paired,
        "wall_sec": dt,
    }


def _audit_online_traces_full(core, promoted_dag):
    trs = core.online_trace_records
    if not trs:
        return {
            "total": 0, "proved": 0, "refuted": 0, "invalid_evidence": 0, "unresolved": 0,
            "weak_beta": 0, "beta_eta": 0, "prim_ks_violations": 0,
            "bank_nf_proved": 0, "bank_nf_mismatch": 0, "bank_nf_unresolved": 0,
        }, {}
    need_eids = set(core.promoted_tool_eids)
    for tr in trs:
        need_eids.add(int(tr["fi"]))
        need_eids.add(int(tr["ai"]))
        need_eids.add(int(tr["resolved_eid"]))
    bank_dag = core.export_minimal_dag(sorted(need_eids))
    dm, _, _, _ = verify_sk_dag_nodes(bank_dag, max_steps=8000)

    snap_envs = []
    ks_viols = 0
    for snap in core.online_law_snapshots:
        teids = snap["tool_eids"]
        for lw in snap["laws"]:
            if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                ks_viols += 1
        ldb = [dm[e] for e in teids]
        lsk = expand_dag_to_sk(promoted_dag, teids, max_leaves=4096)
        snap_envs.append((snap["laws"], len(teids), ldb, lsk))

    lc = {}
    wc = {}
    sp = sr = si = su = sw = se = 0
    bn_p = bn_m = bn_u = 0
    for tr in trs:
        laws, nt, ldb, lsk = snap_envs[tr["snapshot_idx"]]
        st_s, rsn_s, _ = verify_rewrite_trace(
            tr["orig"], tr["rewritten"], tr["trace"], laws, nt,
            lemma_db=ldb, lemma_sk=lsk, _law_cache=lc, _weak_cache=wc,
        )
        if st_s == VerifyStatus.PROVED:
            sp += 1
            if rsn_s == "proved_structural_weak":
                sw += 1
            else:
                se += 1
        elif st_s == VerifyStatus.REFUTED:
            sr += 1
        elif st_s == VerifyStatus.INVALID_EVIDENCE:
            si += 1
        else:
            su += 1
        # Bank-level NF check: nf(db[fi] db[ai]) == db[resolved_eid]
        fi, ai, re = int(tr["fi"]), int(tr["ai"]), int(tr["resolved_eid"])
        if fi in dm and ai in dm and re in dm:
            st_b, nf_b = db_normalize(("a", dm[fi], dm[ai]), max_steps=6000, max_ops=500000)
            if st_b == VerifyStatus.PROVED:
                if nf_b == dm[re]:
                    bn_p += 1
                else:
                    bn_m += 1
            else:
                bn_u += 1
        else:
            bn_u += 1

    return {
        "total": len(trs), "proved": sp, "refuted": sr, "invalid_evidence": si, "unresolved": su,
        "weak_beta": sw, "beta_eta": se, "prim_ks_violations": ks_viols,
        "bank_nf_proved": bn_p, "bank_nf_mismatch": bn_m, "bank_nf_unresolved": bn_u,
    }, bank_dag


def run_e4(reg_e4, p8_libraries, sk_panels, u_hard_typ, u_hard_untyp, limits, scale):
    t0 = time.perf_counter()
    seeds = list(reg_e4["seeds"])
    fc = reg_e4["e4a_online_feedback_config"]
    periods = int(fc["periods"])
    alloc_p = int(fc["allocs_per_period"]) if scale >= 1.0 else max(4800, int(round(fc["allocs_per_period"] * scale)))
    stall = int(fc["max_consec_cached_eps"]) if scale >= 1.0 else max(500, int(round(fc["max_consec_cached_eps"] * scale)))
    sched = _scale_schedule(fc["tool_add_schedule"], scale)
    mt2 = int(fc["batch_max_tools_2var"]) if scale >= 1.0 else 8
    mt3 = int(fc["batch_max_tools_3var"]) if scale >= 1.0 else 6

    print(f"[E4a] Running {len(fc['arms'])} online-law arms x {len(seeds)} seeds ({periods}p, refresh={fc['law_refresh_periods']})...")
    fb_arms = {a["name"]: [] for a in fc["arms"]}
    for arm in fc["arms"]:
        aname = arm["name"]
        for s in seeds:
            cfg = CoreConfig(
                seed=int(s),
                periods=periods,
                allocs_per_period=alloc_p,
                max_consec_cached_eps=stall,
                horizon=int(fc["horizon"]),
                policy_mode=fc["policy_mode"],
                policy_retain=bool(fc["policy_retain"]),
                policy_retain_decay=float(fc["policy_retain_decay"]),
                policy_prune_threshold=float(fc["policy_prune_threshold"]),
                flush_final_batch=bool(fc["flush_final_batch"]),
                expand=True,
                extract_mode="compact_rel",
                tool_add_schedule=list(sched),
                limits=dict(limits),
                online_law_feedback=bool(arm["online_law_feedback"]),
                law_feedback_source=str(arm["law_feedback_source"]),
                charge_theory_to_budget=bool(arm["charge_theory_to_budget"]),
                law_refresh_periods=list(fc["law_refresh_periods"]),
                online_law_max_tools_2var=mt2,
                online_law_max_tools_3var=mt3,
                online_rewrite_max_steps=int(fc["online_rewrite_max_steps"]),
            )
            core = ProtoMindCore(cfg)
            core.run_all_periods()
            pdag = core.export_minimal_dag(core.promoted_tool_eids)
            taud, tbdag = _audit_online_traces_full(core, pdag)
            bset = set(core.id_key)
            sc = _score_keys_posthoc(bset, sk_panels, u_hard_typ, u_hard_untyp)
            uh_eids = [i for i, k in enumerate(core.id_key) if k in sk_panels["u_hard"]]
            cl = core.cost_ledger()
            fb_arms[aname].append({
                "seed": int(s),
                "final": {
                    **sc,
                    "bank_size": len(core.id_key),
                    "exec_allocs": int(core.exec_allocs),
                    "theory_allocs": int(core.theory_allocs),
                    "total_allocs": int(core.exec_allocs + core.theory_allocs),
                    "unique_eval_calls": int(core.unique_eval_calls),
                    "cache_hits": int(core.cache_hits),
                    "alternative_constructions": int(core.alternative_constructions),
                    "abstains": int(core.abstains),
                    "dangling_or_cyclic_errors": int(core.dangling_or_cyclic_errors),
                    "promoted_tools": len(core.promoted_tool_eids),
                    "online_law_hits": int(core.online_law_hits),
                    "online_law_evals_saved": int(core.online_law_evals_saved),
                    "wall_sec": round(core.wall_sec, 4),
                },
                "cost_ledger": cl,
                "online_law_snapshots": core.online_law_snapshots,
                "online_trace_records": core.online_trace_records,
                "online_trace_audit": taud,
                "trace_bank_dag": tbdag,
                "promoted_tool_eids": [int(e) for e in core.promoted_tool_eids],
                "promoted_dag": pdag,
                "u_hard_eids": uh_eids,
                "u_hard_dag": core.export_minimal_dag(uh_eids),
                "bank_keys": [key_to_json(k) for k in core.id_key],
            })
            print(f"  [E4a/{aname}/s{s}] u_hard={sc['u_hard']} exec={core.exec_allocs} th={core.theory_allocs} hits={core.online_law_hits} saved={core.online_law_evals_saved} dbOps={cl['endo_verifier_db_ops']} wall={core.wall_sec:.2f}s")

    budget_gaps = {}
    for idx, s in enumerate(seeds):
        b_tot = fb_arms["BASE_NO_LAW"][idx]["final"]["total_allocs"]
        e_tot = fb_arms["ENDO_LAW_FB"][idx]["final"]["total_allocs"]
        t_tot = fb_arms["BATCH_LAW_FB_TOTAL_MATCHED"][idx]["final"]["total_allocs"]
        budget_gaps[str(s)] = {
            "base": b_tot, "endo": e_tot, "batch": t_tot,
            "max_gap": max(abs(e_tot - b_tot), abs(t_tot - b_tot), abs(e_tot - t_tot)),
        }

    def v4(aname, fld):
        return [r["final"][fld] for r in fb_arms[aname]]

    e4a_paired = {
        "endo_vs_batch_evals_saved": paired_summary(v4("ENDO_LAW_FB", "online_law_evals_saved"), v4("BATCH_LAW_FB_TOTAL_MATCHED", "online_law_evals_saved")),
        "endo_vs_batch_u_hard": paired_summary(v4("ENDO_LAW_FB", "u_hard"), v4("BATCH_LAW_FB_TOTAL_MATCHED", "u_hard")),
        "endo_vs_base_u_hard_obs": paired_summary(v4("ENDO_LAW_FB", "u_hard"), v4("BASE_NO_LAW", "u_hard")),
        "endo_vs_base_beyond_sk7_obs": paired_summary(v4("ENDO_LAW_FB", "beyond_sk7"), v4("BASE_NO_LAW", "beyond_sk7")),
        "batch_vs_base_u_hard_obs": paired_summary(v4("BATCH_LAW_FB_TOTAL_MATCHED", "u_hard"), v4("BASE_NO_LAW", "u_hard")),
    }

    # E4b: matched-horizon external solver transfer (D8 resolution)
    tc = reg_e4["e4b_matched_horizon_transfer_config"]
    max_ex = int(tc["max_exec_allocs"]) if scale >= 1.0 else max(12000, int(round(tc["max_exec_allocs"] * scale)))
    print(f"[E4b] Running {len(tc['conditions'])} matched-horizon transfer conditions x {len(seeds)} seeds (budget={max_ex})...")
    tr_out = {c["name"]: [] for c in tc["conditions"]}
    for cidx, cond in enumerate(tc["conditions"]):
        cname = cond["name"]
        for s in seeds:
            lib = p8_libraries[int(s)]
            all_te = lib["tool_eids"]
            sel = cond["tool_select"]
            if sel == "all":
                use_te = list(all_te)
            elif sel == "min_dl":
                use_te = sorted(all_te, key=lambda e: (lib["tool_dl"][e], e))[: int(cond["k"])]
            else:
                use_te = []
            res = run_external_solver(
                tool_dag_nodes=lib["dag"] if use_te else None,
                tool_eids=use_te if use_te else None,
                rng_seed=88000 + int(s) * 10 + cidx,
                horizon=int(cond["horizon"]),
                max_exec_allocs=max_ex,
                policy_mode=cond["policy_mode"],
                limits=dict(limits),
            )
            all_keys = set(res["all_keys"])
            new_keys = set(res["newly_composed_keys"])
            sc_new = _score_keys_posthoc(new_keys, sk_panels, u_hard_typ, u_hard_untyp)
            sc_tot = _score_keys_posthoc(all_keys, sk_panels, u_hard_typ, u_hard_untyp)
            tr_out[cname].append({
                "seed": int(s),
                "k_tools": len(use_te),
                "horizon": int(cond["horizon"]),
                "policy_mode": cond["policy_mode"],
                "exec_allocs": int(res["exec_allocs"]),
                "unique_evals": int(res["unique_evals"]),
                "allocs_per_eval": round(res["exec_allocs"] / max(1, res["unique_evals"]), 4),
                "new_u_hard": sc_new["u_hard"],
                "tot_u_hard": sc_tot["u_hard"],
                "new_u5_a3": sc_new["u5_a3"],
                "new_beyond_sk7": sc_new["beyond_sk7"],
                "wall_sec": round(res["wall_sec"], 4),
            })

    def vt(cname, fld):
        return [r[fld] for r in tr_out[cname]]

    e4b_paired = {
        "h9_surv_vs_h9_unif_new_u_hard": paired_summary(vt("ALL_28_H9_SURVIVAL", "new_u_hard"), vt("ALL_28_H9_UNIFORM", "new_u_hard")),
        "h7_surv_vs_h7_unif_new_u_hard_obs": paired_summary(vt("ALL_28_H7_SURVIVAL", "new_u_hard"), vt("ALL_28_H7_UNIFORM", "new_u_hard")),
        "h9_surv_vs_prim_h15_new_u_hard_obs": paired_summary(vt("ALL_28_H9_SURVIVAL", "new_u_hard"), vt("PRIM_ONLY_H15_UNIFORM", "new_u_hard")),
        "h9_unif_vs_h7_unif_new_u_hard_obs": paired_summary(vt("ALL_28_H9_UNIFORM", "new_u_hard"), vt("ALL_28_H7_UNIFORM", "new_u_hard")),
    }

    dt = round(time.perf_counter() - t0, 4)
    return {
        "study_id": reg_e4["study_id"],
        "scale": scale,
        "e4a_online_law_feedback": {
            "arms": fb_arms,
            "total_budget_gaps": budget_gaps,
            "paired_stats": e4a_paired,
        },
        "e4b_matched_horizon_transfer": {
            "conditions": tr_out,
            "paired_stats": e4b_paired,
        },
        "wall_sec": dt,
    }


def evaluate_all_verdicts(regs, e1, e2, e3, e4):
    reg_e1, reg_e2, reg_e3, reg_e4 = regs["E1"], regs["E2"], regs["E3"], regs["E4"]
    bat = e1["control_battery"]
    cb = reg_e1["control_battery"]
    sem_ok = sum(1 for k, exp in cb["semantic_refuted_controls"].items() if bat["semantic_refuted"].get(k) == exp)
    inv_ok = sum(1 for k, exp in cb["invalid_evidence_controls"].items() if bat["invalid_evidence"].get(k) == exp)
    val_ok = sum(1 for k, exp in cb["valid_soundness_controls"].items() if bat["valid_soundness"].get(k) == exp)
    div_ok = sum(1 for k in cb["divergence_boundary_via_open_equiv_must_be_unresolved"] if bat["divergence_boundary"].get(k, {}).get("status") == "UNRESOLVED")
    drw_ok = sum(
        1 for k in cb["diverging_context_rewrites_must_be_nf_unresolved_and_indep_struct_proved_weak"]
        if bat["diverging_context_rewrites"].get(k, {}).get("nf_status") == "UNRESOLVED"
        and bat["diverging_context_rewrites"].get(k, {}).get("structural_status") == "PROVED"
        and bat["diverging_context_rewrites"].get(k, {}).get("structural_reason") == "proved_structural_weak"
    )
    c_h1a = {
        "core_fkc_import_violations": len(e1["isolation"]["core_fkc_import_violations"]) == 0,
        "verifier_non_stdlib_imports": len(e1["isolation"]["verifier_non_stdlib_imports"]) == 0,
        "lazy_import_keeps_core_unloaded": bool(e1["isolation"]["lazy_import_keeps_core_unloaded"]),
        "engine_equiv_total_mismatches": e1["engine_equivalence"]["total_mismatches"] == 0,
        "semantic_refuted_exact_matches": sem_ok == 4,
        "invalid_evidence_exact_matches": inv_ok == 15,
        "valid_soundness_exact_matches": val_ok == 2,
        "divergence_boundary_unresolved": div_ok == 3,
        "diverging_rewrites_nf_unresolved_and_indep_struct_weak": drw_ok == 2,
        "m7_inner_lambda_roundtrip_failures": e1["m7_inner_lambda_roundtrip"]["failures"] == 0,
    }
    ra37 = e1["fkc037_reaudit"]
    ra36 = e1["fkc036_ipc_reaudit"]
    c_h1b = {
        "fkc037_archive_sha256_matches": bool(ra37["sha256_intact"]),
        "fkc037_dag_nodes_proved": ra37["dag_nodes"]["proved"] == 10573,
        "fkc037_dag_nodes_not_proved": (ra37["dag_nodes"]["refuted"] + ra37["dag_nodes"]["invalid_evidence"] + ra37["dag_nodes"]["unresolved"]) == 0,
        "fkc037_e3_laws_proved": ra37["e3_laws"]["proved"] == 3082,
        "fkc037_e3_laws_not_proved": (ra37["e3_laws"]["refuted"] + ra37["e3_laws"]["invalid_evidence"] + ra37["e3_laws"]["unresolved"]) == 0,
        "fkc037_e3_laws_prim_ks_violations": ra37["e3_laws"]["prim_ks_violations"] == 0,
        "fkc037_e4_traces_proved": ra37["e4_online_traces"]["proved"] == 734,
        "fkc037_e4_traces_not_proved": (ra37["e4_online_traces"]["refuted"] + ra37["e4_online_traces"]["invalid_evidence"] + ra37["e4_online_traces"]["unresolved"]) == 0,
        "fkc036_archive_sha256_matches": bool(ra36["sha256_intact"]),
        "fkc036_ipc_lemmas_proved": ra36["ipc_lemmas"]["proved"] == 588,
        "fkc036_ipc_lemmas_not_proved": (ra36["ipc_lemmas"]["refuted"] + ra36["ipc_lemmas"]["invalid_evidence"] + ra36["ipc_lemmas"]["unresolved"]) == 0,
    }

    # E2 verdicts
    sp16 = e2["endogenous_snapshots"]["SURVIVAL_RETAIN"]["p16"]
    all_e2_snaps = [r for a in e2["endogenous_snapshots"].values() for sk in ("p8", "p16") for r in a[sk]]
    all_e2_ga = [g for lst in e2["ground_sub_audits_p16"].values() for g in lst]
    e2_adm_bad = 0
    e2_adm_ks = 0
    for a in e2["endogenous_snapshots"].values():
        for r in a["p16"]:
            te = r["tool_eids"]
            for lw in r["tier2a_reducing_min"] + r["tier2b_balanced_min"]:
                if lw["status"] != "PROVED":
                    e2_adm_bad += 1
                if pat_has_primitive_ks(lw["lhs"], te) or pat_has_primitive_ks(lw["rhs"], te):
                    e2_adm_ks += 1
    c_h2a = {
        "endo_sk_eval_allocs_all_zero": all(r["cost_ledger"]["sk_eval_allocs"] == 0 for r in all_e2_snaps),
        "surv_p16_unique_ground_eqs": sum(1 for r in sp16 if r["tier1_unique_ground_eqs"] >= 1000) >= 7,
        "surv_p16_direct_mult_not_proved": sum(r["tier1_direct_mult_verify"]["REFUTED"] + r["tier1_direct_mult_verify"]["INVALID_EVIDENCE"] + r["tier1_direct_mult_verify"]["UNRESOLVED"] for r in sp16) == 0,
        "surv_p16_ground_sample_refuted": sum(r["tier1_ground_sample_verify"]["REFUTED"] for r in sp16) == 0,
        "surv_p16_universal_min_laws": sum(1 for r in sp16 if r["universal_min_total"] >= 80) >= 6,
        "all_arms_admitted_universal_not_proved": e2_adm_bad == 0,
        "all_arms_admitted_prim_ks_violations": e2_adm_ks == 0,
        "all_arms_ground_sub_dag_errors_m5": sum(g["dag_refuted"] + g["dag_invalid"] + g["dag_unresolved"] for g in all_e2_ga) == 0,
        "all_arms_ground_sub_refuted": sum(g["refuted"] for g in all_e2_ga) == 0,
    }
    c_h2b = {
        "surv_p16_refuted_frac_sup_ge_2": sum(1 for r in sp16 if (r["sup_ge_2_refuted_frac"] or 0.0) >= 0.30) >= 7,
        "surv_p16_sup_ge_2_tested_min": sum(1 for r in sp16 if r["sup_ge_2_tested"] >= 200) >= 7,
    }
    cmp_sp16 = e2["bilateral_comparisons"]["SURVIVAL_RETAIN"]["p16"]
    c_h2c = {
        "surv_p16_outside_tpl_and_not_subsumed_by_batch": sum(1 for c in cmp_sp16 if c["endo_outside_tpl_and_not_subsumed"] >= 40) >= 6,
    }

    # E3 verdicts
    e3_tol = int(reg_e3["extended_config"]["alloc_parity_tolerance"])
    e3_dag_bad_p = e3_dag_bad_u = 0
    for lst in e3["arms"].values():
        for rec in lst:
            _, rf, iv, un = verify_sk_dag_nodes(rec["promoted_dag"], max_steps=8000)
            e3_dag_bad_p += len(rf) + len(iv) + len(un)
            _, rf2, iv2, un2 = verify_sk_dag_nodes(rec["u_hard_dag"], max_steps=8000)
            e3_dag_bad_u += len(rf2) + len(iv2) + len(un2)
    e3_law_bad = e3_law_ks = 0
    for lst in e3["endogenous_p32_laws"].values():
        for lr in lst:
            te = lr["tool_eids"]
            for lw in lr["tier2a_reducing_min"] + lr["tier2b_balanced_min"]:
                if lw["status"] != "PROVED":
                    e3_law_bad += 1
                if pat_has_primitive_ks(lw["lhs"], te) or pat_has_primitive_ks(lw["rhs"], te):
                    e3_law_ks += 1
    e3_ga = [g for lst in e3["ground_sub_audits_p32"].values() for g in lst]
    j_key = "FIXED36_H9_SURV__vs__NO_REUSE_H21"
    j_vals = [e3["jaccard_beyond_sk7_p32"]["per_seed"][str(s)][j_key] for s in reg_e3["seeds"]]
    ps3 = e3["paired_stats"]
    c_h3a = {
        "checkpoint_parity_exact_all_3_modes": sum(1 for v in e3["checkpoint_continuation_parity"].values() if v["exact_match"]) == 3,
        "indep_promoted_dag_not_proved_all_arms": e3_dag_bad_p == 0,
        "indep_u_hard_dag_not_proved_all_arms": e3_dag_bad_u == 0,
        "dangling_or_cyclic_errors_all_arms": sum(r["final"]["dangling_or_cyclic_errors"] for lst in e3["arms"].values() for r in lst) == 0,
        "all_arms_exec_alloc_spread_le_tol": all(v["spread"] <= e3_tol for v in e3["per_seed_alloc_spread"].values()),
        "p32_endo_laws_not_proved": e3_law_bad == 0,
        "p32_endo_laws_prim_ks_violations": e3_law_ks == 0,
        "p32_ground_sub_dag_errors_m5": sum(g["dag_refuted"] + g["dag_invalid"] + g["dag_unresolved"] for g in e3_ga) == 0,
        "p32_ground_sub_refuted": sum(g["refuted"] for g in e3_ga) == 0,
        "fixed36_p32_minus_p16_beyond_sk7": sum(1 for r in e3["arms"]["FIXED36_H9_SURV"] if r["final"]["p32_minus_p16_beyond_sk7"] >= 2000) >= 7,
        "fixed36_p32_minus_p16_u_hard_gt_0": sum(1 for d in ps3["fixed36_p32_vs_p16_u_hard"]["diffs"] if d >= 1) >= 6,
        "fixed36_p32_minus_p16_u_hard_p": ps3["fixed36_p32_vs_p16_u_hard"]["wilcoxon_p_gt"] <= 0.015625,
        "jaccard_fixed36_vs_no_reuse_lt_0_15": sum(1 for v in j_vals if v < 0.15) >= 7,
        "fixed36_minus_unif_p32_u_hard": sum(1 for d in ps3["fixed36_vs_unif_p32_u_hard"]["diffs"] if d >= 6) >= 6,
        "fixed36_minus_unif_p32_u_hard_p": ps3["fixed36_vs_unif_p32_u_hard"]["wilcoxon_p_gt"] <= 0.015625,
        "fixed36_minus_no_reuse_p32_u_hard": sum(1 for d in ps3["fixed36_vs_no_reuse_p32_u_hard"]["diffs"] if d >= 6) >= 6,
        "fixed36_minus_no_reuse_p32_u_hard_p": ps3["fixed36_vs_no_reuse_p32_u_hard"]["wilcoxon_p_gt"] <= 0.015625,
    }
    c_h3b = {
        "cont68_minus_fixed36_p25_32_beyond_sk7_gt_0": sum(1 for d in ps3["cont68_vs_fixed36_p25_32_beyond_sk7"]["diffs"] if d >= 1) >= 6,
        "cont68_minus_fixed36_p25_32_beyond_sk7_p": ps3["cont68_vs_fixed36_p25_32_beyond_sk7"]["wilcoxon_p_gt"] <= 0.015625,
        "cont68_minus_fixed36_mean_reuse_depth_gt_0": sum(1 for d in ps3["cont68_vs_fixed36_mean_reuse_depth"]["diffs"] if d >= 0.0001) >= 6,
        "cont68_minus_fixed36_mean_reuse_depth_p": ps3["cont68_vs_fixed36_mean_reuse_depth"]["wilcoxon_p_gt"] <= 0.015625,
    }

    # E4 verdicts
    fb = e4["e4a_online_law_feedback"]
    endo_fb = fb["arms"]["ENDO_LAW_FB"]
    all_fb = [r for lst in fb["arms"].values() for r in lst]
    e4_tol = int(reg_e4["e4a_online_feedback_config"]["budget_parity_tolerance"])
    c_h4a = {
        "endo_theory_sk_allocs_all_zero": all(r["final"]["theory_allocs"] == 0 for r in endo_fb),
        "endo_evals_saved_ge_100": sum(1 for r in endo_fb if r["final"]["online_law_evals_saved"] >= 100) >= 6,
        "endo_evals_saved_ge_50_all": sum(1 for r in endo_fb if r["final"]["online_law_evals_saved"] >= 50) >= 7,
        "indep_all_online_traces_not_proved": sum(r["online_trace_audit"]["refuted"] + r["online_trace_audit"]["invalid_evidence"] + r["online_trace_audit"]["unresolved"] for r in all_fb) == 0,
        "indep_all_online_bank_nf_mismatch": sum(r["online_trace_audit"]["bank_nf_mismatch"] for r in all_fb) == 0,
        "indep_all_online_prim_ks_violations": sum(r["online_trace_audit"]["prim_ks_violations"] for r in all_fb) == 0,
        "total_budget_gap_le_tol": all(v["max_gap"] <= e4_tol for v in fb["total_budget_gaps"].values()),
    }
    ps4a = fb["paired_stats"]
    c_h4b = {
        "endo_minus_batch_evals_saved_gt_0": sum(1 for d in ps4a["endo_vs_batch_evals_saved"]["diffs"] if d >= 1) >= 6,
        "endo_minus_batch_evals_saved_p": ps4a["endo_vs_batch_evals_saved"]["wilcoxon_p_gt"] <= 0.015625,
        "endo_minus_batch_u_hard_gt_0": sum(1 for d in ps4a["endo_vs_batch_u_hard"]["diffs"] if d >= 1) >= 6,
        "endo_minus_batch_u_hard_p": ps4a["endo_vs_batch_u_hard"]["wilcoxon_p_gt"] <= 0.015625,
    }
    ps4b = e4["e4b_matched_horizon_transfer"]["paired_stats"]
    c_h4c = {
        "h9_surv_minus_h9_unif_new_u_hard_gt_0": sum(1 for d in ps4b["h9_surv_vs_h9_unif_new_u_hard"]["diffs"] if d >= 1) >= 6,
        "h9_surv_minus_h9_unif_new_u_hard_p": ps4b["h9_surv_vs_h9_unif_new_u_hard"]["wilcoxon_p_gt"] <= 0.015625,
    }

    def pack(cdict):
        return {
            "verdict": "SUPPORTED" if all(cdict.values()) else "NOT_SUPPORTED",
            "passed": sum(1 for v in cdict.values() if v),
            "total": len(cdict),
            "criteria": cdict,
        }

    return {
        "H1a": pack(c_h1a),
        "H1b": pack(c_h1b),
        "H2a": pack(c_h2a),
        "H2b": pack(c_h2b),
        "H2c": pack(c_h2c),
        "H3a": pack(c_h3a),
        "H3b": pack(c_h3b),
        "H4a": pack(c_h4a),
        "H4b": pack(c_h4b),
        "H4c": pack(c_h4c),
    }


def _execute_once(scale):
    t_start = time.perf_counter()
    regs = {
        "E1": parse_strict_json((REG_DIR / "E1_VERIFIER_V1_2_AND_REAUDIT.json").read_text(encoding="utf-8")),
        "E2": parse_strict_json((REG_DIR / "E2_ENDOGENOUS_COLLISION_KNOWLEDGE.json").read_text(encoding="utf-8")),
        "E3": parse_strict_json((REG_DIR / "E3_EXTENDED_32P_SATURATION.json").read_text(encoding="utf-8")),
        "E4": parse_strict_json((REG_DIR / "E4_ONLINE_ENDOGENOUS_AND_TRANSFER.json").read_text(encoding="utf-8")),
    }
    limits = dict(DEFAULT_LIMITS)
    sk_panels = build_panels()[0]
    u_hard_typ = {k for k in sk_panels["u_hard"] if hm_infer_canon_key(k) is not None}
    u_hard_untyp = sk_panels["u_hard"] - u_hard_typ

    e1 = run_e1(regs["E1"], sk_panels, limits)
    e2, p8_libs = run_e2(regs["E2"], sk_panels, u_hard_typ, u_hard_untyp, limits, scale)
    e3 = run_e3(regs["E3"], regs["E2"], sk_panels, u_hard_typ, u_hard_untyp, limits, scale)
    e4 = run_e4(regs["E4"], p8_libs, sk_panels, u_hard_typ, u_hard_untyp, limits, scale)
    verdicts = evaluate_all_verdicts(regs, e1, e2, e3, e4)
    total_wall = round(time.perf_counter() - t_start, 4)

    reg_hashes = {fn: sha256_file(REG_DIR / fn) for fn in REGISTRY_FILES}
    code_hashes = {rel: sha256_file(REPO_ROOT / rel) for rel in CODE_FILES_TO_HASH}
    supp = sum(1 for v in verdicts.values() if v["verdict"] == "SUPPORTED")
    nots = len(verdicts) - supp
    summary = {
        "phase": "FKC-038",
        "core_version": CORE_VERSION,
        "scale": float(scale),
        "compute_mode": "CPU_ONLY_ZERO_GRADIENT",
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git": _git_info(),
        "registry_sha256": reg_hashes,
        "code_sha256": code_hashes,
        "panel_sizes": {
            "raw_sk_7": len(sk_panels["raw_sk_7"]),
            "u_core": len(sk_panels["u_core"]),
            "u_ext": len(sk_panels["u_ext"]),
            "u_hard": len(sk_panels["u_hard"]),
            "u_hard_typable": len(u_hard_typ),
            "u_hard_untypable": len(u_hard_untyp),
            "u5_a3": len(sk_panels["u5_a3"]),
        },
        "verdicts": verdicts,
        "tally": {"supported": supp, "not_supported": nots, "total": len(verdicts)},
        "clocks_sec": {
            "e1": e1["wall_sec"],
            "e2": e2["wall_sec"],
            "e3": e3["wall_sec"],
            "e4": e4["wall_sec"],
            "total": total_wall,
        },
    }
    return e1, e2, e3, e4, summary


def main():
    ap = argparse.ArgumentParser(description="FKC-038 confirmatory runner")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=str(FKC_DIR / "results"))
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    e1, e2, e3, e4, summary = _execute_once(args.scale)

    if args.replay:
        print("[REPLAY] Running second pass to assert clock-stripped byte-exact determinism...")
        r1, r2, r3, r4, _ = _execute_once(args.scale)
        for name, a, b in (("e1.json", e1, r1), ("e2.json", e2, r2), ("e3.json", e3, r3), ("e4.json", e4, r4)):
            sa = dumps_strict_json(strip_clocks(a), sort_keys=True, separators=(",", ":"))
            sb = dumps_strict_json(strip_clocks(b), sort_keys=True, separators=(",", ":"))
            if sa != sb:
                idx = next((i for i, (ca, cb) in enumerate(zip(sa, sb)) if ca != cb), min(len(sa), len(sb)))
                raise RuntimeError(
                    f"Replay mismatch on {name} at {idx}: A={sa[max(0,idx-40):idx+60]!r} vs B={sb[max(0,idx-40):idx+60]!r}"
                )
        print("[REPLAY] PASS: e1.json..e4.json clock-stripped byte-identical!")

    zip_path = out_dir / "run.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fn, obj in (("e1.json", e1), ("e2.json", e2), ("e3.json", e3), ("e4.json", e4)):
            zi = zipfile.ZipInfo(fn, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, (dumps_strict_json(obj, separators=(",", ":")) + "\n").encode("utf-8"))

    sum_path = out_dir / "summary.json"
    sum_path.write_bytes((dumps_strict_json(summary, indent=2) + "\n").encode("utf-8"))

    sha_lines = [
        f"{sha256_file(zip_path)}  run.zip",
        f"{sha256_file(sum_path)}  summary.json",
    ]
    (out_dir / "SHA256SUMS").write_bytes(("\n".join(sha_lines) + "\n").encode("utf-8"))

    print(f"\n[DONE] scale={args.scale} total_wall={summary['clocks_sec']['total']:.2f}s dirty={summary['git']['code_or_registry_dirty']}")
    print(f"[TALLY] {summary['tally']['supported']} SUPPORTED / {summary['tally']['not_supported']} NOT_SUPPORTED")
    for hid, hv in summary["verdicts"].items():
        print(f"  {hid}: {hv['verdict']} ({hv['passed']}/{hv['total']})")


if __name__ == "__main__":
    main()
