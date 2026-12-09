"""FKC-039 confirmatory runner — Continued Endogenous Knowledge Expansion (ProtoMindCore v1.3.0).

Pure {S, K} combinatory logic, CPU-only zero-gradient. Evaluator-only panels,
taxonomies, and reference labels live strictly here (never imported by protomind_core).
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
    PersistentEndoState,
    ProtoMindCore,
    VerifyCache,
    VerifyStatus,
    __version__ as CORE_VERSION,
    classify_law_weak_vs_ext,
    dumps_strict_json,
    expand_dag_to_sk,
    explain_ground_eq_with_traces,
    parse_strict_json,
    pat_has_primitive_ks,
    run_control_battery,
    verify_ipc_lemma_library,
    verify_open_equiv_db,
    verify_rewrite_trace,
    verify_sk_dag_nodes,
)
from protomind_core.core import build_rule_index
from protomind_core.sk_engine import DEFAULT_LIMITS, eval_demand as core_eval_demand, key_to_json
from protomind_core.verifier import DB_K, DB_S, db_normalize, db_to_level_key

from fkc031.sk_core import eval_demand as ref_fkc031_eval_demand
from fkc034.sk_core import build_panels
from fkc035.ipc_stack import hm_infer_canon_key

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FKC_DIR = REPO_ROOT / "fkc039"
REG_DIR = FKC_DIR / "registry"
CORE_DIR = REPO_ROOT / "protomind_core"

EXCLUDED_SEEDS = {38993, 39007}

CODE_FILES_TO_HASH = [
    "protomind_core/__init__.py",
    "protomind_core/__main__.py",
    "protomind_core/sk_engine.py",
    "protomind_core/verifier.py",
    "protomind_core/core.py",
    "fkc039/__init__.py",
    "fkc039/run.py",
    "fkc039/verify.py",
]

REGISTRY_FILES = [
    "E1_CORE_V1_3_INTEGRITY_AND_REAUDIT.json",
    "E2_CONTINUOUS_INCREMENTAL_ENDOGENOUS.json",
    "E3_KNOWLEDGE_FROM_KNOWLEDGE_AND_ONLINE.json",
    "E4_EXTENDED_64P_EXPANSION.json",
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
    "batch_probe_wall_sec",
    "batch_verify_wall_sec",
    "batch_weak_wall_sec",
    "batch_prune_wall_sec",
    "probe_wall_sec",
    "erase_lift_wall_sec",
    "law_lgg_wall_sec",
    "crit_pair_wall_sec",
    "state_serialize_wall_sec",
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


def sha256_json(obj):
    raw = dumps_strict_json(obj, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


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
    st = run_g([
        "status", "--porcelain", "--",
        "protomind_core", "fkc039/registry", "fkc039/__init__.py", "fkc039/run.py", "fkc039/verify.py",
    ])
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
    is_f = any(isinstance(a, float) or isinstance(b, float) for a, b in zip(xs, ys))
    diffs = [round(a - b, 6) if is_f else (a - b) for a, b in zip(xs, ys)]
    return {
        "label": label,
        "diffs": diffs,
        "median_diff": round(statistics.median(diffs), 6) if is_f else statistics.median(diffs),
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
        st, nf = db_normalize(_sk_to_db(sk), max_steps=12000, max_depth=512, max_ops=8000000)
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
        sigs.add((
            b["arity"], b["inner_lam_depth"], b["linear_bci"], b["relevant"],
            b["erasing"], b["duplicating"], b["permuting"], b["higher_order"],
        ))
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


def _format_pat(p):
    if isinstance(p, int):
        return f"L{p}"
    if isinstance(p, list) and p[0] == "V":
        return f"x{p[1]}"
    return f"({_format_pat(p[0])} {_format_pat(p[1])})"


def _enum_sk_trees(n_leaves):
    if n_leaves == 1:
        yield "K"
        yield "S"
        return
    for left_n in range(1, n_leaves):
        for lt in _enum_sk_trees(left_n):
            for rt in _enum_sk_trees(n_leaves - left_n):
                yield (lt, rt)


def run_engine_equivalence(sk_panels, limits, derived_cases=500, rng_seed=39901):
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

    rng = random.Random(rng_seed)
    c_tmp = ProtoMindCore(CoreConfig(
        seed=rng_seed, periods=3, allocs_per_period=12000, tool_add_schedule=[6, 4, 0], limits=dict(limits),
    ))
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


def run_mechanical_accounting_probes(limits, rng_seed=39902):
    """Run m-A delta-counter injection probe and D2 batch discover_laws verifier ops probe."""
    cfg = CoreConfig(
        seed=rng_seed,
        periods=4,
        horizon=9,
        policy_mode="survival",
        policy_retain=True,
        extract_mode="compact_rel",
        allocs_per_period=10000,
        max_consec_cached_eps=5000,
        tool_add_schedule=[4, 4, 2, 2],
        limits=dict(limits),
    )
    core = ProtoMindCore(cfg)
    core.run_all_periods()

    norm = core.extract_endogenous_knowledge(
        max_tree_leaves=7, max_pat_size=11, verify_ground_sample_count=20, classify_weak=False,
    )
    inj_alloc = 137
    inj_evals = 11

    def _inject(c):
        c.exec_allocs += inj_alloc
        c.unique_eval_calls += inj_evals

    inj = core.extract_endogenous_knowledge(
        max_tree_leaves=7, max_pat_size=11, verify_ground_sample_count=20, classify_weak=False,
        _debug_hook=_inject,
    )
    core.exec_allocs -= inj_alloc
    core.unique_eval_calls -= inj_evals

    ma_ok = (
        norm["cost_ledger"]["sk_eval_allocs"] == 0
        and norm["cost_ledger"]["sk_unique_evals_delta"] == 0
        and inj["cost_ledger"]["sk_eval_allocs"] == inj_alloc
        and inj["cost_ledger"]["sk_unique_evals_delta"] == inj_evals
    )

    dl = core.discover_laws(rng_seed=rng_seed, max_tools_2var=8, max_tools_3var=4)
    cl = dl["cost_ledger"]
    c_led = core.cost_ledger()
    d2_ok = (
        cl["verifier_calls_total"] > 0
        and cl["verifier_db_steps_total"] > 0
        and cl["verifier_db_ops_total"] > 0
        and cl["theory_allocs"] > 0
        and cl["representation_json_bytes"] > 0
        and c_led["batch_verifier_calls"] == cl["verifier_calls_total"]
        and c_led["batch_verifier_db_steps"] == cl["verifier_db_steps_total"]
        and c_led["batch_verifier_db_ops"] == cl["verifier_db_ops_total"]
    )
    return {
        "m_a_probe": {
            "normal_sk_eval_allocs": norm["cost_ledger"]["sk_eval_allocs"],
            "normal_sk_unique_evals_delta": norm["cost_ledger"]["sk_unique_evals_delta"],
            "injected_allocs": inj_alloc,
            "injected_unique_evals": inj_evals,
            "observed_sk_eval_allocs": inj["cost_ledger"]["sk_eval_allocs"],
            "observed_sk_unique_evals_delta": inj["cost_ledger"]["sk_unique_evals_delta"],
            "passed": ma_ok,
        },
        "d2_probe": {
            "batch_cost_ledger": cl,
            "core_ledger_batch_calls": c_led["batch_verifier_calls"],
            "core_ledger_batch_db_steps": c_led["batch_verifier_db_steps"],
            "core_ledger_batch_db_ops": c_led["batch_verifier_db_ops"],
            "passed": d2_ok,
        },
    }


def _indep_ground_sub_audit(
    core,
    laws,
    tool_eids,
    n_samples,
    rng_seed,
    dag_max_steps=8000,
    dag_max_depth=512,
    dag_max_ops=8000000,
    law_max_steps=6000,
    law_max_depth=512,
    law_max_ops=500000,
):
    """Independent verifier ground-sub audit with configurable D1 budgets & archive payload."""
    if not laws or n_samples <= 0:
        return {
            "n_samples": 0,
            "proved": 0, "refuted": 0, "invalid_evidence": 0, "unresolved": 0,
            "dag_refuted": 0, "dag_invalid": 0, "dag_unresolved": 0,
            "verification_budget": {
                "dag_max_steps": int(dag_max_steps),
                "dag_max_depth": int(dag_max_depth),
                "dag_max_ops": int(dag_max_ops),
                "law_max_steps": int(law_max_steps),
                "law_max_depth": int(law_max_depth),
                "law_max_ops": int(law_max_ops),
            },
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
    db_map, dag_ref, dag_inv, dag_unr = verify_sk_dag_nodes(
        dag, max_steps=int(dag_max_steps), max_depth=int(dag_max_depth), max_ops=int(dag_max_ops),
    )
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
        st, rsn = verify_open_equiv_db(
            gl, gr, env_db,
            max_steps=int(law_max_steps),
            max_depth=int(law_max_depth),
            max_ops=int(law_max_ops),
        )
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
        "verification_budget": {
            "dag_max_steps": int(dag_max_steps),
            "dag_max_depth": int(dag_max_depth),
            "dag_max_ops": int(dag_max_ops),
            "law_max_steps": int(law_max_steps),
            "law_max_depth": int(law_max_depth),
            "law_max_ops": int(law_max_ops),
        },
        "audit_dag": dag,
        "samples": samples,
    }


def _scale_schedule(sched, scale):
    if scale >= 1.0:
        return list(sched)
    out = []
    for x in sched:
        if x <= 0:
            out.append(0)
        else:
            out.append(max(1, int(round(x * max(0.35, scale)))))
    return out


def _ckpt_digest_no_clock(core):
    return sha256_json(strip_clocks(core.checkpoint()))


def _build_knowledge_catalog(core, laws_2a, laws_2b, k2_2a=None, k2_2b=None, sk_panels=None, u_hard_typ=None):
    """Build human-readable EVALUATOR_ONLY catalog of promoted tools and exemplar verified laws."""
    tools = []
    for ti, eid in enumerate(core.promoted_tool_eids):
        k = core.id_key[eid]
        meta = core.promoted_meta[ti] if ti < len(core.promoted_meta) else {}
        tools.append({
            "label": f"L{ti}",
            "eid": int(eid),
            "period_added": int(meta.get("period_added", 0)),
            "dl": int(core.id_dl[eid]),
            "prim_leaves": int(core.id_leaves[eid]),
            "reuse_depth": int(meta.get("reuse_depth", 0)),
            "lambda": _format_canon_lambda(k),
            "classic_ref": CLASSIC_REF_MAP.get(k),
            "typable_hm": (hm_infer_canon_key(k) is not None),
            "beyond_sk7": (k not in sk_panels["raw_sk_7"]) if sk_panels else None,
            "in_u_hard": (k in sk_panels["u_hard"]) if sk_panels else None,
        })

    def _fmt_law(d):
        return {
            "eq": f"{_format_pat(d['lhs'])} = {_format_pat(d['rhs'])}",
            "nvars": int(d["nvars"]),
            "source": d.get("source"),
            "tier": d.get("tier"),
            "weak_class": d.get("weak_class"),
            "uses_tier2b_parent": d.get("uses_tier2b_parent"),
            "support_count": d.get("support_count"),
            "lhs_size": int(d["lhs_size"]),
            "rhs_size": int(d["rhs_size"]),
        }

    k2_all = list(k2_2a or []) + list(k2_2b or [])
    k2_mv = sorted([d for d in k2_all if d["nvars"] >= 2], key=lambda x: (-x["nvars"], x["lhs_size"], x["rhs_size"]))
    return {
        "n_tools": len(tools),
        "tools": tools,
        "sample_tier2a": [_fmt_law(d) for d in laws_2a[:20]],
        "sample_tier2b": [_fmt_law(d) for d in laws_2b[:20]],
        "sample_k2_top": [_fmt_law(d) for d in k2_all[:20]],
        "sample_k2_multivar": [_fmt_law(d) for d in k2_mv[:20]],
    }


def _audit_online_traces_full(core, promoted_dag, max_depth=512):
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
    dm, _, _, _ = verify_sk_dag_nodes(bank_dag, max_steps=8000, max_depth=int(max_depth))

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

    vcache = VerifyCache()
    sp = sr = si = su = sw = se = 0
    bn_p = bn_m = bn_u = 0
    for tr in trs:
        laws, nt, ldb, lsk = snap_envs[tr["snapshot_idx"]]
        st_s, rsn_s, _ = verify_rewrite_trace(
            tr["orig"], tr["rewritten"], tr["trace"], laws, nt,
            lemma_db=ldb, lemma_sk=lsk,
            max_law_depth=int(max_depth),
            cache=vcache,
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
        fi, ai, re_ = int(tr["fi"]), int(tr["ai"]), int(tr["resolved_eid"])
        if fi in dm and ai in dm and re_ in dm:
            st_b, nf_b = db_normalize(("a", dm[fi], dm[ai]), max_steps=6000, max_depth=int(max_depth), max_ops=500000)
            if st_b == VerifyStatus.PROVED:
                if nf_b == dm[re_]:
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


def _verify_laws_strict(laws, lemma_db, tool_eids, max_steps=8000, max_depth=512, max_ops=8000000):
    proved = not_proved = ks_viols = 0
    for lw in laws:
        if pat_has_primitive_ks(lw["lhs"], tool_eids) or pat_has_primitive_ks(lw["rhs"], tool_eids):
            ks_viols += 1
        st, _ = verify_open_equiv_db(
            lw["lhs"], lw["rhs"], lemma_db,
            max_steps=int(max_steps), max_depth=int(max_depth), max_ops=int(max_ops),
        )
        if st == VerifyStatus.PROVED:
            proved += 1
        else:
            not_proved += 1
    return proved, not_proved, ks_viols


def run_e1(reg_e1, sk_panels, limits):
    t0 = time.perf_counter()
    print("[E1] Checking isolation, 32-control battery, engine equivalence, m7 round-trip, m-A/D2 probes, and FKC-038/037/036 re-audits...")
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
    probes = run_mechanical_accounting_probes(limits, rng_seed=39902)

    bud = reg_e1["default_verification_budget"]
    d_steps = int(bud["max_steps"])
    d_depth = int(bud["max_depth"])
    d_ops = int(bud["max_ops"])

    # 1. Read-only re-audit of frozen FKC-038 archive
    p38 = REPO_ROOT / reg_e1["fkc038_archive_path_readonly"]
    exp38 = reg_e1["fkc038_archive_sha256"]
    sha38_before = sha256_file(p38)
    with zipfile.ZipFile(p38, "r") as zf:
        f38_e2 = parse_strict_json(zf.read("e2.json"))
        f38_e3 = parse_strict_json(zf.read("e3.json"))
        f38_e4 = parse_strict_json(zf.read("e4.json"))

    d38_p = d38_r = d38_i = d38_u = 0
    e2_38_dm = {}
    e3_38_dm = {}
    for tag, arms_dict in (
        ("E2", f38_e2["arms"]),
        ("E3", f38_e3["arms"]),
        ("E4a", f38_e4["e4a_online_law_feedback"]["arms"]),
    ):
        for aname, lst in arms_dict.items():
            for rec in lst:
                pdag = rec["promoted_dag"]
                dm, rf, iv, un = verify_sk_dag_nodes(pdag, max_steps=d_steps, max_depth=d_depth, max_ops=d_ops)
                d38_p += sum(1 for k in pdag if int(k) in dm)
                d38_r += len(rf)
                d38_i += len(iv)
                d38_u += len(un)
                if tag == "E2":
                    e2_38_dm[(aname, rec["seed"])] = dm
                elif tag == "E3":
                    e3_38_dm[(aname, rec["seed"])] = dm
                udag = rec["u_hard_dag"]
                dm2, rf2, iv2, un2 = verify_sk_dag_nodes(udag, max_steps=d_steps, max_depth=d_depth, max_ops=d_ops)
                d38_p += sum(1 for k in udag if int(k) in dm2)
                d38_r += len(rf2)
                d38_i += len(iv2)
                d38_u += len(un2)

    l38_e2_p = l38_e3_p = l38_bad = l38_ks = 0
    for aname, snap_d in f38_e2["endogenous_snapshots"].items():
        for er in snap_d["p16"]:
            dm = e2_38_dm[(aname, er["seed"])]
            teids = er["tool_eids"]
            ldb = [dm[e] for e in teids]
            all_u = er["tier2a_reducing_min"] + er["tier2b_balanced_min"]
            pr, np_, ks = _verify_laws_strict(all_u, ldb, teids, max_steps=d_steps, max_depth=d_depth, max_ops=d_ops)
            l38_e2_p += pr
            l38_bad += np_
            l38_ks += ks

    for aname, lst in f38_e3["endogenous_p32_laws"].items():
        for lr in lst:
            dm = e3_38_dm[(aname, lr["seed"])]
            teids = lr["tool_eids"]
            ldb = [dm[e] for e in teids]
            all_u = lr["tier2a_reducing_min"] + lr["tier2b_balanced_min"]
            pr, np_, ks = _verify_laws_strict(all_u, ldb, teids, max_steps=d_steps, max_depth=d_depth, max_ops=d_ops)
            l38_e3_p += pr
            l38_bad += np_
            l38_ks += ks

    shared_vc38 = VerifyCache()
    t38_p = t38_r = t38_i = t38_u = t38_weak = t38_eta = 0
    for aname, lst in f38_e4["e4a_online_law_feedback"]["arms"].items():
        for rec in lst:
            trs = rec["online_trace_records"]
            if not trs:
                continue
            dag = rec["promoted_dag"]
            dm, _, _, _ = verify_sk_dag_nodes(dag, max_steps=d_steps, max_depth=d_depth, max_ops=d_ops)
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
                    max_law_steps=d_steps, max_law_depth=d_depth, max_law_ops=d_ops,
                    cache=shared_vc38,
                )
                if st_s == VerifyStatus.PROVED:
                    t38_p += 1
                    if rsn_s == "proved_structural_weak":
                        t38_weak += 1
                    else:
                        t38_eta += 1
                elif st_s == VerifyStatus.REFUTED:
                    t38_r += 1
                elif st_s == VerifyStatus.INVALID_EVIDENCE:
                    t38_i += 1
                else:
                    t38_u += 1

    # D1 diagnostic check on frozen FKC-038 seed 38039 (CONT68_H9_SURV) — strictly diagnostic!
    d1_cfg = reg_e1["historical_separate_reaudit"]["fkc038_d1_diagnostic_node"]
    g38_diag = [
        g for g in f38_e3["ground_sub_audits_p32"][d1_cfg["arm"]]
        if g["seed"] == int(d1_cfg["seed"])
    ][0]
    lo_d = int(d1_cfg["low_max_depth"])
    hi_d = int(d1_cfg["high_max_depth"])
    dm_lo, rf_lo, iv_lo, un_lo = verify_sk_dag_nodes(g38_diag["audit_dag"], max_steps=d_steps, max_depth=lo_d, max_ops=d_ops)
    dm_hi, rf_hi, iv_hi, un_hi = verify_sk_dag_nodes(g38_diag["audit_dag"], max_steps=d_steps, max_depth=hi_d, max_ops=d_ops)
    sha38_after = sha256_file(p38)

    # 2. Read-only re-audit of frozen FKC-037 archive
    p37 = REPO_ROOT / reg_e1["fkc037_archive_path_readonly"]
    exp37 = reg_e1["fkc037_archive_sha256"]
    sha37_before = sha256_file(p37)
    d37_p = d37_r = d37_i = d37_u = 0
    l37_p = l37_r = l37_i = l37_u = l37_ks = 0
    t37_p = t37_r = t37_i = t37_u = 0
    with zipfile.ZipFile(p37, "r") as zf:
        f37_e2 = parse_strict_json(zf.read("e2.json"))
        f37_e3 = parse_strict_json(zf.read("e3.json"))
        f37_e4 = parse_strict_json(zf.read("e4.json"))

    e3_37_dm = {}
    for tag, arms_dict in (
        ("E2", f37_e2["arms"]),
        ("E3", f37_e3["arms"]),
        ("E4", f37_e4["online_law_feedback"]["arms"]),
    ):
        for aname, lst in arms_dict.items():
            for rec in lst:
                dm, rf, iv, un = verify_sk_dag_nodes(rec["promoted_dag"], max_steps=d_steps, max_depth=d_depth, max_ops=d_ops)
                d37_p += max(0, len(dm) - 2)
                d37_r += len(rf)
                d37_i += len(iv)
                d37_u += len(un)
                if tag == "E3":
                    e3_37_dm[(aname, rec["seed"])] = dm
                dm2, rf2, iv2, un2 = verify_sk_dag_nodes(rec["u_hard_dag"], max_steps=d_steps, max_depth=d_depth, max_ops=d_ops)
                d37_p += max(0, len(dm2) - 2)
                d37_r += len(rf2)
                d37_i += len(iv2)
                d37_u += len(un2)

    for arm, snaps in f37_e3["laws"].items():
        for skey in ("p8", "p16"):
            for lr in snaps.get(skey, []):
                dm = e3_37_dm[(arm, lr["seed"])]
                teids = lr["tool_eids"]
                ldb = [dm[e] for e in teids]
                for lw in lr["t_min_laws"]:
                    if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                        l37_ks += 1
                    st, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=d_steps, max_depth=d_depth, max_ops=d_ops)
                    if st == VerifyStatus.PROVED:
                        l37_p += 1
                    elif st == VerifyStatus.REFUTED:
                        l37_r += 1
                    elif st == VerifyStatus.INVALID_EVIDENCE:
                        l37_i += 1
                    else:
                        l37_u += 1

    shared_vc37 = VerifyCache()
    for aname, lst in f37_e4["online_law_feedback"]["arms"].items():
        for rec in lst:
            trs = rec["online_trace_records"]
            if not trs:
                continue
            dag = rec["promoted_dag"]
            dm, _, _, _ = verify_sk_dag_nodes(dag, max_steps=d_steps, max_depth=d_depth, max_ops=d_ops)
            snap_envs = []
            for snap in rec["online_law_snapshots"]:
                teids = snap["tool_eids"]
                ldb = [dm[e] for e in teids]
                lsk = expand_dag_to_sk(dag, teids, max_leaves=4096)
                snap_envs.append((snap["laws"], len(teids), ldb, lsk))
            for tr in trs:
                laws, nt, ldb, lsk = snap_envs[tr["snapshot_idx"]]
                st_s, _, _ = verify_rewrite_trace(
                    tr["orig"], tr["rewritten"], tr["trace"], laws, nt,
                    lemma_db=ldb, lemma_sk=lsk,
                    max_law_steps=d_steps, max_law_depth=d_depth, max_law_ops=d_ops,
                    cache=shared_vc37,
                )
                if st_s == VerifyStatus.PROVED:
                    t37_p += 1
                elif st_s == VerifyStatus.REFUTED:
                    t37_r += 1
                elif st_s == VerifyStatus.INVALID_EVIDENCE:
                    t37_i += 1
                else:
                    t37_u += 1
    sha37_after = sha256_file(p37)

    # 3. Read-only re-audit of frozen FKC-036 IPC(->) library (separate foundation)
    p36 = REPO_ROOT / reg_e1["fkc036_archive_path_readonly"]
    exp36 = reg_e1["fkc036_archive_sha256"]
    sha36_before = sha256_file(p36)
    ipc_p = ipc_r = ipc_i = ipc_u = ipc_strict_p = 0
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
    print(
        f"[E1] Done in {dt:.2f}s | eq_mis={eq['total_mismatches']} m7_fail={m7_rt['failures']} "
        f"mA={probes['m_a_probe']['passed']} D2={probes['d2_probe']['passed']} "
        f"fkc38_dag={d38_p} l2={l38_e2_p} l3={l38_e3_p} tr={t38_p} "
        f"fkc37_dag={d37_p} laws={l37_p} tr={t37_p} ipc={ipc_p}"
    )
    return {
        "study_id": reg_e1["study_id"],
        "core_version": CORE_VERSION,
        "retroactive_verdict_disclaimer": reg_e1["retroactive_verdict_disclaimer"],
        "isolation": {
            "core_fkc_import_violations": fkc_viols,
            "verifier_imports": sorted(set(ver_imports)),
            "verifier_non_stdlib_imports": ver_bad,
            "lazy_import_keeps_core_unloaded": lazy_ok,
        },
        "control_battery": bat,
        "engine_equivalence": eq,
        "m7_inner_lambda_roundtrip": m7_rt,
        "mechanical_accounting_probes": probes,
        "fkc038_reaudit": {
            "sha256_before": sha38_before,
            "sha256_after": sha38_after,
            "expected_sha256": exp38,
            "sha256_intact": (sha38_before == exp38 and sha38_after == exp38),
            "dag_nodes": {"proved": d38_p, "refuted": d38_r, "invalid_evidence": d38_i, "unresolved": d38_u},
            "e2_p16_laws_proved": l38_e2_p,
            "e3_p32_laws_proved": l38_e3_p,
            "laws_not_proved": l38_bad,
            "laws_prim_ks_violations": l38_ks,
            "e4_online_traces": {
                "proved": t38_p, "refuted": t38_r, "invalid_evidence": t38_i, "unresolved": t38_u,
                "weak_beta": t38_weak, "beta_eta": t38_eta,
            },
            "d1_diagnostic_node": {
                "seed": int(d1_cfg["seed"]),
                "arm": d1_cfg["arm"],
                "parent_eid": int(d1_cfg["parent_eid"]),
                "child_eid": int(d1_cfg["child_eid"]),
                "low_max_depth": lo_d,
                "low_proved": len(dm_lo),
                "low_unresolved": [[int(x[0]), x[1]] for x in un_lo],
                "high_max_depth": hi_d,
                "high_proved": len(dm_hi),
                "high_refuted": len(rf_hi),
                "high_invalid": len(iv_hi),
                "high_unresolved": [[int(x[0]), x[1]] for x in un_hi],
                "note": "Diagnostic only; FKC-038 official H3a = NOT_SUPPORTED remains frozen.",
            },
        },
        "fkc037_reaudit": {
            "sha256_before": sha37_before,
            "sha256_after": sha37_after,
            "expected_sha256": exp37,
            "sha256_intact": (sha37_before == exp37 and sha37_after == exp37),
            "dag_nodes": {"proved": d37_p, "refuted": d37_r, "invalid_evidence": d37_i, "unresolved": d37_u},
            "e3_laws": {
                "proved": l37_p, "refuted": l37_r, "invalid_evidence": l37_i, "unresolved": l37_u,
                "prim_ks_violations": l37_ks,
            },
            "e4_online_traces": {"proved": t37_p, "refuted": t37_r, "invalid_evidence": t37_i, "unresolved": t37_u},
            "all_artifacts_not_proved": int(d37_r + d37_i + d37_u + l37_r + l37_i + l37_u + t37_r + t37_i + t37_u),
        },
        "fkc036_ipc_reaudit": {
            "sha256_before": sha36_before,
            "sha256_after": sha36_after,
            "expected_sha256": exp36,
            "sha256_intact": (sha36_before == exp36 and sha36_after == exp36),
            "ipc_lemmas": {
                "proved": ipc_p, "proved_strict_principal": ipc_strict_p,
                "refuted": ipc_r, "invalid_evidence": ipc_i, "unresolved": ipc_u,
            },
        },
        "wall_sec": dt,
    }


def _strip_endo_snap_for_archive(res, keep_laws=False):
    out = {k: v for k, v in res.items() if k not in ("tier1_ground_eqs", "tier2a_reducing_min", "tier2b_balanced_min")}
    if keep_laws:
        out["tier2a_reducing_min"] = res["tier2a_reducing_min"]
        out["tier2b_balanced_min"] = res["tier2b_balanced_min"]
    return out


def run_e2(reg_e2, sk_panels, u_hard_typ, u_hard_untyp, limits, scale):
    t0 = time.perf_counter()
    seeds = [int(s) for s in reg_e2["seeds"]]
    assert not (set(seeds) & EXCLUDED_SEEDS), "Excluded pilot seed in E2!"
    rc = reg_e2["run_config"]
    ec = reg_e2["extraction_config"]
    periods = int(rc["periods"])
    snaps = [int(x) for x in rc["snapshots"]]
    snap_set = set(snaps)
    alloc_p = int(rc["allocs_per_period"]) if scale >= 1.0 else max(4800, int(round(rc["allocs_per_period"] * scale)))
    stall = int(rc["max_consec_cached_eps"]) if scale >= 1.0 else max(500, int(round(rc["max_consec_cached_eps"] * scale)))
    gs_sample = int(ec["verify_ground_sample_count"]) if scale >= 1.0 else 40
    gs_audit_n = int(ec["indep_ground_sub_audit_per_seed_p16"]) if scale >= 1.0 else 10
    sched = _scale_schedule(rc["tool_add_schedule"], scale)

    print(f"[E2] Running {len(reg_e2['arms'])} arms x {len(seeds)} seeds ({periods}p, snaps={snaps}, alloc_p={alloc_p})...")
    arms_out = {a["name"]: [] for a in reg_e2["arms"]}
    snapshots_out = {
        a["name"]: {m: {f"p{p}": [] for p in snaps} for m in ("FULL_REBUILD", "PERSISTENT_PROPAGATED", "NAIVE_NEW_ONLY")}
        for a in reg_e2["arms"]
    }
    tier1_parity_out = {a["name"]: [] for a in reg_e2["arms"]}
    cum_metrics_out = {a["name"]: [] for a in reg_e2["arms"]}
    gs_audits_p16 = {a["name"]: {"FULL_REBUILD": [], "PERSISTENT_PROPAGATED": []} for a in reg_e2["arms"]}
    frozen_p16_states = {a["name"]: {} for a in reg_e2["arms"]}

    ckpt_cfg = reg_e2["persistent_state_checkpoint_parity"]
    ckpt_seed = int(ckpt_cfg["seed"])
    ckpt_arm = ckpt_cfg["arm"]
    ckpt_reloads = set(int(x) for x in ckpt_cfg["reload_after_snapshots"])
    pers_rt_result = None

    for arm in reg_e2["arms"]:
        aname = arm["name"]
        for s in seeds:
            cfg = CoreConfig(
                seed=s,
                periods=periods,
                horizon=int(rc["horizon"]),
                allocs_per_period=alloc_p,
                max_consec_cached_eps=stall,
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
            ps_kwargs = dict(
                max_tree_leaves=int(ec["max_tree_leaves"]),
                max_pat_size=int(ec["max_pat_size"]),
                min_shared_support=int(ec["min_shared_support"]),
                min_erase_support=int(ec["min_erase_support"]),
                lgg_bucket_cap=int(ec["lgg_bucket_cap"]),
                min_lgg_support=int(ec["min_lgg_support"]),
                max_lift_vars=int(ec["max_lift_vars"]),
                verify_max_steps=int(ec["verify_max_steps"]),
                verify_max_depth=int(ec["verify_max_depth"]),
                verify_max_ops=int(ec["verify_max_ops"]),
                subsumption_max_steps=int(ec["subsumption_max_steps"]),
            )
            ps = PersistentEndoState(propagate_old_edges=True, **ps_kwargs)
            ns = PersistentEndoState(propagate_old_edges=False, **ps_kwargs)
            ps_reloaded = PersistentEndoState(propagate_old_edges=True, **ps_kwargs) if (aname == ckpt_arm and s == ckpt_seed) else None

            full_ops_cum = pers_ops_cum = naive_ops_cum = 0
            full_wall_cum = pers_wall_cum = naive_wall_cum = 0.0
            full_calls_cum = pers_calls_cum = naive_calls_cum = 0
            cum_retro_8_12_16 = 0
            p16_retro = 0
            p16_full_res = p16_pers_res = p16_naive_res = None
            p16_t1_sorted = None
            seed_parity_snaps = {}
            rt_snap_matches = {}

            for p in range(1, periods + 1):
                core.step_period()
                if p in snap_set:
                    fr = core.extract_endogenous_knowledge(
                        max_tree_leaves=int(ec["max_tree_leaves"]),
                        max_pat_size=int(ec["max_pat_size"]),
                        min_shared_support=int(ec["min_shared_support"]),
                        min_erase_support=int(ec["min_erase_support"]),
                        lgg_bucket_cap=int(ec["lgg_bucket_cap"]),
                        min_lgg_support=int(ec["min_lgg_support"]),
                        max_lift_vars=int(ec["max_lift_vars"]),
                        verify_max_steps=int(ec["verify_max_steps"]),
                        verify_max_depth=int(ec["verify_max_depth"]),
                        verify_max_ops=int(ec["verify_max_ops"]),
                        subsumption_max_steps=int(ec["subsumption_max_steps"]),
                        verify_direct_mult_all=bool(ec["verify_direct_mult_all"]),
                        verify_ground_sample_count=gs_sample,
                        classify_weak=True,
                        accumulate_ledger=False,
                        include_ground_eqs=True,
                    )
                    pr = ps.update(
                        core,
                        verify_direct_mult_all=bool(ec["verify_direct_mult_all"]),
                        verify_ground_sample_count=gs_sample,
                        classify_weak=True,
                        accumulate_ledger=False,
                        measure_state_bytes=True,
                    )
                    nr = ns.update(
                        core,
                        verify_direct_mult_all=bool(ec["verify_direct_mult_all"]),
                        verify_ground_sample_count=gs_sample,
                        classify_weak=True,
                        accumulate_ledger=False,
                        measure_state_bytes=False,
                    )
                    if ps_reloaded is not None:
                        pr_rt = ps_reloaded.update(
                            core,
                            verify_direct_mult_all=bool(ec["verify_direct_mult_all"]),
                            verify_ground_sample_count=gs_sample,
                            classify_weak=True,
                            accumulate_ledger=False,
                            measure_state_bytes=False,
                        )
                        d_unint = sha256_json(strip_clocks(ps.to_dict()))
                        d_rel = sha256_json(strip_clocks(ps_reloaded.to_dict()))
                        r_unint = sha256_json(strip_clocks({k: v for k, v in pr.items() if k != "cost_ledger"}))
                        r_rel = sha256_json(strip_clocks({k: v for k, v in pr_rt.items() if k != "cost_ledger"}))
                        rt_snap_matches[f"p{p}"] = {
                            "state_sha256_match": (d_unint == d_rel),
                            "result_sha256_match": (r_unint == r_rel),
                            "state_sha256": d_unint,
                        }
                        if p in ckpt_reloads:
                            raw_s = dumps_strict_json(ps_reloaded.to_dict(), separators=(",", ":"))
                            ps_reloaded = PersistentEndoState.from_dict(parse_strict_json(raw_s))

                    f_t1 = fr["tier1_ground_eqs"]
                    p_t1 = [[l, r] for l, r in ps.active_tier1_sorted()]
                    n_t1 = [[l, r] for l, r in ns.active_tier1_sorted()]
                    f_sha = sha256_json(f_t1)
                    p_sha = sha256_json(p_t1)
                    n_sha = sha256_json(n_t1)
                    exact_eq = (f_t1 == p_t1 and f_sha == p_sha)
                    seed_parity_snaps[f"p{p}"] = {
                        "full_count": len(f_t1),
                        "pers_count": len(p_t1),
                        "naive_count": len(n_t1),
                        "full_sha256": f_sha,
                        "pers_sha256": p_sha,
                        "naive_sha256": n_sha,
                        "exact_parity": exact_eq,
                    }

                    keep = (p == periods)
                    sf = _strip_endo_snap_for_archive(fr, keep_laws=keep)
                    sf["seed"] = s
                    sf["tier1_ground_eqs_sha256"] = f_sha
                    sp = _strip_endo_snap_for_archive(pr, keep_laws=keep)
                    sp["seed"] = s
                    sp["tier1_ground_eqs_sha256"] = p_sha
                    sn = _strip_endo_snap_for_archive(nr, keep_laws=False)
                    sn["seed"] = s
                    sn["tier1_ground_eqs_sha256"] = n_sha

                    snapshots_out[aname]["FULL_REBUILD"][f"p{p}"].append(sf)
                    snapshots_out[aname]["PERSISTENT_PROPAGATED"][f"p{p}"].append(sp)
                    snapshots_out[aname]["NAIVE_NEW_ONLY"][f"p{p}"].append(sn)

                    full_ops_cum += int(fr["cost_ledger"]["verifier_db_ops_total"])
                    pers_ops_cum += int(pr["cost_ledger"]["verifier_db_ops_total"])
                    naive_ops_cum += int(nr["cost_ledger"]["verifier_db_ops_total"])
                    full_calls_cum += int(fr["cost_ledger"]["verifier_calls_total"])
                    pers_calls_cum += int(pr["cost_ledger"]["verifier_calls_total"])
                    naive_calls_cum += int(nr["cost_ledger"]["verifier_calls_total"])
                    full_wall_cum += float(fr["cost_ledger"]["total_wall_sec"])
                    pers_wall_cum += float(pr["cost_ledger"]["total_wall_sec"])
                    naive_wall_cum += float(nr["cost_ledger"]["total_wall_sec"])
                    if p >= 8:
                        cum_retro_8_12_16 += int(pr["tier1_provenance"]["retroactive_old_experience"])
                    if p == periods:
                        p16_retro = int(pr["tier1_provenance"]["retroactive_old_experience"])
                        p16_full_res = fr
                        p16_pers_res = pr
                        p16_naive_res = nr
                        p16_t1_sorted = f_t1

            if ps_reloaded is not None:
                all_rt_ok = all(v["state_sha256_match"] and v["result_sha256_match"] for v in rt_snap_matches.values())
                pers_rt_result = {
                    "seed": ckpt_seed,
                    "arm": ckpt_arm,
                    "reload_after_snapshots": sorted(ckpt_reloads),
                    "snapshots": rt_snap_matches,
                    "exact_parity": all_rt_ok,
                }

            tier1_parity_out[aname].append({"seed": s, "snapshots": seed_parity_snaps})
            ops_saved_ratio = (full_ops_cum - pers_ops_cum) / full_ops_cum if full_ops_cum > 0 else 0.0
            wall_saved_ratio = (full_wall_cum - pers_wall_cum) / full_wall_cum if full_wall_cum > 0 else 0.0
            p16_law_ratio = (
                p16_pers_res["universal_min_total"] / p16_full_res["universal_min_total"]
                if p16_full_res["universal_min_total"] > 0 else 1.0
            )
            cum_metrics_out[aname].append({
                "seed": s,
                "full_db_ops_cum": full_ops_cum,
                "pers_db_ops_cum": pers_ops_cum,
                "naive_db_ops_cum": naive_ops_cum,
                "db_ops_saved_ratio": round(ops_saved_ratio, 6),
                "full_calls_cum": full_calls_cum,
                "pers_calls_cum": pers_calls_cum,
                "naive_calls_cum": naive_calls_cum,
                "full_wall_cum": round(full_wall_cum, 4),
                "pers_wall_cum": round(pers_wall_cum, 4),
                "naive_wall_cum": round(naive_wall_cum, 4),
                "wall_saved_ratio": round(wall_saved_ratio, 6),
                "p16_full_universal_min": int(p16_full_res["universal_min_total"]),
                "p16_pers_universal_min": int(p16_pers_res["universal_min_total"]),
                "p16_naive_universal_min": int(p16_naive_res["universal_min_total"]),
                "p16_pers_over_full_law_ratio": round(p16_law_ratio, 6),
                "p16_pers_state_json_bytes": int(p16_pers_res["cost_ledger"]["persistent_state_json_bytes"]),
                "cum_retro_old_only_p8_p12_p16": int(cum_retro_8_12_16),
                "p12_to_p16_fixed_tool_retro": int(p16_retro),
                "p16_pers_active_tier1": int(p16_pers_res["tier1_unique_ground_eqs"]),
                "p16_naive_active_tier1": int(p16_naive_res["tier1_unique_ground_eqs"]),
                "p16_pers_minus_naive_tier1": int(p16_pers_res["tier1_unique_ground_eqs"] - p16_naive_res["tier1_unique_ground_eqs"]),
            })

            # Independent ground-sub audit at P16 for FULL_REBUILD and PERSISTENT_PROPAGATED
            teids = list(core.promoted_tool_eids)
            full_all_u = p16_full_res["tier2a_reducing_min"] + p16_full_res["tier2b_balanced_min"]
            pers_all_u = p16_pers_res["tier2a_reducing_min"] + p16_pers_res["tier2b_balanced_min"]
            ga_f = _indep_ground_sub_audit(
                core, full_all_u, teids, gs_audit_n, rng_seed=s * 101 + 1,
                dag_max_depth=int(ec["verify_max_depth"]), law_max_depth=int(ec["verify_max_depth"]),
                law_max_steps=int(ec["verify_max_steps"]), law_max_ops=int(ec["verify_max_ops"]),
            )
            ga_f["seed"] = s
            gs_audits_p16[aname]["FULL_REBUILD"].append(ga_f)
            ga_p = _indep_ground_sub_audit(
                core, pers_all_u, teids, gs_audit_n, rng_seed=s * 101 + 2,
                dag_max_depth=int(ec["verify_max_depth"]), law_max_depth=int(ec["verify_max_depth"]),
                law_max_steps=int(ec["verify_max_steps"]), law_max_ops=int(ec["verify_max_ops"]),
            )
            ga_p["seed"] = s
            gs_audits_p16[aname]["PERSISTENT_PROPAGATED"].append(ga_p)

            ks = set(core.id_key)
            sc = _score_keys_posthoc(ks, sk_panels, u_hard_typ, u_hard_untyp)
            uh_eids = sorted(i for i, k in enumerate(core.id_key) if k in sk_panels["u_hard"])
            arms_out[aname].append({
                "seed": s,
                "promoted_tool_eids": [int(e) for e in teids],
                "promoted_dag": core.export_minimal_dag(teids),
                "u_hard_eids": uh_eids,
                "u_hard_dag": core.export_minimal_dag(uh_eids),
                "bank_keys": [key_to_json(k) for k in core.id_key],
                "cost_ledger": core.cost_ledger(),
                "final": {
                    **sc,
                    "bank_size": len(core.id_key),
                    "promoted_tools": len(teids),
                    "exec_allocs": int(core.exec_allocs),
                    "unique_eval_calls": int(core.unique_eval_calls),
                    "cache_hits": int(core.cache_hits),
                    "alternative_constructions": int(core.alternative_constructions),
                    "dangling_or_cyclic_errors": int(core.dangling_or_cyclic_errors),
                },
            })
            frozen_p16_states[aname][s] = {
                "core": core,
                "base_tier2a": p16_full_res["tier2a_reducing_min"],
                "base_tier2b": p16_full_res["tier2b_balanced_min"],
                "tier1_sorted": p16_t1_sorted,
            }

        cm = cum_metrics_out[aname]
        print(
            f"  [E2/{aname}] ops_saved med={statistics.median(x['db_ops_saved_ratio'] for x in cm):.3f} "
            f"wall_saved med={statistics.median(x['wall_saved_ratio'] for x in cm):.3f} "
            f"retro_cum med={statistics.median(x['cum_retro_old_only_p8_p12_p16'] for x in cm):.0f} "
            f"p16_retro med={statistics.median(x['p12_to_p16_fixed_tool_retro'] for x in cm):.0f} "
            f"miss_t1 med={statistics.median(x['p16_pers_minus_naive_tier1'] for x in cm):.0f}"
        )

    scm = cum_metrics_out["SURVIVAL_RETAIN"]
    ucm = cum_metrics_out["UNIFORM"]
    paired_stats = {
        "surv_full_minus_pers_db_ops": paired_summary(
            [x["full_db_ops_cum"] for x in scm], [x["pers_db_ops_cum"] for x in scm], "SURV full-pers db_ops"
        ),
        "surv_full_minus_pers_wall": paired_summary(
            [x["full_wall_cum"] for x in scm], [x["pers_wall_cum"] for x in scm], "SURV full-pers wall"
        ),
        "surv_p16_pers_minus_naive_active_tier1": paired_summary(
            [x["p16_pers_active_tier1"] for x in scm], [x["p16_naive_active_tier1"] for x in scm], "SURV pers-naive P16 T1"
        ),
        "unif_full_minus_pers_db_ops": paired_summary(
            [x["full_db_ops_cum"] for x in ucm], [x["pers_db_ops_cum"] for x in ucm], "UNIF full-pers db_ops"
        ),
        "unif_full_minus_pers_wall": paired_summary(
            [x["full_wall_cum"] for x in ucm], [x["pers_wall_cum"] for x in ucm], "UNIF full-pers wall"
        ),
        "unif_p16_pers_minus_naive_active_tier1": paired_summary(
            [x["p16_pers_active_tier1"] for x in ucm], [x["p16_naive_active_tier1"] for x in ucm], "UNIF pers-naive P16 T1"
        ),
    }

    dt = round(time.perf_counter() - t0, 4)
    print(f"[E2] Done in {dt:.2f}s | rt_exact={pers_rt_result['exact_parity'] if pers_rt_result else None}")
    e2_data = {
        "study_id": reg_e2["study_id"],
        "scale": float(scale),
        "arms": arms_out,
        "snapshots": snapshots_out,
        "tier1_parity": tier1_parity_out,
        "cumulative_metrics": cum_metrics_out,
        "ground_sub_audits_p16": gs_audits_p16,
        "persistent_state_checkpoint_parity": pers_rt_result,
        "paired_stats": paired_stats,
        "wall_sec": dt,
    }
    return e2_data, frozen_p16_states


def _run_deductive_explanation(core, tier1_sorted, base_2a, base_2b, k2_2a, k2_2b, exp_cfg, max_depth=512, scale=1.0):
    n_want = int(exp_cfg["sample_ground_eqs_per_seed"]) if scale >= 1.0 else 60
    n_tot = len(tier1_sorted)
    if n_tot == 0:
        return {"n_sampled": 0, "rule_sets": {}, "traces_not_proved": 0}
    n_samp = min(n_want, n_tot)
    stride = max(1, n_tot // n_samp)
    sampled = [tier1_sorted[i] for i in range(0, n_tot, stride)][:n_samp]

    teids = list(core.promoted_tool_eids)
    dag = core.export_minimal_dag(teids)
    dm, _, _, _ = verify_sk_dag_nodes(dag, max_steps=8000, max_depth=int(max_depth))
    ldb = [dm[e] for e in teids]
    lsk = expand_dag_to_sk(dag, teids, max_leaves=4096)
    vcache = VerifyCache()

    max_fwd = int(exp_cfg["max_fwd_steps"])
    max_bridge = int(exp_cfg["max_bridge_expansions"])

    configs = [
        ("R_T2a", base_2a, []),
        ("R_T2ab", base_2a, base_2b),
        ("R_T2ab_K2", base_2a + k2_2a, base_2b + k2_2b),
    ]
    out_sets = {}
    bad_total = 0
    for rname, r2a, r2b in configs:
        t0 = time.perf_counter()
        all_rules = list(r2a) + list(r2b)
        p2a = [(r["lhs"], r["rhs"]) for r in r2a]
        idx_2a = build_rule_index(p2a) if p2a else None
        explained_records = []
        not_proved = 0
        used_bwd = 0
        for gi, (gl, gr) in enumerate(sampled):
            ok, common, tr_l, tr_r = explain_ground_eq_with_traces(
                gl, gr, r2a, r2b,
                max_fwd_steps=max_fwd,
                max_bridge_expansions=max_bridge if r2b else 0,
                idx_2a=idx_2a,
            )
            if not ok:
                continue
            stl, rsl, _ = verify_rewrite_trace(
                gl, common, tr_l, all_rules, len(teids),
                lemma_db=ldb, lemma_sk=lsk, max_law_depth=int(max_depth), cache=vcache,
            )
            str_, rsr, _ = verify_rewrite_trace(
                gr, common, tr_r, all_rules, len(teids),
                lemma_db=ldb, lemma_sk=lsk, max_law_depth=int(max_depth), cache=vcache,
            )
            if stl == VerifyStatus.PROVED and str_ == VerifyStatus.PROVED:
                if any(s.get("direction") == "bwd" for s in tr_l + tr_r):
                    used_bwd += 1
                explained_records.append({
                    "sample_idx": gi,
                    "lhs": gl,
                    "rhs": gr,
                    "common": common,
                    "trace_l": tr_l,
                    "trace_r": tr_r,
                })
            else:
                not_proved += 1
                bad_total += 1
        out_sets[rname] = {
            "n_rules_2a": len(r2a),
            "n_rules_2b": len(r2b),
            "explained_count": len(explained_records),
            "explained_frac": round(len(explained_records) / len(sampled), 6),
            "used_bwd_step_count": used_bwd,
            "traces_not_proved": not_proved,
            "wall_sec": round(time.perf_counter() - t0, 4),
            "proofs": explained_records,
        }
    return {
        "n_tier1_active": n_tot,
        "n_sampled": len(sampled),
        "stride": stride,
        "rule_sets": out_sets,
        "traces_not_proved": bad_total,
    }


def run_e3(reg_e3, frozen_p16_states, sk_panels, u_hard_typ, u_hard_untyp, limits, scale):
    t0 = time.perf_counter()
    seeds = [int(s) for s in reg_e3["seeds"]]
    assert not (set(seeds) & EXCLUDED_SEEDS), "Excluded pilot seed in E3!"
    kcfg = reg_e3["e3a_knowledge_from_knowledge_config"]
    exp_cfg = kcfg["deductive_explanation_config"]
    gs_n = int(kcfg["indep_ground_sub_audit_per_seed"]) if scale >= 1.0 else 10

    print(f"[E3a] Running derive_knowledge_from_knowledge & deductive explanation on 2 arms x {len(seeds)} seeds...")
    k2_out = {"SURVIVAL_RETAIN": [], "UNIFORM": []}
    k2_gs_out = {"SURVIVAL_RETAIN": [], "UNIFORM": []}
    expl_out = {"SURVIVAL_RETAIN": [], "UNIFORM": []}
    catalogs = {}

    for aname in ("SURVIVAL_RETAIN", "UNIFORM"):
        for s in seeds:
            st = frozen_p16_states[aname][s]
            core = st["core"]
            b2a = st["base_tier2a"]
            b2b = st["base_tier2b"]
            k2 = core.derive_knowledge_from_knowledge(
                b2a, b2b,
                max_lift_vars=int(kcfg["max_lift_vars"]),
                max_pat_size=int(kcfg["max_pat_size"]),
                lgg_bucket_cap=int(kcfg["lgg_bucket_cap"]),
                crit_pair_max_lhs_size=int(kcfg["crit_pair_max_lhs_size"]),
                crit_pair_max_out_size=int(kcfg["crit_pair_max_out_size"]),
                join_check_max_steps=int(kcfg["join_check_max_steps"]),
                subsumption_max_steps=int(kcfg["subsumption_max_steps"]),
                verify_max_steps=int(kcfg["verify_max_steps"]),
                verify_max_depth=int(kcfg["verify_max_depth"]),
                verify_max_ops=int(kcfg["verify_max_ops"]),
                classify_weak=True,
            )
            k2["seed"] = s
            k2_out[aname].append(k2)

            k2_all = k2["k2a_min_new"] + k2["k2b_min_new"]
            ga = _indep_ground_sub_audit(
                core, k2_all, list(core.promoted_tool_eids), gs_n, rng_seed=s * 131 + 7,
                dag_max_depth=int(kcfg["verify_max_depth"]),
                law_max_steps=int(kcfg["verify_max_steps"]),
                law_max_depth=int(kcfg["verify_max_depth"]),
                law_max_ops=int(kcfg["verify_max_ops"]),
            )
            ga["seed"] = s
            k2_gs_out[aname].append(ga)

            ex = _run_deductive_explanation(
                core, st["tier1_sorted"], b2a, b2b, k2["k2a_min_new"], k2["k2b_min_new"],
                exp_cfg, max_depth=int(kcfg["verify_max_depth"]), scale=scale,
            )
            ex["seed"] = s
            expl_out[aname].append(ex)

            if s == seeds[0]:
                catalogs[aname] = _build_knowledge_catalog(
                    core, b2a, b2b, k2["k2a_min_new"], k2["k2b_min_new"], sk_panels, u_hard_typ,
                )

        print(
            f"  [E3a/{aname}] k2_new med={statistics.median(x['k2_min_new_total'] for x in k2_out[aname]):.0f} "
            f"mv base->{statistics.median(x['base_min_multivar'] for x in k2_out[aname]):.0f} "
            f"comb->{statistics.median(x['combined_min_multivar'] for x in k2_out[aname]):.0f} "
            f"expl R_T2a={statistics.median(x['rule_sets']['R_T2a']['explained_count'] for x in expl_out[aname]):.0f} "
            f"R_T2ab={statistics.median(x['rule_sets']['R_T2ab']['explained_count'] for x in expl_out[aname]):.0f} "
            f"R_T2ab_K2={statistics.median(x['rule_sets']['R_T2ab_K2']['explained_count'] for x in expl_out[aname]):.0f}"
        )

    sk2 = k2_out["SURVIVAL_RETAIN"]
    uk2 = k2_out["UNIFORM"]
    sex = expl_out["SURVIVAL_RETAIN"]
    uex = expl_out["UNIFORM"]
    e3a_paired = {
        "surv_k2_multivar_gain": paired_summary(
            [x["combined_min_multivar"] for x in sk2],
            [x["base_min_multivar"] for x in sk2],
            "SURV combined-base multivar",
        ),
        "unif_k2_multivar_gain": paired_summary(
            [x["combined_min_multivar"] for x in uk2],
            [x["base_min_multivar"] for x in uk2],
            "UNIF combined-base multivar",
        ),
        "surv_minus_unif_enriched_multivar": paired_summary(
            [x["combined_min_multivar"] for x in sk2],
            [x["combined_min_multivar"] for x in uk2],
            "SURV-UNIF combined multivar",
        ),
        "surv_minus_unif_base_multivar": paired_summary(
            [x["base_min_multivar"] for x in sk2],
            [x["base_min_multivar"] for x in uk2],
            "SURV-UNIF base multivar",
        ),
        "surv_explained_t2ab_k2_minus_t2a": paired_summary(
            [x["rule_sets"]["R_T2ab_K2"]["explained_count"] for x in sex],
            [x["rule_sets"]["R_T2a"]["explained_count"] for x in sex],
            "SURV explained R_T2ab_K2 - R_T2a",
        ),
        "surv_explained_t2ab_minus_t2a": paired_summary(
            [x["rule_sets"]["R_T2ab"]["explained_count"] for x in sex],
            [x["rule_sets"]["R_T2a"]["explained_count"] for x in sex],
            "SURV explained R_T2ab - R_T2a",
        ),
        "surv_explained_t2ab_k2_minus_t2ab": paired_summary(
            [x["rule_sets"]["R_T2ab_K2"]["explained_count"] for x in sex],
            [x["rule_sets"]["R_T2ab"]["explained_count"] for x in sex],
            "SURV explained R_T2ab_K2 - R_T2ab",
        ),
        "unif_explained_t2ab_k2_minus_t2a": paired_summary(
            [x["rule_sets"]["R_T2ab_K2"]["explained_count"] for x in uex],
            [x["rule_sets"]["R_T2a"]["explained_count"] for x in uex],
            "UNIF explained R_T2ab_K2 - R_T2a",
        ),
    }

    # E3b: Online incremental law feedback (4 arms x 7 seeds, 16p)
    oc = reg_e3["e3b_online_incremental_feedback_config"]
    periods_b = int(oc["periods"])
    alloc_b = int(oc["allocs_per_period"]) if scale >= 1.0 else max(4800, int(round(oc["allocs_per_period"] * scale)))
    stall_b = int(oc["max_consec_cached_eps"]) if scale >= 1.0 else max(500, int(round(oc["max_consec_cached_eps"] * scale)))
    sched_b = _scale_schedule(oc["tool_add_schedule"], scale)
    ref_ps = [int(x) for x in oc["law_refresh_periods"]]

    print(f"[E3b] Running {len(oc['arms'])} online arms x {len(seeds)} seeds ({periods_b}p, refresh={ref_ps}, alloc_p={alloc_b})...")
    e3b_arms = {a["name"]: [] for a in oc["arms"]}
    for arm in oc["arms"]:
        aname = arm["name"]
        for s in seeds:
            cfg = CoreConfig(
                seed=s,
                periods=periods_b,
                horizon=int(oc["horizon"]),
                allocs_per_period=alloc_b,
                max_consec_cached_eps=stall_b,
                policy_mode=oc["policy_mode"],
                policy_retain=bool(oc["policy_retain"]),
                policy_retain_decay=float(oc["policy_retain_decay"]),
                policy_prune_threshold=float(oc["policy_prune_threshold"]),
                flush_final_batch=bool(oc["flush_final_batch"]),
                expand=True,
                extract_mode="compact_rel",
                tool_add_schedule=list(sched_b),
                online_law_feedback=bool(arm["online_law_feedback"]),
                law_feedback_source=arm["law_feedback_source"],
                charge_theory_to_budget=bool(arm["charge_theory_to_budget"]),
                law_refresh_periods=list(ref_ps),
                online_rewrite_max_steps=int(oc["online_rewrite_max_steps"]),
                online_law_max_tools_2var=int(oc["batch_max_tools_2var"]),
                online_law_max_tools_3var=int(oc["batch_max_tools_3var"]),
                limits=dict(limits),
            )
            core = ProtoMindCore(cfg)
            core.run_all_periods()
            teids = list(core.promoted_tool_eids)
            pdag = core.export_minimal_dag(teids)
            taud, tbdag = _audit_online_traces_full(core, pdag, max_depth=512)
            state_bytes_end = 0
            if core._online_endo_state is not None:
                state_bytes_end = len(
                    dumps_strict_json(core._online_endo_state.to_dict(), separators=(",", ":")).encode("utf-8")
                )
            ks = set(core.id_key)
            sc = _score_keys_posthoc(ks, sk_panels, u_hard_typ, u_hard_untyp)
            uh_eids = sorted(i for i, k in enumerate(core.id_key) if k in sk_panels["u_hard"])
            cled = core.cost_ledger()
            e3b_arms[aname].append({
                "seed": s,
                "promoted_tool_eids": [int(e) for e in teids],
                "promoted_dag": pdag,
                "u_hard_eids": uh_eids,
                "u_hard_dag": core.export_minimal_dag(uh_eids),
                "trace_bank_dag": tbdag,
                "bank_keys": [key_to_json(k) for k in core.id_key],
                "online_law_snapshots": core.online_law_snapshots,
                "online_trace_records": core.online_trace_records,
                "online_trace_audit": taud,
                "endo_state_json_bytes_end": int(state_bytes_end),
                "cost_ledger": cled,
                "final": {
                    **sc,
                    "bank_size": len(core.id_key),
                    "promoted_tools": len(teids),
                    "exec_allocs": int(core.exec_allocs),
                    "theory_allocs": int(core.theory_allocs),
                    "total_allocs": int(core.exec_allocs + core.theory_allocs),
                    "unique_eval_calls": int(core.unique_eval_calls),
                    "online_law_hits": int(core.online_law_hits),
                    "online_law_evals_saved": int(core.online_law_evals_saved),
                    "theory_wall_sec": round(float(core.theory_wall_sec), 4),
                    "wall_sec": round(float(core.wall_sec), 4),
                    "endo_verifier_db_ops": int(cled["endo_verifier_db_ops"]),
                    "endo_verifier_calls": int(cled["endo_verifier_calls"]),
                    "batch_verifier_db_ops": int(cled["batch_verifier_db_ops"]),
                    "batch_verifier_calls": int(cled["batch_verifier_calls"]),
                    "dangling_or_cyclic_errors": int(core.dangling_or_cyclic_errors),
                },
            })
        lst = e3b_arms[aname]
        print(
            f"  [E3b/{aname}] u_hard med={statistics.median(r['final']['u_hard'] for r in lst):.1f} "
            f"saved med={statistics.median(r['final']['online_law_evals_saved'] for r in lst):.0f} "
            f"th_wall med={statistics.median(r['final']['theory_wall_sec'] for r in lst):.3f}s "
            f"endo_ops med={statistics.median(r['final']['endo_verifier_db_ops'] for r in lst):.0f} "
            f"batch_ops med={statistics.median(r['final']['batch_verifier_db_ops'] for r in lst):.0f}"
        )

    budget_gaps = {}
    for si, s in enumerate(seeds):
        tots = [e3b_arms[a["name"]][si]["final"]["total_allocs"] for a in oc["arms"]]
        budget_gaps[str(s)] = int(max(tots) - min(tots))

    def vb(an, fld):
        return [r["final"][fld] for r in e3b_arms[an]]

    e3b_paired = {
        "full_minus_incr_theory_db_ops": paired_summary(
            vb("FULL_ENDO_LAW_FB", "endo_verifier_db_ops"),
            vb("INCR_ENDO_LAW_FB", "endo_verifier_db_ops"),
            "FULL-INCR theory db_ops",
        ),
        "full_minus_incr_theory_wall": paired_summary(
            vb("FULL_ENDO_LAW_FB", "theory_wall_sec"),
            vb("INCR_ENDO_LAW_FB", "theory_wall_sec"),
            "FULL-INCR theory wall",
        ),
        "incr_minus_base_u_hard": paired_summary(
            vb("INCR_ENDO_LAW_FB", "u_hard"), vb("BASE_NO_LAW", "u_hard"), "INCR-BASE u_hard"
        ),
        "incr_minus_base_beyond_sk7": paired_summary(
            vb("INCR_ENDO_LAW_FB", "beyond_sk7"), vb("BASE_NO_LAW", "beyond_sk7"), "INCR-BASE beyond_sk7"
        ),
        "incr_minus_batch_u_hard": paired_summary(
            vb("INCR_ENDO_LAW_FB", "u_hard"), vb("BATCH_LAW_FB_TOTAL_MATCHED", "u_hard"), "INCR-BATCH u_hard"
        ),
    }

    dt = round(time.perf_counter() - t0, 4)
    print(f"[E3] Done in {dt:.2f}s | max_budget_gap={max(budget_gaps.values())}")
    return {
        "study_id": reg_e3["study_id"],
        "scale": float(scale),
        "e3a_knowledge_from_knowledge": {
            "k2_results": k2_out,
            "ground_sub_audits_k2": k2_gs_out,
            "deductive_explanation": expl_out,
            "knowledge_catalogs": catalogs,
            "paired_stats": e3a_paired,
        },
        "e3b_online_incremental_feedback": {
            "arms": e3b_arms,
            "total_budget_gaps": budget_gaps,
            "paired_stats": e3b_paired,
        },
        "wall_sec": dt,
    }


def _make_e4_cfg(arm, seed, ec, alloc_p, stall, limits, scale):
    sname = arm["schedule"]
    if sname == "fixed36":
        sched = _scale_schedule(ec["tool_schedule_fixed36"], scale)
    elif sname == "cont68":
        sched = _scale_schedule(ec["tool_schedule_cont68"], scale)
    else:
        sched = [0] * int(ec["periods"])
    return CoreConfig(
        seed=int(seed),
        periods=int(ec["periods"]),
        horizon=int(arm["horizon"]),
        allocs_per_period=int(alloc_p),
        max_consec_cached_eps=int(stall),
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


def run_e4(reg_e4, reg_e2, reg_e3, sk_panels, u_hard_typ, u_hard_untyp, limits, scale):
    t0 = time.perf_counter()
    seeds = [int(s) for s in reg_e4["seeds"]]
    assert not (set(seeds) & EXCLUDED_SEEDS), "Excluded pilot seed in E4!"
    ec = reg_e4["extended_config"]
    vb = ec["verification_budget"]
    endo_cfg = reg_e2["extraction_config"]
    kcfg = reg_e3["e3a_knowledge_from_knowledge_config"]
    tc = reg_e4["persistent_endogenous_trajectory_config"]

    periods = int(ec["periods"])
    splits = set(int(x) for x in ec["checkpoint_splits_after_periods"])
    alloc_p = int(ec["allocs_per_period"]) if scale >= 1.0 else max(4800, int(round(ec["allocs_per_period"] * scale)))
    stall = int(ec["max_consec_cached_eps"]) if scale >= 1.0 else max(500, int(round(ec["max_consec_cached_eps"] * scale)))
    gs_n = int(tc["indep_ground_sub_audit_per_seed_p64"]) if scale >= 1.0 else 10
    endo_arms = set(tc["arms"])
    endo_snap_ps = set(int(x) for x in tc["snapshots"])
    k2_snap_ps = set(int(x) for x in tc["k2_snapshots"])
    block_ends = (8, 16, 24, 32, 40, 48, 56, 64)

    print(f"[E4] Running {len(reg_e4['arms'])} arms x {len(seeds)} seeds ({periods}p, live P16->P32->P48->P64 reload, alloc_p={alloc_p})...")
    arms_out = {a["name"]: [] for a in reg_e4["arms"]}
    endo_traj = {a: [] for a in tc["arms"]}
    endo_p64_laws = {a: [] for a in tc["arms"]}
    k2_p64_laws = {a: [] for a in tc["arms"]}
    gs_p64 = {a: [] for a in tc["arms"]}
    catalogs = {}
    ckpt_resumed_digests = {}
    keys_p64 = {s: {} for s in seeds}

    for arm in reg_e4["arms"]:
        aname = arm["name"]
        t_arm = time.perf_counter()
        for si_s, s in enumerate(seeds):
            t_seed = time.perf_counter()
            cfg = _make_e4_cfg(arm, s, ec, alloc_p, stall, limits, scale)
            core = ProtoMindCore(cfg)
            ps = None
            if aname in endo_arms:
                ps = PersistentEndoState(
                    max_tree_leaves=int(endo_cfg["max_tree_leaves"]),
                    max_pat_size=int(endo_cfg["max_pat_size"]),
                    min_shared_support=int(endo_cfg["min_shared_support"]),
                    min_erase_support=int(endo_cfg["min_erase_support"]),
                    lgg_bucket_cap=int(endo_cfg["lgg_bucket_cap"]),
                    min_lgg_support=int(endo_cfg["min_lgg_support"]),
                    max_lift_vars=int(endo_cfg["max_lift_vars"]),
                    verify_max_steps=int(vb["law_max_steps"]),
                    verify_max_depth=int(vb["law_max_depth"]),
                    verify_max_ops=int(vb["law_max_ops"]),
                    subsumption_max_steps=int(endo_cfg["subsumption_max_steps"]),
                    propagate_old_edges=True,
                )

            per_period_panel = []
            block_snaps = {}
            seed_endo_traj = []
            ckpt_kb = {}
            prev_block_b7 = 0
            prev_block_ev = 0
            prev_push = []
            block_deltas_b7 = []
            block_stop_reasons = Counter()
            p16_uh = p32_uh = p48_uh = p16_b7 = p32_b7 = p48_b7 = 0

            for p in range(1, periods + 1):
                core.step_period()
                sr_last = core.period_logs[-1]["stop_reason"]
                block_stop_reasons[sr_last] += 1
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
                    "stop_reason": sr_last,
                })
                if p == 16:
                    p16_uh, p16_b7 = sc["u_hard"], sc["beyond_sk7"]
                elif p == 32:
                    p32_uh, p32_b7 = sc["u_hard"], sc["beyond_sk7"]
                elif p == 48:
                    p48_uh, p48_b7 = sc["u_hard"], sc["beyond_sk7"]

                if p in block_ends:
                    tax = _bank_taxonomy_and_sigs(core.id_key, core.id_dl)
                    rds = [m["reuse_depth"] for m in core.promoted_meta]
                    lfs = [m["prim_leaves"] for m in core.promoted_meta]
                    cur_push = list(core.action_push_counts[2:])
                    prev_pad = prev_push + [0] * (len(cur_push) - len(prev_push))
                    delta_push = [c - pv for c, pv in zip(cur_push, prev_pad)]
                    active_in_blk = sum(1 for d in delta_push if d > 0)
                    prev_push = cur_push
                    gini, ent = _gini_and_entropy(cur_push)
                    ev = int(core.unique_eval_calls)
                    ch = int(core.cache_hits)
                    ab = int(core.abstains)
                    alt = int(core.alternative_constructions)
                    b7_delta = sc["beyond_sk7"] - prev_block_b7
                    ev_delta = ev - prev_block_ev
                    prev_block_b7 = sc["beyond_sk7"]
                    prev_block_ev = ev
                    block_deltas_b7.append(b7_delta)
                    block_snaps[f"p{p}"] = {
                        **sc,
                        "delta_beyond_sk7": int(b7_delta),
                        "unique_evals_in_block": int(ev_delta),
                        "bank_size": len(core.id_key),
                        "promoted_tools": len(core.promoted_tool_eids),
                        "active_tools_used_in_block": int(active_in_blk),
                        "unique_eval_calls": ev,
                        "exec_allocs": int(core.exec_allocs),
                        "allocs_per_eval": round(core.exec_allocs / max(1, ev), 4),
                        "cache_hit_rate": round(ch / max(1, ch + ev), 6),
                        "abstain_rate": round(ab / max(1, ev), 6),
                        "abstain_reasons": dict(core.abstain_reasons),
                        "collision_rate": round(alt / max(1, ev - ab), 6),
                        "stop_reasons_in_block": dict(block_stop_reasons),
                        "max_reuse_depth": max(rds, default=0),
                        "mean_reuse_depth": round(sum(rds) / len(rds), 6) if rds else 0.0,
                        "median_prim_leaves": statistics.median(lfs) if lfs else 1,
                        "max_prim_leaves": max(lfs, default=1),
                        "push_gini": gini,
                        "push_entropy_norm": ent,
                        "taxonomy": tax,
                    }
                    block_stop_reasons = Counter()

                if ps is not None and p in endo_snap_ps:
                    pr = ps.update(
                        core,
                        verify_direct_mult_all=(p == periods),
                        verify_ground_sample_count=0,
                        classify_weak=(p == periods),
                        accumulate_ledger=False,
                        measure_state_bytes=(p == periods),
                    )
                    traj_rec = {
                        "period": p,
                        "n_tools": pr["n_tools"],
                        "tier1_unique_ground_eqs": pr["tier1_unique_ground_eqs"],
                        "tier1_provenance": pr["tier1_provenance"],
                        "tier1_direct_mult_count": pr["tier1_direct_mult_count"],
                        "new_conjectures_tested": pr["new_conjectures_tested"],
                        "new_conjectures_proved": pr["new_conjectures_proved"],
                        "new_conjectures_refuted": pr["new_conjectures_refuted"],
                        "reused_verified_conjectures": pr["reused_verified_conjectures"],
                        "law_evolution": pr["law_evolution"],
                        "tier2a_reducing_min_count": pr["tier2a_reducing_min_count"],
                        "tier2b_balanced_min_count": pr["tier2b_balanced_min_count"],
                        "universal_min_total": pr["universal_min_total"],
                        "universal_min_by_nvars": pr["universal_min_by_nvars"],
                        "cost_ledger": pr["cost_ledger"],
                    }
                    k2_snap = None
                    if p in k2_snap_ps:
                        k2_snap = core.derive_knowledge_from_knowledge(
                            pr["tier2a_reducing_min"], pr["tier2b_balanced_min"],
                            max_lift_vars=int(kcfg["max_lift_vars"]),
                            max_pat_size=int(kcfg["max_pat_size"]),
                            lgg_bucket_cap=int(kcfg["lgg_bucket_cap"]),
                            crit_pair_max_lhs_size=int(kcfg["crit_pair_max_lhs_size"]),
                            crit_pair_max_out_size=int(kcfg["crit_pair_max_out_size"]),
                            join_check_max_steps=int(kcfg["join_check_max_steps"]),
                            subsumption_max_steps=int(kcfg["subsumption_max_steps"]),
                            verify_max_steps=int(vb["law_max_steps"]),
                            verify_max_depth=int(vb["law_max_depth"]),
                            verify_max_ops=int(vb["law_max_ops"]),
                            classify_weak=(p == periods),
                        )
                        traj_rec["k2_summary"] = {
                            "k2_min_new_total": k2_snap["k2_min_new_total"],
                            "k2a_min_new_count": k2_snap["k2a_min_new_count"],
                            "k2b_min_new_count": k2_snap["k2b_min_new_count"],
                            "k2_min_new_multivar": k2_snap["k2_min_new_multivar"],
                            "combined_min_total": k2_snap["combined_min_total"],
                            "combined_min_multivar": k2_snap["combined_min_multivar"],
                            "by_operator": k2_snap["by_operator"],
                            "cost_ledger": k2_snap["cost_ledger"],
                        }
                    seed_endo_traj.append(traj_rec)

                    if p == periods:
                        endo_p64_laws[aname].append({
                            "seed": s,
                            "n_tools": pr["n_tools"],
                            "tool_eids": pr["tool_eids"],
                            "tier1_unique_ground_eqs": pr["tier1_unique_ground_eqs"],
                            "tier1_direct_mult_count": pr["tier1_direct_mult_count"],
                            "tier1_direct_mult_verify": pr["tier1_direct_mult_verify"],
                            "universal_min_weak_beta": pr["universal_min_weak_beta"],
                            "universal_min_ext_beta_eta": pr["universal_min_ext_beta_eta"],
                            "universal_min_weak_unresolved": pr["universal_min_weak_unresolved"],
                            "tier2a_reducing_min": pr["tier2a_reducing_min"],
                            "tier2b_balanced_min": pr["tier2b_balanced_min"],
                        })
                        if k2_snap is not None:
                            k2_p64_laws[aname].append({
                                "seed": s,
                                "n_tools": k2_snap["n_tools"],
                                "tool_eids": k2_snap["tool_eids"],
                                "k2a_min_new": k2_snap["k2a_min_new"],
                                "k2b_min_new": k2_snap["k2b_min_new"],
                                "by_operator": k2_snap["by_operator"],
                                "cost_ledger": k2_snap["cost_ledger"],
                            })
                        all_u64 = pr["tier2a_reducing_min"] + pr["tier2b_balanced_min"]
                        ga64 = _indep_ground_sub_audit(
                            core, all_u64, list(core.promoted_tool_eids), gs_n, rng_seed=s * 173 + 19,
                            dag_max_steps=int(vb["dag_max_steps"]),
                            dag_max_depth=int(vb["dag_max_depth"]),
                            dag_max_ops=int(vb["dag_max_ops"]),
                            law_max_steps=int(vb["law_max_steps"]),
                            law_max_depth=int(vb["law_max_depth"]),
                            law_max_ops=int(vb["law_max_ops"]),
                        )
                        ga64["seed"] = s
                        gs_p64[aname].append(ga64)
                        if s == seeds[0]:
                            catalogs[aname] = _build_knowledge_catalog(
                                core, pr["tier2a_reducing_min"], pr["tier2b_balanced_min"],
                                k2_snap["k2a_min_new"] if k2_snap else [],
                                k2_snap["k2b_min_new"] if k2_snap else [],
                                sk_panels, u_hard_typ,
                            )

                if p in splits:
                    raw_ck = dumps_strict_json(core.checkpoint(), separators=(",", ":"))
                    ckpt_kb[f"p{p}"] = round(len(raw_ck.encode("utf-8")) / 1024.0, 2)
                    core = ProtoMindCore.from_checkpoint(parse_strict_json(raw_ck))

            if aname in endo_arms:
                endo_traj[aname].append({"seed": s, "snapshots": seed_endo_traj})

            raw_fin = dumps_strict_json(core.checkpoint(), separators=(",", ":"))
            ckpt_kb[f"p{periods}"] = round(len(raw_fin.encode("utf-8")) / 1024.0, 2)
            ckpt_resumed_digests[(aname, s)] = {
                "ckpt_sha256_no_clock": _ckpt_digest_no_clock(core),
                "policy_state_digest": core.policy_state_digest(),
            }

            ks = set(core.id_key)
            keys_p64[s][aname] = ks - sk_panels["raw_sk_7"]
            sc = _score_keys_posthoc(ks, sk_panels, u_hard_typ, u_hard_untyp)
            teids = list(core.promoted_tool_eids)
            uh_eids = sorted(i for i, k in enumerate(core.id_key) if k in sk_panels["u_hard"])
            rds = [m["reuse_depth"] for m in core.promoted_meta]
            arms_out[aname].append({
                "seed": s,
                "promoted_tool_eids": [int(e) for e in teids],
                "promoted_dag": core.export_minimal_dag(teids),
                "u_hard_eids": uh_eids,
                "u_hard_dag": core.export_minimal_dag(uh_eids),
                "bank_keys": [key_to_json(k) for k in core.id_key],
                "per_period_panel": per_period_panel,
                "block_snapshots": block_snaps,
                "checkpoint_sizes_kb": ckpt_kb,
                "cost_ledger": core.cost_ledger(),
                "final": {
                    **sc,
                    "p16_u_hard": int(p16_uh),
                    "p32_u_hard": int(p32_uh),
                    "p48_u_hard": int(p48_uh),
                    "p16_beyond_sk7": int(p16_b7),
                    "p32_beyond_sk7": int(p32_b7),
                    "p48_beyond_sk7": int(p48_b7),
                    "p64_minus_p32_u_hard": int(sc["u_hard"] - p32_uh),
                    "p64_minus_p32_beyond_sk7": int(sc["beyond_sk7"] - p32_b7),
                    "block_delta_beyond_sk7": [int(x) for x in block_deltas_b7],
                    "bank_size": len(core.id_key),
                    "promoted_tools": len(teids),
                    "exec_allocs": int(core.exec_allocs),
                    "unique_eval_calls": int(core.unique_eval_calls),
                    "cache_hits": int(core.cache_hits),
                    "alternative_constructions": int(core.alternative_constructions),
                    "max_reuse_depth": max(rds, default=0),
                    "mean_reuse_depth": round(sum(rds) / len(rds), 6) if rds else 0.0,
                    "dangling_or_cyclic_errors": int(core.dangling_or_cyclic_errors),
                    "wall_sec": round(float(core.wall_sec), 4),
                },
            })
            print(
                f"    [E4/{aname}] seed={s} ({si_s+1}/{len(seeds)}) {time.perf_counter()-t_seed:.1f}s | "
                f"u_hard={p32_uh}->{sc['u_hard']} b7={p32_b7}->{sc['beyond_sk7']}",
                flush=True,
            )
        lst = arms_out[aname]
        print(
            f"  [E4/{aname}] ({time.perf_counter()-t_arm:.1f}s) "
            f"u_hard p32={statistics.median(r['final']['p32_u_hard'] for r in lst):.1f}->"
            f"p64={statistics.median(r['final']['u_hard'] for r in lst):.1f} "
            f"b7 p32={statistics.median(r['final']['p32_beyond_sk7'] for r in lst):.0f}->"
            f"p64={statistics.median(r['final']['beyond_sk7'] for r in lst):.0f}"
        )

    # Checkpoint continuation parity on seed 39019 across 3 arms (uninterrupted P1..P64 vs 4-split live reload)
    cp_cfg = reg_e4["checkpoint_continuation_parity"]
    cp_seed = int(cp_cfg["seed"])
    arm_map = {a["name"]: a for a in reg_e4["arms"]}
    cp_out = {}
    print(f"[E4] Running uninterrupted 64p checkpoint parity check on seed {cp_seed} ({len(cp_cfg['arms_checked'])} arms)...")
    for aname in cp_cfg["arms_checked"]:
        cfg_u = _make_e4_cfg(arm_map[aname], cp_seed, ec, alloc_p, stall, limits, scale)
        cu = ProtoMindCore(cfg_u)
        cu.run_all_periods()
        u_ck = _ckpt_digest_no_clock(cu)
        u_pol = cu.policy_state_digest()
        res_d = ckpt_resumed_digests[(aname, cp_seed)]
        exact = (u_ck == res_d["ckpt_sha256_no_clock"]) and (u_pol == res_d["policy_state_digest"])
        cp_out[aname] = {
            "seed": cp_seed,
            "uninterrupted_ckpt_sha256": u_ck,
            "resumed_ckpt_sha256": res_d["ckpt_sha256_no_clock"],
            "uninterrupted_policy_digest": u_pol,
            "resumed_policy_digest": res_d["policy_state_digest"],
            "exact_parity": exact,
        }

    # Per-seed exec_alloc spread & pairwise Jaccard on beyond_SK7 at P64
    arm_names = [a["name"] for a in reg_e4["arms"]]
    alloc_spread = {}
    jaccard_per_seed = {}
    for si, s in enumerate(seeds):
        ea = [arms_out[an][si]["final"]["exec_allocs"] for an in arm_names]
        alloc_spread[str(s)] = int(max(ea) - min(ea))
        jm = {}
        for i in range(len(arm_names)):
            for j in range(i + 1, len(arm_names)):
                a1, a2 = arm_names[i], arm_names[j]
                sa, sb = keys_p64[s][a1], keys_p64[s][a2]
                jm[f"{a1}__vs__{a2}"] = round(len(sa & sb) / len(sa | sb), 6) if (sa or sb) else 1.0
        jaccard_per_seed[str(s)] = jm

    jaccard_medians = {}
    for k in jaccard_per_seed[str(seeds[0])]:
        jaccard_medians[k] = round(statistics.median(jaccard_per_seed[str(s)][k] for s in seeds), 6)

    def vf(an, fld):
        return [r["final"][fld] for r in arms_out[an]]

    paired_stats = {
        "fixed36_p64_vs_p32_beyond_sk7": paired_summary(
            vf("FIXED36_H9_SURV", "beyond_sk7"), vf("FIXED36_H9_SURV", "p32_beyond_sk7"), "F36 P64-P32 beyond_sk7"
        ),
        "fixed36_p64_vs_p32_u_hard": paired_summary(
            vf("FIXED36_H9_SURV", "u_hard"), vf("FIXED36_H9_SURV", "p32_u_hard"), "F36 P64-P32 u_hard"
        ),
        "fixed36_vs_unif_p64_u_hard": paired_summary(
            vf("FIXED36_H9_SURV", "u_hard"), vf("FIXED36_H9_UNIF", "u_hard"), "F36-UNIF P64 u_hard"
        ),
        "fixed36_vs_no_reuse_p64_u_hard": paired_summary(
            vf("FIXED36_H9_SURV", "u_hard"), vf("NO_REUSE_H21", "u_hard"), "F36-NR P64 u_hard"
        ),
        "cont68_vs_fixed36_p64_u_hard": paired_summary(
            vf("CONT68_H9_SURV", "u_hard"), vf("FIXED36_H9_SURV", "u_hard"), "C68-F36 P64 u_hard"
        ),
        "cont68_vs_fixed36_p64_beyond_sk7": paired_summary(
            vf("CONT68_H9_SURV", "beyond_sk7"), vf("FIXED36_H9_SURV", "beyond_sk7"), "C68-F36 P64 beyond_sk7"
        ),
        "cont68_vs_fixed36_mean_reuse_depth": paired_summary(
            vf("CONT68_H9_SURV", "mean_reuse_depth"), vf("FIXED36_H9_SURV", "mean_reuse_depth"), "C68-F36 mean_reuse_depth"
        ),
    }

    dt = round(time.perf_counter() - t0, 4)
    print(f"[E4] Done in {dt:.2f}s | ckpt_exact={sum(1 for v in cp_out.values() if v['exact_parity'])}/{len(cp_out)} max_spread={max(alloc_spread.values())}")
    return {
        "study_id": reg_e4["study_id"],
        "scale": float(scale),
        "arms": arms_out,
        "checkpoint_continuation_parity": cp_out,
        "per_seed_alloc_spread": alloc_spread,
        "jaccard_beyond_sk7_p64": {"per_seed": jaccard_per_seed, "medians": jaccard_medians},
        "endogenous_trajectory": endo_traj,
        "endogenous_p64_laws": endo_p64_laws,
        "k2_p64_laws": k2_p64_laws,
        "ground_sub_audits_p64": gs_p64,
        "knowledge_catalogs": catalogs,
        "paired_stats": paired_stats,
        "wall_sec": dt,
    }


def evaluate_all_verdicts(regs, e1, e2, e3, e4):
    """Evaluate all 11 prospectively registered FKC-039 hypotheses against archived evidence."""
    def pack(checks):
        ok = all(v["passed"] for v in checks.values())
        return {"verdict": "SUPPORTED" if ok else "NOT_SUPPORTED", "checks": checks}

    reg_e1, reg_e2, reg_e3, reg_e4 = regs["E1"], regs["E2"], regs["E3"], regs["E4"]
    alpha2 = float(reg_e2["alpha"])
    alpha3 = float(reg_e3["alpha"])
    alpha4 = float(reg_e4["alpha"])

    # --- H1a ---
    cb = e1["control_battery"]
    cbr = reg_e1["control_battery"]
    sr_match = sum(1 for k, ev in cbr["semantic_refuted_controls"].items() if cb["semantic_refuted"].get(k) == ev)
    ie_match = sum(1 for k, ev in cbr["invalid_evidence_controls"].items() if cb["invalid_evidence"].get(k) == ev)
    vs_match = sum(1 for k, ev in cbr["valid_soundness_controls"].items() if cb["valid_soundness"].get(k) == ev)
    db_unr = sum(
        1 for k in cbr["divergence_boundary_via_open_equiv_must_be_unresolved"]
        if cb["divergence_boundary"].get(k, {}).get("status") == "UNRESOLVED"
    )
    dr_ok = sum(
        1 for k in cbr["diverging_context_rewrites_must_be_nf_unresolved_and_indep_struct_proved_weak"]
        if cb["diverging_context_rewrites"].get(k, {}).get("nf_status") == "UNRESOLVED"
        and cb["diverging_context_rewrites"].get(k, {}).get("structural_status") == "PROVED"
        and cb["diverging_context_rewrites"].get(k, {}).get("structural_reason") == "proved_structural_weak"
    )
    iso = e1["isolation"]
    h1a = pack({
        "core_fkc_import_violations": {"actual": len(iso["core_fkc_import_violations"]), "expected": 0, "passed": len(iso["core_fkc_import_violations"]) == 0},
        "verifier_non_stdlib_imports": {"actual": len(iso["verifier_non_stdlib_imports"]), "expected": 0, "passed": len(iso["verifier_non_stdlib_imports"]) == 0},
        "lazy_import_keeps_core_unloaded": {"actual": bool(iso["lazy_import_keeps_core_unloaded"]), "expected": True, "passed": bool(iso["lazy_import_keeps_core_unloaded"])},
        "engine_equiv_total_mismatches": {"actual": int(e1["engine_equivalence"]["total_mismatches"]), "expected": 0, "passed": e1["engine_equivalence"]["total_mismatches"] == 0},
        "semantic_refuted_exact_matches": {"actual": sr_match, "expected": 4, "passed": sr_match == 4 and len(cb["semantic_refuted"]) == 4},
        "invalid_evidence_exact_matches": {"actual": ie_match, "expected": 18, "passed": ie_match == 18 and len(cb["invalid_evidence"]) == 18},
        "valid_soundness_exact_matches": {"actual": vs_match, "expected": 3, "passed": vs_match == 3 and len(cb["valid_soundness"]) == 3},
        "divergence_boundary_unresolved": {"actual": db_unr, "expected": 5, "passed": db_unr == 5 and len(cb["divergence_boundary"]) == 5},
        "diverging_rewrites_nf_unresolved_and_indep_struct_weak": {"actual": dr_ok, "expected": 2, "passed": dr_ok == 2 and len(cb["diverging_context_rewrites"]) == 2},
        "m7_inner_lambda_roundtrip_failures": {"actual": int(e1["m7_inner_lambda_roundtrip"]["failures"]), "expected": 0, "passed": e1["m7_inner_lambda_roundtrip"]["failures"] == 0},
        "m_a_delta_counter_probe_passed": {"actual": bool(e1["mechanical_accounting_probes"]["m_a_probe"]["passed"]), "expected": True, "passed": bool(e1["mechanical_accounting_probes"]["m_a_probe"]["passed"])},
        "d2_batch_verifier_ops_itemized": {"actual": bool(e1["mechanical_accounting_probes"]["d2_probe"]["passed"]), "expected": True, "passed": bool(e1["mechanical_accounting_probes"]["d2_probe"]["passed"])},
    })

    # --- H1b ---
    r38 = e1["fkc038_reaudit"]
    r37 = e1["fkc037_reaudit"]
    r36 = e1["fkc036_ipc_reaudit"]
    d38_np = int(r38["dag_nodes"]["refuted"] + r38["dag_nodes"]["invalid_evidence"] + r38["dag_nodes"]["unresolved"])
    t38_np = int(r38["e4_online_traces"]["refuted"] + r38["e4_online_traces"]["invalid_evidence"] + r38["e4_online_traces"]["unresolved"])
    i36_np = int(r36["ipc_lemmas"]["refuted"] + r36["ipc_lemmas"]["invalid_evidence"] + r36["ipc_lemmas"]["unresolved"])
    hr = reg_e1["historical_separate_reaudit"]
    h1b = pack({
        "fkc038_archive_sha256_matches": {"actual": bool(r38["sha256_intact"]), "expected": True, "passed": bool(r38["sha256_intact"])},
        "fkc038_dag_nodes_proved": {"actual": int(r38["dag_nodes"]["proved"]), "expected": int(hr["fkc038_expected_dag_nodes"]), "passed": r38["dag_nodes"]["proved"] == hr["fkc038_expected_dag_nodes"]},
        "fkc038_dag_nodes_not_proved": {"actual": d38_np, "expected": 0, "passed": d38_np == 0},
        "fkc038_e2_p16_laws_proved": {"actual": int(r38["e2_p16_laws_proved"]), "expected": int(hr["fkc038_expected_e2_p16_laws"]), "passed": r38["e2_p16_laws_proved"] == hr["fkc038_expected_e2_p16_laws"]},
        "fkc038_e3_p32_laws_proved": {"actual": int(r38["e3_p32_laws_proved"]), "expected": int(hr["fkc038_expected_e3_p32_laws"]), "passed": r38["e3_p32_laws_proved"] == hr["fkc038_expected_e3_p32_laws"]},
        "fkc038_laws_not_proved": {"actual": int(r38["laws_not_proved"]), "expected": 0, "passed": r38["laws_not_proved"] == 0},
        "fkc038_laws_prim_ks_violations": {"actual": int(r38["laws_prim_ks_violations"]), "expected": 0, "passed": r38["laws_prim_ks_violations"] == 0},
        "fkc038_e4_traces_proved": {"actual": int(r38["e4_online_traces"]["proved"]), "expected": int(hr["fkc038_expected_e4_traces"]), "passed": r38["e4_online_traces"]["proved"] == hr["fkc038_expected_e4_traces"]},
        "fkc038_e4_traces_not_proved": {"actual": t38_np, "expected": 0, "passed": t38_np == 0},
        "fkc037_archive_sha256_matches": {"actual": bool(r37["sha256_intact"]), "expected": True, "passed": bool(r37["sha256_intact"])},
        "fkc037_all_artifacts_not_proved": {"actual": int(r37["all_artifacts_not_proved"]), "expected": 0, "passed": r37["all_artifacts_not_proved"] == 0},
        "fkc036_archive_sha256_matches": {"actual": bool(r36["sha256_intact"]), "expected": True, "passed": bool(r36["sha256_intact"])},
        "fkc036_ipc_lemmas_proved": {"actual": int(r36["ipc_lemmas"]["proved"]), "expected": int(hr["fkc036_expected_ipc_lemmas"]), "passed": r36["ipc_lemmas"]["proved"] == hr["fkc036_expected_ipc_lemmas"]},
        "fkc036_ipc_lemmas_not_proved": {"actual": i36_np, "expected": 0, "passed": i36_np == 0},
    })

    # --- E2: H2a, H2b, H2c ---
    e2_alloc_sum = e2_eval_sum = e2_law_np = e2_law_ks = e2_dm_np = e2_gsamp_ref = 0
    for aname in ("SURVIVAL_RETAIN", "UNIFORM"):
        for mode in ("FULL_REBUILD", "PERSISTENT_PROPAGATED", "NAIVE_NEW_ONLY"):
            for skey, lst in e2["snapshots"][aname][mode].items():
                for rec in lst:
                    e2_alloc_sum += abs(int(rec["cost_ledger"]["sk_eval_allocs"]))
                    e2_eval_sum += abs(int(rec["cost_ledger"]["sk_unique_evals_delta"]))
                    mv = rec["tier1_direct_mult_verify"]
                    e2_dm_np += int(mv["REFUTED"] + mv["INVALID_EVIDENCE"] + mv["UNRESOLVED"])
                    gv = rec["tier1_ground_sample_verify"]
                    e2_gsamp_ref += int(gv["REFUTED"])
                    if "tier2a_reducing_min" in rec:
                        teids = rec["tool_eids"]
                        for lw in rec["tier2a_reducing_min"] + rec["tier2b_balanced_min"]:
                            if lw.get("status") != "PROVED":
                                e2_law_np += 1
                            if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                                e2_law_ks += 1
    surv_par = sum(
        1 for r in e2["tier1_parity"]["SURVIVAL_RETAIN"]
        for sv in r["snapshots"].values() if sv["exact_parity"]
    )
    unif_par = sum(
        1 for r in e2["tier1_parity"]["UNIFORM"]
        for sv in r["snapshots"].values() if sv["exact_parity"]
    )
    e2_gs_dag_err = e2_gs_ref = 0
    for aname in ("SURVIVAL_RETAIN", "UNIFORM"):
        for mode in ("FULL_REBUILD", "PERSISTENT_PROPAGATED"):
            for g in e2["ground_sub_audits_p16"][aname][mode]:
                e2_gs_dag_err += int(g["dag_refuted"] + g["dag_invalid"] + g["dag_unresolved"])
                e2_gs_ref += int(g["refuted"])
    pers_rt_ok = bool(e2["persistent_state_checkpoint_parity"]["exact_parity"])

    h2a = pack({
        "all_modes_measured_sk_eval_allocs_zero": {"actual": e2_alloc_sum, "expected": 0, "passed": e2_alloc_sum == 0},
        "all_modes_measured_sk_unique_evals_delta_zero": {"actual": e2_eval_sum, "expected": 0, "passed": e2_eval_sum == 0},
        "surv_persistent_exact_tier1_parity_all_snaps": {"actual": surv_par, "expected": 28, "passed": surv_par == 28},
        "unif_persistent_exact_tier1_parity_all_snaps": {"actual": unif_par, "expected": 28, "passed": unif_par == 28},
        "all_admitted_universal_laws_not_proved": {"actual": e2_law_np, "expected": 0, "passed": e2_law_np == 0},
        "all_admitted_prim_ks_violations": {"actual": e2_law_ks, "expected": 0, "passed": e2_law_ks == 0},
        "all_direct_mult_not_proved": {"actual": e2_dm_np, "expected": 0, "passed": e2_dm_np == 0},
        "all_ground_sample_refuted": {"actual": e2_gsamp_ref, "expected": 0, "passed": e2_gsamp_ref == 0},
        "all_p16_ground_sub_dag_errors": {"actual": e2_gs_dag_err, "expected": 0, "passed": e2_gs_dag_err == 0},
        "all_p16_ground_sub_refuted": {"actual": e2_gs_ref, "expected": 0, "passed": e2_gs_ref == 0},
        "persistent_state_json_roundtrip_exact": {"actual": pers_rt_ok, "expected": True, "passed": pers_rt_ok},
    })

    scm = e2["cumulative_metrics"]["SURVIVAL_RETAIN"]
    n_ops_30 = sum(1 for x in scm if x["db_ops_saved_ratio"] >= 0.30)
    n_wall_25 = sum(1 for x in scm if x["wall_saved_ratio"] >= 0.25)
    n_law_85 = sum(1 for x in scm if x["p16_pers_over_full_law_ratio"] >= 0.85)
    p_ops = float(e2["paired_stats"]["surv_full_minus_pers_db_ops"]["wilcoxon_p_gt"])
    p_wall = float(e2["paired_stats"]["surv_full_minus_pers_wall"]["wilcoxon_p_gt"])
    h2b = pack({
        "surv_db_ops_saved_ratio_ge_0_30": {"actual": n_ops_30, "expected": ">=7/7 (>=0.30)", "passed": n_ops_30 >= 7},
        "surv_full_minus_pers_db_ops_p": {"actual": p_ops, "expected": f"<={alpha2}", "passed": p_ops <= alpha2},
        "surv_wall_saved_ratio_ge_0_25": {"actual": n_wall_25, "expected": ">=6/7 (>=0.25)", "passed": n_wall_25 >= 6},
        "surv_full_minus_pers_wall_p": {"actual": p_wall, "expected": f"<={alpha2}", "passed": p_wall <= alpha2},
        "surv_p16_pers_universal_min_laws_ge_0_85_of_full": {"actual": n_law_85, "expected": ">=7/7 (>=0.85)", "passed": n_law_85 >= 7},
    })

    n_retro_500 = sum(1 for x in scm if x["cum_retro_old_only_p8_p12_p16"] >= 500)
    n_retro_p16 = sum(1 for x in scm if x["p12_to_p16_fixed_tool_retro"] >= 50)
    n_miss_100 = sum(1 for x in scm if x["p16_pers_minus_naive_tier1"] >= 100)
    p_miss = float(e2["paired_stats"]["surv_p16_pers_minus_naive_active_tier1"]["wilcoxon_p_gt"])
    h2c = pack({
        "surv_cum_retro_old_only_ground_eqs_ge_500": {"actual": n_retro_500, "expected": ">=7/7 (>=500)", "passed": n_retro_500 >= 7},
        "surv_p12_to_p16_fixed_tool_retro_ge_50": {"actual": n_retro_p16, "expected": ">=7/7 (>=50)", "passed": n_retro_p16 >= 7},
        "surv_p16_pers_minus_naive_active_tier1_ge_100": {"actual": n_miss_100, "expected": ">=7/7 (>=100)", "passed": n_miss_100 >= 7},
        "surv_p16_pers_minus_naive_active_tier1_p": {"actual": p_miss, "expected": f"<={alpha2}", "passed": p_miss <= alpha2},
    })

    # --- E3: H3a, H3b, H3c, H3d ---
    e3a = e3["e3a_knowledge_from_knowledge"]
    k2_alloc = k2_eval = k2_np = k2_ks = k2_cp_ref = k2_gs_de = k2_gs_ref = 0
    for aname in ("SURVIVAL_RETAIN", "UNIFORM"):
        for r in e3a["k2_results"][aname]:
            k2_alloc += abs(int(r["cost_ledger"]["sk_eval_allocs"]))
            k2_eval += abs(int(r["cost_ledger"]["sk_unique_evals_delta"]))
            k2_cp_ref += int(r["by_operator"]["crit_pair"]["REFUTED"])
            teids = r["tool_eids"]
            for lw in r["k2a_min_new"] + r["k2b_min_new"]:
                if lw.get("status") != "PROVED":
                    k2_np += 1
                if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                    k2_ks += 1
        for g in e3a["ground_sub_audits_k2"][aname]:
            k2_gs_de += int(g["dag_refuted"] + g["dag_invalid"] + g["dag_unresolved"])
            k2_gs_ref += int(g["refuted"])
    n_k2_30 = sum(1 for r in e3a["k2_results"]["SURVIVAL_RETAIN"] if r["k2_min_new_total"] >= 30)
    h3a = pack({
        "k2_measured_sk_eval_allocs_zero": {"actual": k2_alloc, "expected": 0, "passed": k2_alloc == 0},
        "k2_measured_sk_unique_evals_delta_zero": {"actual": k2_eval, "expected": 0, "passed": k2_eval == 0},
        "surv_k2_min_new_total_ge_30": {"actual": n_k2_30, "expected": ">=7/7 (>=30)", "passed": n_k2_30 >= 7},
        "all_k2_admitted_not_proved": {"actual": k2_np, "expected": 0, "passed": k2_np == 0},
        "all_k2_admitted_prim_ks_violations": {"actual": k2_ks, "expected": 0, "passed": k2_ks == 0},
        "all_k2_crit_pair_refuted": {"actual": k2_cp_ref, "expected": 0, "passed": k2_cp_ref == 0},
        "all_k2_ground_sub_dag_errors": {"actual": k2_gs_de, "expected": 0, "passed": k2_gs_de == 0},
        "all_k2_ground_sub_refuted": {"actual": k2_gs_ref, "expected": 0, "passed": k2_gs_ref == 0},
    })

    mv_gain_diffs = e3a["paired_stats"]["surv_k2_multivar_gain"]["diffs"]
    mv_gain_p = float(e3a["paired_stats"]["surv_k2_multivar_gain"]["wilcoxon_p_gt"])
    mv_su_diffs = e3a["paired_stats"]["surv_minus_unif_enriched_multivar"]["diffs"]
    mv_su_p = float(e3a["paired_stats"]["surv_minus_unif_enriched_multivar"]["wilcoxon_p_gt"])
    n_mv_5 = sum(1 for d in mv_gain_diffs if d >= 5)
    n_mv_su = sum(1 for d in mv_su_diffs if d >= 1)
    h3b = pack({
        "surv_k2_adds_multivar_min_laws_ge_5": {"actual": n_mv_5, "expected": ">=6/7 (>=5)", "passed": n_mv_5 >= 6},
        "surv_k2_multivar_gain_p": {"actual": mv_gain_p, "expected": f"<={alpha3}", "passed": mv_gain_p <= alpha3},
        "surv_minus_unif_enriched_multivar_gt_0": {"actual": n_mv_su, "expected": ">=6/7 (>=1)", "passed": n_mv_su >= 6},
        "surv_minus_unif_enriched_multivar_p": {"actual": mv_su_p, "expected": f"<={alpha3}", "passed": mv_su_p <= alpha3},
    })

    ex_diffs = e3a["paired_stats"]["surv_explained_t2ab_k2_minus_t2a"]["diffs"]
    ex_p = float(e3a["paired_stats"]["surv_explained_t2ab_k2_minus_t2a"]["wilcoxon_p_gt"])
    n_ex_gt = sum(1 for d in ex_diffs if d >= 1)
    ex_bad = sum(
        int(x["traces_not_proved"])
        for aname in ("SURVIVAL_RETAIN", "UNIFORM")
        for x in e3a["deductive_explanation"][aname]
    )
    h3c = pack({
        "surv_explained_t2ab_k2_minus_t2a_gt_0": {"actual": n_ex_gt, "expected": ">=6/7 (>=1)", "passed": n_ex_gt >= 6},
        "surv_explained_t2ab_k2_minus_t2a_p": {"actual": ex_p, "expected": f"<={alpha3}", "passed": ex_p <= alpha3},
        "all_explanation_traces_not_proved": {"actual": ex_bad, "expected": 0, "passed": ex_bad == 0},
    })

    e3b = e3["e3b_online_incremental_feedback"]
    incr_recs = e3b["arms"]["INCR_ENDO_LAW_FB"]
    batch_recs = e3b["arms"]["BATCH_LAW_FB_TOTAL_MATCHED"]
    incr_th_alloc = sum(abs(int(r["final"]["theory_allocs"])) for r in incr_recs)
    n_saved_100 = sum(1 for r in incr_recs if r["final"]["online_law_evals_saved"] >= 100)
    fi_ops_diffs = e3b["paired_stats"]["full_minus_incr_theory_db_ops"]["diffs"]
    fi_ops_p = float(e3b["paired_stats"]["full_minus_incr_theory_db_ops"]["wilcoxon_p_gt"])
    fi_wall_p = float(e3b["paired_stats"]["full_minus_incr_theory_wall"]["wilcoxon_p_gt"])
    n_fi_ops = sum(1 for d in fi_ops_diffs if d >= 1)
    batch_ops_pos = all(int(r["final"]["batch_verifier_db_ops"]) > 0 for r in batch_recs)
    on_np = on_bn_mis = on_ks = 0
    for lst in e3b["arms"].values():
        for r in lst:
            ta = r["online_trace_audit"]
            on_np += int(ta["refuted"] + ta["invalid_evidence"] + ta["unresolved"])
            on_bn_mis += int(ta["bank_nf_mismatch"])
            on_ks += int(ta["prim_ks_violations"])
    max_gap = max(e3b["total_budget_gaps"].values())
    tol_b = int(reg_e3["e3b_online_incremental_feedback_config"]["budget_parity_tolerance"])
    h3d = pack({
        "incr_endo_theory_sk_allocs_zero": {"actual": incr_th_alloc, "expected": 0, "passed": incr_th_alloc == 0},
        "incr_endo_evals_saved_ge_100": {"actual": n_saved_100, "expected": ">=6/7 (>=100)", "passed": n_saved_100 >= 6},
        "full_minus_incr_theory_db_ops_gt_0": {"actual": n_fi_ops, "expected": ">=7/7 (>=1)", "passed": n_fi_ops >= 7},
        "full_minus_incr_theory_db_ops_p": {"actual": fi_ops_p, "expected": f"<={alpha3}", "passed": fi_ops_p <= alpha3},
        "full_minus_incr_theory_wall_p": {"actual": fi_wall_p, "expected": f"<={alpha3}", "passed": fi_wall_p <= alpha3},
        "batch_verifier_db_ops_all_positive": {"actual": batch_ops_pos, "expected": True, "passed": batch_ops_pos},
        "all_online_traces_not_proved": {"actual": on_np, "expected": 0, "passed": on_np == 0},
        "all_online_bank_nf_mismatch": {"actual": on_bn_mis, "expected": 0, "passed": on_bn_mis == 0},
        "all_online_prim_ks_violations": {"actual": on_ks, "expected": 0, "passed": on_ks == 0},
        "total_budget_gap_le_tol": {"actual": max_gap, "expected": f"<={tol_b}", "passed": max_gap <= tol_b},
    })

    # --- E4: H4a, H4b ---
    vb4 = reg_e4["extended_config"]["verification_budget"]
    cp_exact = sum(1 for v in e4["checkpoint_continuation_parity"].values() if v["exact_parity"])
    pd_np = ud_np = dang = 0
    for lst in e4["arms"].values():
        for r in lst:
            dang += int(r["final"]["dangling_or_cyclic_errors"])
            _, rf, iv, un = verify_sk_dag_nodes(
                r["promoted_dag"],
                max_steps=int(vb4["dag_max_steps"]),
                max_depth=int(vb4["dag_max_depth"]),
                max_ops=int(vb4["dag_max_ops"]),
            )
            pd_np += len(rf) + len(iv) + len(un)
            _, rf2, iv2, un2 = verify_sk_dag_nodes(
                r["u_hard_dag"],
                max_steps=int(vb4["dag_max_steps"]),
                max_depth=int(vb4["dag_max_depth"]),
                max_ops=int(vb4["dag_max_ops"]),
            )
            ud_np += len(rf2) + len(iv2) + len(un2)
    max_spr = max(e4["per_seed_alloc_spread"].values())
    tol4 = int(reg_e4["extended_config"]["alloc_parity_tolerance"])
    p64_law_np = p64_law_ks = 0
    for aname, lst in e4["endogenous_p64_laws"].items():
        for lr in lst:
            teids = lr["tool_eids"]
            for lw in lr["tier2a_reducing_min"] + lr["tier2b_balanced_min"]:
                if lw.get("status") != "PROVED":
                    p64_law_np += 1
                if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                    p64_law_ks += 1
    p64_gs_ri = p64_gs_unr = p64_gs_ref = 0
    for lst in e4["ground_sub_audits_p64"].values():
        for g in lst:
            p64_gs_ri += int(g["dag_refuted"] + g["dag_invalid"])
            p64_gs_unr += int(g["dag_unresolved"])
            p64_gs_ref += int(g["refuted"])

    b7_diffs = e4["paired_stats"]["fixed36_p64_vs_p32_beyond_sk7"]["diffs"]
    b7_p = float(e4["paired_stats"]["fixed36_p64_vs_p32_beyond_sk7"]["wilcoxon_p_gt"])
    n_b7_3k = sum(1 for d in b7_diffs if d >= 3000)
    j_ps = e4["jaccard_beyond_sk7_p64"]["per_seed"]
    n_j_lt = sum(1 for s in reg_e4["seeds"] if j_ps[str(s)]["FIXED36_H9_SURV__vs__NO_REUSE_H21"] < 0.15)
    fu_diffs = e4["paired_stats"]["fixed36_vs_unif_p64_u_hard"]["diffs"]
    fu_p = float(e4["paired_stats"]["fixed36_vs_unif_p64_u_hard"]["wilcoxon_p_gt"])
    n_fu_6 = sum(1 for d in fu_diffs if d >= 6)
    fn_diffs = e4["paired_stats"]["fixed36_vs_no_reuse_p64_u_hard"]["diffs"]
    fn_p = float(e4["paired_stats"]["fixed36_vs_no_reuse_p64_u_hard"]["wilcoxon_p_gt"])
    n_fn_4 = sum(1 for d in fn_diffs if d >= 4)

    h4a = pack({
        "checkpoint_parity_exact_all_3_modes": {"actual": cp_exact, "expected": 3, "passed": cp_exact == 3},
        "indep_promoted_dag_not_proved_all_arms": {"actual": pd_np, "expected": 0, "passed": pd_np == 0},
        "indep_u_hard_dag_not_proved_all_arms": {"actual": ud_np, "expected": 0, "passed": ud_np == 0},
        "dangling_or_cyclic_errors_all_arms": {"actual": dang, "expected": 0, "passed": dang == 0},
        "all_arms_exec_alloc_spread_le_tol": {"actual": max_spr, "expected": f"<={tol4}", "passed": max_spr <= tol4},
        "p64_endo_laws_not_proved": {"actual": p64_law_np, "expected": 0, "passed": p64_law_np == 0},
        "p64_endo_laws_prim_ks_violations": {"actual": p64_law_ks, "expected": 0, "passed": p64_law_ks == 0},
        "p64_ground_sub_dag_refuted_or_invalid": {"actual": p64_gs_ri, "expected": 0, "passed": p64_gs_ri == 0},
        "p64_ground_sub_dag_unresolved": {"actual": p64_gs_unr, "expected": 0, "passed": p64_gs_unr == 0},
        "p64_ground_sub_refuted": {"actual": p64_gs_ref, "expected": 0, "passed": p64_gs_ref == 0},
        "fixed36_p64_minus_p32_beyond_sk7": {"actual": n_b7_3k, "expected": ">=7/7 (>=3000)", "passed": n_b7_3k >= 7},
        "fixed36_p64_minus_p32_beyond_sk7_p": {"actual": b7_p, "expected": f"<={alpha4}", "passed": b7_p <= alpha4},
        "jaccard_fixed36_vs_no_reuse_lt_0_15": {"actual": n_j_lt, "expected": ">=7/7 (<0.15)", "passed": n_j_lt >= 7},
        "fixed36_minus_unif_p64_u_hard": {"actual": n_fu_6, "expected": ">=6/7 (>=6)", "passed": n_fu_6 >= 6},
        "fixed36_minus_unif_p64_u_hard_p": {"actual": fu_p, "expected": f"<={alpha4}", "passed": fu_p <= alpha4},
        "fixed36_minus_no_reuse_p64_u_hard": {"actual": n_fn_4, "expected": ">=6/7 (>=4)", "passed": n_fn_4 >= 6},
        "fixed36_minus_no_reuse_p64_u_hard_p": {"actual": fn_p, "expected": f"<={alpha4}", "passed": fn_p <= alpha4},
    })

    uh_diffs = e4["paired_stats"]["fixed36_p64_vs_p32_u_hard"]["diffs"]
    uh_p = float(e4["paired_stats"]["fixed36_p64_vs_p32_u_hard"]["wilcoxon_p_gt"])
    n_uh_3 = sum(1 for d in uh_diffs if d >= 3)
    h4b = pack({
        "fixed36_p64_minus_p32_u_hard_ge_3": {"actual": n_uh_3, "expected": ">=6/7 (>=3)", "passed": n_uh_3 >= 6},
        "fixed36_p64_minus_p32_u_hard_p": {"actual": uh_p, "expected": f"<={alpha4}", "passed": uh_p <= alpha4},
    })

    hyps = {
        "H1a": h1a, "H1b": h1b,
        "H2a": h2a, "H2b": h2b, "H2c": h2c,
        "H3a": h3a, "H3b": h3b, "H3c": h3c, "H3d": h3d,
        "H4a": h4a, "H4b": h4b,
    }
    n_sup = sum(1 for v in hyps.values() if v["verdict"] == "SUPPORTED")
    return {
        "phase": "FKC-039",
        "core_version": CORE_VERSION,
        "total_hypotheses": len(hyps),
        "supported_count": n_sup,
        "not_supported_count": len(hyps) - n_sup,
        "hypotheses": hyps,
    }


def _load_registries():
    return {
        "E1": parse_strict_json((REG_DIR / REGISTRY_FILES[0]).read_text(encoding="utf-8")),
        "E2": parse_strict_json((REG_DIR / REGISTRY_FILES[1]).read_text(encoding="utf-8")),
        "E3": parse_strict_json((REG_DIR / REGISTRY_FILES[2]).read_text(encoding="utf-8")),
        "E4": parse_strict_json((REG_DIR / REGISTRY_FILES[3]).read_text(encoding="utf-8")),
    }


def _execute_once(scale):
    t_start = time.perf_counter()
    regs = _load_registries()
    sk_panels = build_panels()[0]
    u_hard_typ = {k for k in sk_panels["u_hard"] if hm_infer_canon_key(k) is not None}
    u_hard_untyp = sk_panels["u_hard"] - u_hard_typ
    limits = dict(DEFAULT_LIMITS)

    e1 = run_e1(regs["E1"], sk_panels, limits)
    e2, frozen_p16 = run_e2(regs["E2"], sk_panels, u_hard_typ, u_hard_untyp, limits, scale)
    e3 = run_e3(regs["E3"], frozen_p16, sk_panels, u_hard_typ, u_hard_untyp, limits, scale)
    del frozen_p16
    e4 = run_e4(regs["E4"], regs["E2"], regs["E3"], sk_panels, u_hard_typ, u_hard_untyp, limits, scale)
    verdicts = evaluate_all_verdicts(regs, e1, e2, e3, e4)

    reg_sums = {fn: sha256_file(REG_DIR / fn) for fn in REGISTRY_FILES}
    code_sums = {
        rel: sha256_file(REPO_ROOT / rel)
        for rel in CODE_FILES_TO_HASH
        if (REPO_ROOT / rel).exists()
    }
    meta = {
        "phase": "FKC-039",
        "core_version": CORE_VERSION,
        "scale": float(scale),
        "compute_mode": "CPU_ONLY_ZERO_GRADIENT",
        "python_version": sys.version,
        "platform": platform.platform(),
        "git": _git_info(),
        "registry_sha256": reg_sums,
        "code_sha256": code_sums,
        "total_wall_sec": round(time.perf_counter() - t_start, 4),
    }
    return {"meta": meta, "e1": e1, "e2": e2, "e3": e3, "e4": e4, "verdicts": verdicts}


def main():
    ap = argparse.ArgumentParser(description="FKC-039 confirmatory runner (ProtoMindCore v1.3.0)")
    ap.add_argument("--scale", type=float, default=1.0, help="Budget scale factor (1.0 = full confirmatory)")
    ap.add_argument("--out", type=str, default=str(FKC_DIR / "results" / "run.zip"), help="Output run.zip path")
    ap.add_argument("--allow-dirty", action="store_true", help="Allow uncommitted code/registry (smoke tests only)")
    ap.add_argument("--check-determinism", action="store_true", help="Run twice and confirm byte-exact clock-stripped JSON")
    args = ap.parse_args()

    ginfo = _git_info()
    if args.scale >= 1.0 and ginfo["code_or_registry_dirty"] and not args.allow_dirty:
        print(f"ERROR: Refusing full-scale confirmatory run with dirty code/registry:\n{ginfo['dirty_paths']}")
        sys.exit(2)

    bundle = _execute_once(args.scale)
    if args.check_determinism:
        b2 = _execute_once(args.scale)
        for key in ("e1", "e2", "e3", "e4", "verdicts"):
            h1 = sha256_json(strip_clocks(bundle[key]))
            h2 = sha256_json(strip_clocks(b2[key]))
            if h1 != h2:
                print(f"ERROR: Determinism mismatch in {key}: {h1} != {h2}")
                sys.exit(3)
        print("[DETERMINISM] Byte-exact clock-stripped JSON across two runs: PASS")

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in ("meta", "e1", "e2", "e3", "e4", "verdicts"):
            payload = dumps_strict_json(bundle[name], separators=(",", ":")).encode("utf-8")
            zf.writestr(f"{name}.json", payload)

    z_sha = sha256_file(out_path)
    vs = bundle["verdicts"]
    print(f"\n[FKC-039 COMPLETE] scale={args.scale} wall={bundle['meta']['total_wall_sec']:.1f}s out={out_path} sha256={z_sha}")
    print(f"Verdicts: {vs['supported_count']}/{vs['total_hypotheses']} SUPPORTED")
    for hid, hd in vs["hypotheses"].items():
        failed = [k for k, v in hd["checks"].items() if not v["passed"]]
        print(f"  {hid}: {hd['verdict']}" + ("" if not failed else f" (failed: {', '.join(failed)})"))


if __name__ == "__main__":
    main()
