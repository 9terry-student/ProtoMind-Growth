"""FKC-037 prospectively registered experiment runner (CPU-only, zero gradient).

Executes four cleanly separated studies on standalone `protomind_core` v1.1.0:
  - E1: Hardened 4-valued verifier isolation (incl. lazy import m6), 17-case
        control battery (m1-m4, D1), expanded sk_engine vs fkc031 equivalence
        incl. 500 derived-tool rules with need_raw=True/False (m5), and separate
        read-only re-audit of frozen FKC-036 `run.zip`.
  - E2: Causal decomposition of the learning principle (7 matched-alloc arms x 7
        seeds @ 600k exec_allocs: UNIFORM, SURVIVAL_RESET, SURVIVAL_RETAIN,
        HINDSIGHT_RESET, HINDSIGHT_RETAIN, NO_REUSE_LONG, RAND_TOOL) with full
        multi-category cost_ledger and complete bank/u_hard DAG archival.
  - E3: Extended 16-period (1.2M exec_allocs) standalone autonomous expansion with
        live P8->P16 JSON checkpoint continuation, bit-exact parity audit across
        3 policy modes, intrinsic behavioral taxonomy, tool reuse concentration,
        cross-policy Jaccard divergence, P8/P16 law audits (incl. independent
        verifier ground-sub audit, D6), and preserved substantive knowledge catalog.
  - E4: Online verified-law feedback inside ongoing expansion under full total-
        budget parity (BASE_NO_LAW, LAW_FB_TOTAL_MATCHED, LAW_FB_EXEC_MATCHED_DIAG)
        plus concise secondary compact/guided external solver transfer diagnostic.

EVALUATOR_ONLY panels and behavioral taxonomies are computed strictly post-hoc
inside this runner and are NEVER exposed to `protomind_core`.
"""

import argparse
import ast
from collections import Counter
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
from protomind_core.sk_engine import (
    DEFAULT_LIMITS,
    eval_demand as core_eval_demand,
    key_to_json,
)

from fkc031.sk_core import eval_demand as ref_fkc031_eval_demand
from fkc034.sk_core import build_panels
from fkc035.ipc_stack import hm_infer_canon_key

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FKC_DIR = REPO_ROOT / "fkc037"
REG_DIR = FKC_DIR / "registry"
CORE_DIR = REPO_ROOT / "protomind_core"

CODE_FILES_TO_HASH = [
    "protomind_core/__init__.py",
    "protomind_core/__main__.py",
    "protomind_core/sk_engine.py",
    "protomind_core/verifier.py",
    "protomind_core/core.py",
    "fkc037/__init__.py",
    "fkc037/run.py",
    "fkc037/verify.py",
]

REGISTRY_FILES = [
    "E1_VERIFIER_V1_1_AND_REAUDIT.json",
    "E2_LEARNING_PRINCIPLE_DECOMPOSITION.json",
    "E3_EXTENDED_STANDALONE_EXPANSION.json",
    "E4_LAW_FEEDBACK_AND_SECONDARY_TRANSFER.json",
]

CLOCK_KEYS = {
    "wall_sec",
    "policy_wall_sec",
    "verify_wall_sec",
    "theory_wall_sec",
    "rewrite_wall_sec",
    "total_wall_sec",
    "clocks_sec",
}

# EVALUATOR_ONLY reference catalog of well-known classical combinators (never seen by Core)
CLASSIC_REF_MAP = {
    (1, 0): "I",
    (2, 0): "K",
    (2, 1): "KI",
    (1, (0, 0)): "M",
    (2, (1, 0)): "T",
    (2, ((0, 1), 1)): "W",
    (3, (0, (1, 2))): "B",
    (3, ((0, 2), 1)): "C",
    (3, ((0, 2), (1, 2))): "S",
    (2, (0, (0, 1))): "C2",
    (3, (0, (1, (1, 2)))): "D",
    (3, ((2, 0), 1)): "V",
    (2, (1, (0, 1))): "O",
    (2, (0, (1, 1))): "L",
    (2, (1, ((0, 0), 1))): "U",
    (3, ((0, (1, 2)), 2)): "S_rev_like",
    (4, (0, (1, (2, 3)))): "B1",
    (4, ((0, (1, 3)), (2, 3))): "Phi",
    (4, ((0, (1, 2)), (1, 3))): "Psi",
    (4, ((0, 1), (2, 3))): "B2_like",
    (4, (((0, 1), 3), 2)): "C_star",
    (1, ((0, 0), 0)): "M3",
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
        return [strip_clocks(v) for v in obj]
    return obj


def git_info():
    def rg(args):
        cp = subprocess.run(["git", "-C", str(REPO_ROOT)] + args, capture_output=True, text=True, check=False)
        return cp.stdout.strip() if cp.returncode == 0 else None

    head = rg(["rev-parse", "HEAD"])
    branch = rg(["rev-parse", "--abbrev-ref", "HEAD"])
    st = rg(["status", "--porcelain", "--", "protomind_core", "fkc037"]) or ""
    dirty = []
    for ln in st.splitlines():
        p = ln[3:].strip().strip('"')
        if p.startswith("fkc037/results") or "__pycache__" in p:
            continue
        dirty.append(ln)
    return {
        "head": head,
        "branch": branch,
        "code_or_registry_dirty": len(dirty) > 0,
        "dirty_entries": dirty,
    }


def wilcoxon_onesided_gt(diffs):
    """Exact one-sided Wilcoxon signed-rank test (zeros dropped, avg ranks for ties)."""
    nz = [float(d) for d in diffs if d != 0]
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
    diffs = [a - b for a, b in zip(xs, ys)]
    return {
        "label": label,
        "diffs": diffs,
        "median_diff": statistics.median(diffs),
        "mean_diff": round(statistics.mean(diffs), 4),
        "n_gt_0": sum(1 for d in diffs if d > 0),
        "n_ge_0": sum(1 for d in diffs if d >= 0),
        "wilcoxon_p_gt": wilcoxon_onesided_gt(diffs),
    }


def _score_keys_posthoc(keys_set, sk_panels, u_hard_typ, u_hard_untyp):
    uh = keys_set & sk_panels["u_hard"]
    return {
        "beyond_sk7": len(keys_set - sk_panels["raw_sk_7"]),
        "u_core": len(keys_set & sk_panels["u_core"]),
        "u_ext": len(keys_set & sk_panels["u_ext"]),
        "u_hard": len(uh),
        "u_hard_typable": len(uh & u_hard_typ),
        "u_hard_untypable": len(uh & u_hard_untyp),
        "u5_a3": len(keys_set & sk_panels["u5_a3"]),
    }


def _format_canon_lambda(key):
    """Readable lambda representation of a canonical de Bruijn level key [arity, body]."""
    arity, body = key
    def fmt(node):
        if isinstance(node, int):
            return f"x{node}"
        if isinstance(node, tuple) and node[0] == "L":
            return f"(lam x{node[1]}. {fmt(node[2])})"
        return f"({fmt(node[0])} {fmt(node[1])})"
    if arity == 0:
        return fmt(body)
    vars_s = " ".join(f"x{i}" for i in range(arity))
    return f"lam {vars_s}. {fmt(body)}"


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
        elif isinstance(node, tuple):
            if node[0] == "L":
                has_inner_lam = True
                walk(node[2], False)
            else:
                walk(node[0], True)
                walk(node[1], False)

    walk(body, False)
    if arity == 0:
        return {
            "arity": 0, "relevant": False, "linear_bci": False,
            "erasing": False, "duplicating": False, "permuting": False,
            "higher_order": higher_order, "has_inner_lam": has_inner_lam,
        }
    erasing = any(c == 0 for c in counts)
    duplicating = any(c >= 2 for c in counts)
    relevant = not erasing
    linear_bci = (not erasing) and (not duplicating)
    first_seen = []
    seen = set()
    for v in occ_order:
        if v not in seen:
            seen.add(v)
            first_seen.append(v)
    permuting = first_seen != sorted(first_seen)
    return {
        "arity": arity,
        "relevant": relevant,
        "linear_bci": linear_bci,
        "erasing": erasing,
        "duplicating": duplicating,
        "permuting": permuting,
        "higher_order": higher_order,
        "has_inner_lam": has_inner_lam,
    }


def compute_behavioral_taxonomy(id_key, id_dl):
    n = len(id_key)
    arity_hist = Counter()
    c_rel = c_lin = c_era = c_dup = c_perm = c_ho = c_ilam = 0
    for k in id_key:
        b = _classify_key_behavior(k)
        arity_hist[str(min(6, b["arity"]))] += 1
        if b["relevant"]: c_rel += 1
        if b["linear_bci"]: c_lin += 1
        if b["erasing"]: c_era += 1
        if b["duplicating"]: c_dup += 1
        if b["permuting"]: c_perm += 1
        if b["higher_order"]: c_ho += 1
        if b["has_inner_lam"]: c_ilam += 1
    dls = sorted(id_dl)
    def q(p):
        idx = min(len(dls) - 1, int(round(p * (len(dls) - 1))))
        return int(dls[idx])
    return {
        "n_keys": n,
        "arity_hist": {str(a): int(arity_hist.get(str(a), 0)) for a in range(7)},
        "relevant_frac": round(c_rel / n, 6),
        "linear_bci_frac": round(c_lin / n, 6),
        "erasing_frac": round(c_era / n, 6),
        "duplicating_frac": round(c_dup / n, 6),
        "permuting_frac": round(c_perm / n, 6),
        "higher_order_frac": round(c_ho / n, 6),
        "inner_lambda_frac": round(c_ilam / n, 6),
        "dl_quantiles": {"min": q(0.0), "p25": q(0.25), "median": q(0.5), "p75": q(0.75), "max": q(1.0)},
    }


def gini_and_norm_entropy(counts):
    vals = [float(c) for c in counts]
    n = len(vals)
    tot = sum(vals)
    if n == 0 or tot <= 0.0:
        return {"gini": None, "norm_entropy": None, "nonzero": 0, "total": 0}
    sv = sorted(vals)
    num = sum((2 * (i + 1) - n - 1) * v for i, v in enumerate(sv))
    gini = num / (n * tot)
    ent = -sum((v / tot) * math.log(v / tot) for v in vals if v > 0.0)
    nent = (ent / math.log(n)) if n > 1 else 0.0
    return {
        "gini": round(gini, 6),
        "norm_entropy": round(nent, 6),
        "nonzero": sum(1 for v in vals if v > 0),
        "total": int(tot),
    }


def _bracket_abs(var_lvl, term):
    if isinstance(term, int):
        if term == var_lvl:
            return (("S", "K"), "K")
        return ("K", term)
    if isinstance(term, str):
        return ("K", term)
    if isinstance(term, tuple) and term[0] == "L":
        inner = _bracket_abs(term[1], term[2])
        return _bracket_abs(var_lvl, inner)
    return (("S", _bracket_abs(var_lvl, term[0])), _bracket_abs(var_lvl, term[1]))


def key_to_sk_term(key):
    arity, body = key
    cur = body
    for v in range(arity - 1, -1, -1):
        cur = _bracket_abs(v, cur)
    return cur


def _enum_sk_trees(n_leaves):
    if n_leaves == 1:
        yield "K"
        yield "S"
        return
    for i in range(1, n_leaves):
        for lt in _enum_sk_trees(i):
            for rt in _enum_sk_trees(n_leaves - i):
                yield (lt, rt)


# ---------------------------------------------------------------------------
# E1: Isolation, 4-Valued Control Battery, Expanded Equivalence, FKC-036 Re-Audit
# ---------------------------------------------------------------------------

def run_e1(reg_e1, sk_panels, limits):
    t0 = time.perf_counter()

    # 1. AST isolation
    bad_fkc = []
    for p in sorted(CORE_DIR.glob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for nd in ast.walk(tree):
            if isinstance(nd, ast.Import):
                for a in nd.names:
                    if a.name.startswith("fkc"):
                        bad_fkc.append((p.name, a.name))
            elif isinstance(nd, ast.ImportFrom):
                if (nd.module or "").startswith("fkc"):
                    bad_fkc.append((p.name, nd.module))
    vtree = ast.parse((CORE_DIR / "verifier.py").read_text(encoding="utf-8"))
    vmods = set()
    vrel = []
    for nd in ast.walk(vtree):
        if isinstance(nd, ast.Import):
            for a in nd.names:
                vmods.add(a.name.split(".")[0])
        elif isinstance(nd, ast.ImportFrom):
            if nd.level and nd.level > 0:
                vrel.append(nd.module or ".")
            elif nd.module:
                vmods.add(nd.module.split(".")[0])
    verifier_stdlib_only = (len(vrel) == 0) and all(m in sys.stdlib_module_names for m in vmods)

    # Fresh subprocess check for lazy import (m6 fix)
    lazy_code = (
        "import sys; import protomind_core.verifier; "
        "assert 'protomind_core.core' not in sys.modules; "
        "assert 'protomind_core.sk_engine' not in sys.modules; "
        "print('LAZY_OK')"
    )
    cp = subprocess.run(
        [sys.executable, "-B", "-c", lazy_code],
        cwd=str(REPO_ROOT), capture_output=True, text=True, check=False,
    )
    lazy_ok = (cp.returncode == 0 and cp.stdout.strip() == "LAZY_OK")

    # 2. Control battery
    bat = run_control_battery()

    # 3. Expanded engine equivalence vs fkc031 (incl. 500 derived-tool rules w/ need_raw=True/False)
    raw_checked = 0
    raw_mism = 0
    raw_keys = set()
    for nl in range(1, 8):
        for tr in _enum_sk_trees(nl):
            raw_checked += 1
            r1 = core_eval_demand(tr, rules=None, need_raw=False, **limits)
            r2 = ref_fkc031_eval_demand(tr, rules=None, need_raw=False, **limits)
            if r1 != r2:
                raw_mism += 1
            if r1[0]:
                raw_keys.add((r1[2], r1[4]))

    uext_checked = 0
    uext_mism = 0
    for k in sorted(sk_panels["u_ext"], key=str):
        a, b = k
        uext_checked += 1
        r1 = core_eval_demand(b, rules=None, base_level=a, need_raw=False, **limits)
        r2 = ref_fkc031_eval_demand(b, rules=None, base_level=a, need_raw=False, **limits)
        if r1 != r2:
            uext_mism += 1
        sk_t = key_to_sk_term(k)
        uext_checked += 1
        s1 = core_eval_demand(sk_t, rules=None, need_raw=False, **limits)
        s2 = ref_fkc031_eval_demand(sk_t, rules=None, need_raw=False, **limits)
        if s1 != s2:
            uext_mism += 1

    # m5 fix: 500 deterministic multi-depth derived-tool rules applications (need_raw=True & False)
    n_der = int(reg_e1["engine_equivalence_check"]["derived_tool_cases"])
    drng = random.Random(int(reg_e1["engine_equivalence_check"]["derived_tool_rng_seed"]))
    rules_core = [None, None]
    rules_ref = [None, None]
    def _datom(i):
        return "K" if i == 0 else ("S" if i == 1 else ("D", i))
    der_checked_true = 0
    der_checked_false = 0
    der_mism = 0
    # Seed initial bank with small compiled rules up to depth 3+
    while der_checked_true < n_der:
        n_id = len(rules_core)
        fi = drng.randrange(n_id)
        ai = drng.randrange(n_id)
        if drng.random() < 0.35 and n_id >= 4:
            bi = drng.randrange(n_id)
            expr = ((_datom(fi), _datom(ai)), _datom(bi))
        else:
            expr = (_datom(fi), _datom(ai))
        rt1 = core_eval_demand(expr, rules=rules_core, need_raw=True, **limits)
        rt2 = ref_fkc031_eval_demand(expr, rules=rules_ref, need_raw=True, **limits)
        der_checked_true += 1
        if rt1 != rt2:
            der_mism += 1
        rf1 = core_eval_demand(expr, rules=rules_core, need_raw=False, **limits)
        rf2 = ref_fkc031_eval_demand(expr, rules=rules_ref, need_raw=False, **limits)
        der_checked_false += 1
        if rf1 != rf2:
            der_mism += 1
        if rt1[0] and len(rules_core) < 40 and drng.random() < 0.5:
            rules_core.append(rt1[3])
            rules_ref.append(rt2[3])

    # 4. Separate read-only re-audit of frozen FKC-036 archive under hardened v1.1.0 verifier
    p36 = REPO_ROOT / reg_e1["parent_archive_path_readonly"]
    exp_sha = reg_e1["parent_archive_sha256"]
    sha_before = sha256_file(p36)
    with zipfile.ZipFile(p36, "r") as z36:
        fe2 = parse_strict_json(z36.read("e2.json"))
        fe3 = parse_strict_json(z36.read("e3.json"))

    e2_dag_p = e2_dag_r = e2_dag_i = e2_dag_u = 0
    db_maps = {}
    sk_maps = {}
    for arm, lst in fe2["arms"].items():
        for rec in lst:
            dag = rec["extracted_dag"]
            dm, rf, iv, un = verify_sk_dag_nodes(dag, max_steps=8000)
            e2_dag_p += max(0, len(dm) - 2)
            e2_dag_r += len(rf)
            e2_dag_i += len(iv)
            e2_dag_u += len(un)
            db_maps[(arm, rec["seed"])] = dm
            sk_maps[(arm, rec["seed"])] = dag

    e2_law_p = e2_law_r = e2_law_i = e2_law_u = e2_law_ks = 0
    wc_agree = wc_disagree = 0
    wc_counts = Counter()
    for arm, lst in fe2["laws"].items():
        for rec in lst:
            teids = rec["tool_eids"]
            dm = db_maps[(arm, rec["seed"])]
            dag = sk_maps[(arm, rec["seed"])]
            ldb = [dm[e] for e in teids]
            lsk = expand_dag_to_sk(dag, teids, max_leaves=4096)
            for lw in rec["t_min_laws"]:
                if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                    e2_law_ks += 1
                sv, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=8000)
                if sv == VerifyStatus.PROVED:
                    e2_law_p += 1
                elif sv == VerifyStatus.REFUTED:
                    e2_law_r += 1
                elif sv == VerifyStatus.INVALID_EVIDENCE:
                    e2_law_i += 1
                else:
                    e2_law_u += 1
                indep_wc = classify_law_weak_vs_ext(lw["lhs"], lw["rhs"], lsk) if all(s is not None for s in lsk) else "weak_unresolved"
                wc_counts[indep_wc] += 1
                if indep_wc == lw.get("weak_class"):
                    wc_agree += 1
                else:
                    wc_disagree += 1

    lmap36 = {r["seed"]: r for r in fe2["laws"]["CORE_V1_UNIFORM"]}
    sp_p = sp_r = sp_i = sp_u = 0
    sp_weak = sp_eta = 0
    nf_p = nf_r = nf_i = nf_u = 0
    for s_str, srec in fe2["simplification"].items():
        s = int(s_str)
        lrec = lmap36[s]
        teids = lrec["tool_eids"]
        v_laws = lrec["t_min_laws"]
        dm = db_maps[("CORE_V1_UNIFORM", s)]
        dag = sk_maps[("CORE_V1_UNIFORM", s)]
        ldb = [dm[e] for e in teids]
        lsk = expand_dag_to_sk(dag, teids, max_leaves=4096)
        lc = {}
        wc = {}
        for cname in ("random_corpus", "observed_corpus"):
            for item in srec[cname]["records"]:
                ss, rsn_s, _ = verify_rewrite_trace(
                    item["orig"], item["rewritten"], item["trace"], v_laws, len(teids),
                    lemma_db=ldb, lemma_sk=lsk, _law_cache=lc, _weak_cache=wc,
                )
                if ss == VerifyStatus.PROVED:
                    sp_p += 1
                    if rsn_s == "proved_structural_weak": sp_weak += 1
                    else: sp_eta += 1
                elif ss == VerifyStatus.REFUTED: sp_r += 1
                elif ss == VerifyStatus.INVALID_EVIDENCE: sp_i += 1
                else: sp_u += 1
                sn, _ = verify_open_equiv_db(item["orig"], item["rewritten"], ldb, max_steps=8000)
                if sn == VerifyStatus.PROVED: nf_p += 1
                elif sn == VerifyStatus.REFUTED: nf_r += 1
                elif sn == VerifyStatus.INVALID_EVIDENCE: nf_i += 1
                else: nf_u += 1

    e3_p = e3_r = e3_i = e3_u = 0
    for lst in fe3["arms"].values():
        for rec in lst:
            p, rf, iv, un = verify_ipc_lemma_library(rec["extracted_lemmas"], max_nodes=128)
            e3_p += p; e3_r += len(rf); e3_i += len(iv); e3_u += len(un)
    sha_after = sha256_file(p36)

    return {
        "isolation": {
            "protomind_core_zero_fkc_imports": len(bad_fkc) == 0,
            "bad_fkc_imports": bad_fkc,
            "verifier_stdlib_only_imports": verifier_stdlib_only,
            "verifier_imported_modules": sorted(vmods),
            "verifier_relative_imports": vrel,
            "verifier_import_does_not_load_core_or_engine": lazy_ok,
        },
        "control_battery": bat,
        "engine_equivalence": {
            "raw_sk_7_trees_checked": raw_checked,
            "raw_sk_7_mismatches": raw_mism,
            "raw_sk_7_unique_keys": len(raw_keys),
            "raw_sk_7_matches_panel_set": raw_keys == sk_panels["raw_sk_7"],
            "u_ext_evals_checked": uext_checked,
            "u_ext_mismatches": uext_mism,
            "derived_rules_pool_size": len(rules_core) - 2,
            "derived_rules_need_raw_true_checked": der_checked_true,
            "derived_rules_need_raw_false_checked": der_checked_false,
            "derived_rules_mismatches": der_mism,
        },
        "fkc036_readonly_reaudit": {
            "expected_sha256": exp_sha,
            "sha256_before": sha_before,
            "sha256_after": sha_after,
            "sha256_intact": (sha_before == exp_sha and sha_after == exp_sha),
            "e2_dag_nodes": {"proved": e2_dag_p, "refuted": e2_dag_r, "invalid_evidence": e2_dag_i, "unresolved": e2_dag_u},
            "e2_t_min_laws": {
                "proved": e2_law_p, "refuted": e2_law_r, "invalid_evidence": e2_law_i,
                "unresolved": e2_law_u, "prim_ks_violations": e2_law_ks,
                "indep_weak_class_counts": dict(wc_counts),
                "weak_class_agree_with_archived": wc_agree,
                "weak_class_disagree_with_archived": wc_disagree,
            },
            "e2_simp_structural_live_recheck": {
                "proved": sp_p, "refuted": sp_r, "invalid_evidence": sp_i, "unresolved": sp_u,
                "proved_weak": sp_weak, "proved_beta_eta": sp_eta,
            },
            "e2_simp_nf": {"proved": nf_p, "refuted": nf_r, "invalid_evidence": nf_i, "unresolved": nf_u},
            "e3_ipc_lemmas": {"proved": e3_p, "refuted": e3_r, "invalid_evidence": e3_i, "unresolved": e3_u},
        },
        "wall_sec": round(time.perf_counter() - t0, 4),
    }


def _scale_schedule(base_sched, scale):
    if scale >= 1.0:
        return list(base_sched)
    return [max(1, int(round(x * max(0.4, scale)))) if x > 0 else 0 for x in base_sched]


def _extract_u_hard_eids(core, u_hard_set):
    return [int(eid) for eid, k in enumerate(core.id_key) if k in u_hard_set]


def _tool_reuse_stats(core):
    teids = core.promoted_tool_eids
    if not teids:
        return {"push": gini_and_norm_entropy([]), "bank_parent": gini_and_norm_entropy([]), "per_tool_pushes": [], "per_tool_bank_parents": []}
    pushes = list(core.action_push_counts[2:])
    p_cnt = Counter()
    for pair in core.id_pair[2:]:
        if pair is not None:
            p_cnt[pair[0]] += 1
            p_cnt[pair[1]] += 1
    bp = [int(p_cnt.get(e, 0)) for e in teids]
    return {
        "push": gini_and_norm_entropy(pushes),
        "bank_parent": gini_and_norm_entropy(bp),
        "per_tool_pushes": [int(x) for x in pushes],
        "per_tool_bank_parents": bp,
    }


def _pairwise_jaccard(arms_keys_by_seed, seeds, raw_sk_7):
    arm_names = list(arms_keys_by_seed.keys())
    per_seed = {}
    pair_lists = {}
    for s in seeds:
        per_seed[str(s)] = {}
        for i, a in enumerate(arm_names):
            sa = arms_keys_by_seed[a][s] - raw_sk_7
            for b in arm_names[i + 1:]:
                sb = arms_keys_by_seed[b][s] - raw_sk_7
                u = len(sa | sb)
                j = round(len(sa & sb) / u, 6) if u > 0 else 0.0
                pk = f"{a}__vs__{b}"
                per_seed[str(s)][pk] = j
                pair_lists.setdefault(pk, []).append(j)
    medians = {pk: round(statistics.median(vs), 6) for pk, vs in pair_lists.items()}
    return {"per_seed": per_seed, "median": medians}


# ---------------------------------------------------------------------------
# E2: Causal Decomposition of the Learning Principle (8 periods, 600k allocs)
# ---------------------------------------------------------------------------

def run_e2(reg_e2, sk_panels, u_hard_typ, u_hard_untyp, limits, scale):
    t0 = time.perf_counter()
    seeds = list(reg_e2["seeds"])
    cc = reg_e2["core_config"]
    periods = int(cc["periods"])
    alloc_p = int(cc["allocs_per_period"]) if scale >= 1.0 else max(3600, int(round(cc["allocs_per_period"] * scale)))
    stall = int(cc["max_consec_cached_eps"]) if scale >= 1.0 else max(500, int(round(cc["max_consec_cached_eps"] * scale)))
    sched = _scale_schedule(cc["tool_add_schedule"], scale)

    arms_out = {}
    keys_by_seed = {}
    for arm in reg_e2["arms"]:
        aname = arm["name"]
        arms_out[aname] = []
        keys_by_seed[aname] = {}
        for s in seeds:
            cfg = CoreConfig(
                seed=int(s),
                periods=periods,
                allocs_per_period=alloc_p,
                max_consec_cached_eps=stall,
                horizon=int(arm["horizon"]),
                policy_mode=arm["policy_mode"],
                policy_retain=bool(arm["policy_retain"]),
                policy_retain_decay=float(cc["policy_retain_decay"]),
                policy_prune_threshold=float(cc["policy_prune_threshold"]),
                flush_final_batch=bool(cc["flush_final_batch"]),
                expand=bool(arm["expand"]),
                extract_mode=arm["extract_mode"],
                tool_add_schedule=list(sched) if arm["expand"] else [0] * periods,
                limits=dict(limits),
                hindsight_update_every_eps=int(cc["policy_update_every_eps"]),
                hindsight_iter_decay=float(cc["policy_iter_decay"]),
                hindsight_epsilon_explore=float(cc["policy_epsilon_explore"]),
                hindsight_backoff_weights=dict(cc["backoff_weights"]),
            )
            core = ProtoMindCore(cfg)
            p_scores = []
            for _ in range(periods):
                rec = core.step_period()
                sc = _score_keys_posthoc(set(core.id_key), sk_panels, u_hard_typ, u_hard_untyp)
                rec_s = dict(rec)
                rec_s.update(sc)
                p_scores.append(rec_s)

            kset = set(core.id_key)
            keys_by_seed[aname][s] = kset
            fsc = _score_keys_posthoc(kset, sk_panels, u_hard_typ, u_hard_untyp)
            teids = core.promoted_tool_eids
            uhe = _extract_u_hard_eids(core, sk_panels["u_hard"])
            ckpt_bytes = len(dumps_strict_json(strip_clocks(core.checkpoint()), separators=(",", ":")).encode("utf-8"))
            ledger = core.cost_ledger()
            ledger["checkpoint_bytes"] = ckpt_bytes
            ledger["allocs_per_unique_eval"] = round(core.exec_allocs / max(1, core.unique_eval_calls), 4)
            ledger["abstain_rate"] = round(core.abstains / max(1, core.unique_eval_calls), 6)

            dm_new = sum(1 for x in core.id_derived_mediated[2:] if x)
            n_new = max(1, len(core.id_key) - 2)
            arms_out[aname].append({
                "seed": int(s),
                "arm": aname,
                "final": {
                    **fsc,
                    "bank_size": len(core.id_key),
                    "discovered_unique": len(core.discovered),
                    "exec_allocs": int(core.exec_allocs),
                    "unique_eval_calls": int(core.unique_eval_calls),
                    "cache_hits": int(core.cache_hits),
                    "episodes": int(core.total_episodes),
                    "stack_steps": int(core.total_steps),
                    "abstains": int(core.abstains),
                    "abstain_reasons": dict(core.abstain_reasons),
                    "alternative_constructions": int(core.alternative_constructions),
                    "alt_per_eval": round(core.alternative_constructions / max(1, core.unique_eval_calls), 6),
                    "derived_mediated_frac": round(dm_new / n_new, 6),
                    "promoted_tools_count": len(teids),
                    "max_reuse_depth": max((m["reuse_depth"] for m in core.promoted_meta), default=0),
                    "max_prim_leaves": max((m["prim_leaves"] for m in core.promoted_meta), default=1),
                    "dangling_or_cyclic_errors": int(core.dangling_or_cyclic_errors),
                },
                "cost_ledger": ledger,
                "behavioral_taxonomy": compute_behavioral_taxonomy(core.id_key, core.id_dl),
                "tool_reuse": _tool_reuse_stats(core),
                "period_logs": p_scores,
                "promoted_tool_eids": [int(e) for e in teids],
                "promoted_meta": list(core.promoted_meta),
                "promoted_dag": core.export_minimal_dag(teids),
                "u_hard_eids": uhe,
                "u_hard_dag": core.export_minimal_dag(uhe),
                "bank_keys": [key_to_json(k) for k in core.id_key],
            })
        uhs = [r["final"]["u_hard"] for r in arms_out[aname]]
        print(f"  [E2] {aname:18s} | u_hard={uhs} (med={statistics.median(uhs)})")

    # Paired stats
    def vec(arm, field):
        return [r["final"][field] for r in arms_out[arm]]

    stats = {
        "surv_reset_vs_uniform_u_hard": paired_summary(vec("SURVIVAL_RESET", "u_hard"), vec("UNIFORM", "u_hard")),
        "surv_reset_vs_no_reuse_u_hard": paired_summary(vec("SURVIVAL_RESET", "u_hard"), vec("NO_REUSE_LONG", "u_hard")),
        "surv_reset_vs_uniform_evals": paired_summary(vec("SURVIVAL_RESET", "unique_eval_calls"), vec("UNIFORM", "unique_eval_calls")),
        "hind_reset_vs_surv_reset_u_hard": paired_summary(vec("HINDSIGHT_RESET", "u_hard"), vec("SURVIVAL_RESET", "u_hard")),
        "hind_retain_vs_surv_retain_u_hard": paired_summary(vec("HINDSIGHT_RETAIN", "u_hard"), vec("SURVIVAL_RETAIN", "u_hard")),
        "surv_retain_vs_reset_evals": paired_summary(vec("SURVIVAL_RETAIN", "unique_eval_calls"), vec("SURVIVAL_RESET", "unique_eval_calls")),
        "surv_retain_vs_reset_beyond_sk7": paired_summary(vec("SURVIVAL_RETAIN", "beyond_sk7"), vec("SURVIVAL_RESET", "beyond_sk7")),
        "surv_retain_vs_reset_u5_a3": paired_summary(vec("SURVIVAL_RETAIN", "u5_a3"), vec("SURVIVAL_RESET", "u5_a3")),
        "surv_retain_vs_reset_u_hard": paired_summary(vec("SURVIVAL_RETAIN", "u_hard"), vec("SURVIVAL_RESET", "u_hard")),
        "hind_retain_vs_reset_evals": paired_summary(vec("HINDSIGHT_RETAIN", "unique_eval_calls"), vec("HINDSIGHT_RESET", "unique_eval_calls")),
        "hind_retain_vs_reset_beyond_sk7": paired_summary(vec("HINDSIGHT_RETAIN", "beyond_sk7"), vec("HINDSIGHT_RESET", "beyond_sk7")),
        "hind_retain_vs_reset_u5_a3": paired_summary(vec("HINDSIGHT_RETAIN", "u5_a3"), vec("HINDSIGHT_RESET", "u5_a3")),
        "hind_retain_vs_reset_u_hard": paired_summary(vec("HINDSIGHT_RETAIN", "u_hard"), vec("HINDSIGHT_RESET", "u_hard")),
        "surv_retain_vs_uniform_u_hard_obs": paired_summary(vec("SURVIVAL_RETAIN", "u_hard"), vec("UNIFORM", "u_hard")),
        "surv_retain_vs_no_reuse_u_hard_obs": paired_summary(vec("SURVIVAL_RETAIN", "u_hard"), vec("NO_REUSE_LONG", "u_hard")),
        "surv_retain_vs_rand_tool_u_hard_obs": paired_summary(vec("SURVIVAL_RETAIN", "u_hard"), vec("RAND_TOOL", "u_hard")),
        "hind_retain_vs_uniform_u_hard_obs": paired_summary(vec("HINDSIGHT_RETAIN", "u_hard"), vec("UNIFORM", "u_hard")),
        "hind_retain_vs_no_reuse_u_hard_obs": paired_summary(vec("HINDSIGHT_RETAIN", "u_hard"), vec("NO_REUSE_LONG", "u_hard")),
    }

    per_seed_alloc_spread = {}
    for idx, s in enumerate(seeds):
        als = [arms_out[a][idx]["final"]["exec_allocs"] for a in arms_out]
        per_seed_alloc_spread[str(s)] = {"min": min(als), "max": max(als), "spread": max(als) - min(als)}

    return {
        "scale": scale,
        "seeds": seeds,
        "allocs_per_period_used": alloc_p,
        "arms": arms_out,
        "per_seed_alloc_spread": per_seed_alloc_spread,
        "jaccard_beyond_sk7": _pairwise_jaccard(keys_by_seed, seeds, sk_panels["raw_sk_7"]),
        "paired_stats": stats,
        "wall_sec": round(time.perf_counter() - t0, 4),
    }


# ---------------------------------------------------------------------------
# E3: Extended 16-Period Standalone Expansion & Multi-Faceted Knowledge Profile
# ---------------------------------------------------------------------------

def _indep_ground_sub_audit(core, t_min_laws, tool_eids, n_samples, rng_seed):
    """Independent ground-substitution audit using verifier.verify_open_equiv_db (D6 fix)."""
    if not t_min_laws or n_samples <= 0:
        return {"samples": 0, "proved": 0, "refuted": 0, "invalid_evidence": 0, "unresolved": 0, "records": []}
    rng = random.Random(rng_seed)
    bank_n = len(core.id_key)
    picks = []
    need_eids = set(tool_eids)
    for _ in range(n_samples):
        lidx = rng.randrange(len(t_min_laws))
        lw = t_min_laws[lidx]
        veids = [rng.randrange(bank_n) for _ in range(lw["nvars"])]
        picks.append((lidx, veids))
        need_eids.update(veids)
    dag = core.export_minimal_dag(sorted(need_eids))
    db_map, _, _, _ = verify_sk_dag_nodes(dag, max_steps=8000)

    def subst_ground(pat, veids, idx_map):
        if isinstance(pat, int):
            return idx_map[tool_eids[pat]]
        if isinstance(pat, list) and pat[0] == "V":
            return idx_map[veids[pat[1]]]
        return [subst_ground(pat[0], veids, idx_map), subst_ground(pat[1], veids, idx_map)]

    env_eids = sorted(e for e in need_eids if e in db_map)
    idx_map = {e: i for i, e in enumerate(env_eids)}
    env_db = [db_map[e] for e in env_eids]
    proved = refuted = invalid = unresolved = 0
    recs = []
    for lidx, veids in picks:
        if any(e not in db_map for e in veids) or any(e not in db_map for e in tool_eids):
            unresolved += 1
            recs.append({"law_idx": lidx, "var_eids": veids, "status": "UNRESOLVED", "reason": "dag_node_unresolved"})
            continue
        lw = t_min_laws[lidx]
        gl = subst_ground(lw["lhs"], veids, idx_map)
        gr = subst_ground(lw["rhs"], veids, idx_map)
        st, rsn = verify_open_equiv_db(gl, gr, env_db, max_steps=6000, max_ops=500000)
        if st == VerifyStatus.PROVED: proved += 1
        elif st == VerifyStatus.REFUTED: refuted += 1
        elif st == VerifyStatus.INVALID_EVIDENCE: invalid += 1
        else: unresolved += 1
        recs.append({"law_idx": lidx, "var_eids": veids, "status": st.value, "reason": rsn})
    return {
        "samples": len(picks),
        "proved": proved,
        "refuted": refuted,
        "invalid_evidence": invalid,
        "unresolved": unresolved,
        "dag_for_audit": dag,
        "records": recs,
    }


def _build_knowledge_catalog(core, lres_p16, sk_panels, u_hard_typ):
    """Build substantive preserved knowledge catalog (strictly post-hoc metadata)."""
    p_cnt = Counter()
    for pair in core.id_pair[2:]:
        if pair is not None:
            p_cnt[pair[0]] += 1
            p_cnt[pair[1]] += 1
    tools_cat = []
    for meta in core.promoted_meta:
        eid = meta["eid"]
        k = core.id_key[eid]
        beh = _classify_key_behavior(k)
        tidx = meta["tool_idx"]
        in_raw7 = k in sk_panels["raw_sk_7"]
        in_uh = k in sk_panels["u_hard"]
        classic = CLASSIC_REF_MAP.get(k)
        tools_cat.append({
            "label": meta["label"],
            "eid": eid,
            "period_added": meta["period_added"],
            "dl": meta["dl"],
            "prim_leaves": meta["prim_leaves"],
            "reuse_depth": meta["reuse_depth"],
            "lambda_nf": _format_canon_lambda(k),
            "key": key_to_json(k),
            "behavior": beh,
            "push_count": int(core.action_push_counts[2 + tidx]),
            "bank_parent_uses": int(p_cnt.get(eid, 0)),
            "eval_only_in_raw_sk_7": in_raw7,
            "eval_only_in_u_hard": in_uh,
            "eval_only_simply_typable": (hm_infer_canon_key(k) is not None),
            "eval_only_classic_name": classic,
        })

    # Representative non-classical, non-panel high-reuse or deep combinators beyond RawSK_{<=7} and U_hard
    novel_cands = []
    for eid in range(2, len(core.id_key)):
        k = core.id_key[eid]
        if k in sk_panels["raw_sk_7"] or k in sk_panels["u_hard"] or k in CLASSIC_REF_MAP:
            continue
        if core.id_rel[eid] and core.id_depth[eid] >= 2:
            novel_cands.append((p_cnt.get(eid, 0), core.id_depth[eid], -core.id_dl[eid], eid))
    novel_cands.sort(reverse=True)
    rep_non_panel = []
    for uses, depth, _ndl, eid in novel_cands[:15]:
        k = core.id_key[eid]
        rep_non_panel.append({
            "eid": int(eid),
            "period_discovered": int(core.id_period[eid]),
            "dl": int(core.id_dl[eid]),
            "prim_leaves": int(core.id_leaves[eid]),
            "reuse_depth": int(depth),
            "bank_parent_uses": int(uses),
            "derived_mediated": bool(core.id_derived_mediated[eid]),
            "lambda_nf": _format_canon_lambda(k),
            "key": key_to_json(k),
            "behavior": _classify_key_behavior(k),
            "eval_only_simply_typable": (hm_infer_canon_key(k) is not None),
        })

    def fmt_pat(p):
        if isinstance(p, int):
            return f"L{p}"
        if isinstance(p, list) and p[0] == "V":
            return f"x{p[1]}"
        return f"({fmt_pat(p[0])} {fmt_pat(p[1])})"

    rep_laws = []
    for lw in sorted(
        lres_p16["t_min_laws"],
        key=lambda d: (-int(d["nvars"]), -int(d["all_vars_retained"]), d["lhs_size"], d["rhs_size"]),
    )[:25]:
        rep_laws.append({
            "equation": f"{fmt_pat(lw['lhs'])} -> {fmt_pat(lw['rhs'])}",
            "lhs": lw["lhs"],
            "rhs": lw["rhs"],
            "nvars": lw["nvars"],
            "weak_class": lw["weak_class"],
            "all_vars_retained": lw["all_vars_retained"],
            "lhs_size": lw["lhs_size"],
            "rhs_size": lw["rhs_size"],
        })

    return {
        "promoted_tools": tools_cat,
        "representative_non_panel_discoveries": rep_non_panel,
        "representative_non_panel_dag": core.export_minimal_dag([d["eid"] for d in rep_non_panel]),
        "representative_p16_laws": rep_laws,
    }


def run_e3(reg_e3, sk_panels, u_hard_typ, u_hard_untyp, limits, scale):
    t0 = time.perf_counter()
    seeds = list(reg_e3["seeds"])
    ec = reg_e3["extended_config"]
    lc = reg_e3["law_audit_config"]
    periods = int(ec["periods"])
    split_p = int(ec["checkpoint_split_after_period"])
    alloc_p = int(ec["allocs_per_period"]) if scale >= 1.0 else max(3600, int(round(ec["allocs_per_period"] * scale)))
    stall = int(ec["max_consec_cached_eps"]) if scale >= 1.0 else max(500, int(round(ec["max_consec_cached_eps"] * scale)))
    sched = _scale_schedule(ec["tool_add_schedule"], scale)
    law_arms = set(lc["arms"])
    mt2 = int(lc["max_tools_2var"]) if scale >= 1.0 else min(8, int(lc["max_tools_2var"]))
    mt3 = int(lc["max_tools_3var"]) if scale >= 1.0 else min(6, int(lc["max_tools_3var"]))
    gs_indep_n = int(lc["independent_verifier_ground_sub_audit_per_seed"]) if scale >= 1.0 else 8

    arms_out = {}
    laws_out = {a: {"p8": [], "p16": []} for a in lc["arms"]}
    keys_p16 = {}
    keys_p8 = {}
    catalogs = {}

    def make_cfg(arm, s):
        return CoreConfig(
            seed=int(s),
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
            tool_add_schedule=list(sched) if arm["expand"] else [0] * periods,
            limits=dict(limits),
        )

    for arm in reg_e3["arms"]:
        aname = arm["name"]
        arms_out[aname] = []
        keys_p16[aname] = {}
        keys_p8[aname] = {}
        for s in seeds:
            cfg = make_cfg(arm, s)
            core = ProtoMindCore(cfg)
            p_logs = []
            for _ in range(split_p):
                rec = core.step_period()
                sc = _score_keys_posthoc(set(core.id_key), sk_panels, u_hard_typ, u_hard_untyp)
                rec_s = dict(rec); rec_s.update(sc)
                p_logs.append(rec_s)

            # Live P8 checkpoint save & reload continuation
            p8_ckpt = core.checkpoint()
            p8_raw = dumps_strict_json(p8_ckpt)
            p8_noclock = dumps_strict_json(strip_clocks(p8_ckpt), sort_keys=True, separators=(",", ":")).encode("utf-8")
            p8_sha = hashlib.sha256(p8_noclock).hexdigest()
            p8_keys = set(core.id_key)
            keys_p8[aname][s] = p8_keys
            p8_scores = _score_keys_posthoc(p8_keys, sk_panels, u_hard_typ, u_hard_untyp)
            p8_tax = compute_behavioral_taxonomy(core.id_key, core.id_dl)

            if aname in law_arms:
                ta_save = core.theory_allocs
                lr8 = core.discover_laws(
                    rng_seed=92000 + s * 10 + split_p,
                    max_tools_2var=mt2, max_tools_3var=mt3,
                    rewrite_max_steps=int(lc["rewrite_max_steps"]),
                    ground_sub_samples=int(lc["full_bank_ground_sub_samples_per_law"]),
                )
                core.theory_allocs = ta_save
                laws_out[aname]["p8"].append({
                    "seed": int(s), "period": split_p,
                    "n_tools": lr8["n_tools"], "tool_eids": lr8["tool_eids"],
                    "theory_allocs": lr8["theory_allocs"],
                    "t_full_count": lr8["t_full_count"], "t_min_count": lr8["t_min_count"],
                    "t_min_non_degen_frac": lr8["t_min_non_degen_frac"],
                    "t_min_ge2var_non_degen": lr8["t_min_ge2var_non_degen"],
                    "t_min_3var_non_degen": lr8["t_min_3var_non_degen"],
                    "t_min_weak_beta": lr8["t_min_weak_beta"],
                    "t_min_ext_beta_eta": lr8["t_min_ext_beta_eta"],
                    "t_min_weak_unresolved": lr8["t_min_weak_unresolved"],
                    "ground_sub_proved": lr8["ground_sub_proved"],
                    "ground_sub_refuted": lr8["ground_sub_refuted"],
                    "ground_sub_unresolved": lr8["ground_sub_unresolved"],
                    "t_min_laws": lr8["t_min_laws"],
                })

            # Reload into a completely fresh instance from P8 JSON checkpoint
            core = ProtoMindCore.from_checkpoint(parse_strict_json(p8_raw))
            for _ in range(periods - split_p):
                rec = core.step_period()
                sc = _score_keys_posthoc(set(core.id_key), sk_panels, u_hard_typ, u_hard_untyp)
                rec_s = dict(rec); rec_s.update(sc)
                p_logs.append(rec_s)

            p16_keys = set(core.id_key)
            keys_p16[aname][s] = p16_keys
            p16_scores = _score_keys_posthoc(p16_keys, sk_panels, u_hard_typ, u_hard_untyp)
            teids = core.promoted_tool_eids
            uhe = _extract_u_hard_eids(core, sk_panels["u_hard"])
            p16_noclock = dumps_strict_json(strip_clocks(core.checkpoint()), sort_keys=True, separators=(",", ":")).encode("utf-8")
            p16_sha = hashlib.sha256(p16_noclock).hexdigest()
            ledger = core.cost_ledger()
            ledger["p8_checkpoint_bytes"] = len(p8_noclock)
            ledger["p16_checkpoint_bytes"] = len(p16_noclock)
            ledger["allocs_per_unique_eval"] = round(core.exec_allocs / max(1, core.unique_eval_calls), 4)
            ledger["abstain_rate"] = round(core.abstains / max(1, core.unique_eval_calls), 6)

            if aname in law_arms:
                ta_save = core.theory_allocs
                lr16 = core.discover_laws(
                    rng_seed=92000 + s * 10 + periods,
                    max_tools_2var=mt2, max_tools_3var=mt3,
                    rewrite_max_steps=int(lc["rewrite_max_steps"]),
                    ground_sub_samples=int(lc["full_bank_ground_sub_samples_per_law"]),
                )
                core.theory_allocs = ta_save
                indep_gs = _indep_ground_sub_audit(core, lr16["t_min_laws"], lr16["tool_eids"], gs_indep_n, 93000 + s)
                laws_out[aname]["p16"].append({
                    "seed": int(s), "period": periods,
                    "n_tools": lr16["n_tools"], "tool_eids": lr16["tool_eids"],
                    "theory_allocs": lr16["theory_allocs"],
                    "t_full_count": lr16["t_full_count"], "t_min_count": lr16["t_min_count"],
                    "t_min_non_degen_frac": lr16["t_min_non_degen_frac"],
                    "t_min_ge2var_non_degen": lr16["t_min_ge2var_non_degen"],
                    "t_min_3var_non_degen": lr16["t_min_3var_non_degen"],
                    "t_min_weak_beta": lr16["t_min_weak_beta"],
                    "t_min_ext_beta_eta": lr16["t_min_ext_beta_eta"],
                    "t_min_weak_unresolved": lr16["t_min_weak_unresolved"],
                    "ground_sub_proved": lr16["ground_sub_proved"],
                    "ground_sub_refuted": lr16["ground_sub_refuted"],
                    "ground_sub_unresolved": lr16["ground_sub_unresolved"],
                    "indep_verifier_ground_sub": indep_gs,
                    "t_min_laws": lr16["t_min_laws"],
                })
                if s == seeds[0] and aname == "EXT16_SURVIVAL_RETAIN":
                    catalogs["EXT16_SURVIVAL_RETAIN_seed_" + str(s)] = _build_knowledge_catalog(core, lr16, sk_panels, u_hard_typ)

            arms_out[aname].append({
                "seed": int(s),
                "arm": aname,
                "p8_summary": {
                    **p8_scores,
                    "bank_size": len(p8_keys),
                    "checkpoint_sha256_noclocks": p8_sha,
                    "behavioral_taxonomy": p8_tax,
                },
                "final": {
                    **p16_scores,
                    "second_half_u_hard_gain": p16_scores["u_hard"] - p8_scores["u_hard"],
                    "second_half_beyond_sk7_gain": p16_scores["beyond_sk7"] - p8_scores["beyond_sk7"],
                    "second_half_u5_a3_gain": p16_scores["u5_a3"] - p8_scores["u5_a3"],
                    "bank_size": len(core.id_key),
                    "discovered_unique": len(core.discovered),
                    "exec_allocs": int(core.exec_allocs),
                    "unique_eval_calls": int(core.unique_eval_calls),
                    "cache_hits": int(core.cache_hits),
                    "episodes": int(core.total_episodes),
                    "stack_steps": int(core.total_steps),
                    "abstains": int(core.abstains),
                    "abstain_reasons": dict(core.abstain_reasons),
                    "alternative_constructions": int(core.alternative_constructions),
                    "promoted_tools_count": len(teids),
                    "max_reuse_depth": max((m["reuse_depth"] for m in core.promoted_meta), default=0),
                    "mean_reuse_depth": round(statistics.mean(m["reuse_depth"] for m in core.promoted_meta), 4) if core.promoted_meta else 0.0,
                    "max_prim_leaves": max((m["prim_leaves"] for m in core.promoted_meta), default=1),
                    "median_prim_leaves": statistics.median(m["prim_leaves"] for m in core.promoted_meta) if core.promoted_meta else 1,
                    "dangling_or_cyclic_errors": int(core.dangling_or_cyclic_errors),
                    "policy_state_digest": core.policy_state_digest(),
                    "final_checkpoint_sha256_noclocks": p16_sha,
                },
                "cost_ledger": ledger,
                "behavioral_taxonomy": compute_behavioral_taxonomy(core.id_key, core.id_dl),
                "tool_reuse": _tool_reuse_stats(core),
                "period_logs": p_logs,
                "promoted_tool_eids": [int(e) for e in teids],
                "promoted_dag": core.export_minimal_dag(teids),
                "u_hard_eids": uhe,
                "u_hard_dag": core.export_minimal_dag(uhe),
                "bank_keys": [key_to_json(k) for k in core.id_key],
            })
        uhs = [r["final"]["u_hard"] for r in arms_out[aname]]
        g2 = [r["final"]["second_half_u_hard_gain"] for r in arms_out[aname]]
        print(f"  [E3] {aname:22s} | p16 u_hard={uhs} (med={statistics.median(uhs)}) p9-16 gain={g2}")

    # Bit-exact uninterrupted vs P8-resumed checkpoint parity on seed 37061 across 3 policy modes
    p_seed = int(reg_e3["checkpoint_continuation_parity"]["seed"])
    parity = {}
    for aname in reg_e3["checkpoint_continuation_parity"]["arms_checked"]:
        arm_cfg = next(a for a in reg_e3["arms"] if a["name"] == aname)
        c_full = ProtoMindCore(make_cfg(arm_cfg, p_seed))
        c_full.run_all_periods()
        full_noclock = dumps_strict_json(strip_clocks(c_full.checkpoint()), sort_keys=True, separators=(",", ":")).encode("utf-8")
        full_sha = hashlib.sha256(full_noclock).hexdigest()
        resumed = next(r for r in arms_out[aname] if r["seed"] == p_seed)
        checks = {
            "final_checkpoint_sha256_match": (full_sha == resumed["final"]["final_checkpoint_sha256_noclocks"]),
            "policy_state_digest_match": (c_full.policy_state_digest() == resumed["final"]["policy_state_digest"]),
            "exec_allocs_match": (c_full.exec_allocs == resumed["final"]["exec_allocs"]),
            "bank_size_match": (len(c_full.id_key) == resumed["final"]["bank_size"]),
            "episodes_match": (c_full.total_episodes == resumed["final"]["episodes"]),
            "stack_steps_match": (c_full.total_steps == resumed["final"]["stack_steps"]),
            "promoted_eids_match": (c_full.promoted_tool_eids == resumed["promoted_tool_eids"]),
        }
        parity[aname] = {
            "seed": p_seed,
            "uninterrupted_sha256": full_sha,
            "resumed_sha256": resumed["final"]["final_checkpoint_sha256_noclocks"],
            "policy_state_digest": c_full.policy_state_digest(),
            "checks": checks,
            "exact_match": all(checks.values()),
        }

    def vec16(arm, field):
        return [r["final"][field] for r in arms_out[arm]]

    per_seed_spread = {}
    for idx, s in enumerate(seeds):
        als = [arms_out[a][idx]["final"]["exec_allocs"] for a in arms_out]
        per_seed_spread[str(s)] = {"min": min(als), "max": max(als), "spread": max(als) - min(als)}

    return {
        "scale": scale,
        "seeds": seeds,
        "periods": periods,
        "split_after_period": split_p,
        "allocs_per_period_used": alloc_p,
        "arms": arms_out,
        "per_seed_alloc_spread": per_seed_spread,
        "checkpoint_continuation_parity": parity,
        "jaccard_beyond_sk7_p8": _pairwise_jaccard(keys_p8, seeds, sk_panels["raw_sk_7"]),
        "jaccard_beyond_sk7_p16": _pairwise_jaccard(keys_p16, seeds, sk_panels["raw_sk_7"]),
        "laws": laws_out,
        "knowledge_catalogs": catalogs,
        "paired_stats": {
            "ext16_surv_vs_uniform_u_hard": paired_summary(vec16("EXT16_SURVIVAL_RETAIN", "u_hard"), vec16("EXT16_UNIFORM", "u_hard")),
            "ext16_surv_vs_no_reuse_u_hard": paired_summary(vec16("EXT16_SURVIVAL_RETAIN", "u_hard"), vec16("EXT16_NO_REUSE_LONG", "u_hard")),
            "ext16_hind_vs_surv_u_hard_obs": paired_summary(vec16("EXT16_HINDSIGHT_RETAIN", "u_hard"), vec16("EXT16_SURVIVAL_RETAIN", "u_hard")),
            "ext16_hind_vs_uniform_u_hard_obs": paired_summary(vec16("EXT16_HINDSIGHT_RETAIN", "u_hard"), vec16("EXT16_UNIFORM", "u_hard")),
            "ext16_surv_vs_uniform_u5_a3_obs": paired_summary(vec16("EXT16_SURVIVAL_RETAIN", "u5_a3"), vec16("EXT16_UNIFORM", "u5_a3")),
        },
        "wall_sec": round(time.perf_counter() - t0, 4),
    }


# ---------------------------------------------------------------------------
# E4: Online Verified-Law Feedback + Secondary External Solver Transfer
# ---------------------------------------------------------------------------

def _audit_online_traces(core):
    """Verify every online short-circuit RewriteTrace with live lemma_db + lemma_sk."""
    if not core.online_trace_records:
        return {
            "total": 0, "struct_proved": 0, "struct_refuted": 0,
            "struct_invalid": 0, "struct_unresolved": 0,
            "struct_proved_weak": 0, "struct_proved_beta_eta": 0,
            "nf_proved": 0, "nf_refuted": 0, "nf_invalid": 0, "nf_unresolved": 0,
            "nf_unresolved_examples": [],
        }
    snap_envs = []
    for snap in core.online_law_snapshots:
        teids = snap["tool_eids"]
        dag = core.export_minimal_dag(teids)
        dm, _, _, _ = verify_sk_dag_nodes(dag, max_steps=8000)
        ldb = [dm[e] for e in teids]
        lsk = expand_dag_to_sk(dag, teids, max_leaves=4096)
        snap_envs.append((snap["laws"], len(teids), ldb, lsk, {}, {}))

    sp = sr = si = su = sw = se = 0
    np_ = nr = ni = nu = 0
    unr_ex = []
    for rec in core.online_trace_records:
        laws, nt, ldb, lsk, lc, wc = snap_envs[rec["snapshot_idx"]]
        st_s, rsn_s, _ = verify_rewrite_trace(
            rec["orig"], rec["rewritten"], rec["trace"], laws, nt,
            lemma_db=ldb, lemma_sk=lsk, _law_cache=lc, _weak_cache=wc,
        )
        if st_s == VerifyStatus.PROVED:
            sp += 1
            if rsn_s == "proved_structural_weak": sw += 1
            else: se += 1
        elif st_s == VerifyStatus.REFUTED: sr += 1
        elif st_s == VerifyStatus.INVALID_EVIDENCE: si += 1
        else: su += 1

        st_n, rsn_n = verify_open_equiv_db(rec["orig"], rec["rewritten"], ldb, max_steps=6000)
        if st_n == VerifyStatus.PROVED: np_ += 1
        elif st_n == VerifyStatus.REFUTED: nr += 1
        elif st_n == VerifyStatus.INVALID_EVIDENCE: ni += 1
        else:
            nu += 1
            if len(unr_ex) < 5:
                unr_ex.append({
                    "period": rec["period"],
                    "orig": rec["orig"],
                    "rewritten": rec["rewritten"],
                    "nf_reason": rsn_n,
                    "struct_reason": rsn_s,
                    "trace": rec["trace"],
                })
    return {
        "total": len(core.online_trace_records),
        "struct_proved": sp, "struct_refuted": sr,
        "struct_invalid": si, "struct_unresolved": su,
        "struct_proved_weak": sw, "struct_proved_beta_eta": se,
        "nf_proved": np_, "nf_refuted": nr, "nf_invalid": ni, "nf_unresolved": nu,
        "nf_unresolved_examples": unr_ex,
    }


def run_e4(reg_e4, e2_data, sk_panels, u_hard_typ, u_hard_untyp, limits, scale):
    t0 = time.perf_counter()
    seeds = list(reg_e4["seeds"])
    fc = reg_e4["online_law_feedback_config"]
    periods = int(fc["periods"])
    alloc_p = int(fc["allocs_per_period"]) if scale >= 1.0 else max(4800, int(round(fc["allocs_per_period"] * scale)))
    stall = 20000 if scale >= 1.0 else max(500, int(round(20000 * scale)))
    sched = _scale_schedule(fc["tool_add_schedule"], scale)
    mt2 = int(fc["max_tools_2var"]) if scale >= 1.0 else min(6, int(fc["max_tools_2var"]))
    mt3 = int(fc["max_tools_3var"]) if scale >= 1.0 else min(4, int(fc["max_tools_3var"]))

    fb_arms = {}
    for arm in fc["arms"]:
        aname = arm["name"]
        fb_arms[aname] = []
        for s in seeds:
            cfg = CoreConfig(
                seed=int(s),
                periods=periods,
                allocs_per_period=alloc_p,
                max_consec_cached_eps=stall,
                horizon=int(fc["horizon"]),
                policy_mode="survival",
                policy_retain=True,
                policy_retain_decay=0.5,
                policy_prune_threshold=1e-5,
                flush_final_batch=True,
                expand=True,
                extract_mode="compact_rel",
                tool_add_schedule=list(sched),
                limits=dict(limits),
                online_law_feedback=bool(arm["online_law_feedback"]),
                charge_theory_to_budget=bool(arm["charge_theory_to_budget"]),
                law_refresh_periods=list(fc["law_refresh_periods"]),
                online_law_max_tools_2var=mt2,
                online_law_max_tools_3var=mt3,
                online_rewrite_max_steps=int(fc["online_rewrite_max_steps"]),
            )
            core = ProtoMindCore(cfg)
            core.run_all_periods()
            kset = set(core.id_key)
            fsc = _score_keys_posthoc(kset, sk_panels, u_hard_typ, u_hard_untyp)
            teids = core.promoted_tool_eids
            uhe = _extract_u_hard_eids(core, sk_panels["u_hard"])
            taud = _audit_online_traces(core)
            ledger = core.cost_ledger()
            ledger["allocs_per_unique_eval"] = round(core.exec_allocs / max(1, core.unique_eval_calls), 4)
            fb_arms[aname].append({
                "seed": int(s),
                "arm": aname,
                "final": {
                    **fsc,
                    "bank_size": len(core.id_key),
                    "exec_allocs": int(core.exec_allocs),
                    "theory_allocs": int(core.theory_allocs),
                    "total_allocs": int(core.exec_allocs + core.theory_allocs),
                    "unique_eval_calls": int(core.unique_eval_calls),
                    "online_law_hits": int(core.online_law_hits),
                    "online_law_evals_saved": int(core.online_law_evals_saved),
                    "dangling_or_cyclic_errors": int(core.dangling_or_cyclic_errors),
                },
                "cost_ledger": ledger,
                "online_trace_audit": taud,
                "online_law_snapshots": core.online_law_snapshots,
                "online_trace_records": core.online_trace_records,
                "promoted_tool_eids": [int(e) for e in teids],
                "promoted_dag": core.export_minimal_dag(teids),
                "u_hard_eids": uhe,
                "u_hard_dag": core.export_minimal_dag(uhe),
                "bank_keys": [key_to_json(k) for k in core.id_key],
            })
        uhs = [r["final"]["u_hard"] for r in fb_arms[aname]]
        svs = [r["final"]["online_law_evals_saved"] for r in fb_arms[aname]]
        print(f"  [E4a] {aname:24s} | u_hard={uhs} saved={svs}")

    # ROI breakdown
    roi = []
    for i, s in enumerate(seeds):
        b = fb_arms["BASE_NO_LAW"][i]["final"]
        tm = fb_arms["LAW_FB_TOTAL_MATCHED"][i]["final"]
        em = fb_arms["LAW_FB_EXEC_MATCHED_DIAG"][i]["final"]
        base_ape = b["exec_allocs"] / max(1, b["unique_eval_calls"])
        est_saved_tm = tm["online_law_evals_saved"] * base_ape
        est_saved_em = em["online_law_evals_saved"] * base_ape
        roi.append({
            "seed": int(s),
            "base_mean_allocs_per_eval": round(base_ape, 4),
            "tm_total_alloc_delta_vs_base": abs(tm["total_allocs"] - b["total_allocs"]),
            "tm_theory_allocs": tm["theory_allocs"],
            "tm_evals_saved": tm["online_law_evals_saved"],
            "tm_est_saved_allocs": round(est_saved_tm, 2),
            "tm_roi_ratio": round(est_saved_tm / tm["theory_allocs"], 6) if tm["theory_allocs"] > 0 else None,
            "tm_recouped": bool(est_saved_tm > tm["theory_allocs"]),
            "em_theory_allocs": em["theory_allocs"],
            "em_evals_saved": em["online_law_evals_saved"],
            "em_est_saved_allocs": round(est_saved_em, 2),
            "em_roi_ratio": round(est_saved_em / em["theory_allocs"], 6) if em["theory_allocs"] > 0 else None,
        })

    # Part B: Secondary External Solver Transfer Diagnostic
    tc = reg_e4["secondary_transfer_config"]
    s_alloc = int(tc["max_exec_allocs"]) if scale >= 1.0 else max(4800, int(round(tc["max_exec_allocs"] * scale)))
    s_stall = int(tc["max_consec_cached_eps"]) if scale >= 1.0 else max(500, int(round(tc["max_consec_cached_eps"] * scale)))
    transfer_out = {}
    for cond in tc["conditions"]:
        cname = cond["name"]
        transfer_out[cname] = []
        for s in seeds:
            src = cond["source"]
            k_tools = int(cond["k_tools"])
            if src == "PRIMITIVE_ONLY" or k_tools == 0:
                tdag, teids = None, None
            else:
                arec = next(r for r in e2_data["arms"][src] if r["seed"] == s)
                pmeta = arec.get("promoted_meta")
                if pmeta and k_tools < len(pmeta):
                    ordered = [int(m["eid"]) for m in sorted(pmeta, key=lambda m: (int(m["dl"]), int(m["eid"])))]
                    teids = ordered[:k_tools]
                else:
                    full_t = arec["promoted_tool_eids"]
                    teids = full_t[: min(k_tools, len(full_t))]
                # Filter minimal transitive DAG for selected subset
                full_dag = arec["promoted_dag"]
                need = set()
                stk = [int(e) for e in teids if int(e) >= 2]
                while stk:
                    u = stk.pop()
                    if u in need or u < 2:
                        continue
                    need.add(u)
                    nd = full_dag[str(u)]
                    if nd["left"] >= 2: stk.append(nd["left"])
                    if nd["right"] >= 2: stk.append(nd["right"])
                tdag = {str(u): full_dag[str(u)] for u in sorted(need)}
            res = run_external_solver(
                tdag, teids,
                rng_seed=95000 + int(s),
                horizon=int(cond["horizon"]),
                max_exec_allocs=s_alloc,
                policy_mode=cond["solver_policy"],
                max_consec_cached_eps=s_stall,
                limits=limits,
            )
            nk = res["newly_composed_keys"]
            ak = res["all_keys"]
            transfer_out[cname].append({
                "seed": int(s),
                "k_tools_supplied": 0 if teids is None else len(teids),
                "horizon": int(cond["horizon"]),
                "solver_policy": cond["solver_policy"],
                "exec_allocs": int(res["exec_allocs"]),
                "unique_evals": int(res["unique_evals"]),
                "allocs_per_eval": round(res["exec_allocs"] / max(1, res["unique_evals"]), 4),
                "episodes": int(res["episodes"]),
                "stop_reason": res["stop_reason"],
                "u_hard_newly_composed": len(nk & sk_panels["u_hard"]),
                "u_hard_total": len(ak & sk_panels["u_hard"]),
                "beyond_sk7_newly_composed": len(nk - sk_panels["raw_sk_7"]),
                "u5_a3_newly_composed": len(nk & sk_panels["u5_a3"]),
                "wall_sec": res["wall_sec"],
            })
        nuh = [r["u_hard_newly_composed"] for r in transfer_out[cname]]
        print(f"  [E4b] {cname:24s} | new_uh={nuh} (med={statistics.median(nuh)})")

    return {
        "scale": scale,
        "seeds": seeds,
        "online_law_feedback": {
            "arms": fb_arms,
            "roi": roi,
            "paired_stats": {
                "tm_vs_base_u_hard": paired_summary(
                    [r["final"]["u_hard"] for r in fb_arms["LAW_FB_TOTAL_MATCHED"]],
                    [r["final"]["u_hard"] for r in fb_arms["BASE_NO_LAW"]],
                ),
                "em_vs_base_u_hard_diag": paired_summary(
                    [r["final"]["u_hard"] for r in fb_arms["LAW_FB_EXEC_MATCHED_DIAG"]],
                    [r["final"]["u_hard"] for r in fb_arms["BASE_NO_LAW"]],
                ),
            },
        },
        "secondary_transfer": {
            "conditions": transfer_out,
            "paired_stats_obs": {
                "all28_surv_vs_all28_unif": paired_summary(
                    [r["u_hard_newly_composed"] for r in transfer_out["ALL_28_H9_SURVIVAL"]],
                    [r["u_hard_newly_composed"] for r in transfer_out["ALL_28_H7_UNIFORM"]],
                ),
                "all28_surv_vs_prim15": paired_summary(
                    [r["u_hard_newly_composed"] for r in transfer_out["ALL_28_H9_SURVIVAL"]],
                    [r["u_hard_newly_composed"] for r in transfer_out["PRIM_ONLY_H15_UNIFORM"]],
                ),
                "compact6_vs_all28_unif": paired_summary(
                    [r["u_hard_newly_composed"] for r in transfer_out["COMPACT_6_H9_UNIFORM"]],
                    [r["u_hard_newly_composed"] for r in transfer_out["ALL_28_H7_UNIFORM"]],
                ),
                "compact6_vs_prim15": paired_summary(
                    [r["u_hard_newly_composed"] for r in transfer_out["COMPACT_6_H9_UNIFORM"]],
                    [r["u_hard_newly_composed"] for r in transfer_out["PRIM_ONLY_H15_UNIFORM"]],
                ),
            },
        },
        "wall_sec": round(time.perf_counter() - t0, 4),
    }


# ---------------------------------------------------------------------------
# Independent Audit & Official Verdict Evaluation (8 Preregistered Hypotheses)
# ---------------------------------------------------------------------------

def run_internal_formal_audit(e2, e3, e4):
    t0 = time.perf_counter()
    def audit_dags(arms_dict):
        pp = pb = up = ub = 0
        for lst in arms_dict.values():
            for rec in lst:
                dm, rf, iv, un = verify_sk_dag_nodes(rec["promoted_dag"], max_steps=8000)
                pp += max(0, len(dm) - 2)
                pb += len(rf) + len(iv) + len(un)
                dm2, rf2, iv2, un2 = verify_sk_dag_nodes(rec["u_hard_dag"], max_steps=8000)
                up += max(0, len(dm2) - 2)
                ub += len(rf2) + len(iv2) + len(un2)
        return pp, pb, up, ub

    e2_pp, e2_pb, e2_up, e2_ub = audit_dags(e2["arms"])
    e3_pp, e3_pb, e3_up, e3_ub = audit_dags(e3["arms"])
    e4_pp, e4_pb, e4_up, e4_ub = audit_dags(e4["online_law_feedback"]["arms"])

    e3_law_p = e3_law_bad = e3_law_ks = 0
    for arm, snaps in e3["laws"].items():
        amap = {r["seed"]: r for r in e3["arms"][arm]}
        for lr in snaps["p16"]:
            dag = amap[lr["seed"]]["promoted_dag"]
            dm, _, _, _ = verify_sk_dag_nodes(dag, max_steps=8000)
            teids = lr["tool_eids"]
            ldb = [dm[e] for e in teids]
            for lw in lr["t_min_laws"]:
                if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                    e3_law_ks += 1
                sv, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=8000)
                if sv == VerifyStatus.PROVED:
                    e3_law_p += 1
                else:
                    e3_law_bad += 1

    e3_gs_ref = sum(
        lr["indep_verifier_ground_sub"]["refuted"] + lr["indep_verifier_ground_sub"]["invalid_evidence"]
        for snaps in e3["laws"].values() for lr in snaps["p16"]
    )
    e3_gs_proved = sum(
        lr["indep_verifier_ground_sub"]["proved"]
        for snaps in e3["laws"].values() for lr in snaps["p16"]
    )
    e3_gs_unr = sum(
        lr["indep_verifier_ground_sub"]["unresolved"]
        for snaps in e3["laws"].values() for lr in snaps["p16"]
    )

    fb = e4["online_law_feedback"]["arms"]
    tm_tr_p = sum(r["online_trace_audit"]["struct_proved"] for r in fb["LAW_FB_TOTAL_MATCHED"])
    tm_tr_bad = sum(r["online_trace_audit"]["total"] - r["online_trace_audit"]["struct_proved"] for r in fb["LAW_FB_TOTAL_MATCHED"])
    em_tr_p = sum(r["online_trace_audit"]["struct_proved"] for r in fb["LAW_FB_EXEC_MATCHED_DIAG"])
    em_tr_bad = sum(r["online_trace_audit"]["total"] - r["online_trace_audit"]["struct_proved"] for r in fb["LAW_FB_EXEC_MATCHED_DIAG"])
    on_nf_ref = sum(
        r["online_trace_audit"]["nf_refuted"] + r["online_trace_audit"]["nf_invalid"]
        for an in ("LAW_FB_TOTAL_MATCHED", "LAW_FB_EXEC_MATCHED_DIAG") for r in fb[an]
    )
    on_nf_unr = sum(
        r["online_trace_audit"]["nf_unresolved"]
        for an in ("LAW_FB_TOTAL_MATCHED", "LAW_FB_EXEC_MATCHED_DIAG") for r in fb[an]
    )
    return {
        "e2_promoted_dag_proved": e2_pp, "e2_promoted_dag_not_proved": e2_pb,
        "e2_u_hard_dag_proved": e2_up, "e2_u_hard_dag_not_proved": e2_ub,
        "e3_promoted_dag_proved": e3_pp, "e3_promoted_dag_not_proved": e3_pb,
        "e3_u_hard_dag_proved": e3_up, "e3_u_hard_dag_not_proved": e3_ub,
        "e4_promoted_dag_proved": e4_pp, "e4_promoted_dag_not_proved": e4_pb,
        "e4_u_hard_dag_proved": e4_up, "e4_u_hard_dag_not_proved": e4_ub,
        "e3_p16_laws_proved": e3_law_p, "e3_p16_laws_not_proved": e3_law_bad,
        "e3_p16_laws_prim_ks_violations": e3_law_ks,
        "e3_indep_ground_sub_proved": e3_gs_proved,
        "e3_indep_ground_sub_refuted_or_invalid": e3_gs_ref,
        "e3_indep_ground_sub_unresolved": e3_gs_unr,
        "e4_tm_online_traces_proved": tm_tr_p, "e4_tm_online_traces_not_proved": tm_tr_bad,
        "e4_em_online_traces_proved": em_tr_p, "e4_em_online_traces_not_proved": em_tr_bad,
        "e4_online_nf_refuted_or_invalid": on_nf_ref,
        "e4_online_nf_unresolved": on_nf_unr,
        "wall_sec": round(time.perf_counter() - t0, 4),
    }


def evaluate_verdicts(reg_e1, reg_e2, reg_e3, reg_e4, e1, e2, e3, e4, aud):
    verdicts = {}

    # H1a
    cb_reg = reg_e1["control_battery"]
    bat = e1["control_battery"]
    sem_ok = sum(1 for k, exp in cb_reg["semantic_refuted_controls"].items() if bat["semantic_refuted"].get(k) == exp)
    inv_ok = sum(1 for k, exp in cb_reg["invalid_evidence_controls"].items() if bat["invalid_evidence"].get(k) == exp)
    div_ok = sum(
        1 for k in cb_reg["divergence_boundary_via_open_equiv_must_be_unresolved"]
        if bat["divergence_boundary"].get(k, {}).get("status") == "UNRESOLVED"
    )
    drw_ok = sum(
        1 for k in cb_reg["diverging_context_rewrites_must_be_nf_unresolved_and_indep_struct_proved_weak"]
        if bat["diverging_context_rewrites"].get(k, {}).get("nf_status") == "UNRESOLVED"
        and bat["diverging_context_rewrites"].get(k, {}).get("structural_status") == "PROVED"
        and bat["diverging_context_rewrites"].get(k, {}).get("structural_reason") == "proved_structural_weak"
    )
    iso = e1["isolation"]
    eq = e1["engine_equivalence"]
    c_h1a = {
        "protomind_core_zero_fkc_imports": bool(iso["protomind_core_zero_fkc_imports"]),
        "verifier_stdlib_only_imports": bool(iso["verifier_stdlib_only_imports"]),
        "verifier_import_does_not_load_core_or_engine": bool(iso["verifier_import_does_not_load_core_or_engine"]),
        "sk_engine_raw_sk_7_mismatches": eq["raw_sk_7_mismatches"] == 0 and bool(eq["raw_sk_7_matches_panel_set"]),
        "sk_engine_u_ext_mismatches": eq["u_ext_mismatches"] == 0,
        "sk_engine_derived_rules_mismatches": eq["derived_rules_mismatches"] == 0,
        "semantic_refuted_controls_exact": sem_ok == 3,
        "invalid_evidence_controls_exact": inv_ok == 10,
        "divergence_open_equiv_unresolved": div_ok == 2,
        "diverging_rewrites_nf_unresolved_and_indep_weak_proved": drw_ok == 2,
    }
    verdicts["H1a"] = {"verdict": "SUPPORTED" if all(c_h1a.values()) else "NOT_SUPPORTED", "criteria_pass": c_h1a}

    # H1b
    ra = e1["fkc036_readonly_reaudit"]
    c_h1b = {
        "fkc036_run_zip_sha256_intact": bool(ra["sha256_intact"]),
        "fkc036_e2_dag_nodes_proved_all": ra["e2_dag_nodes"] == {"proved": 1072, "refuted": 0, "invalid_evidence": 0, "unresolved": 0},
        "fkc036_e2_laws_proved_all": ra["e2_t_min_laws"]["proved"] == 3488 and ra["e2_t_min_laws"]["refuted"] == 0 and ra["e2_t_min_laws"]["invalid_evidence"] == 0 and ra["e2_t_min_laws"]["unresolved"] == 0,
        "fkc036_e2_laws_prim_ks_violations": ra["e2_t_min_laws"]["prim_ks_violations"] == 0,
        "fkc036_e2_simp_structural_proved_with_live_recheck": ra["e2_simp_structural_live_recheck"]["proved"] == 97 and ra["e2_simp_structural_live_recheck"]["refuted"] == 0 and ra["e2_simp_structural_live_recheck"]["invalid_evidence"] == 0 and ra["e2_simp_structural_live_recheck"]["unresolved"] == 0,
        "fkc036_e2_simp_nf_proved": ra["e2_simp_nf"]["proved"] == 95,
        "fkc036_e2_simp_nf_unresolved": ra["e2_simp_nf"]["unresolved"] == 2,
        "fkc036_e2_simp_nf_refuted": ra["e2_simp_nf"]["refuted"] == 0 and ra["e2_simp_nf"]["invalid_evidence"] == 0,
        "fkc036_e3_ipc_lemmas_proved_all": ra["e3_ipc_lemmas"] == {"proved": 588, "refuted": 0, "invalid_evidence": 0, "unresolved": 0},
    }
    verdicts["H1b"] = {"verdict": "SUPPORTED" if all(c_h1b.values()) else "NOT_SUPPORTED", "criteria_pass": c_h1b}

    # H2a
    e2_tol = int(reg_e2["core_config"]["alloc_parity_tolerance"])
    e2_dang = sum(r["final"]["dangling_or_cyclic_errors"] for lst in e2["arms"].values() for r in lst)
    e2_sp_ok = all(v["spread"] <= e2_tol for v in e2["per_seed_alloc_spread"].values())
    ps2 = e2["paired_stats"]
    sr_untyp = [r["final"]["u_hard_untypable"] for r in e2["arms"]["SURVIVAL_RESET"]]
    c_h2a = {
        "indep_promoted_dag_not_proved_all_arms": aud["e2_promoted_dag_not_proved"] == 0,
        "indep_u_hard_dag_not_proved_all_arms": aud["e2_u_hard_dag_not_proved"] == 0,
        "dangling_or_cyclic_errors_all_arms": e2_dang == 0,
        "all_arms_exec_alloc_spread_le_tol": e2_sp_ok,
        "survival_reset_minus_uniform_u_hard": sum(1 for d in ps2["surv_reset_vs_uniform_u_hard"]["diffs"] if d >= 4) >= 6,
        "survival_reset_minus_uniform_u_hard_wilcoxon_p": ps2["surv_reset_vs_uniform_u_hard"]["wilcoxon_p_gt"] <= 0.015625,
        "survival_reset_minus_no_reuse_u_hard": sum(1 for d in ps2["surv_reset_vs_no_reuse_u_hard"]["diffs"] if d >= 4) >= 6,
        "survival_reset_minus_no_reuse_u_hard_wilcoxon_p": ps2["surv_reset_vs_no_reuse_u_hard"]["wilcoxon_p_gt"] <= 0.015625,
        "survival_reset_u_hard_untypable": sum(1 for x in sr_untyp if x >= 8) >= 6,
        "survival_reset_minus_uniform_unique_evals": sum(1 for d in ps2["surv_reset_vs_uniform_evals"]["diffs"] if d >= 1) >= 6,
        "survival_reset_minus_uniform_unique_evals_wilcoxon_p": ps2["surv_reset_vs_uniform_evals"]["wilcoxon_p_gt"] <= 0.015625,
    }
    verdicts["H2a"] = {"verdict": "SUPPORTED" if all(c_h2a.values()) else "NOT_SUPPORTED", "criteria_pass": c_h2a}

    # H2b
    c_h2b = {
        "hindsight_reset_minus_survival_reset_u_hard": sum(1 for d in ps2["hind_reset_vs_surv_reset_u_hard"]["diffs"] if d >= 1) >= 6,
        "hindsight_reset_minus_survival_reset_wilcoxon_p": ps2["hind_reset_vs_surv_reset_u_hard"]["wilcoxon_p_gt"] <= 0.015625,
        "hindsight_retain_minus_survival_retain_u_hard": sum(1 for d in ps2["hind_retain_vs_surv_retain_u_hard"]["diffs"] if d >= 1) >= 6,
        "hindsight_retain_minus_survival_retain_wilcoxon_p": ps2["hind_retain_vs_surv_retain_u_hard"]["wilcoxon_p_gt"] <= 0.015625,
    }
    verdicts["H2b"] = {"verdict": "SUPPORTED" if all(c_h2b.values()) else "NOT_SUPPORTED", "criteria_pass": c_h2b}

    # H2c
    c_h2c = {
        "survival_retain_minus_reset_unique_evals": sum(1 for d in ps2["surv_retain_vs_reset_evals"]["diffs"] if d >= 1) >= 6,
        "survival_retain_minus_reset_unique_evals_p": ps2["surv_retain_vs_reset_evals"]["wilcoxon_p_gt"] <= 0.015625,
        "survival_retain_minus_reset_beyond_sk7": sum(1 for d in ps2["surv_retain_vs_reset_beyond_sk7"]["diffs"] if d >= 1) >= 6,
        "survival_retain_minus_reset_beyond_sk7_p": ps2["surv_retain_vs_reset_beyond_sk7"]["wilcoxon_p_gt"] <= 0.015625,
        "survival_retain_minus_reset_u5_a3": sum(1 for d in ps2["surv_retain_vs_reset_u5_a3"]["diffs"] if d >= 1) >= 6,
        "survival_retain_minus_reset_u5_a3_p": ps2["surv_retain_vs_reset_u5_a3"]["wilcoxon_p_gt"] <= 0.015625,
        "survival_retain_minus_reset_u_hard_median": ps2["surv_retain_vs_reset_u_hard"]["median_diff"] >= 1,
        "hindsight_retain_minus_reset_unique_evals": sum(1 for d in ps2["hind_retain_vs_reset_evals"]["diffs"] if d >= 1) >= 6,
        "hindsight_retain_minus_reset_unique_evals_p": ps2["hind_retain_vs_reset_evals"]["wilcoxon_p_gt"] <= 0.015625,
        "hindsight_retain_minus_reset_beyond_sk7": sum(1 for d in ps2["hind_retain_vs_reset_beyond_sk7"]["diffs"] if d >= 1) >= 6,
        "hindsight_retain_minus_reset_beyond_sk7_p": ps2["hind_retain_vs_reset_beyond_sk7"]["wilcoxon_p_gt"] <= 0.015625,
        "hindsight_retain_minus_reset_u5_a3": sum(1 for d in ps2["hind_retain_vs_reset_u5_a3"]["diffs"] if d >= 1) >= 6,
        "hindsight_retain_minus_reset_u5_a3_p": ps2["hind_retain_vs_reset_u5_a3"]["wilcoxon_p_gt"] <= 0.015625,
        "hindsight_retain_minus_reset_u_hard_median": ps2["hind_retain_vs_reset_u_hard"]["median_diff"] >= 1,
    }
    verdicts["H2c"] = {"verdict": "SUPPORTED" if all(c_h2c.values()) else "NOT_SUPPORTED", "criteria_pass": c_h2c}

    # H3a
    e3_tol = int(reg_e3["extended_config"]["alloc_parity_tolerance"])
    e3_dang = sum(r["final"]["dangling_or_cyclic_errors"] for lst in e3["arms"].values() for r in lst)
    e3_sp_ok = all(v["spread"] <= e3_tol for v in e3["per_seed_alloc_spread"].values())
    cp_ok = sum(1 for v in e3["checkpoint_continuation_parity"].values() if v["exact_match"])
    j_key = "EXT16_SURVIVAL_RETAIN__vs__EXT16_NO_REUSE_LONG"
    j_vals = [e3["jaccard_beyond_sk7_p16"]["per_seed"][str(s)][j_key] for s in reg_e3["seeds"]]
    ps3 = e3["paired_stats"]
    c_h3a = {
        "checkpoint_parity_exact_all_3_modes": cp_ok == 3,
        "indep_promoted_dag_not_proved_all_arms": aud["e3_promoted_dag_not_proved"] == 0,
        "indep_u_hard_dag_not_proved_all_arms": aud["e3_u_hard_dag_not_proved"] == 0,
        "dangling_or_cyclic_errors_all_arms": e3_dang == 0,
        "all_arms_exec_alloc_spread_le_tol": e3_sp_ok,
        "indep_p16_laws_not_proved": aud["e3_p16_laws_not_proved"] == 0,
        "indep_p16_laws_prim_ks_violations": aud["e3_p16_laws_prim_ks_violations"] == 0,
        "indep_ground_sub_audit_refuted": aud["e3_indep_ground_sub_refuted_or_invalid"] == 0,
        "jaccard_surv_vs_no_reuse_lt_0_15": sum(1 for j in j_vals if j < 0.15) == 7,
        "ext16_surv_minus_uniform_u_hard": sum(1 for d in ps3["ext16_surv_vs_uniform_u_hard"]["diffs"] if d >= 6) >= 6,
        "ext16_surv_minus_uniform_u_hard_p": ps3["ext16_surv_vs_uniform_u_hard"]["wilcoxon_p_gt"] <= 0.015625,
        "ext16_surv_minus_no_reuse_u_hard": sum(1 for d in ps3["ext16_surv_vs_no_reuse_u_hard"]["diffs"] if d >= 6) >= 6,
        "ext16_surv_minus_no_reuse_u_hard_p": ps3["ext16_surv_vs_no_reuse_u_hard"]["wilcoxon_p_gt"] <= 0.015625,
    }
    verdicts["H3a"] = {"verdict": "SUPPORTED" if all(c_h3a.values()) else "NOT_SUPPORTED", "criteria_pass": c_h3a}

    # H4a
    e4_tol = int(reg_e4["online_law_feedback_config"]["alloc_parity_tolerance"])
    fb = e4["online_law_feedback"]["arms"]
    roi = e4["online_law_feedback"]["roi"]
    tm_sv = [r["final"]["online_law_evals_saved"] for r in fb["LAW_FB_TOTAL_MATCHED"]]
    em_sv = [r["final"]["online_law_evals_saved"] for r in fb["LAW_FB_EXEC_MATCHED_DIAG"]]
    c_h4a = {
        "total_matched_online_traces_not_proved": aud["e4_tm_online_traces_not_proved"] == 0,
        "exec_matched_online_traces_not_proved": aud["e4_em_online_traces_not_proved"] == 0,
        "online_semantic_check_refuted": aud["e4_online_nf_refuted_or_invalid"] == 0,
        "total_matched_evals_saved": sum(1 for x in tm_sv if x >= 20) >= 6,
        "exec_matched_evals_saved": sum(1 for x in em_sv if x >= 20) >= 6,
        "total_matched_budget_parity_le_tol": all(r["tm_total_alloc_delta_vs_base"] <= e4_tol for r in roi),
    }
    verdicts["H4a"] = {"verdict": "SUPPORTED" if all(c_h4a.values()) else "NOT_SUPPORTED", "criteria_pass": c_h4a}

    # H4b
    tm_vs_b = e4["online_law_feedback"]["paired_stats"]["tm_vs_base_u_hard"]
    branch_uh = (sum(1 for d in tm_vs_b["diffs"] if d >= 2) >= 6) and (tm_vs_b["wilcoxon_p_gt"] <= 0.015625)
    branch_rec = sum(1 for r in roi if r["tm_recouped"]) >= 6
    c_h4b = {
        "branch_u_hard": branch_uh,
        "branch_alloc_recoup": branch_rec,
        "u_hard_gain_or_alloc_recoup": branch_uh or branch_rec,
    }
    verdicts["H4b"] = {"verdict": "SUPPORTED" if (branch_uh or branch_rec) else "NOT_SUPPORTED", "criteria_pass": c_h4b}

    return verdicts


def main():
    ap = argparse.ArgumentParser(description="Run FKC-037 prospectively registered studies (E1-E4).")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--package", type=str, default="fkc037/results")
    args = ap.parse_args()

    t_all = time.perf_counter()
    ginfo = git_info()
    print(f"[FKC-037] core=v{CORE_VERSION} scale={args.scale} head={ginfo['head']} dirty={ginfo['code_or_registry_dirty']}")

    reg_e1 = parse_strict_json((REG_DIR / "E1_VERIFIER_V1_1_AND_REAUDIT.json").read_bytes())
    reg_e2 = parse_strict_json((REG_DIR / "E2_LEARNING_PRINCIPLE_DECOMPOSITION.json").read_bytes())
    reg_e3 = parse_strict_json((REG_DIR / "E3_EXTENDED_STANDALONE_EXPANSION.json").read_bytes())
    reg_e4 = parse_strict_json((REG_DIR / "E4_LAW_FEEDBACK_AND_SECONDARY_TRANSFER.json").read_bytes())
    limits = dict(reg_e2["limits"])

    t_pan = time.perf_counter()
    sk_panels, _ = build_panels(limits)
    u_hard_typ = {k for k in sk_panels["u_hard"] if hm_infer_canon_key(k) is not None}
    u_hard_untyp = sk_panels["u_hard"] - u_hard_typ
    pan_sec = round(time.perf_counter() - t_pan, 4)
    print(f"[FKC-037] panels built in {pan_sec}s (u_hard={len(sk_panels['u_hard'])}, typ={len(u_hard_typ)}, untyp={len(u_hard_untyp)})")

    print("[FKC-037] Running E1 (hardened 4-valued verifier & read-only FKC-036 re-audit)...")
    e1 = run_e1(reg_e1, sk_panels, limits)
    print(f"  [E1] done in {e1['wall_sec']}s")

    print("[FKC-037] Running E2 (learning principle decomposition: 7 arms x 7 seeds)...")
    e2 = run_e2(reg_e2, sk_panels, u_hard_typ, u_hard_untyp, limits, args.scale)
    print(f"  [E2] done in {e2['wall_sec']}s")

    print("[FKC-037] Running E3 (extended 16-period expansion & checkpoint continuation)...")
    e3 = run_e3(reg_e3, sk_panels, u_hard_typ, u_hard_untyp, limits, args.scale)
    print(f"  [E3] done in {e3['wall_sec']}s")

    print("[FKC-037] Running E4 (online verified-law feedback & secondary transfer)...")
    e4 = run_e4(reg_e4, e2, sk_panels, u_hard_typ, u_hard_untyp, limits, args.scale)
    print(f"  [E4] done in {e4['wall_sec']}s")

    print("[FKC-037] Running formal DAG / law / trace audit...")
    aud = run_internal_formal_audit(e2, e3, e4)
    print(f"  [Audit] done in {aud['wall_sec']}s")

    verdicts = evaluate_verdicts(reg_e1, reg_e2, reg_e3, reg_e4, e1, e2, e3, e4, aud)
    n_sup = sum(1 for v in verdicts.values() if v["verdict"] == "SUPPORTED")
    n_nsup = len(verdicts) - n_sup

    reg_hashes = {"REGISTRATION_SHA256SUMS": sha256_file(REG_DIR / "REGISTRATION_SHA256SUMS")}
    for fn in REGISTRY_FILES:
        reg_hashes[fn] = sha256_file(REG_DIR / fn)
    code_hashes = {rel: sha256_file(REPO_ROOT / rel) for rel in CODE_FILES_TO_HASH}

    total_sec = round(time.perf_counter() - t_all, 4)
    summary = {
        "phase": "FKC-037",
        "title": "Autonomous Knowledge Expansion with ProtoMindCore v1.1.0",
        "core_package": "protomind_core",
        "core_version": CORE_VERSION,
        "scale": float(args.scale),
        "compute_mode": "CPU_ONLY_ZERO_GRADIENT",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "git": ginfo,
        "parent_fkc036_commit": reg_e1["parent_final_commit"],
        "parent_fkc036_archive_sha256": reg_e1["parent_archive_sha256"],
        "registration_sha256": reg_hashes,
        "code_sha256": code_hashes,
        "clocks_sec": {
            "panels": pan_sec,
            "e1": e1["wall_sec"],
            "e2": e2["wall_sec"],
            "e3": e3["wall_sec"],
            "e4": e4["wall_sec"],
            "indep_audit": aud["wall_sec"],
            "total": total_sec,
        },
        "independent_audit": aud,
        "verdict_counts": {"SUPPORTED": n_sup, "NOT_SUPPORTED": n_nsup, "TOTAL": len(verdicts)},
        "verdicts": verdicts,
        "key_paired_stats": {
            "e2": e2["paired_stats"],
            "e3": e3["paired_stats"],
            "e4_law_fb": e4["online_law_feedback"]["paired_stats"],
            "e4_transfer_obs": e4["secondary_transfer"]["paired_stats_obs"],
        },
    }

    payloads = {
        "e1.json": (dumps_strict_json(e1, separators=(",", ":")) + "\n").encode("utf-8"),
        "e2.json": (dumps_strict_json(e2, separators=(",", ":")) + "\n").encode("utf-8"),
        "e3.json": (dumps_strict_json(e3, separators=(",", ":")) + "\n").encode("utf-8"),
        "e4.json": (dumps_strict_json(e4, separators=(",", ":")) + "\n").encode("utf-8"),
    }
    sum_bytes = (dumps_strict_json(summary, indent=2) + "\n").encode("utf-8")

    if args.out_dir:
        od = pathlib.Path(args.out_dir)
        od.mkdir(parents=True, exist_ok=True)
        for fn, b in payloads.items():
            (od / fn).write_bytes(b)
        (od / "summary.json").write_bytes(sum_bytes)

    pkg = pathlib.Path(args.package)
    if not pkg.is_absolute():
        pkg = REPO_ROOT / pkg
    pkg.mkdir(parents=True, exist_ok=True)
    zp = pkg / "run.zip"
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fn in sorted(payloads.keys()):
            zi = zipfile.ZipInfo(fn, date_time=(2026, 12, 9, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, payloads[fn])
    sp = pkg / "summary.json"
    sp.write_bytes(sum_bytes)
    sums = f"{sha256_file(zp)}  run.zip\n{sha256_file(sp)}  summary.json\n".encode("utf-8")
    (pkg / "SHA256SUMS").write_bytes(sums)

    print(f"[FKC-037] COMPLETE in {total_sec}s | verdicts: {n_sup} SUPPORTED / {n_nsup} NOT_SUPPORTED")
    for hid in sorted(verdicts.keys()):
        print(f"  {hid}: {verdicts[hid]['verdict']}")
    print(f"[FKC-037] packaged: {zp} ({zp.stat().st_size} B)")


if __name__ == "__main__":
    main()
