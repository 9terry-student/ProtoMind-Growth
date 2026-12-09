"""FKC-040 confirmatory runner — Continued Development of Acquired Knowledge (Core v1.4.0).

Pure {S, K} combinatory logic, CPU-only zero-gradient. Evaluator-only panels
and descriptive SK renderings live strictly here (never imported by protomind_core).
"""

import argparse
import ast
from collections import Counter
from fractions import Fraction
import hashlib
import pathlib
import platform
import random
import subprocess
import sys
import time
import zipfile

import protomind_core.core as core_mod
from protomind_core import (
    CoreConfig,
    PersistentEndoState,
    ProtoMindCore,
    VerifyCache,
    VerifyStatus,
    __version__ as CORE_VERSION,
    bidir_equational_entailed,
    dumps_strict_json,
    expand_dag_to_sk,
    explain_ground_eq_with_traces,
    parse_strict_json,
    pat_has_primitive_ks,
    run_control_battery,
    verify_open_equiv_db,
    verify_rewrite_trace,
    verify_sk_dag_nodes,
)
from protomind_core.core import (
    _eq_key_pair,
    _is_direct_mult,
    _nonvar_paths,
    _pat_to_str_key,
    _psize,
    _rep_path,
    _stable_pat_key,
    _subst_pat_int,
    build_rule_index,
    rewrite_with_trace,
)
from protomind_core.sk_engine import DEFAULT_LIMITS, key_to_json
from protomind_core.verifier import DB_K, DB_S, db_normalize, db_to_level_key

from fkc034.sk_core import build_panels

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FKC_DIR = REPO_ROOT / "fkc040"
REG_DIR = FKC_DIR / "registry"
CORE_DIR = REPO_ROOT / "protomind_core"
EXCLUDED_SEEDS = {40009}

CODE_FILES_TO_HASH = [
    "protomind_core/__init__.py",
    "protomind_core/__main__.py",
    "protomind_core/sk_engine.py",
    "protomind_core/verifier.py",
    "protomind_core/core.py",
    "fkc040/__init__.py",
    "fkc040/run.py",
    "fkc040/verify.py",
]

REGISTRY_FILES = [
    "E1_CORE_V1_4_INTEGRITY_AND_ACCOUNTING.json",
    "E2_PERSISTENT_COMPACTION_AND_LIFECYCLE.json",
    "E3_UNIFIED_EQUATIONAL_EXPANSION_AND_EXPLANATION.json",
    "E4_ONLINE_UNIFIED_UTILIZATION.json",
]

CLOCK_KEYS = {
    "wall_sec",
    "policy_wall_sec",
    "verify_wall_sec",
    "theory_wall_sec",
    "rewrite_wall_sec",
    "total_wall_sec",
    "state_serialize_wall_sec",
    "total_wall_sec_incl_serialize",
    "candidate_form_wall_sec",
    "probe_wall_sec",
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
    "erase_lift_wall_sec",
    "law_lgg_wall_sec",
    "crit_pair_wall_sec",
    "elapsed_wall_sec",
    "serialize_wall_sec",
    "cumulative_wall_sec",
    "cumulative_wall_sec_incl_serialize",
    "wall_sec_incl_serialize",
    "persist_total_wall_sec",
    "persist_state_serialize_wall_sec",
    "persist_total_wall_sec_incl_serialize",
}


class DirectEvalCounter:
    """Direct monkeypatch probe wrapping protomind_core.core.eval_demand (m39-E)."""

    def __init__(self):
        self.calls = 0
        self._orig = None

    def __enter__(self):
        self._orig = core_mod.eval_demand

        def _wrapped(*args, **kwargs):
            self.calls += 1
            return self._orig(*args, **kwargs)

        core_mod.eval_demand = _wrapped
        return self

    def __exit__(self, exc_type, exc, tb):
        core_mod.eval_demand = self._orig
        return False


def _sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _sha256_file(path):
    return _sha256_bytes(pathlib.Path(path).read_bytes())


def _hash_key_set(keys):
    payload = dumps_strict_json(sorted([list(k) for k in keys]), separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(payload)


def _law_keys(laws):
    return {_eq_key_pair(d["lhs"], d["rhs"]) for d in laws}


def _check_5key(d):
    req = ("tested", "proved", "refuted", "invalid", "unresolved")
    if not isinstance(d, dict) or any(k not in d for k in req):
        return False
    vals = [int(d[k]) for k in req]
    return all(v >= 0 for v in vals) and vals[0] == sum(vals[1:])


def exact_wilcoxon_one_sided_gt(diffs):
    """Exact one-sided Wilcoxon signed-rank test p-value for H1: median(diffs) > 0."""
    nz = [d for d in diffs if d != 0]
    n = len(nz)
    if n == 0:
        return {"n_nonzero": 0, "w_plus": "0", "p_num": 1, "p_den": 1, "p_float": 1.0}
    abs_vals = sorted((abs(d), i) for i, d in enumerate(nz))
    ranks = [Fraction(0)] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs_vals[j][0] == abs_vals[i][0]:
            j += 1
        avg_r = Fraction(i + 1 + j, 2)
        for k in range(i, j):
            ranks[abs_vals[k][1]] = avg_r
        i = j
    w_obs = sum(r for r, d in zip(ranks, nz) if d > 0)
    total = 1 << n
    ge = 0
    for mask in range(total):
        w = Fraction(0)
        for bit in range(n):
            if (mask >> bit) & 1:
                w += ranks[bit]
        if w >= w_obs:
            ge += 1
    p_frac = Fraction(ge, total)
    return {
        "n_nonzero": n,
        "w_plus": str(w_obs),
        "p_num": int(p_frac.numerator),
        "p_den": int(p_frac.denominator),
        "p_float": float(p_frac),
    }


def _strip_clocks(obj):
    if isinstance(obj, dict):
        return {k: _strip_clocks(v) for k, v in obj.items() if k not in CLOCK_KEYS}
    if isinstance(obj, list):
        return [_strip_clocks(x) for x in obj]
    return obj


def _sk_to_str(t, max_len=64):
    if t is None:
        return "<BIG>"
    if isinstance(t, str):
        return t
    s = f"({_sk_to_str(t[0], max_len)}{_sk_to_str(t[1], max_len)})"
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def _pat_to_str(t):
    if isinstance(t, int):
        return f"L{t}"
    if isinstance(t, list) and t[0] == "V":
        return f"x{t[1]}"
    return f"({_pat_to_str(t[0])} {_pat_to_str(t[1])})"


def _tools_in_pat(t, out):
    if isinstance(t, int):
        out.add(t)
    elif isinstance(t, list) and t[0] != "V":
        _tools_in_pat(t[0], out)
        _tools_in_pat(t[1], out)


def _connected_components(n_nodes, edges):
    adj = {i: set() for i in range(n_nodes)}
    for u, v in edges:
        if u != v and 0 <= u < n_nodes and 0 <= v < n_nodes:
            adj[u].add(v)
            adj[v].add(u)
    seen = set()
    sizes = []
    for i in range(n_nodes):
        if i in seen:
            continue
        stk = [i]
        seen.add(i)
        cnt = 0
        while stk:
            cur = stk.pop()
            cnt += 1
            for nb in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    stk.append(nb)
        sizes.append(cnt)
    sizes.sort(reverse=True)
    return sizes


def _load_registries():
    out = {}
    for fn in REGISTRY_FILES:
        key = fn.split("_")[0]
        raw = (REG_DIR / fn).read_bytes()
        obj = parse_strict_json(raw)
        seeds = obj.get("seeds", [])
        assert not (set(seeds) & EXCLUDED_SEEDS), f"Excluded pilot seed found in {fn}"
        out[key] = obj
    return out


def _git_info():
    def _run(args):
        cp = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=True)
        return cp.stdout.strip()

    head = _run(["rev-parse", "HEAD"])
    branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
    status = _run(["status", "--porcelain"])
    dirty_paths = [line[3:].strip() for line in status.splitlines() if line.strip()]
    code_or_reg_set = set(CODE_FILES_TO_HASH) | {f"fkc040/registry/{f}" for f in REGISTRY_FILES} | {"fkc040/registry/REGISTRATION_SHA256SUMS"}
    dirty_code_or_reg = any(p in code_or_reg_set for p in dirty_paths)
    return {
        "head": head,
        "branch": branch,
        "dirty_paths": dirty_paths,
        "code_or_registry_dirty": bool(dirty_code_or_reg),
    }


def _eval_tool_tree_db(tree, lemma_db, max_steps=8000, max_depth=512, max_ops=8000000):
    def _build(t):
        if isinstance(t, int):
            return lemma_db[t]
        return ("a", _build(t[0]), _build(t[1]))

    st, nf = db_normalize(_build(tree), max_steps=max_steps, max_depth=max_depth, max_ops=max_ops)
    if st != VerifyStatus.PROVED:
        return st.value, None
    return st.value, key_to_json(db_to_level_key(nf))


def _strip_law_for_archive(lw):
    keep = (
        "lhs", "rhs", "nvars", "tier", "source", "epistemic_class", "round_discovered",
        "support_count", "weak_class", "all_vars_retained", "is_nonlinear",
        "var_headed_lhs", "lhs_size", "rhs_size", "status", "parent_ground",
        "parent_refuted", "parent_refuted_support", "spec_tool_idx",
        "non_entailed_by_law_iter",
    )
    return {k: lw[k] for k in keep if k in lw}


def _compact_status_check(vdict):
    return {
        "tested": int(vdict["tested"]),
        "proved": int(vdict["proved"]),
        "refuted": int(vdict["refuted"]),
        "invalid": int(vdict["invalid"]),
        "unresolved": int(vdict["unresolved"]),
    }


def run_e1(reg):
    t0 = time.perf_counter()
    print("[E1] Running Core v1.4.0 integrity, isolation, and m39-A..E checks...", flush=True)
    vb = reg["verification_budget"]

    # Verifier stdlib-only AST check
    ver_tree = ast.parse((CORE_DIR / "verifier.py").read_text(encoding="utf-8"))
    ver_imports = []
    for node in ast.walk(ver_tree):
        if isinstance(node, ast.Import):
            ver_imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            ver_imports.append(("." * node.level) + (node.module or ""))
    stdlib_names = getattr(sys, "stdlib_module_names", {"enum", "json"})
    verifier_stdlib_only = all((not m.startswith(".")) and (m.split(".")[0] in stdlib_names) for m in ver_imports)

    # Zero fkc* imports across protomind_core
    fkc_imports = []
    for pyf in sorted(CORE_DIR.glob("*.py")):
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith("fkc"):
                        fkc_imports.append(f"{pyf.name}:{a.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith("fkc"):
                    fkc_imports.append(f"{pyf.name}:{node.module}")
    core_zero_fkc = len(fkc_imports) == 0

    # PEP 562 lazy import isolation in fresh subprocess
    probe_code = (
        "import sys, json, protomind_core.verifier; "
        "print(json.dumps({'core': 'protomind_core.core' in sys.modules, "
        "'sk': 'protomind_core.sk_engine' in sys.modules}))"
    )
    cp = subprocess.run(
        [sys.executable, "-B", "-c", probe_code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    lazy_res = parse_strict_json(cp.stdout.strip())
    lazy_isolated = (not lazy_res["core"]) and (not lazy_res["sk"])

    # m39-A: VerifyCache docstring honesty + raw dict & subclass rejection
    vc_doc = VerifyCache.__doc__ or ""
    no_tamper_claim = "tamper-resistant" not in vc_doc.lower()
    st_dict, rsn_dict, _ = verify_rewrite_trace(
        0, 0, [], [], n_tools=1, lemma_db=[DB_K], cache={}
    )
    rejects_raw_dict = (st_dict == VerifyStatus.INVALID_EVIDENCE and rsn_dict == "invalid_cache_object")

    class _SubCache(VerifyCache):
        pass

    st_sub, rsn_sub, _ = verify_rewrite_trace(
        0, 0, [], [], n_tools=1, lemma_db=[DB_K], cache=_SubCache()
    )
    rejects_subclass = (st_sub == VerifyStatus.INVALID_EVIDENCE and rsn_sub == "invalid_cache_object")

    # Control battery (all 32 checks across 5 verifier categories)
    bat = run_control_battery()
    _bat_sr_ok = sum(1 for v in bat["semantic_refuted"].values() if v.get("status") == "REFUTED")
    _bat_ie_ok = sum(1 for v in bat["invalid_evidence"].values() if v.get("status") == "INVALID_EVIDENCE")
    _bat_vs_exp = {
        "ipc_valid_non_principal_instance_m4": ("PROVED", "proved_instance"),
        "infer_witness_forged_proved_law_rejected_m1": ("UNRESOLVED", "no_single_step_witness_found"),
        "deep_dag_node_resolved_high_max_depth_d1": ("PROVED", "proved_within_depth"),
    }
    _bat_vs_ok = sum(
        1 for k, (es, er) in _bat_vs_exp.items()
        if bat["valid_soundness"].get(k) == {"status": es, "reason": er}
    )
    _bat_db_ok = sum(1 for v in bat["divergence_boundary"].values() if v.get("status") == "UNRESOLVED")
    _bat_dr_ok = sum(
        1 for v in bat["diverging_context_rewrites"].values()
        if v.get("nf_status") == "UNRESOLVED"
        and v.get("structural_status") == "PROVED"
        and v.get("structural_reason") == "proved_structural_weak"
    )
    _bat_total = (
        len(bat["semantic_refuted"])
        + len(bat["invalid_evidence"])
        + len(bat["valid_soundness"])
        + len(bat["divergence_boundary"])
        + len(bat["diverging_context_rewrites"])
    )
    _bat_passed = _bat_sr_ok + _bat_ie_ok + _bat_vs_ok + _bat_db_ok + _bat_dr_ok
    _bat_all_passed = (_bat_passed == _bat_total and _bat_total == 32 and len(bat["valid_soundness"]) == 3)

    # D1 deep left-spine check
    n_sp = int(vb["deep_spine_n"])
    id_db = ("a", ("a", DB_S, DB_K), DB_K)
    spine = id_db
    for _ in range(n_sp):
        spine = ("a", spine, id_db)
    st_sp, nf_sp = db_normalize(
        spine,
        max_steps=max(8000, n_sp * 4),
        max_depth=int(vb["dag_max_depth"]),
        max_ops=int(vb["dag_max_ops"]),
    )
    st_id, nf_id = db_normalize(id_db, max_steps=100, max_depth=int(vb["dag_max_depth"]), max_ops=10000)
    deep_spine_proved = (st_sp == VerifyStatus.PROVED and st_id == VerifyStatus.PROVED and db_to_level_key(nf_sp) == db_to_level_key(nf_id))

    # Build small probe core for m39-E (direct eval_demand monkeypatch) & m39-D accounting checks
    pseed = int(reg["probe_seed"])
    cfg_p = CoreConfig(
        seed=pseed,
        periods=4,
        allocs_per_period=25000,
        horizon=9,
        policy_mode="survival",
        tool_add_schedule=[4, 4, 4, 4],
    )
    with DirectEvalCounter() as pos_ctr:
        core_p = ProtoMindCore(cfg_p)
        for _ in range(4):
            core_p.step_period()
    pos_ctrl_calls = int(pos_ctr.calls)

    with DirectEvalCounter() as c_ext:
        ext_res = core_p.extract_endogenous_knowledge(
            verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False
        )
    ps = PersistentEndoState(propagate_old_edges=True, compact_storage=True)
    with DirectEvalCounter() as c_prs:
        prs_res = ps.update(
            core_p, verify_direct_mult_all=False, verify_ground_sample_count=0,
            classify_weak=False, measure_state_bytes=True
        )
    dm_eqs = [(l, r) for l, r in ps.active_tier1_sorted() if _is_direct_mult(l, r)]
    with DirectEvalCounter() as c_uni:
        uni_res = core_p.expand_equational_knowledge(
            prs_res["tier2a_reducing_min"],
            prs_res["tier2b_balanced_min"],
            ground_eqs=dm_eqs,
            refuted_cands=ps.refuted_candidates_list(),
            max_rounds=2,
            classify_weak=False,
        )
    k2_res = core_p.derive_knowledge_from_knowledge(
        prs_res["tier2a_reducing_min"], prs_res["tier2b_balanced_min"], classify_weak=False
    )

    # Direct eval probe inside online endogenous_unified refresh
    def _run_online_probe(src_mode):
        cfg_o = CoreConfig(
            seed=pseed,
            periods=4,
            allocs_per_period=20000,
            horizon=9,
            policy_mode="survival",
            tool_add_schedule=[4, 4, 4, 0],
            online_law_feedback=True,
            law_feedback_source=src_mode,
            law_refresh_periods=[2, 4],
            online_unified_max_rounds=1,
        )
        co = ProtoMindCore(cfg_o)
        ref_calls = 0
        orig_upd = PersistentEndoState.update
        orig_exp = ProtoMindCore.expand_equational_knowledge

        def _wrap_upd(self_s, *a, **kw):
            nonlocal ref_calls
            with DirectEvalCounter() as dc:
                r = orig_upd(self_s, *a, **kw)
            ref_calls += dc.calls
            return r

        def _wrap_exp(self_c, *a, **kw):
            nonlocal ref_calls
            with DirectEvalCounter() as dc:
                r = orig_exp(self_c, *a, **kw)
            ref_calls += dc.calls
            return r

        PersistentEndoState.update = _wrap_upd
        ProtoMindCore.expand_equational_knowledge = _wrap_exp
        try:
            for _ in range(4):
                co.step_period()
        finally:
            PersistentEndoState.update = orig_upd
            ProtoMindCore.expand_equational_knowledge = orig_exp
        return co.cost_ledger(), ref_calls

    incr_ledger, incr_ref_calls = _run_online_probe("endogenous_incremental")
    uni_ledger, uni_ref_calls = _run_online_probe("endogenous_unified")

    # discover_laws unique_eval_calls & tool_dag stats (m39-D)
    ue_before = int(core_p.unique_eval_calls)
    dl_res = core_p.discover_laws(
        rng_seed=pseed * 100 + 4, max_tools_2var=6, max_tools_3var=4, ground_sub_samples=0
    )
    ue_after = int(core_p.unique_eval_calls)
    dl_ledger = dl_res["cost_ledger"]
    dl_ue_ok = (
        dl_ledger["sk_unique_evals_delta"] > 0
        and (ue_after - ue_before) == dl_ledger["sk_unique_evals_delta"]
        and dl_ledger["theory_allocs"] > 0
    )

    def _has_dag_ops(bd):
        td = bd.get("tool_dag", {})
        return int(td.get("calls", 0)) > 0 and int(td.get("db_ops", 0)) > 0

    cl_p = core_p.cost_ledger()
    delta_zero = (
        ext_res["cost_ledger"]["sk_eval_allocs"] == 0
        and ext_res["cost_ledger"]["sk_unique_evals_delta"] == 0
        and prs_res["cost_ledger"]["sk_eval_allocs"] == 0
        and prs_res["cost_ledger"]["sk_unique_evals_delta"] == 0
        and uni_res["cost_ledger"]["sk_eval_allocs"] == 0
        and uni_res["cost_ledger"]["sk_unique_evals_delta"] == 0
    )
    status_ok = (
        _check_5key(ext_res["status_5key"])
        and _check_5key(prs_res["status_5key"])
        and _check_5key(uni_res["status_5key"])
        and all(_check_5key(v) for v in uni_res["by_operator"].values())
        and all(_check_5key(rd["status_5key"]) for rd in uni_res["rounds"])
    )
    pl = prs_res["cost_ledger"]
    wall_incl_ok = (
        "total_wall_sec_incl_serialize" in pl
        and pl["state_serialize_wall_sec"] >= 0.0
        and pl["total_wall_sec_incl_serialize"] + 1e-9 >= pl["total_wall_sec"]
    )

    out = {
        "core_version": CORE_VERSION,
        "verifier_imports": sorted(set(ver_imports)),
        "verifier_stdlib_only": verifier_stdlib_only,
        "fkc_imports_in_core": fkc_imports,
        "core_zero_fkc_imports": core_zero_fkc,
        "lazy_import_probe": lazy_res,
        "lazy_import_isolated": lazy_isolated,
        "verify_cache_docstring_no_tamper_resistant_claim": no_tamper_claim,
        "verify_cache_rejects_raw_dict": rejects_raw_dict,
        "verify_cache_rejects_subclass": rejects_subclass,
        "control_battery": {
            "all_passed": bool(_bat_all_passed),
            "passed": int(_bat_passed),
            "total": int(_bat_total),
            "raw": bat,
        },
        "deep_spine_n": n_sp,
        "deep_spine_proved": deep_spine_proved,
        "direct_eval_probe": {
            "positive_control_calls": pos_ctrl_calls,
            "extract_calls": int(c_ext.calls),
            "persist_update_calls": int(c_prs.calls),
            "unified_expand_calls": int(c_uni.calls),
            "online_incr_refresh_calls": int(incr_ref_calls),
            "online_unified_refresh_calls": int(uni_ref_calls),
            "delta_counters_zero": delta_zero,
        },
        "accounting_probe": {
            "promote_tools_dag": {
                "calls": int(cl_p["verify_dag_calls"]),
                "db_steps": int(cl_p["verify_dag_db_steps"]),
                "db_ops": int(cl_p["verify_dag_db_ops"]),
            },
            "extract_tool_dag": ext_res["cost_ledger"]["verifier_breakdown"]["tool_dag"],
            "persist_tool_dag": prs_res["cost_ledger"]["verifier_breakdown"]["tool_dag"],
            "k2_tool_dag": k2_res["cost_ledger"]["verifier_breakdown"]["tool_dag"],
            "unified_expand_tool_dag": uni_res["cost_ledger"]["verifier_breakdown"]["tool_dag"],
            "discover_laws_tool_dag": dl_ledger["verifier_breakdown"]["tool_dag"],
            "tool_dag_stats_promote_tools_recorded": int(cl_p["verify_dag_calls"]) > 0 and int(cl_p["verify_dag_db_ops"]) > 0,
            "tool_dag_stats_extract_recorded": _has_dag_ops(ext_res["cost_ledger"]["verifier_breakdown"]),
            "tool_dag_stats_persist_recorded": _has_dag_ops(prs_res["cost_ledger"]["verifier_breakdown"]),
            "tool_dag_stats_k2_recorded": _has_dag_ops(k2_res["cost_ledger"]["verifier_breakdown"]),
            "tool_dag_stats_unified_expand_recorded": _has_dag_ops(uni_res["cost_ledger"]["verifier_breakdown"]),
            "tool_dag_stats_discover_laws_recorded": _has_dag_ops(dl_ledger["verifier_breakdown"]),
            "persist_total_wall_sec": pl["total_wall_sec"],
            "persist_state_serialize_wall_sec": pl["state_serialize_wall_sec"],
            "persist_total_wall_sec_incl_serialize": pl["total_wall_sec_incl_serialize"],
            "persist_wall_incl_serialize_ge_total": wall_incl_ok,
            "online_incr_endo_state_json_bytes": int(incr_ledger["endo_state_json_bytes"]),
            "online_unified_endo_state_json_bytes": int(uni_ledger["endo_state_json_bytes"]),
            "discover_laws_unique_evals_before": ue_before,
            "discover_laws_unique_evals_after": ue_after,
            "discover_laws_sk_unique_evals_delta": int(dl_ledger["sk_unique_evals_delta"]),
            "discover_laws_theory_allocs": int(dl_ledger["theory_allocs"]),
            "discover_laws_unique_eval_calls_accounted": dl_ue_ok,
            "extract_status_5key": ext_res["status_5key"],
            "persist_status_5key": prs_res["status_5key"],
            "unified_status_5key": uni_res["status_5key"],
            "status_5key_sum_identity_all_ok": status_ok,
        },
        "elapsed_wall_sec": round(time.perf_counter() - t0, 4),
    }
    print(f"[E1] Done in {out['elapsed_wall_sec']:.2f}s (battery {_bat_passed}/{_bat_total})", flush=True)
    return out


def _scale_e2_cfg(reg, scale):
    rc = dict(reg["rollout_config"])
    seeds = list(reg["seeds"])
    if scale < 1.0:
        seeds = seeds[:2]
        rc["periods"] = 8
        rc["checkpoints"] = [4, 8]
        rc["roundtrip_split_period"] = 4
        rc["allocs_per_period"] = max(15000, int(rc["allocs_per_period"] * scale))
    return seeds, rc


def run_e2(reg, scale):
    t0 = time.perf_counter()
    seeds, rc = _scale_e2_cfg(reg, scale)
    ec = reg["endo_config"]
    p_end = int(rc["periods"])
    ckpts = [int(x) for x in rc["checkpoints"]]
    p_split = int(rc["roundtrip_split_period"])
    p_e3 = 16 if scale >= 1.0 else p_end

    ek_kwargs = {
        "max_tree_leaves": int(ec["max_tree_leaves"]),
        "max_pat_size": int(ec["max_pat_size"]),
        "min_shared_support": int(ec["min_shared_support"]),
        "min_erase_support": int(ec["min_erase_support"]),
        "lgg_bucket_cap": int(ec["lgg_bucket_cap"]),
        "min_lgg_support": int(ec["min_lgg_support"]),
        "max_lift_vars": int(ec["max_lift_vars"]),
        "subsumption_max_steps": int(ec["subsumption_max_steps"]),
        "verify_max_steps": int(ec["verify_max_steps"]),
        "verify_max_depth": int(ec["verify_max_depth"]),
        "verify_max_ops": int(ec["verify_max_ops"]),
    }

    runs = {}
    e3_snapshots = {}
    total_direct_eval_calls = 0

    for pol in ("survival", "uniform"):
        runs[pol] = {}
        arms = list(reg["arms"][pol])
        for seed in seeds:
            ts0 = time.perf_counter()
            cfg = CoreConfig(
                seed=int(seed),
                periods=p_end,
                allocs_per_period=int(rc["allocs_per_period"]),
                horizon=int(rc["horizon"]),
                policy_mode=pol,
                tool_add_schedule=list(rc["tool_add_schedule"]),
                max_consec_cached_eps=int(rc["max_consec_cached_eps"]),
                extract_mode=str(rc["extract_mode"]),
                policy_retain=bool(rc["policy_retain"]),
                policy_retain_decay=float(rc["policy_retain_decay"]),
                policy_prune_threshold=float(rc["policy_prune_threshold"]),
                limits=dict(rc["limits"]),
            )
            core = ProtoMindCore(cfg)
            states = {}
            if "PERS_V1_HIST" in arms:
                states["PERS_V1_HIST"] = PersistentEndoState(
                    **ek_kwargs, verify_dag_max_ops=int(ec["dag_max_ops"]),
                    propagate_old_edges=True, support_policy="historical", compact_storage=False,
                )
            if "PERS_V2_COMPACT_LOSSLESS" in arms:
                states["PERS_V2_COMPACT_LOSSLESS"] = PersistentEndoState(
                    **ek_kwargs, verify_dag_max_ops=int(ec["dag_max_ops"]),
                    propagate_old_edges=True, support_policy="historical", compact_storage=True,
                )
            if "PERS_V2_ACTIVE_ONLY" in arms:
                states["PERS_V2_ACTIVE_ONLY"] = PersistentEndoState(
                    **ek_kwargs, verify_dag_max_ops=int(ec["dag_max_ops"]),
                    propagate_old_edges=True, support_policy="active_only", compact_storage=True,
                )
            if "PERS_V2_PRUNE_STALE_SUP1" in arms:
                states["PERS_V2_PRUNE_STALE_SUP1"] = PersistentEndoState(
                    **ek_kwargs, verify_dag_max_ops=int(ec["dag_max_ops"]),
                    propagate_old_edges=True, support_policy="prune_superseded_sup1", compact_storage=True,
                )
            rt_state = None
            rt_split_bytes = 0
            arm_ckpts = {a: [] for a in arms}
            cum_wall = {a: 0.0 for a in arms}
            cum_wall_ser = {a: 0.0 for a in arms}
            cum_ops = {a: 0 for a in arms}
            cum_new_ver = {a: 0 for a in arms}
            final_laws = {}
            final_proved_sets = {}

            for p in range(1, p_end + 1):
                core.step_period()
                if p not in ckpts:
                    continue
                is_final = (p == p_end)
                v_dm = bool(ec["verify_direct_mult_all_at_final"]) if is_final else False
                v_gs = int(ec["verify_ground_sample_count_at_final"]) if is_final else 0

                with DirectEvalCounter() as dc:
                    fres = core.extract_endogenous_knowledge(
                        **ek_kwargs,
                        verify_direct_mult_all=v_dm,
                        verify_ground_sample_count=v_gs,
                        classify_weak=is_final,
                        include_ground_eqs=True,
                    )
                total_direct_eval_calls += dc.calls
                full_t1_keys = {_eq_key_pair(l, r) for l, r in fres["tier1_ground_eqs"]}
                full_t1_hash = _hash_key_set(full_t1_keys)
                fl = fres["cost_ledger"]
                cum_wall["FULL_REBUILD"] += float(fl["total_wall_sec"])
                cum_wall_ser["FULL_REBUILD"] += float(fl["total_wall_sec"])
                cum_ops["FULL_REBUILD"] += int(fl["verifier_db_ops_total"])
                cum_new_ver["FULL_REBUILD"] += int(fres["status_5key"]["tested"])
                arm_ckpts["FULL_REBUILD"].append({
                    "period": p,
                    "n_tools": int(fres["n_tools"]),
                    "tier1_count": len(full_t1_keys),
                    "tier1_hash": full_t1_hash,
                    "tier2a_count": len(fres["tier2a_reducing_min"]),
                    "tier2b_count": len(fres["tier2b_balanced_min"]),
                    "tier2a_hash": _hash_key_set(_law_keys(fres["tier2a_reducing_min"])),
                    "tier2b_hash": _hash_key_set(_law_keys(fres["tier2b_balanced_min"])),
                    "status_5key": _compact_status_check(fres["status_5key"]),
                    "direct_mult_verify": dict(fres["tier1_direct_mult_verify"]),
                    "ground_sample_verify": dict(fres["tier1_ground_sample_verify"]),
                    "tool_dag_ops": int(fl["verifier_breakdown"]["tool_dag"]["db_ops"]),
                    "verifier_db_ops_total": int(fl["verifier_db_ops_total"]),
                    "repr_json_bytes": int(fl["representation_json_bytes"]),
                    "state_json_bytes": int(fl["representation_json_bytes"]),
                    "total_wall_sec": fl["total_wall_sec"],
                    "total_wall_sec_incl_serialize": fl["total_wall_sec"],
                    "direct_eval_calls": int(dc.calls),
                })

                for aname, ps_obj in states.items():
                    with DirectEvalCounter() as dc:
                        pres = ps_obj.update(
                            core,
                            verify_direct_mult_all=v_dm,
                            verify_ground_sample_count=v_gs,
                            classify_weak=is_final,
                            measure_state_bytes=True,
                        )
                    total_direct_eval_calls += dc.calls
                    t1_keys = ps_obj.active_tier1_keys()
                    t1_hash = _hash_key_set(t1_keys)
                    t2a_k = _law_keys(pres["tier2a_reducing_min"])
                    t2b_k = _law_keys(pres["tier2b_balanced_min"])
                    pr_k = set(ps_obj.proved.keys())
                    pl = pres["cost_ledger"]
                    cum_wall[aname] += float(pl["total_wall_sec"])
                    cum_wall_ser[aname] += float(pl["total_wall_sec_incl_serialize"])
                    cum_ops[aname] += int(pl["verifier_db_ops_total"])
                    cum_new_ver[aname] += int(pres["status_5key"]["tested"])
                    arm_ckpts[aname].append({
                        "period": p,
                        "n_tools": int(pres["n_tools"]),
                        "tier1_count": len(t1_keys),
                        "tier1_hash": t1_hash,
                        "tier2a_count": len(pres["tier2a_reducing_min"]),
                        "tier2b_count": len(pres["tier2b_balanced_min"]),
                        "proved_count": len(pr_k),
                        "tier2a_hash": _hash_key_set(t2a_k),
                        "tier2b_hash": _hash_key_set(t2b_k),
                        "proved_hash": _hash_key_set(pr_k),
                        "status_5key": _compact_status_check(pres["status_5key"]),
                        "evidence_separation": dict(pres["evidence_separation"]),
                        "tier1_provenance": dict(pres["tier1_provenance"]),
                        "direct_mult_verify": dict(pres["tier1_direct_mult_verify"]),
                        "ground_sample_verify": dict(pres["tier1_ground_sample_verify"]),
                        "tool_dag_ops": int(pl["verifier_breakdown"]["tool_dag"]["db_ops"]),
                        "verifier_db_ops_total": int(pl["verifier_db_ops_total"]),
                        "repr_json_bytes": int(pl["representation_json_bytes"]),
                        "state_json_bytes": int(pl["persistent_state_json_bytes"]),
                        "state_serialize_wall_sec": pl["state_serialize_wall_sec"],
                        "total_wall_sec": pl["total_wall_sec"],
                        "total_wall_sec_incl_serialize": pl["total_wall_sec_incl_serialize"],
                        "direct_eval_calls": int(dc.calls),
                    })
                    if pol == "survival" and aname == "PERS_V2_COMPACT_LOSSLESS" and p == p_split:
                        raw_rt = dumps_strict_json(ps_obj.to_dict(compact=True), separators=(",", ":"))
                        rt_split_bytes = len(raw_rt.encode("utf-8"))
                        rt_state = PersistentEndoState.from_dict(parse_strict_json(raw_rt))
                    if is_final:
                        final_proved_sets[aname] = pr_k
                        final_laws[aname] = {
                            "tier2a": [_strip_law_for_archive(x) for x in pres["tier2a_reducing_min"]],
                            "tier2b": [_strip_law_for_archive(x) for x in pres["tier2b_balanced_min"]],
                        }
                    if aname == "PERS_V2_COMPACT_LOSSLESS" and p == p_e3:
                        raw_p16 = dumps_strict_json(ps_obj.to_dict(compact=True), separators=(",", ":"))
                        e3_snapshots[(pol, int(seed))] = {
                            "core_ckpt": dumps_strict_json(core.checkpoint(), separators=(",", ":")),
                            "endo_v2": raw_p16,
                            "tier2a": list(pres["tier2a_reducing_min"]),
                            "tier2b": list(pres["tier2b_balanced_min"]),
                        }

                if pol == "survival" and rt_state is not None and p > p_split:
                    with DirectEvalCounter() as dc:
                        rt_res = rt_state.update(
                            core, verify_direct_mult_all=False, verify_ground_sample_count=0,
                            classify_weak=False, measure_state_bytes=False,
                        )
                    total_direct_eval_calls += dc.calls

            teids = [int(e) for e in core.promoted_tool_eids]
            dag = core.export_minimal_dag(teids)
            rt_info = None
            if pol == "survival" and rt_state is not None:
                v2_final = arm_ckpts["PERS_V2_COMPACT_LOSSLESS"][-1]
                rt_t2a_h = _hash_key_set(_law_keys(rt_res["tier2a_reducing_min"]))
                rt_t2b_h = _hash_key_set(_law_keys(rt_res["tier2b_balanced_min"]))
                rt_pr_h = _hash_key_set(set(rt_state.proved.keys()))
                rt_info = {
                    "split_period": p_split,
                    "split_json_bytes": rt_split_bytes,
                    "p_end_tier2a_hash": rt_t2a_h,
                    "p_end_tier2b_hash": rt_t2b_h,
                    "p_end_proved_hash": rt_pr_h,
                    "expected_tier2a_hash": v2_final["tier2a_hash"],
                    "expected_tier2b_hash": v2_final["tier2b_hash"],
                    "expected_proved_hash": v2_final["proved_hash"],
                }

            hist_set = final_proved_sets["PERS_V2_COMPACT_LOSSLESS"]
            act_set = final_proved_sets["PERS_V2_ACTIVE_ONLY"]
            set_diffs = {
                "hist_only_proved_vs_active": len(hist_set - act_set),
                "active_only_proved_vs_hist": len(act_set - hist_set),
            }
            if "PERS_V2_PRUNE_STALE_SUP1" in final_proved_sets:
                prn_set = final_proved_sets["PERS_V2_PRUNE_STALE_SUP1"]
                set_diffs["lost_proved_by_prune_stale_sup1"] = len(hist_set - prn_set)
                set_diffs["extra_proved_in_prune_stale_sup1"] = len(prn_set - hist_set)

            runs[pol][str(seed)] = {
                "seed": int(seed),
                "policy": pol,
                "tool_eids": teids,
                "tool_dag": dag,
                "checkpoints": arm_ckpts,
                "cumulative": {
                    a: {
                        "wall_sec": round(cum_wall[a], 4),
                        "wall_sec_incl_serialize": round(cum_wall_ser[a], 4),
                        "verifier_db_ops": int(cum_ops[a]),
                        "newly_verified_conjectures": int(cum_new_ver[a]),
                    }
                    for a in arms
                },
                "proved_set_diffs_at_final": set_diffs,
                "roundtrip_p12_to_p20": rt_info,
                "final_laws": final_laws,
                "final_full_laws": {
                    "tier2a": [_strip_law_for_archive(x) for x in fres["tier2a_reducing_min"]],
                    "tier2b": [_strip_law_for_archive(x) for x in fres["tier2b_balanced_min"]],
                },
            }
            v2_b = arm_ckpts["PERS_V2_COMPACT_LOSSLESS"][-1]["state_json_bytes"]
            if pol == "survival":
                v1_b = arm_ckpts["PERS_V1_HIST"][-1]["state_json_bytes"]
                print(
                    f"[E2] {pol:8s} seed={seed} ({time.perf_counter()-ts0:.1f}s) "
                    f"v2={v2_b:,}B / v1={v1_b:,}B ({v2_b/v1_b:.3f}x) "
                    f"proved: hist={len(hist_set)} act={len(act_set)} prune={len(final_proved_sets['PERS_V2_PRUNE_STALE_SUP1'])}",
                    flush=True,
                )
            else:
                print(
                    f"[E2] {pol:8s} seed={seed} ({time.perf_counter()-ts0:.1f}s) "
                    f"v2={v2_b:,}B proved: hist={len(hist_set)} act={len(act_set)}",
                    flush=True,
                )

    return {
        "periods": p_end,
        "checkpoints": ckpts,
        "roundtrip_split_period": p_split,
        "seeds": seeds,
        "direct_eval_demand_calls_total": int(total_direct_eval_calls),
        "runs": runs,
        "elapsed_wall_sec": round(time.perf_counter() - t0, 4),
    }, e3_snapshots


def _explain_with_dm_loo(l, r, gk, p_red, p_bal, dms, max_fwd, max_bridge):
    dm_loo = [(dl, dr) for dl, dr in dms if _eq_key_pair(dl, dr) != gk]
    rules_r = list(p_red) + dm_loo
    ex, common, tr_l, tr_r = explain_ground_eq_with_traces(
        l, r, rules_r, p_bal, max_fwd_steps=max_fwd, max_bridge_expansions=max_bridge
    )
    if not ex:
        return None
    n_red = len(p_red)
    n_dm = len(dm_loo)

    def _remap(trace):
        out = []
        for st in trace:
            li = int(st["law_idx"])
            sc = dict(st)
            if li < n_red:
                sc["pool"] = "red"
            elif li < n_red + n_dm:
                dl, dr = dm_loo[li - n_red]
                sc["pool"] = "dm_loo"
                sc["ground_eq"] = [dl, dr]
                del sc["law_idx"]
            else:
                sc["pool"] = "bal"
                sc["law_idx"] = li - n_red - n_dm
            out.append(sc)
        return out

    return {"common": common, "trace_l": _remap(tr_l), "trace_r": _remap(tr_r)}


def _explain_loo_t1_1step(l, r, gk, p2a, idx_2a, t1_by_key, max_fwd):
    nl, tr_l0 = rewrite_with_trace(l, p2a, max_steps=max_fwd, rule_index=idx_2a) if p2a else (l, [])
    nr, tr_r0 = rewrite_with_trace(r, p2a, max_steps=max_fwd, rule_index=idx_2a) if p2a else (r, [])
    nl_k = _pat_to_str_key(nl)
    nr_k = _pat_to_str_key(nr)
    for side_name, side_term, other_nf, other_tr, other_k in (
        ("l", l, nr, tr_r0, nr_k),
        ("r", r, nl, tr_l0, nl_k),
    ):
        for pth, sub in _nonvar_paths(side_term):
            for gl, gr, g_key, rep, direction in t1_by_key.get(_pat_to_str_key(sub), ()):
                if g_key == gk:
                    continue
                mid = _rep_path(side_term, pth, rep)
                mid_nf, tr_mid = rewrite_with_trace(mid, p2a, max_steps=max_fwd, rule_index=idx_2a) if p2a else (mid, [])
                if _pat_to_str_key(mid_nf) == other_k:
                    return {
                        "kind": "loo_t1_1step",
                        "side": side_name,
                        "ground_eq": [gl, gr],
                        "direction": direction,
                        "path": list(pth),
                        "mid": mid,
                        "common": other_nf,
                        "trace_mid": tr_mid,
                        "trace_other": other_tr,
                    }
    return None


def _sample_ground_subs(laws, n_tools, lemma_db, n_samples, rng, max_steps, max_depth, max_ops):
    if not laws or n_tools == 0 or n_samples <= 0:
        return {"tried": 0, "proved": 0, "refuted": 0, "invalid": 0, "unresolved": 0, "samples": []}
    cnt = Counter()
    samples = []
    for _ in range(n_samples):
        lw = laws[rng.randrange(len(laws))]
        nv = int(lw["nvars"])
        env = {v: rng.randrange(n_tools) for v in range(nv)}
        gl = _subst_pat_int(lw["lhs"], env)
        gr = _subst_pat_int(lw["rhs"], env)
        st, _ = verify_open_equiv_db(gl, gr, lemma_db, max_steps=max_steps, max_depth=max_depth, max_ops=max_ops)
        cnt[st.value] += 1
        samples.append({"lhs": gl, "rhs": gr, "status": st.value})
    return {
        "tried": len(samples),
        "proved": int(cnt["PROVED"]),
        "refuted": int(cnt["REFUTED"]),
        "invalid": int(cnt["INVALID_EVIDENCE"]),
        "unresolved": int(cnt["UNRESOLVED"]),
        "samples": samples,
    }


def _connectivity_summary(n_tools, laws):
    used = set()
    edges = set()
    for lw in laws:
        ts = set()
        _tools_in_pat(lw["lhs"], ts)
        _tools_in_pat(lw["rhs"], ts)
        used |= ts
        tl = sorted(ts)
        for i in range(len(tl)):
            for j in range(i + 1, len(tl)):
                edges.add((tl[i], tl[j]))
    comps = _connected_components(n_tools, edges)
    return {
        "tools_covered": len(used),
        "tools_uncovered": [i for i in range(n_tools) if i not in used],
        "cooccurrence_edges": len(edges),
        "largest_component": comps[0] if comps else 0,
        "component_count": len(comps),
    }


def run_e3(reg, e3_snapshots, scale):
    t0 = time.perf_counter()
    seeds = list(reg["seeds"]) if scale >= 1.0 else list(reg["seeds"])[:2]
    xc = reg["expansion_config"]
    entc = reg["entailment_check_config"]
    expc = reg["explanation_config"]
    n_samp = int(expc["sample_size"]) if scale >= 1.0 else 60
    n_gsub = int(xc["ground_sub_samples_per_run"]) if scale >= 1.0 else 10
    law_max_steps = int(xc["verify_max_steps"])
    law_max_depth = int(xc["verify_max_depth"])
    law_max_ops = int(xc["verify_max_ops"])
    dag_max_steps = int(xc["dag_max_steps"])
    dag_max_depth = int(xc["dag_max_depth"])
    dag_max_ops = int(xc["dag_max_ops"])

    common_kw = {
        "max_rounds": int(xc["max_rounds"]),
        "max_pool_size_for_next_round": int(xc["max_pool_size_for_next_round"]),
        "max_lift_vars": int(xc["max_lift_vars"]),
        "max_pat_size": int(xc["max_pat_size"]),
        "lgg_bucket_cap": int(xc["lgg_bucket_cap"]),
        "crit_pair_max_lhs_size": int(xc["crit_pair_max_lhs_size"]),
        "crit_pair_max_out_size": int(xc["crit_pair_max_out_size"]),
        "ground_overlap_max_lhs_size": int(xc["ground_overlap_max_lhs_size"]),
        "ground_overlap_max_rhs_size": int(xc["ground_overlap_max_rhs_size"]),
        "ground_overlap_max_out_size": int(xc["ground_overlap_max_out_size"]),
        "refutation_spec_min_support": int(xc["refutation_spec_min_support"]),
        "refutation_spec_max_pat_sum": int(xc["refutation_spec_max_pat_sum"]),
        "refutation_spec_top_k": int(xc["refutation_spec_top_k"]),
        "refutation_spec_max_out_size": int(xc["refutation_spec_max_out_size"]),
        "join_check_max_steps": int(xc["join_check_max_steps"]),
        "subsumption_max_steps": int(xc["subsumption_max_steps"]),
        "verify_max_steps": law_max_steps,
        "verify_max_depth": law_max_depth,
        "verify_max_ops": law_max_ops,
        "dag_max_steps": dag_max_steps,
        "dag_max_depth": dag_max_depth,
        "dag_max_ops": dag_max_ops,
        "classify_weak": True,
    }

    runs = {"survival": {}, "uniform": {}}
    total_direct_eval_calls = 0
    representative = None

    for pol in ("survival", "uniform"):
        for seed in seeds:
            ts0 = time.perf_counter()
            snap = e3_snapshots[(pol, int(seed))]
            core = ProtoMindCore.from_checkpoint(parse_strict_json(snap["core_ckpt"]))
            ps = PersistentEndoState.from_dict(parse_strict_json(snap["endo_v2"]))
            t2a = snap["tier2a"]
            t2b = snap["tier2b"]
            teids = [int(e) for e in core.promoted_tool_eids]
            n_tools = len(teids)
            dag = core.export_minimal_dag(teids)
            db_map, _, _, _ = verify_sk_dag_nodes(dag, max_steps=dag_max_steps, max_depth=dag_max_depth, max_ops=dag_max_ops)
            lemma_db = [db_map[e] for e in teids]

            t1_sorted = ps.active_tier1_sorted()
            dms = [(l, r) for l, r in t1_sorted if _is_direct_mult(l, r)]
            ref_cands = ps.refuted_candidates_list(
                min_support=int(xc["refutation_spec_min_support"]),
                max_pat_sum=int(xc["refutation_spec_max_pat_sum"]),
                nvars=1,
            )

            with DirectEvalCounter() as dc1:
                law_only = core.expand_equational_knowledge(
                    t2a, t2b, ground_eqs=None, refuted_cands=None,
                    enable_law_ops=True, enable_ground_overlap=False, enable_refutation_spec=False,
                    **common_kw,
                )
            with DirectEvalCounter() as dc2:
                unified = core.expand_equational_knowledge(
                    t2a, t2b, ground_eqs=dms, refuted_cands=ref_cands,
                    enable_law_ops=True, enable_ground_overlap=True, enable_refutation_spec=True,
                    **common_kw,
                )
            total_direct_eval_calls += dc1.calls + dc2.calls

            # Non-entailment check against T2 union LAW_ONLY_ITER
            lo_red_pairs = [(d["lhs"], d["rhs"]) for d in law_only["combined_min_reducing"]]
            lo_bal_pairs = [(d["lhs"], d["rhs"]) for d in law_only["combined_min_balanced"]]
            lo_red_idx = build_rule_index(lo_red_pairs) if lo_red_pairs else None
            non_ent_by_src = Counter()
            for lw in unified["new_reducing_min"] + unified["new_balanced_min"]:
                ent = bidir_equational_entailed(
                    lw["lhs"], lw["rhs"], lo_red_pairs, lo_bal_pairs,
                    max_nodes=int(entc["max_nodes"]),
                    max_term_size=int(entc["max_term_size"]),
                    fwd_rewrite_steps=int(entc["fwd_rewrite_steps"]),
                    idx_red=lo_red_idx,
                )
                lw["non_entailed_by_law_iter"] = bool(not ent)
                if not ent:
                    non_ent_by_src[lw["source"]] += 1

            gsub = _sample_ground_subs(
                unified["new_reducing_min"] + unified["new_balanced_min"],
                n_tools, lemma_db, n_gsub,
                random.Random(int(seed) * 1009 + (1 if pol == "survival" else 2)),
                law_max_steps, law_max_depth, law_max_ops,
            )

            # Ground-equation explanation decomposition on 300 deterministic strided active T1 eqs
            stride = max(1, len(t1_sorted) // n_samp)
            sample = t1_sorted[::stride][:n_samp]
            p2a = [(d["lhs"], d["rhs"]) for d in t2a]
            p2b = [(d["lhs"], d["rhs"]) for d in t2b]
            idx_2a = build_rule_index(p2a) if p2a else None
            u_red_pairs = [(d["lhs"], d["rhs"]) for d in unified["combined_min_reducing"]]
            u_bal_pairs = [(d["lhs"], d["rhs"]) for d in unified["combined_min_balanced"]]
            idx_u = build_rule_index(u_red_pairs) if u_red_pairs else None
            mf = int(expc["max_fwd_steps"])
            mb = int(expc["max_bridge_expansions"])

            t1_by_key = {}
            for gl, gr in t1_sorted:
                gk_i = _eq_key_pair(gl, gr)
                t1_by_key.setdefault(_pat_to_str_key(gl), []).append((gl, gr, gk_i, gr, "fwd"))
                t1_by_key.setdefault(_pat_to_str_key(gr), []).append((gl, gr, gk_i, gl, "bwd"))

            # Non-proved diagnostic only: high-support REFUTED 1-var reducing conjectures
            ref_near = ps.refuted_candidates_list(
                min_support=int(expc["diag_refuted_near_law_min_support"]),
                max_pat_sum=int(expc["diag_refuted_near_law_max_pat_sum"]),
                nvars=1,
            )
            ref_near_red = [(r["lhs"], r["rhs"]) for r in ref_near if _psize(r["rhs"]) < _psize(r["lhs"])]

            store_traces = (pol == "survival")
            traces = {
                "R_T2a": [],
                "R_T2ab": [],
                "R_T2ab_LAW_ITER": [],
                "R_UNIFIED_1step": [],
                "R_UNIFIED_DM_1step": [],
                "R_T2ab_LOO_T1_1step": [],
            } if store_traces else None
            cov = Counter()
            loo_dir_counts = Counter()

            for i, (l, r) in enumerate(sample):
                gk = _eq_key_pair(l, r)
                ex_a, cm_a, tl_a, tr_a = explain_ground_eq_with_traces(l, r, p2a, [], mf, 0, idx_2a=idx_2a)
                if ex_a:
                    cov["R_T2a"] += 1
                    if store_traces:
                        traces["R_T2a"].append({"idx": i, "common": cm_a, "trace_l": tl_a, "trace_r": tr_a})
                ex_ab, cm_ab, tl_ab, tr_ab = explain_ground_eq_with_traces(l, r, p2a, p2b, mf, mb, idx_2a=idx_2a)
                if ex_ab:
                    cov["R_T2ab"] += 1
                    if store_traces:
                        traces["R_T2ab"].append({"idx": i, "common": cm_ab, "trace_l": tl_ab, "trace_r": tr_ab})
                ex_lo, cm_lo, tl_lo, tr_lo = explain_ground_eq_with_traces(l, r, lo_red_pairs, lo_bal_pairs, mf, mb, idx_2a=lo_red_idx)
                if ex_lo:
                    cov["R_T2ab_LAW_ITER"] += 1
                    if store_traces:
                        traces["R_T2ab_LAW_ITER"].append({"idx": i, "common": cm_lo, "trace_l": tl_lo, "trace_r": tr_lo})
                ex_u, cm_u, tl_u, tr_u = explain_ground_eq_with_traces(l, r, u_red_pairs, u_bal_pairs, mf, mb, idx_2a=idx_u)
                if ex_u:
                    cov["R_UNIFIED_1step"] += 1
                    if store_traces:
                        traces["R_UNIFIED_1step"].append({"idx": i, "common": cm_u, "trace_l": tl_u, "trace_r": tr_u})
                dm_hit = _explain_with_dm_loo(l, r, gk, u_red_pairs, u_bal_pairs, dms, mf, mb)
                if dm_hit is not None:
                    cov["R_UNIFIED_DM_1step"] += 1
                    if store_traces:
                        dm_hit["idx"] = i
                        traces["R_UNIFIED_DM_1step"].append(dm_hit)
                if ex_ab:
                    cov["R_T2ab_LOO_T1_1step"] += 1
                    if store_traces:
                        traces["R_T2ab_LOO_T1_1step"].append({
                            "idx": i, "kind": "t2ab", "common": cm_ab, "trace_l": tl_ab, "trace_r": tr_ab,
                        })
                else:
                    lt_hit = _explain_loo_t1_1step(l, r, gk, p2a, idx_2a, t1_by_key, mf)
                    if lt_hit is not None:
                        cov["R_T2ab_LOO_T1_1step"] += 1
                        loo_dir_counts[lt_hit["direction"]] += 1
                        if store_traces:
                            lt_hit["idx"] = i
                            traces["R_T2ab_LOO_T1_1step"].append(lt_hit)
                if bidir_equational_entailed(
                    l, r, p2a, p2b,
                    max_nodes=int(expc["bfs_max_nodes"]),
                    max_term_size=int(expc["bfs_max_term_size"]),
                    fwd_rewrite_steps=mf,
                    idx_red=idx_2a,
                ):
                    cov["R_T2ab_BFS_diag"] += 1
                if ex_ab or (ref_near_red and explain_ground_eq_with_traces(l, r, p2a + ref_near_red, p2b, mf, mb)[0]):
                    cov["DIAG_T2ab_plus_REFUTED_NEAR_LAWS"] += 1

            # Refuted near-law empirical direct-mult left-identity summary (diagnostic only)
            left_tot, left_id = Counter(), Counter()
            for (a, b), res_t in dms:
                left_tot[a] += 1
                if res_t == b:
                    left_id[a] += 1
            top_left_id = [
                {"tool_idx": int(a), "pass": int(c), "total": int(left_tot[a])}
                for a, c in left_id.most_common(5)
                if c >= 5
            ]

            ref_key_set = {_eq_key_pair(r["lhs"], r["rhs"]) for r in ref_cands}
            def _pack_exp(res_obj, dcalls):
                return {
                    "ground_eqs_eligible": int(res_obj["ground_eqs_eligible"]),
                    "refuted_cands_eligible": int(res_obj["refuted_cands_eligible"]),
                    "rounds_executed": int(res_obj["rounds_executed"]),
                    "stop_reason": res_obj["stop_reason"],
                    "rounds": res_obj["rounds"],
                    "by_operator": res_obj["by_operator"],
                    "status_5key": res_obj["status_5key"],
                    "base_min_total": int(res_obj["base_min_total"]),
                    "new_reducing_min_count": int(res_obj["new_reducing_min_count"]),
                    "new_balanced_min_count": int(res_obj["new_balanced_min_count"]),
                    "new_min_total": int(res_obj["new_min_total"]),
                    "new_min_by_source": res_obj["new_min_by_source"],
                    "new_min_by_epistemic_class": res_obj["new_min_by_epistemic_class"],
                    "new_min_by_round": res_obj["new_min_by_round"],
                    "new_min_by_nvars": res_obj["new_min_by_nvars"],
                    "new_min_multivar": int(res_obj["new_min_multivar"]),
                    "new_reducing_min": [_strip_law_for_archive(x) for x in res_obj["new_reducing_min"]],
                    "new_balanced_min": [_strip_law_for_archive(x) for x in res_obj["new_balanced_min"]],
                    "combined_min_reducing": [_strip_law_for_archive(x) for x in res_obj["combined_min_reducing"]],
                    "combined_min_balanced": [_strip_law_for_archive(x) for x in res_obj["combined_min_balanced"]],
                    "cost_ledger": res_obj["cost_ledger"],
                    "direct_eval_calls": int(dcalls),
                }

            runs[pol][str(seed)] = {
                "seed": int(seed),
                "policy": pol,
                "n_tools": n_tools,
                "tool_eids": teids,
                "tool_dag": dag,
                "active_tier1_count": len(t1_sorted),
                "direct_mult_count": len(dms),
                "refuted_cand_keys_hash": _hash_key_set(ref_key_set),
                "refuted_cands_passed": ref_cands,
                "base_tier2a": [_strip_law_for_archive(x) for x in t2a],
                "base_tier2b": [_strip_law_for_archive(x) for x in t2b],
                "law_only_iter": _pack_exp(law_only, dc1.calls),
                "unified_iter": _pack_exp(unified, dc2.calls),
                "non_entailed_by_source": {str(k): int(v) for k, v in sorted(non_ent_by_src.items())},
                "non_entailed_bridge_total": int(non_ent_by_src["ground_law_overlap"] + non_ent_by_src["refutation_spec"]),
                "ground_sub_verify": gsub,
                "explanation_sample": [[l, r] for l, r in sample] if store_traces else [],
                "explanation_sample_size": len(sample),
                "explanation_coverage": {k: int(cov[k]) for k in (
                    "R_T2a", "R_T2ab", "R_T2ab_LAW_ITER", "R_UNIFIED_1step",
                    "R_UNIFIED_DM_1step", "R_T2ab_LOO_T1_1step",
                    "R_T2ab_BFS_diag", "DIAG_T2ab_plus_REFUTED_NEAR_LAWS",
                )},
                "loo_t1_extra_direction_counts": {"fwd": int(loo_dir_counts["fwd"]), "bwd": int(loo_dir_counts["bwd"])},
                "diag_refuted_near_law_rules_count": len(ref_near_red),
                "diag_top_left_identity_near_laws": top_left_id,
                "explanation_traces": traces,
                "connectivity": {
                    "base_T2": _connectivity_summary(n_tools, t2a + t2b),
                    "law_only_iter": _connectivity_summary(n_tools, law_only["combined_min_reducing"] + law_only["combined_min_balanced"]),
                    "unified_iter": _connectivity_summary(n_tools, unified["combined_min_reducing"] + unified["combined_min_balanced"]),
                },
            }
            if pol == "survival" and representative is None:
                lsk = expand_dag_to_sk(dag, teids, max_leaves=128)
                gl_ex = [lw for lw in unified["new_reducing_min"] + unified["new_balanced_min"] if lw["source"] == "ground_law_overlap"][:8]
                rs_ex = [lw for lw in unified["new_reducing_min"] + unified["new_balanced_min"] if lw["source"] == "refutation_spec" and lw.get("non_entailed_by_law_iter")][:8]
                cp_ex = [lw for lw in unified["new_reducing_min"] + unified["new_balanced_min"] if lw["source"] == "crit_pair"][:6]
                representative = {
                    "seed": int(seed),
                    "policy": pol,
                    "sample_tools_sk": [
                        {"label": f"L{i}", "eid": teids[i], "leaves": int(core.id_leaves[teids[i]]), "sk": _sk_to_str(lsk[i])}
                        for i in range(min(12, n_tools))
                    ],
                    "sample_t2b": [_pat_to_str(d["lhs"]) + " = " + _pat_to_str(d["rhs"]) for d in t2b[:8]],
                    "sample_ground_law_overlap": [
                        {
                            "law": f"{_pat_to_str(d['lhs'])} -> {_pat_to_str(d['rhs'])}",
                            "parent_ground": f"{_pat_to_str(d['parent_ground'][0])} = {_pat_to_str(d['parent_ground'][1])}",
                            "non_entailed_by_law_iter": bool(d["non_entailed_by_law_iter"]),
                        }
                        for d in gl_ex
                    ],
                    "sample_refutation_spec_non_entailed": [
                        {
                            "law": f"{_pat_to_str(d['lhs'])} -> {_pat_to_str(d['rhs'])}",
                            "parent_refuted": f"{_pat_to_str(d['parent_refuted'][0])} = {_pat_to_str(d['parent_refuted'][1])}",
                            "parent_support": int(d["parent_refuted_support"]),
                            "spec_tool": f"L{d['spec_tool_idx']}",
                        }
                        for d in rs_ex
                    ],
                    "sample_crit_pair": [f"{_pat_to_str(d['lhs'])} -> {_pat_to_str(d['rhs'])}" for d in cp_ex],
                    "sample_refuted_near_laws_NOT_PROVED": [
                        {
                            "conjecture": f"{_pat_to_str(r['lhs'])} = {_pat_to_str(r['rhs'])}",
                            "support": int(r["support"]),
                            "status": "REFUTED",
                        }
                        for r in ref_near[:8]
                    ],
                }
            br = non_ent_by_src["ground_law_overlap"] + non_ent_by_src["refutation_spec"]
            print(
                f"[E3] {pol:8s} seed={seed} ({time.perf_counter()-ts0:.1f}s) "
                f"law_iter=+{law_only['new_min_total']}({law_only['rounds_executed']}r/{law_only['stop_reason']}) "
                f"unified=+{unified['new_min_total']}({unified['rounds_executed']}r/{unified['stop_reason']}) "
                f"non_ent(GL={non_ent_by_src['ground_law_overlap']},RS={non_ent_by_src['refutation_spec']},tot={br}) "
                f"cov(T2ab={cov['R_T2ab']},LO={cov['R_T2ab_LAW_ITER']},U={cov['R_UNIFIED_1step']},T1={cov['R_T2ab_LOO_T1_1step']},refDiag={cov['DIAG_T2ab_plus_REFUTED_NEAR_LAWS']})",
                flush=True,
            )

    return {
        "seeds": seeds,
        "sample_size": n_samp,
        "ground_sub_samples_per_run": n_gsub,
        "direct_eval_demand_calls_total": int(total_direct_eval_calls),
        "runs": runs,
        "representative_knowledge": representative,
        "elapsed_wall_sec": round(time.perf_counter() - t0, 4),
    }


def run_e4(reg, sk_panels, scale):
    t0 = time.perf_counter()
    rc = dict(reg["rollout_config"])
    seeds = list(reg["seeds"])
    if scale < 1.0:
        seeds = seeds[:2]
        rc["periods"] = 8
        rc["law_refresh_periods"] = [2, 4, 6]
        rc["allocs_per_period"] = max(15000, int(rc["allocs_per_period"] * scale))
    vb = reg["verification_budget"]
    arm_names = list(reg["arms"].keys())
    runs = {}
    total_refresh_eval_calls = 0

    for seed in seeds:
        ts0 = time.perf_counter()
        runs[str(seed)] = {}
        for aname in arm_names:
            acfg = reg["arms"][aname]
            cfg = CoreConfig(
                seed=int(seed),
                periods=int(rc["periods"]),
                allocs_per_period=int(rc["allocs_per_period"]),
                horizon=int(rc["horizon"]),
                policy_mode=str(rc["policy_mode"]),
                tool_add_schedule=list(rc["tool_add_schedule"]),
                law_refresh_periods=list(rc["law_refresh_periods"]),
                online_rewrite_max_steps=int(rc["online_rewrite_max_steps"]),
                online_unified_max_rounds=int(rc["online_unified_max_rounds"]),
                online_law_feedback=bool(acfg["online_law_feedback"]),
                law_feedback_source=str(acfg["law_feedback_source"]),
                online_eval_uncached_rewrite=bool(acfg["online_eval_uncached_rewrite"]),
                max_consec_cached_eps=int(rc["max_consec_cached_eps"]),
                extract_mode=str(rc["extract_mode"]),
                policy_retain=bool(rc["policy_retain"]),
                policy_retain_decay=float(rc["policy_retain_decay"]),
                policy_prune_threshold=float(rc["policy_prune_threshold"]),
                limits=dict(rc["limits"]),
            )
            core = ProtoMindCore(cfg)
            ref_calls = 0
            orig_upd = PersistentEndoState.update
            orig_exp = ProtoMindCore.expand_equational_knowledge

            def _wrap_upd(self_s, *a, **kw):
                nonlocal ref_calls
                with DirectEvalCounter() as dc:
                    r = orig_upd(self_s, *a, **kw)
                ref_calls += dc.calls
                return r

            def _wrap_exp(self_c, *a, **kw):
                nonlocal ref_calls
                with DirectEvalCounter() as dc:
                    r = orig_exp(self_c, *a, **kw)
                ref_calls += dc.calls
                return r

            PersistentEndoState.update = _wrap_upd
            ProtoMindCore.expand_equational_knowledge = _wrap_exp
            try:
                for _ in range(int(rc["periods"])):
                    core.step_period()
            finally:
                PersistentEndoState.update = orig_upd
                ProtoMindCore.expand_equational_knowledge = orig_exp

            total_refresh_eval_calls += ref_calls
            keys_set = set(core.id_key)
            teids = [int(e) for e in core.promoted_tool_eids]
            needed_eids = set(teids)
            for tr in core.online_trace_records:
                needed_eids.add(int(tr["fi"]))
                needed_eids.add(int(tr["ai"]))
                needed_eids.add(int(tr["resolved_eid"]))
            audit_dag = core.export_minimal_dag(sorted(needed_eids)) if needed_eids else {}
            endpoint_keys = {str(e): key_to_json(core.id_key[e]) for e in sorted(needed_eids)}
            snaps_out = [
                {
                    "period": int(s["period"]),
                    "source": str(s["source"]),
                    "tool_eids": [int(e) for e in s["tool_eids"]],
                    "laws": [
                        {"lhs": lw["lhs"], "rhs": lw["rhs"], "nvars": int(lw["nvars"]), "source": str(lw.get("source", "unknown"))}
                        for lw in s["laws"]
                    ],
                }
                for s in core.online_law_snapshots
            ]
            runs[str(seed)][aname] = {
                "seed": int(seed),
                "arm": aname,
                "tool_eids": teids,
                "audit_dag": audit_dag,
                "endpoint_keys": endpoint_keys,
                "bank_size": len(core.id_key),
                "discovered_count": len(core.discovered),
                "raw_sk_7": len(keys_set & sk_panels["raw_sk_7"]),
                "beyond_sk7": len(keys_set - sk_panels["raw_sk_7"]),
                "u_core": len(keys_set & sk_panels["u_core"]),
                "u_ext": len(keys_set & sk_panels["u_ext"]),
                "u_hard": len(keys_set & sk_panels["u_hard"]),
                "direct_eval_demand_calls_in_refresh": int(ref_calls),
                "cost_ledger": core.cost_ledger(),
                "online_law_snapshots": snaps_out,
                "online_trace_records": list(core.online_trace_records),
            }
        sb = runs[str(seed)]["BASE_NO_LAW"]
        su = runs[str(seed)]["UNIFIED_REWRITE_EXEC"]
        cl_u = su["cost_ledger"]
        print(
            f"[E4] seed={seed} ({time.perf_counter()-ts0:.1f}s) "
            f"beyond_SK7: base={sb['beyond_sk7']} u_exec={su['beyond_sk7']} (u_hard: {sb['u_hard']} vs {su['u_hard']}) "
            f"cached={cl_u['online_law_evals_saved']} uncached_exec={cl_u['online_uncached_rewrite_execs']} "
            f"interm_new_bank={cl_u['online_rw_intermediate_new_bank']} by_src={cl_u['online_law_hits_by_source']}",
            flush=True,
        )

    return {
        "periods": int(rc["periods"]),
        "law_refresh_periods": list(rc["law_refresh_periods"]),
        "seeds": seeds,
        "arms": arm_names,
        "direct_eval_demand_calls_in_refresh_total": int(total_refresh_eval_calls),
        "runs": runs,
        "elapsed_wall_sec": round(time.perf_counter() - t0, 4),
    }


def evaluate_all_verdicts(regs, e1, e2, e3, e4):
    verdicts = {}

    # H1a
    c1a = regs["E1"]["hypotheses"]["H1a"]["pass_criteria"]
    dep = e1["direct_eval_probe"]
    h1a_chk = {
        "core_version_eq": e1["core_version"] == c1a["core_version_eq"],
        "verifier_stdlib_only": e1["verifier_stdlib_only"] is True,
        "core_zero_fkc_imports": e1["core_zero_fkc_imports"] is True,
        "lazy_import_isolated": e1["lazy_import_isolated"] is True,
        "verify_cache_docstring_no_tamper_resistant_claim": e1["verify_cache_docstring_no_tamper_resistant_claim"] is True,
        "verify_cache_rejects_raw_dict": e1["verify_cache_rejects_raw_dict"] is True,
        "verify_cache_rejects_subclass": e1["verify_cache_rejects_subclass"] is True,
        "control_battery_all_passed": e1["control_battery"]["all_passed"] is True,
        "deep_spine_proved": e1["deep_spine_proved"] is True,
        "direct_eval_probe_positive_control_gt_0": dep["positive_control_calls"] > 0,
        "direct_eval_probe_extract_calls_eq": dep["extract_calls"] == 0,
        "direct_eval_probe_persist_update_calls_eq": dep["persist_update_calls"] == 0,
        "direct_eval_probe_unified_expand_calls_eq": dep["unified_expand_calls"] == 0,
        "direct_eval_probe_online_refresh_calls_eq": dep["online_unified_refresh_calls"] == 0 and dep["online_incr_refresh_calls"] == 0,
        "direct_eval_probe_delta_counters_zero": dep["delta_counters_zero"] is True,
    }
    verdicts["H1a"] = {"verdict": "SUPPORTED" if all(h1a_chk.values()) else "NOT_SUPPORTED", "checks": h1a_chk}

    # H1b
    ap = e1["accounting_probe"]
    h1b_chk = {
        "tool_dag_stats_promote_tools_recorded": ap["tool_dag_stats_promote_tools_recorded"] is True,
        "tool_dag_stats_extract_recorded": ap["tool_dag_stats_extract_recorded"] is True,
        "tool_dag_stats_persist_recorded": ap["tool_dag_stats_persist_recorded"] is True,
        "tool_dag_stats_k2_recorded": ap["tool_dag_stats_k2_recorded"] is True,
        "tool_dag_stats_unified_expand_recorded": ap["tool_dag_stats_unified_expand_recorded"] is True,
        "tool_dag_stats_discover_laws_recorded": ap["tool_dag_stats_discover_laws_recorded"] is True,
        "persist_wall_incl_serialize_ge_total": ap["persist_wall_incl_serialize_ge_total"] is True,
        "online_incr_endo_state_json_bytes_gt_0": ap["online_incr_endo_state_json_bytes"] > 0,
        "online_unified_endo_state_json_bytes_gt_0": ap["online_unified_endo_state_json_bytes"] > 0,
        "discover_laws_unique_eval_calls_accounted": ap["discover_laws_unique_eval_calls_accounted"] is True,
        "status_5key_sum_identity_all_ok": ap["status_5key_sum_identity_all_ok"] is True,
    }
    verdicts["H1b"] = {"verdict": "SUPPORTED" if all(h1b_chk.values()) else "NOT_SUPPORTED", "checks": h1b_chk}

    # E2 (H2a, H2b, H2c)
    ec = regs["E2"]["endo_config"]
    t1_match = t1_tot = v2v1_match = v2v1_tot = rt_match = 0
    e2_non_proved = e2_ks_viol = e2_dag_bad = e2_dm_bad = e2_gs_ref = e2_st_bad = 0
    retracted_tot = 0
    for pol in ("survival", "uniform"):
        for s_str, r in e2["runs"][pol].items():
            teids = r["tool_eids"]
            db_map, ref, inv, unr = verify_sk_dag_nodes(
                r["tool_dag"], max_steps=int(ec["dag_max_steps"]), max_depth=int(ec["dag_max_depth"]), max_ops=int(ec["dag_max_ops"])
            )
            if ref or inv or unr:
                e2_dag_bad += len(ref) + len(inv) + len(unr)
            ldb = [db_map[e] for e in teids]
            f_ck = r["checkpoints"]["FULL_REBUILD"]
            v2_ck = r["checkpoints"]["PERS_V2_COMPACT_LOSSLESS"]
            for fc, vc in zip(f_ck, v2_ck):
                t1_tot += 1
                if fc["tier1_hash"] == vc["tier1_hash"] and fc["tier1_count"] == vc["tier1_count"]:
                    t1_match += 1
            if pol == "survival":
                v1_ck = r["checkpoints"]["PERS_V1_HIST"]
                for c1, c2 in zip(v1_ck, v2_ck):
                    v2v1_tot += 1
                    if c1["tier2a_hash"] == c2["tier2a_hash"] and c1["tier2b_hash"] == c2["tier2b_hash"] and c1["proved_hash"] == c2["proved_hash"]:
                        v2v1_match += 1
                rt = r["roundtrip_p12_to_p20"]
                if rt and rt["p_end_tier2a_hash"] == rt["expected_tier2a_hash"] and rt["p_end_tier2b_hash"] == rt["expected_tier2b_hash"] and rt["p_end_proved_hash"] == rt["expected_proved_hash"]:
                    rt_match += 1
            for aname, ck_list in r["checkpoints"].items():
                for c in ck_list:
                    if not _check_5key(c["status_5key"]):
                        e2_st_bad += 1
                    if aname == "PERS_V2_ACTIVE_ONLY":
                        retracted_tot += int(c["evidence_separation"]["retracted_proved_count"])
                last = ck_list[-1]
                dmv = last["direct_mult_verify"]
                gsv = last["ground_sample_verify"]
                e2_dm_bad += int(dmv.get("REFUTED", 0)) + int(dmv.get("INVALID_EVIDENCE", 0))
                e2_gs_ref += int(gsv.get("REFUTED", 0))
            all_bundles = list(r["final_laws"].values()) + [r["final_full_laws"]]
            for bundle in all_bundles:
                for lw in bundle["tier2a"] + bundle["tier2b"]:
                    if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                        e2_ks_viol += 1
                    st, _ = verify_open_equiv_db(
                        lw["lhs"], lw["rhs"], ldb,
                        max_steps=int(ec["verify_max_steps"]), max_depth=int(ec["verify_max_depth"]), max_ops=int(ec["verify_max_ops"]),
                    )
                    if st != VerifyStatus.PROVED:
                        e2_non_proved += 1

    c2a = regs["E2"]["hypotheses"]["H2a"]["pass_criteria"]
    h2a_chk = {
        "tier1_parity": t1_match == t1_tot == c2a["tier1_parity_total_eq"],
        "surv_v2_vs_v1_law_parity": v2v1_match == v2v1_tot == c2a["surv_v2_vs_v1_law_parity_total_eq"],
        "surv_roundtrip_p12_to_p20_parity": rt_match == c2a["surv_roundtrip_p12_to_p20_parity_eq"],
        "admitted_p20_laws_non_proved_eq": e2_non_proved == 0,
        "admitted_p20_laws_ks_violations_eq": e2_ks_viol == 0,
        "dag_non_proved_eq": e2_dag_bad == 0,
        "final_direct_mult_refuted_or_invalid_eq": e2_dm_bad == 0,
        "final_ground_sub_refuted_eq": e2_gs_ref == 0,
        "checkpoint_status_5key_mismatches_eq": e2_st_bad == 0,
        "direct_eval_demand_calls_eq": e2["direct_eval_demand_calls_total"] == 0,
    }
    verdicts["H2a"] = {
        "verdict": "SUPPORTED" if all(h2a_chk.values()) else "NOT_SUPPORTED",
        "checks": h2a_chk,
        "counts": {"t1_match": t1_match, "t1_tot": t1_tot, "v2v1_match": v2v1_match, "v2v1_tot": v2v1_tot, "rt_match": rt_match},
    }

    ratios = []
    byte_diffs = []
    act_le_cnt = 0
    hist_only_gt0_cnt = 0
    for s in e2["seeds"]:
        r = e2["runs"]["survival"][str(s)]
        b1 = int(r["checkpoints"]["PERS_V1_HIST"][-1]["state_json_bytes"])
        b2 = int(r["checkpoints"]["PERS_V2_COMPACT_LOSSLESS"][-1]["state_json_bytes"])
        ratios.append(Fraction(b2, b1))
        byte_diffs.append(b1 - b2)
        if r["cumulative"]["PERS_V2_ACTIVE_ONLY"]["newly_verified_conjectures"] <= r["cumulative"]["PERS_V2_COMPACT_LOSSLESS"]["newly_verified_conjectures"]:
            act_le_cnt += 1
        if int(r["checkpoints"]["PERS_V2_ACTIVE_ONLY"][-1]["evidence_separation"]["historical_only_sup_candidates"] or 0) > 0:
            hist_only_gt0_cnt += 1
    le_060 = sum(1 for fr in ratios if fr <= Fraction(3, 5))
    w2b = exact_wilcoxon_one_sided_gt(byte_diffs)
    c2b = regs["E2"]["hypotheses"]["H2b"]["pass_criteria"]
    h2b_chk = {
        "surv_p20_bytes_ratio_le_0_60_count": le_060 >= c2b["surv_p20_bytes_ratio_le_0_60_count_min"],
        "surv_p20_bytes_wilcoxon_p": Fraction(w2b["p_num"], w2b["p_den"]) <= Fraction(1, 20),
    }
    verdicts["H2b"] = {
        "verdict": "SUPPORTED" if all(h2b_chk.values()) else "NOT_SUPPORTED",
        "checks": h2b_chk,
        "le_060_count": le_060,
        "ratios_float": [round(float(fr), 6) for fr in ratios],
        "wilcoxon": w2b,
    }

    c2c = regs["E2"]["hypotheses"]["H2c"]["pass_criteria"]
    h2c_chk = {
        "retracted_proved_total_eq": retracted_tot == 0,
        "surv_p20_active_verified_le_hist_count": act_le_cnt >= c2c["surv_p20_active_verified_le_hist_count_min"],
        "surv_p20_historical_only_sup_candidates_gt_0_count": hist_only_gt0_cnt >= c2c["surv_p20_historical_only_sup_candidates_gt_0_count_min"],
    }
    verdicts["H2c"] = {
        "verdict": "SUPPORTED" if all(h2c_chk.values()) else "NOT_SUPPORTED",
        "checks": h2c_chk,
        "retracted_proved_total": retracted_tot,
        "act_le_cnt": act_le_cnt,
        "hist_only_gt0_cnt": hist_only_gt0_cnt,
    }

    # E3 (H3a, H3b, H3c)
    xc = regs["E3"]["expansion_config"]
    e3_non_p = e3_ks = e3_cp_ref = e3_gl_ref = e3_gs_ref = e3_ref_adm = e3_st_bad = e3_dag_miss = 0
    tr_fail = loo_self = 0
    for pol in ("survival", "uniform"):
        for s_str, r in e3["runs"][pol].items():
            teids = r["tool_eids"]
            db_map, _, _, _ = verify_sk_dag_nodes(
                r["tool_dag"], max_steps=int(xc["dag_max_steps"]), max_depth=int(xc["dag_max_depth"]), max_ops=int(xc["dag_max_ops"])
            )
            ldb = [db_map[e] for e in teids]
            ref_ks = {_eq_key_pair(x["lhs"], x["rhs"]) for x in r["refuted_cands_passed"]}
            for blk_name in ("law_only_iter", "unified_iter"):
                blk = r[blk_name]
                if not _check_5key(blk["status_5key"]):
                    e3_st_bad += 1
                for opv in blk["by_operator"].values():
                    if not _check_5key(opv):
                        e3_st_bad += 1
                for rd in blk["rounds"]:
                    if not _check_5key(rd["status_5key"]):
                        e3_st_bad += 1
                    for opv in rd["by_operator"].values():
                        if not _check_5key(opv):
                            e3_st_bad += 1
                e3_cp_ref += int(blk["by_operator"]["crit_pair"]["refuted"])
                e3_gl_ref += int(blk["by_operator"]["ground_law_overlap"]["refuted"])
                td = blk["cost_ledger"]["verifier_breakdown"].get("tool_dag", {})
                if int(td.get("calls", 0)) <= 0 or int(td.get("db_ops", 0)) <= 0:
                    e3_dag_miss += 1
                for lw in blk["new_reducing_min"] + blk["new_balanced_min"]:
                    if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                        e3_ks += 1
                    if _eq_key_pair(lw["lhs"], lw["rhs"]) in ref_ks:
                        e3_ref_adm += 1
                    st, _ = verify_open_equiv_db(
                        lw["lhs"], lw["rhs"], ldb,
                        max_steps=int(xc["verify_max_steps"]), max_depth=int(xc["verify_max_depth"]), max_ops=int(xc["verify_max_ops"]),
                    )
                    if st != VerifyStatus.PROVED:
                        e3_non_p += 1
            e3_gs_ref += int(r["ground_sub_verify"]["refuted"])
            if pol == "survival":
                samp = r["explanation_sample"]
                tr_map = r["explanation_traces"]
                vc = VerifyCache()
                p2a_l = [{"lhs": x["lhs"], "rhs": x["rhs"]} for x in r["base_tier2a"]]
                p2b_l = [{"lhs": x["lhs"], "rhs": x["rhs"]} for x in r["base_tier2b"]]
                lo_r = [{"lhs": x["lhs"], "rhs": x["rhs"]} for x in r["law_only_iter"]["combined_min_reducing"]]
                lo_b = [{"lhs": x["lhs"], "rhs": x["rhs"]} for x in r["law_only_iter"]["combined_min_balanced"]]
                u_r = [{"lhs": x["lhs"], "rhs": x["rhs"]} for x in r["unified_iter"]["combined_min_reducing"]]
                u_b = [{"lhs": x["lhs"], "rhs": x["rhs"]} for x in r["unified_iter"]["combined_min_balanced"]]
                lkw = dict(
                    max_law_steps=int(xc["verify_max_steps"]),
                    max_law_depth=int(xc["verify_max_depth"]),
                    max_law_ops=int(xc["verify_max_ops"]),
                    cache=vc,
                )
                for rname, ruleset in (
                    ("R_T2a", p2a_l),
                    ("R_T2ab", p2a_l + p2b_l),
                    ("R_T2ab_LAW_ITER", lo_r + lo_b),
                    ("R_UNIFIED_1step", u_r + u_b),
                ):
                    for rec in tr_map[rname]:
                        l, rr = samp[rec["idx"]]
                        sl, _, _ = verify_rewrite_trace(l, rec["common"], rec["trace_l"], ruleset, len(teids), lemma_db=ldb, **lkw)
                        sr, _, _ = verify_rewrite_trace(rr, rec["common"], rec["trace_r"], ruleset, len(teids), lemma_db=ldb, **lkw)
                        if sl != VerifyStatus.PROVED or sr != VerifyStatus.PROVED:
                            tr_fail += 1
                g_cache = {}
                def _chk_ground(gl, gr, tgt_gk):
                    nonlocal loo_self
                    gk_i = _eq_key_pair(gl, gr)
                    if gk_i == tgt_gk:
                        loo_self += 1
                        return False
                    if gk_i not in g_cache:
                        st_g, _ = verify_open_equiv_db(gl, gr, ldb, max_steps=int(xc["verify_max_steps"]), max_depth=int(xc["verify_max_depth"]), max_ops=int(xc["verify_max_ops"]))
                        g_cache[gk_i] = (st_g == VerifyStatus.PROVED)
                    return g_cache[gk_i]
                for rec in tr_map["R_UNIFIED_DM_1step"]:
                    l, rr = samp[rec["idx"]]
                    tgt_gk = _eq_key_pair(l, rr)
                    ok_rec = True
                    for side_t, tlist in ((l, rec["trace_l"]), (rr, rec["trace_r"])):
                        local_laws = list(u_r) + list(u_b)
                        remapped = []
                        for st in tlist:
                            if st["pool"] == "red":
                                remapped.append({"law_idx": st["law_idx"], "path": st["path"], "subst": st["subst"], "direction": st.get("direction", "fwd")})
                            elif st["pool"] == "bal":
                                remapped.append({"law_idx": len(u_r) + st["law_idx"], "path": st["path"], "subst": st["subst"], "direction": st.get("direction", "fwd")})
                            else:
                                gl, gr = st["ground_eq"]
                                if not _chk_ground(gl, gr, tgt_gk):
                                    ok_rec = False
                                local_laws.append({"lhs": gl, "rhs": gr})
                                remapped.append({"law_idx": len(local_laws) - 1, "path": st["path"], "subst": {}, "direction": "fwd"})
                        st_v, _, _ = verify_rewrite_trace(side_t, rec["common"], remapped, local_laws, len(teids), lemma_db=ldb, **lkw)
                        if st_v != VerifyStatus.PROVED:
                            ok_rec = False
                    if not ok_rec:
                        tr_fail += 1
                for rec in tr_map["R_T2ab_LOO_T1_1step"]:
                    l, rr = samp[rec["idx"]]
                    if rec["kind"] == "t2ab":
                        sl, _, _ = verify_rewrite_trace(l, rec["common"], rec["trace_l"], p2a_l + p2b_l, len(teids), lemma_db=ldb, **lkw)
                        sr, _, _ = verify_rewrite_trace(rr, rec["common"], rec["trace_r"], p2a_l + p2b_l, len(teids), lemma_db=ldb, **lkw)
                        if sl != VerifyStatus.PROVED or sr != VerifyStatus.PROVED:
                            tr_fail += 1
                    else:
                        gl, gr = rec["ground_eq"]
                        tgt_gk = _eq_key_pair(l, rr)
                        ok_g = _chk_ground(gl, gr, tgt_gk)
                        src_t, oth_t = (l, rr) if rec["side"] == "l" else (rr, l)
                        exp_sub, rep_sub = (gl, gr) if rec["direction"] == "fwd" else (gr, gl)
                        cur_sub = src_t
                        for bit in rec["path"]:
                            cur_sub = cur_sub[bit]
                        ok_rep = (cur_sub == exp_sub and _rep_path(src_t, tuple(rec["path"]), rep_sub) == rec["mid"])
                        sm, _, _ = verify_rewrite_trace(rec["mid"], rec["common"], rec["trace_mid"], p2a_l, len(teids), lemma_db=ldb, **lkw)
                        so, _, _ = verify_rewrite_trace(oth_t, rec["common"], rec["trace_other"], p2a_l, len(teids), lemma_db=ldb, **lkw)
                        if not (ok_g and ok_rep and sm == VerifyStatus.PROVED and so == VerifyStatus.PROVED):
                            tr_fail += 1

    h3a_chk = {
        "admitted_laws_non_proved_eq": e3_non_p == 0,
        "admitted_laws_ks_violations_eq": e3_ks == 0,
        "deductive_crit_pair_refuted_eq": e3_cp_ref == 0,
        "deductive_ground_overlap_refuted_eq": e3_gl_ref == 0,
        "ground_sub_refuted_eq": e3_gs_ref == 0,
        "refuted_conjectures_admitted_eq": e3_ref_adm == 0,
        "status_5key_mismatches_eq": e3_st_bad == 0,
        "tool_dag_stats_missing_eq": e3_dag_miss == 0,
        "direct_eval_demand_calls_eq": e3["direct_eval_demand_calls_total"] == 0,
    }
    verdicts["H3a"] = {"verdict": "SUPPORTED" if all(h3a_chk.values()) else "NOT_SUPPORTED", "checks": h3a_chk}

    s_br = [int(e3["runs"]["survival"][str(s)]["non_entailed_bridge_total"]) for s in e3["seeds"]]
    u_br = [int(e3["runs"]["uniform"][str(s)]["non_entailed_bridge_total"]) for s in e3["seeds"]]
    ws_br = exact_wilcoxon_one_sided_gt(s_br)
    wu_br = exact_wilcoxon_one_sided_gt(u_br)
    c3b = regs["E3"]["hypotheses"]["H3b"]["pass_criteria"]
    h3b_chk = {
        "surv_non_entailed_bridge_ge_1_count": sum(1 for x in s_br if x >= 1) >= c3b["surv_non_entailed_bridge_ge_1_count_min"],
        "surv_non_entailed_bridge_wilcoxon_p": Fraction(ws_br["p_num"], ws_br["p_den"]) <= Fraction(1, 20),
        "unif_non_entailed_bridge_ge_1_count": sum(1 for x in u_br if x >= 1) >= c3b["unif_non_entailed_bridge_ge_1_count_min"],
        "unif_non_entailed_bridge_wilcoxon_p": Fraction(wu_br["p_num"], wu_br["p_den"]) <= Fraction(1, 20),
    }
    verdicts["H3b"] = {
        "verdict": "SUPPORTED" if all(h3b_chk.values()) else "NOT_SUPPORTED",
        "checks": h3b_chk,
        "surv_vals": s_br,
        "surv_wilcoxon": ws_br,
        "unif_vals": u_br,
        "unif_wilcoxon": wu_br,
    }

    d_t1 = []
    d_margin = []
    for s in e3["seeds"]:
        cv = e3["runs"]["survival"][str(s)]["explanation_coverage"]
        g_t1 = int(cv["R_T2ab_LOO_T1_1step"]) - int(cv["R_T2ab"])
        g_lo = int(cv["R_T2ab_LAW_ITER"]) - int(cv["R_T2ab"])
        d_t1.append(g_t1)
        d_margin.append(g_t1 - g_lo)
    wt1 = exact_wilcoxon_one_sided_gt(d_t1)
    wm = exact_wilcoxon_one_sided_gt(d_margin)
    c3c = regs["E3"]["hypotheses"]["H3c"]["pass_criteria"]
    h3c_chk = {
        "explanation_traces_failed_eq": tr_fail == 0,
        "loo_target_self_use_eq": loo_self == 0,
        "surv_loo_t1_gt_t2ab_count": sum(1 for x in d_t1 if x > 0) >= c3c["surv_loo_t1_gt_t2ab_count_min"],
        "surv_loo_t1_gt_t2ab_wilcoxon_p": Fraction(wt1["p_num"], wt1["p_den"]) <= Fraction(1, 20),
        "surv_loo_t1_gain_gt_law_iter_gain_count": sum(1 for x in d_margin if x > 0) >= c3c["surv_loo_t1_gain_gt_law_iter_gain_count_min"],
        "surv_loo_t1_gain_gt_law_iter_gain_wilcoxon_p": Fraction(wm["p_num"], wm["p_den"]) <= Fraction(1, 20),
    }
    verdicts["H3c"] = {
        "verdict": "SUPPORTED" if all(h3c_chk.values()) else "NOT_SUPPORTED",
        "checks": h3c_chk,
        "d_t1": d_t1,
        "w_t1": wt1,
        "d_margin": d_margin,
        "w_margin": wm,
    }

    # E4 (H4a, H4b, H4c)
    vb4 = regs["E4"]["verification_budget"]
    o_fail = o_nf_bad = o_ks = o_state_ok = o_dag_ok = 0
    for s in e4["seeds"]:
        for aname, rec in e4["runs"][str(s)].items():
            if int(rec["cost_ledger"]["verify_dag_db_ops"]) > 0:
                o_dag_ok += 1
            if aname == "BASE_NO_LAW":
                continue
            if int(rec["cost_ledger"]["endo_state_json_bytes"]) > 0:
                o_state_ok += 1
            db_map, _, _, _ = verify_sk_dag_nodes(
                rec["audit_dag"], max_steps=int(vb4["dag_max_steps"]), max_depth=int(vb4["dag_max_depth"]), max_ops=int(vb4["dag_max_ops"])
            )
            snaps = rec["online_law_snapshots"]
            snap_envs = []
            for sn in snaps:
                steids = sn["tool_eids"]
                slaws = [{"lhs": lw["lhs"], "rhs": lw["rhs"]} for lw in sn["laws"]]
                for lw in slaws:
                    if pat_has_primitive_ks(lw["lhs"], steids) or pat_has_primitive_ks(lw["rhs"], steids):
                        o_ks += 1
                snap_envs.append((len(steids), [db_map[e] for e in steids], slaws, VerifyCache()))
            for tr in rec["online_trace_records"]:
                nt, ldb, slaws, vc = snap_envs[int(tr["snapshot_idx"])]
                st_v, _, _ = verify_rewrite_trace(
                    tr["orig"], tr["rewritten"], tr["trace"], slaws, nt, lemma_db=ldb,
                    max_law_steps=int(vb4["law_max_steps"]), max_law_depth=int(vb4["law_max_depth"]), max_law_ops=int(vb4["law_max_ops"]), cache=vc,
                )
                if st_v != VerifyStatus.PROVED:
                    o_fail += 1
                so, ko = _eval_tool_tree_db(tr["orig"], ldb, int(vb4["dag_max_steps"]), int(vb4["dag_max_depth"]), int(vb4["dag_max_ops"]))
                sr, kr = _eval_tool_tree_db(tr["rewritten"], ldb, int(vb4["dag_max_steps"]), int(vb4["dag_max_depth"]), int(vb4["dag_max_ops"]))
                sa, nfa = db_normalize(("a", db_map[int(tr["fi"])], db_map[int(tr["ai"])]), max_steps=int(vb4["dag_max_steps"]), max_depth=int(vb4["dag_max_depth"]), max_ops=int(vb4["dag_max_ops"]))
                ka = key_to_json(db_to_level_key(nfa)) if sa == VerifyStatus.PROVED else None
                ke = key_to_json(db_to_level_key(db_map[int(tr["resolved_eid"])]))
                kb = rec["endpoint_keys"][str(tr["resolved_eid"])]
                if not (so == sr == VerifyStatus.PROVED.value and sa == VerifyStatus.PROVED and ko == kr == ka == ke == kb):
                    o_nf_bad += 1

    c4a = regs["E4"]["hypotheses"]["H4a"]["pass_criteria"]
    h4a_chk = {
        "online_traces_failed_eq": o_fail == 0,
        "online_traces_nf_mismatch_eq": o_nf_bad == 0,
        "snapshot_laws_ks_violations_eq": o_ks == 0,
        "direct_eval_demand_calls_in_refresh_eq": e4["direct_eval_demand_calls_in_refresh_total"] == 0,
        "law_arms_endo_state_bytes_gt_0_eq": o_state_ok == c4a["law_arms_endo_state_bytes_gt_0_eq"],
        "all_arms_tool_dag_ops_gt_0_eq": o_dag_ok == c4a["all_arms_tool_dag_ops_gt_0_eq"],
    }
    verdicts["H4a"] = {"verdict": "SUPPORTED" if all(h4a_chk.values()) else "NOT_SUPPORTED", "checks": h4a_chk}

    unc_vals = [int(e4["runs"][str(s)]["UNIFIED_REWRITE_EXEC"]["cost_ledger"]["online_uncached_rewrite_execs"]) for s in e4["seeds"]]
    cch_vals = [int(e4["runs"][str(s)]["UNIFIED_REWRITE_EXEC"]["cost_ledger"]["online_law_evals_saved"]) for s in e4["seeds"]]
    w_unc = exact_wilcoxon_one_sided_gt(unc_vals)
    w_cch = exact_wilcoxon_one_sided_gt(cch_vals)
    c4b = regs["E4"]["hypotheses"]["H4b"]["pass_criteria"]
    h4b_chk = {
        "uncached_rewrite_exec_ge_1_count": sum(1 for x in unc_vals if x >= 1) >= c4b["uncached_rewrite_exec_ge_1_count_min"],
        "uncached_rewrite_exec_wilcoxon_p": Fraction(w_unc["p_num"], w_unc["p_den"]) <= Fraction(1, 20),
        "cached_shortcut_ge_1_count": sum(1 for x in cch_vals if x >= 1) >= c4b["cached_shortcut_ge_1_count_min"],
        "cached_shortcut_wilcoxon_p": Fraction(w_cch["p_num"], w_cch["p_den"]) <= Fraction(1, 20),
    }
    verdicts["H4b"] = {
        "verdict": "SUPPORTED" if all(h4b_chk.values()) else "NOT_SUPPORTED",
        "checks": h4b_chk,
        "uncached_vals": unc_vals,
        "w_uncached": w_unc,
        "cached_vals": cch_vals,
        "w_cached": w_cch,
    }

    bsk_diffs = [
        int(e4["runs"][str(s)]["UNIFIED_REWRITE_EXEC"]["beyond_sk7"]) - int(e4["runs"][str(s)]["BASE_NO_LAW"]["beyond_sk7"])
        for s in e4["seeds"]
    ]
    w_bsk = exact_wilcoxon_one_sided_gt(bsk_diffs)
    c4c = regs["E4"]["hypotheses"]["H4c"]["pass_criteria"]
    h4c_chk = {
        "beyond_sk7_gt_base_count": sum(1 for x in bsk_diffs if x > 0) >= c4c["beyond_sk7_gt_base_count_min"],
        "beyond_sk7_gt_base_wilcoxon_p": Fraction(w_bsk["p_num"], w_bsk["p_den"]) <= Fraction(1, 20),
    }
    verdicts["H4c"] = {
        "verdict": "SUPPORTED" if all(h4c_chk.values()) else "NOT_SUPPORTED",
        "checks": h4c_chk,
        "beyond_sk7_diffs": bsk_diffs,
        "w_beyond_sk7": w_bsk,
    }
    return verdicts


def _execute_once(scale):
    t_all = time.perf_counter()
    regs = _load_registries()
    sk_panels = build_panels()[0]
    e1 = run_e1(regs["E1"])
    e2, e3_snaps = run_e2(regs["E2"], scale)
    e3 = run_e3(regs["E3"], e3_snaps, scale)
    e4 = run_e4(regs["E4"], sk_panels, scale)
    verdicts = evaluate_all_verdicts(regs, e1, e2, e3, e4)
    meta = {
        "phase": "FKC-040",
        "core_version": CORE_VERSION,
        "parent_commit": "71c6ab8c4d5b24e4a03b311f8516f7404d9fabda",
        "scale": float(scale),
        "compute_mode": "CPU_ONLY_ZERO_GRADIENT",
        "excluded_pilot_seeds": sorted(EXCLUDED_SEEDS),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git": _git_info(),
        "code_sha256": {f: _sha256_file(REPO_ROOT / f) for f in CODE_FILES_TO_HASH},
        "registry_sha256": {f: _sha256_file(REG_DIR / f) for f in REGISTRY_FILES},
        "registration_sha256sums_sha256": _sha256_file(REG_DIR / "REGISTRATION_SHA256SUMS"),
        "elapsed_wall_sec": round(time.perf_counter() - t_all, 4),
    }
    return meta, verdicts, e1, e2, e3, e4


def main():
    ap = argparse.ArgumentParser(description="FKC-040 confirmatory runner")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=str(FKC_DIR / "results" / "run.zip"))
    ap.add_argument("--check-determinism", action="store_true")
    args = ap.parse_args()

    meta, verdicts, e1, e2, e3, e4 = _execute_once(args.scale)
    if args.check_determinism:
        print("[DET] Running second pass to confirm non-clock determinism...", flush=True)
        _, v2, e1_2, e2_2, e3_2, e4_2 = _execute_once(args.scale)
        for name, a, b in (("verdicts", verdicts, v2), ("e1", e1, e1_2), ("e2", e2, e2_2), ("e3", e3, e3_2), ("e4", e4, e4_2)):
            sa = _sha256_bytes(dumps_strict_json(_strip_clocks(a), separators=(",", ":")).encode("utf-8"))
            sb = _sha256_bytes(dumps_strict_json(_strip_clocks(b), separators=(",", ":")).encode("utf-8"))
            assert sa == sb, f"Determinism mismatch in {name}: {sa} != {sb}"
        print("[DET] EXACT non-clock determinism confirmed across verdicts and e1..e4!", flush=True)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fn, obj in (
            ("meta.json", meta),
            ("verdicts.json", verdicts),
            ("e1.json", e1),
            ("e2.json", e2),
            ("e3.json", e3),
            ("e4.json", e4),
        ):
            zi = zipfile.ZipInfo(fn, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, dumps_strict_json(obj, separators=(",", ":")).encode("utf-8"))
    zsha = _sha256_file(out_path)
    sup = sum(1 for v in verdicts.values() if v["verdict"] == "SUPPORTED")
    print(f"\n[SUMMARY] {sup}/{len(verdicts)} SUPPORTED | elapsed={meta['elapsed_wall_sec']:.1f}s | zip={out_path} ({out_path.stat().st_size:,} B) sha256={zsha}", flush=True)
    for hk, hv in verdicts.items():
        print(f"  {hk}: {hv['verdict']}  ({sum(1 for x in hv['checks'].values() if x)}/{len(hv['checks'])})", flush=True)


if __name__ == "__main__":
    main()
