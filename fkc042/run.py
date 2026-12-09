"""FKC-042 confirmatory runner — Autonomous Development Through Acquired Knowledge.

Implements Studies E1..E4 against locked prospective registrations in
`fkc042/registry/E1..E4*.json` with zero placeholder criteria (every registered
metric is computed directly and wired into verdict predicates).
"""

import argparse
import ast
from collections import Counter
import hashlib
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import protomind_core as PM
from protomind_core import (
    CoreConfig,
    PersistentEndoState,
    ProtoMindCore,
    VerifyCache,
    VerifyStatus,
    __version__,
    check_equational_entailment,
    dumps_strict_json,
    parse_strict_json,
    run_control_battery,
    verify_birkhoff_countermodel,
    verify_conditional_horn_cert,
    verify_equational_entailment_witness,
    verify_open_equiv_db,
    verify_sk_dag_nodes,
)
from protomind_core import core as C
from protomind_core import sk_engine as SK
from protomind_core.verifier import pat_has_primitive_ks, pat_vars, verify_rewrite_trace

REG_DIR = REPO_ROOT / "fkc042" / "registry"
OUT_DIR_DEFAULT = REPO_ROOT / "fkc042" / "results"
CODE_FILES = [
    "protomind_core/__init__.py",
    "protomind_core/__main__.py",
    "protomind_core/sk_engine.py",
    "protomind_core/verifier.py",
    "protomind_core/core.py",
    "fkc042/__init__.py",
    "fkc042/run.py",
    "fkc042/verify.py",
]
REG_FILES = [
    "fkc042/registry/E1_CORE_V1_6_INTEGRITY_AND_REMEDIATIONS.json",
    "fkc042/registry/E2_CROSS_FORM_AND_CONDITIONAL_PARTICIPATION.json",
    "fkc042/registry/E3_PROSPECTIVE_LAW_AND_EDGE_DEVELOPMENT.json",
    "fkc042/registry/E4_STABLE_CONTINUOUS_DEVELOPMENT.json",
    "fkc042/registry/REGISTRATION_SHA256SUMS",
]
NF_CHECK_LIMITS = {
    "max_steps": 4000,
    "max_allocs": 20000,
    "max_visits": 80000,
    "max_arity": 6,
    "max_lambda_depth": 24,
    "max_canon_tree": 4000,
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for ch in iter(lambda: fh.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def load_reg(name: str) -> dict:
    return parse_strict_json((REG_DIR / name).read_text(encoding="utf-8"))


def git_info():
    head = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    tracked = CODE_FILES + REG_FILES + ["fkc042/AGENTS.md"]
    porc = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", *tracked],
        text=True,
    ).strip()
    return head, bool(porc), (porc.splitlines() if porc else [])


class _DualEvalProbe:
    """Counts top-level invocations of core.eval_demand and sk_engine.eval_demand."""

    def __init__(self):
        self.calls = 0
        self._depth = 0
        self._orig_sk = None
        self._orig_core = None

    def __enter__(self):
        self._orig_sk = SK.eval_demand
        self._orig_core = C.eval_demand
        probe = self
        orig = self._orig_sk

        def wrapped(*args, **kwargs):
            if probe._depth == 0:
                probe.calls += 1
            probe._depth += 1
            try:
                return orig(*args, **kwargs)
            finally:
                probe._depth -= 1

        SK.eval_demand = wrapped
        C.eval_demand = wrapped
        return self

    def __exit__(self, exc_type, exc, tb):
        SK.eval_demand = self._orig_sk
        C.eval_demand = self._orig_core
        return False


def valid_accounting_boundary(ab) -> bool:
    return (
        isinstance(ab, dict)
        and isinstance(ab.get("rollout_cap_includes"), list)
        and len(ab["rollout_cap_includes"]) >= 1
        and isinstance(ab.get("rollout_cap_excludes"), list)
        and len(ab["rollout_cap_excludes"]) >= 1
        and ab.get("compute_mode") == "CPU_ONLY_ZERO_GRADIENT"
    )


def find_missing_boundaries(obj, prefix="root", is_top_ledger=False):
    missing = []
    if isinstance(obj, dict):
        if is_top_ledger:
            if not valid_accounting_boundary(obj.get("accounting_boundary")):
                missing.append(prefix)
        for k, v in obj.items():
            if k == "cost_ledger" and isinstance(v, dict):
                if not valid_accounting_boundary(v.get("accounting_boundary")):
                    missing.append(f"{prefix}.cost_ledger")
            elif isinstance(v, (dict, list)):
                missing.extend(find_missing_boundaries(v, f"{prefix}.{k}", False))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, (dict, list)):
                missing.extend(find_missing_boundaries(v, f"{prefix}[{i}]", False))
    return missing


def ast_check_cost_ledgers(core_path: Path):
    tree = ast.parse(core_path.read_text(encoding="utf-8"), filename=str(core_path))
    sites = []

    def _dict_has_key(dnode: ast.Dict, key_str: str) -> bool:
        for kn in dnode.keys:
            if isinstance(kn, ast.Constant) and kn.value == key_str:
                return True
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for kn, vn in zip(node.keys, node.values):
                if isinstance(kn, ast.Constant) and kn.value == "cost_ledger" and isinstance(vn, ast.Dict):
                    sites.append((int(vn.lineno), "dict_key", _dict_has_key(vn, "accounting_boundary")))
        elif isinstance(node, ast.ClassDef) and node.name == "ProtoMindCore":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "cost_ledger":
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Dict):
                            sites.append((int(sub.value.lineno), "method_return", _dict_has_key(sub.value, "accounting_boundary")))
    sites.sort()
    missing = [ln for ln, _kind, ok in sites if not ok]
    return len(sites), missing, sites


def wilcoxon_one_sided_gt(diffs) -> float:
    """Exact one-sided Wilcoxon signed-rank test (H1: diff > 0), dropping zeros."""
    nz = [d for d in diffs if d != 0]
    n = len(nz)
    if n == 0:
        return 1.0
    indexed = sorted(enumerate(abs(x) for x in nz), key=lambda kv: kv[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    w_obs = sum(r for x, r in zip(nz, ranks) if x > 0)
    ge = 0
    total = 1 << n
    for mask in range(total):
        w = 0.0
        for bit in range(n):
            if (mask >> bit) & 1:
                w += ranks[bit]
        if w >= w_obs - 1e-12:
            ge += 1
    return ge / total


def eval_criteria(metrics: dict, criteria: dict):
    """Evaluate every single registered pass_criteria key; fail closed on unknown suffix."""
    details = {}
    all_ok = True
    for ck, expected in criteria.items():
        if ck.endswith("_eq"):
            mk = ck[:-3]
            ok = mk in metrics and metrics[mk] == expected
        elif ck.endswith("_gte"):
            mk = ck[:-4]
            ok = mk in metrics and metrics[mk] is not None and metrics[mk] >= expected
        elif ck.endswith("_gt"):
            mk = ck[:-3]
            ok = mk in metrics and metrics[mk] is not None and metrics[mk] > expected
        elif ck.endswith("_lte"):
            mk = ck[:-4]
            ok = mk in metrics and metrics[mk] is not None and metrics[mk] <= expected
        elif ck.endswith("_lt"):
            mk = ck[:-3]
            ok = mk in metrics and metrics[mk] is not None and metrics[mk] < expected
        else:
            mk = ck
            ok = mk in metrics and metrics[mk] == expected
        details[ck] = {"metric": mk, "actual": metrics.get(mk), "expected": expected, "ok": bool(ok)}
        if not ok:
            all_ok = False
    return all_ok, details


def build_lemma_db(core_obj, tool_eids, dag_max_ops=8000000):
    dag = core_obj.export_minimal_dag(tool_eids)
    db_map, ref, inv, unr = verify_sk_dag_nodes(
        dag, max_steps=8000, max_depth=512, max_ops=int(dag_max_ops)
    )
    if ref or inv or unr:
        raise RuntimeError(f"Tool DAG verification failed: ref={ref} inv={inv} unr={unr}")
    return dag, [db_map[int(e)] for e in tool_eids]


def check_renamed_bfs_self(rules_red, rules_bal, ent_cfg, offset=100):
    """Verify BFS entailment of every non-ground member after variable renaming (no shortcut)."""
    checked = 0
    shortcuts = 0
    failures = 0
    for l, r in list(rules_red) + list(rules_bal):
        if not (pat_vars(l) | pat_vars(r)):
            continue
        checked += 1
        ls = C._shift_vars(l, offset)
        rs = C._shift_vars(r, offset)
        res = check_equational_entailment(
            ls, rs, rules_red, rules_bal,
            max_nodes=int(ent_cfg["max_nodes"]),
            max_term_size=int(ent_cfg["max_term_size"]),
            fwd_rewrite_steps=int(ent_cfg["fwd_rewrite_steps"]),
            allow_expanding_steps=bool(ent_cfg["allow_expanding_steps"]),
            enable_countermodel=False,
        )
        if res.get("method") == "literal_member":
            shortcuts += 1
        if res.get("status") != "ENTAILED_VERIFIED":
            failures += 1
            continue
        ok, _msg = verify_equational_entailment_witness(ls, rs, rules_red, rules_bal, res)
        if not ok:
            failures += 1
    return checked, shortcuts, failures


def dedup_pairs(pairs):
    out = []
    seen = set()
    for l, r in pairs:
        k = C._eq_key_pair(l, r)
        if k not in seen:
            seen.add(k)
            out.append((l, r))
    return out


def verify_entailment_result(lhs, rhs, rules_red, rules_bal, union_pairs, res, lemma_db, ent_cfg):
    """Returns (trace_failed, cm_failed)."""
    st = res.get("status")
    if st == "ENTAILED_VERIFIED":
        ok, _ = verify_equational_entailment_witness(lhs, rhs, rules_red, rules_bal, res)
        return (0 if ok else 1), 0
    if st == "NOT_ENTAILED_ESTABLISHED":
        wit = res.get("countermodel")
        min_pairs = list(rules_red) + list(rules_bal)
        ok1, _ = verify_birkhoff_countermodel(
            lhs, rhs, min_pairs, wit, lemma_db=lemma_db,
            max_steps=int(ent_cfg["verify_max_steps"]),
            max_depth=int(ent_cfg["verify_max_depth"]),
            max_ops=int(ent_cfg["verify_max_ops"]),
        )
        wit_u = wit
        if isinstance(wit, dict) and wit.get("kind") in ("sk_reinterp_fresh_const", "sk_reinterp_shared_const"):
            c_idx = wit.get("const_idx")
            n_touch_u = sum(1 for rl, rr in union_pairs if c_idx in (C._pat_consts(rl) | C._pat_consts(rr)))
            wit_u = dict(wit)
            wit_u["rules_rechecked"] = n_touch_u
            wit_u["kind"] = "sk_reinterp_fresh_const" if n_touch_u == 0 else "sk_reinterp_shared_const"
        ok2, _ = verify_birkhoff_countermodel(
            lhs, rhs, union_pairs, wit_u, lemma_db=lemma_db,
            max_steps=int(ent_cfg["verify_max_steps"]),
            max_depth=int(ent_cfg["verify_max_depth"]),
            max_ops=int(ent_cfg["verify_max_ops"]),
        )
        return 0, (0 if (ok1 and ok2) else 1)
    if st == "UNESTABLISHED_WITHIN_BUDGET":
        return 0, 0
    return 1, 1


def verify_horn_cert_full(cert, bd_map, lemma_db, max_ops=500000):
    ok, _msg = verify_conditional_horn_cert(
        cert, lemma_db, max_steps=4000, max_depth=512, max_ops=int(max_ops)
    )
    if not ok:
        return False
    # Directly recompute wrapper_extends_finite_domain and domain_extension_witness (matching core.py semantics)
    if "wrapper_extends_finite_domain" in cert:
        ak = C._eq_key_pair(cert["antecedent"][0], cert["antecedent"][1])
        d_pro = [int(x) for x in bd_map.get(ak, ())]
        if list(cert.get("antecedent_domain_proved", d_pro)) != d_pro:
            return False
        w_tool = cert.get("wrapper_tool")
        w_side = cert.get("wrapper_side")
        extends = False
        ext_wit = None
        if w_tool is not None and w_side in ("left", "right"):
            for g in d_pro[:6]:
                wrapped = [int(w_tool), int(g)] if w_side == "left" else [int(g), int(w_tool)]
                all_diff = True
                for h in d_pro:
                    st_eq, _ = verify_open_equiv_db(wrapped, int(h), lemma_db, max_steps=4000, max_depth=512, max_ops=int(max_ops))
                    if st_eq != VerifyStatus.REFUTED:
                        all_diff = False
                        break
                if all_diff:
                    extends = True
                    ext_wit = wrapped
                    break
        if bool(cert["wrapper_extends_finite_domain"]) != bool(extends):
            return False
        if cert.get("domain_extension_witness") != ext_wit:
            return False
    return True


def check_parent_laws_complete(new_laws):
    expected_len = {
        "erase_lift": 1,
        "law_lgg": 2,
        "crit_pair": 2,
        "ground_law_overlap_reduce": 1,
        "ground_law_overlap_expand": 1,
        "refutation_spec": 0,
        "cond_detach_open": 1,
    }
    missing = 0
    for lw in new_laws:
        pl = lw.get("parent_laws")
        src = lw.get("source")
        if not isinstance(pl, list):
            missing += 1
            continue
        req = expected_len.get(src)
        if req is not None and len(pl) != req:
            missing += 1
            continue
        for p in pl:
            if not (isinstance(p, list) and len(p) == 2):
                missing += 1
                break
    return missing


def check_active_lgg_invariants(ps: PersistentEndoState):
    active = ps.active_tier1_keys()
    expected = Counter()
    superseded_pairs = 0
    for g1, g2, ck in ps.lgg_pairs:
        if g1 in active and g2 in active:
            expected[ck] += 1
        else:
            superseded_pairs += 1
    keys = set(expected.keys()) | {k for k, v in ps.lgg_active_sup.items() if v > 0}
    mismatches = sum(1 for k in keys if int(ps.lgg_active_sup.get(k, 0)) != int(expected.get(k, 0)))
    sup_in_bkt = 0
    for items in ps.lgg_buckets.values():
        for l, r in items:
            if C._eq_key_pair(l, r) not in active:
                sup_in_bkt += 1
    return {
        "lgg_pairs_total": len(ps.lgg_pairs),
        "superseded_lgg_pairs": int(superseded_pairs),
        "mismatches": int(mismatches),
        "bucket_superseded": int(sup_in_bkt),
    }


def run_real_update_dual_parent_probe(probe_core: ProtoMindCore):
    """Drive PersistentEndoState(active_only) strictly through real update() calls."""
    te = [int(e) for e in probe_core.promoted_tool_eids[:10]]
    if len(te) < 10:
        return {"ok": False, "reason": "fewer_than_10_tools", "seq": []}

    class _StubCfg:
        charge_theory_to_budget = False

    class _StubCore:
        def __init__(self, tool_eids, app_cache):
            self.promoted_tool_eids = list(tool_eids)
            self.app_cache = dict(app_cache)
            self.exec_allocs = 0
            self.theory_allocs = 0
            self.unique_eval_calls = 0
            self.cfg = _StubCfg()

        def export_minimal_dag(self, target_eids):
            return probe_core.export_minimal_dag(target_eids)

    base_te = te[:8]
    t0, t1, t2, t3, t4, t5, t6, t7 = base_te
    t8, t9 = te[8], te[9]
    # Fresh synthetic eids strictly disjoint from existing tool eids
    mx = max(te) + 100
    em1, em2 = mx + 1, mx + 2
    # Use t8 and t9 (unpromoted relative to base_te = te[:8]) so export_minimal_dag resolves their real SK DAGs.
    ps = PersistentEndoState(
        support_policy="active_only",
        propagate_old_edges=True,
        min_lgg_support=99,
        min_shared_support=99,
        min_erase_support=99,
    )
    stub = _StubCore(
        base_te,
        {
            (t2, t4): t8,
            (t2, t5): t9,
            (t8, t6): t3,
            (t9, t7): t3,
        },
    )
    ps.update(stub, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
    g1 = C._eq_key_pair([[2, 4], 6], 3)
    g2 = C._eq_key_pair([[2, 5], 7], 3)
    pat_l, pat_r, nv = C._orient_law([[2, ["V", 0]], ["V", 1]], 3)
    ck = C._eq_key_pair(pat_l, pat_r)
    seq = [int(ps.lgg_active_sup.get(ck, 0))]
    inv1 = check_active_lgg_invariants(ps)

    # Step 2: promote t8 -> index 8 so rep_tree[t8] shrinks from [2,4] to 8, superseding g1 only
    stub.promoted_tool_eids.append(t8)
    ps.update(stub, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
    seq.append(int(ps.lgg_active_sup.get(ck, 0)))
    inv2 = check_active_lgg_invariants(ps)
    g1_evicted = all(
        C._eq_key_pair(l, r) != g1 for items in ps.lgg_buckets.values() for l, r in items
    )

    # Step 3: promote t9 -> index 9, superseding g2 too
    stub.promoted_tool_eids.append(t9)
    ps.update(stub, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
    seq.append(int(ps.lgg_active_sup.get(ck, 0)))

    # Step 4: synthetic re-binding of (t2, t4) to fresh unpromoted eid em1 exercises update() reactivation of g1 only
    stub.app_cache[(t2, t4)] = em1
    stub.app_cache[(em1, t6)] = t3
    ps.update(stub, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
    seq.append(int(ps.lgg_active_sup.get(ck, 0)))

    # Step 5: synthetic re-binding of (t2, t5) to em2 reactivates g2 -> active support returns to 1
    stub.app_cache[(t2, t5)] = em2
    stub.app_cache[(em2, t7)] = t3
    ps.update(stub, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
    seq.append(int(ps.lgg_active_sup.get(ck, 0)))
    inv5 = check_active_lgg_invariants(ps)

    ok = (
        seq == [1, 0, 0, 0, 1]
        and g1_evicted
        and inv1["mismatches"] == 0
        and inv2["mismatches"] == 0
        and inv2["bucket_superseded"] == 0
        and inv5["mismatches"] == 0
        and inv5["bucket_superseded"] == 0
    )
    return {
        "ok": bool(ok),
        "seq": seq,
        "g1_evicted_after_step2": bool(g1_evicted),
        "g1": list(g1),
        "g2": list(g2),
        "ck": list(ck),
        "note": "Steps 4-5 use synthetic non-functional app_cache re-binding to exercise PersistentEndoState.update() reactivation branch.",
    }


def run_e1(reg: dict, scale: float):
    t0 = time.perf_counter()
    sk_sha = sha256_file(REPO_ROOT / "protomind_core" / "sk_engine.py")
    ver_sha = sha256_file(REPO_ROOT / "protomind_core" / "verifier.py")

    stale_hits = []
    for rel in ("protomind_core/__init__.py", "protomind_core/__main__.py", "protomind_core/core.py"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for m in re.finditer(r"1\.[45]\.0", txt):
            stale_hits.append(f"{rel}@{m.start()}:{m.group(0)}")

    fkc_imports = []
    for rel in ("protomind_core/__init__.py", "protomind_core/__main__.py", "protomind_core/core.py", "protomind_core/sk_engine.py", "protomind_core/verifier.py"):
        tr = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for nd in ast.walk(tr):
            if isinstance(nd, ast.Import):
                for al in nd.names:
                    if al.name.startswith("fkc"):
                        fkc_imports.append(f"{rel}:{al.name}")
            elif isinstance(nd, ast.ImportFrom) and nd.module and nd.module.startswith("fkc"):
                fkc_imports.append(f"{rel}:{nd.module}")

    lazy_out = subprocess.check_output(
        [
            sys.executable, "-B", "-c",
            "import sys, protomind_core.verifier; print('protomind_core.core' in sys.modules, 'protomind_core.sk_engine' in sys.modules)",
        ],
        cwd=str(REPO_ROOT),
        text=True,
    ).strip()
    verifier_lazy_isolated = lazy_out == "False False"

    v_ast = ast.parse((REPO_ROOT / "protomind_core" / "verifier.py").read_text(encoding="utf-8"))
    v_mods = set()
    for nd in ast.walk(v_ast):
        if isinstance(nd, ast.Import):
            for al in nd.names:
                v_mods.add(al.name.split(".")[0])
        elif isinstance(nd, ast.ImportFrom):
            v_mods.add(nd.module.split(".")[0] if nd.module else ".")
    verifier_stdlib_only = v_mods == {"enum", "json"}

    bat = run_control_battery()
    _bat_vs_exp = {
        "ipc_valid_non_principal_instance_m4": ("PROVED", "proved_instance"),
        "infer_witness_forged_proved_law_rejected_m1": ("UNRESOLVED", "no_single_step_witness_found"),
        "deep_dag_node_resolved_high_max_depth_d1": ("PROVED", "proved_within_depth"),
    }
    bat_passed = int(
        sum(1 for v in bat["semantic_refuted"].values() if v.get("status") == "REFUTED")
        + sum(1 for v in bat["invalid_evidence"].values() if v.get("status") == "INVALID_EVIDENCE")
        + sum(1 for k, (es, er) in _bat_vs_exp.items() if bat["valid_soundness"].get(k) == {"status": es, "reason": er})
        + sum(1 for v in bat["divergence_boundary"].values() if v.get("status") == "UNRESOLVED")
        + sum(
            1 for v in bat["diverging_context_rewrites"].values()
            if v.get("nf_status") == "UNRESOLVED"
            and v.get("structural_status") == "PROVED"
            and v.get("structural_reason") == "proved_structural_weak"
        )
    )
    bat_total = int(sum(len(bat[k]) for k in ("semantic_refuted", "invalid_evidence", "valid_soundness", "divergence_boundary", "diverging_context_rewrites")))

    db_ks, *_ = verify_sk_dag_nodes({0: "K", 1: "S"})
    st_raw, msg_raw, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=[db_ks[0]], cache={})
    raw_rejected = st_raw == VerifyStatus.INVALID_EVIDENCE
    try:
        class _SubCache(VerifyCache):
            pass
        st_sub, msg_sub, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=[db_ks[0]], cache=_SubCache())
        sub_rejected = st_sub == VerifyStatus.INVALID_EVIDENCE
    except TypeError:
        sub_rejected = True

    pcfg = dict(reg["probe_rollout_config"])
    allocs = max(12000, int(round(pcfg["allocs_per_period"] * scale)))
    cfg = CoreConfig(
        seed=int(reg["probe_seed"]),
        horizon=int(pcfg["horizon"]),
        periods=int(pcfg["periods"]),
        allocs_per_period=allocs,
        tool_add_schedule=list(pcfg["tool_add_schedule"]),
        max_consec_cached_eps=int(pcfg["max_consec_cached_eps"]),
        extract_mode=str(pcfg["extract_mode"]),
        policy_mode=str(pcfg["policy_mode"]),
        policy_retain=bool(pcfg["policy_retain"]),
        policy_retain_decay=float(pcfg["policy_retain_decay"]),
        policy_prune_threshold=float(pcfg["policy_prune_threshold"]),
        limits=dict(pcfg["limits"]),
    )
    core = ProtoMindCore(cfg)
    ps_hist = PersistentEndoState(compact_storage=True, support_policy="historical", track_lineage=True)
    ps_act = PersistentEndoState(compact_storage=True, support_policy="active_only", propagate_old_edges=True)
    with _DualEvalProbe() as dp_pos:
        for _ in range(cfg.periods):
            core.step_period()
            u_act = ps_act.update(core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
            u_hist = ps_hist.update(core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
    pos_ctrl = int(dp_pos.calls)

    dm_eqs = [pair for pair in ps_hist.active_tier1_sorted() if C._is_direct_mult(pair[0], pair[1])]
    ref_cands = ps_hist.refuted_candidates_list()
    with _DualEvalProbe() as dp_zero:
        ext_res = core.extract_endogenous_knowledge(verify_ground_sample_count=10, classify_weak=False)
        u_hist2 = ps_hist.update(core, verify_direct_mult_all=False, verify_ground_sample_count=10, classify_weak=False)
        dk_res = core.derive_knowledge_from_knowledge(
            u_hist["tier2a_reducing_min"], u_hist["tier2b_balanced_min"], classify_weak=False
        )
        scoped_res = core.discover_scoped_knowledge(ref_cands, top_k_refuted=10)
        exp_res = core.expand_equational_knowledge(
            u_hist["tier2a_reducing_min"],
            u_hist["tier2b_balanced_min"],
            ground_eqs=dm_eqs,
            refuted_cands=ref_cands,
            conditional_horns=scoped_res["conditional_horn"],
            bounded_domains=scoped_res["bounded_domain"],
            cond_detach_feed_ground=True,
            max_rounds=2,
            classify_weak=False,
        )
    zero_calls = int(dp_zero.calls)

    # m-5: discover_laws with explicit probe / ground_sub eval split
    gs_n = int(reg["discover_laws_probe"]["ground_sub_samples"])
    ue_before = int(core.unique_eval_calls)
    with _DualEvalProbe() as dp_dl:
        dl_res = core.discover_laws(
            rng_seed=int(reg["probe_seed"]),
            max_tools_2var=8,
            max_tools_3var=6,
            ground_sub_samples=gs_n,
            run_shuffled_ctrl=False,
        )
    ue_delta = int(core.unique_eval_calls) - ue_before
    dl_cl = dl_res["cost_ledger"]
    dl_probe_calls = int(dl_cl.get("probe_eval_calls", -1))
    dl_gs_calls = int(dl_cl.get("ground_sub_eval_calls", -1))
    dl_tot_calls = int(dl_cl.get("sk_unique_evals_delta", -1))
    gs_split_exact = (dl_probe_calls + dl_gs_calls) == dl_tot_calls
    dl_delta_exact = (dl_tot_calls == ue_delta) and (ue_delta == int(dp_dl.calls))

    # m-1: behavioral online rewrite-None fallback & budget-exhaustion probes
    ocfg = CoreConfig(
        seed=int(reg["probe_seed"]),
        horizon=9,
        periods=12,
        allocs_per_period=max(25000, int(round(75000 * max(scale, 0.4)))),
        tool_add_schedule=[4, 4, 4, 4, 4, 4, 4, 4, 4],
        max_consec_cached_eps=20000,
        extract_mode="compact_rel",
        policy_mode="survival",
        policy_retain=True,
        policy_retain_decay=0.5,
        policy_prune_threshold=1e-5,
        online_law_feedback=True,
        law_feedback_source="endogenous_unified",
        online_eval_uncached_rewrite=True,
        online_unified_max_rounds=1,
        online_carry_derived_laws=True,
        law_refresh_periods=[4, 8],
        charge_theory_to_budget=False,
        limits=dict(pcfg["limits"]),
    )
    ocore = ProtoMindCore(ocfg)
    orig_upd = PersistentEndoState.update
    orig_exp = ProtoMindCore.expand_equational_knowledge
    refresh_eval_probe = _DualEvalProbe()

    def _wrap_upd(self_ps, *a, **kw):
        with refresh_eval_probe:
            return orig_upd(self_ps, *a, **kw)

    def _wrap_exp(self_c, *a, **kw):
        with refresh_eval_probe:
            return orig_exp(self_c, *a, **kw)

    try:
        PersistentEndoState.update = _wrap_upd
        ProtoMindCore.expand_equational_knowledge = _wrap_exp
        for _ in range(4):
            ocore.step_period()
        ckpt_p4 = ocore.checkpoint()

        # Probe 1: forced (None, True, 0, 0) on first 3 calls
        orig_eval_tree = ocore._eval_tool_tree_exec
        orig_apply = ocore._apply_ids
        forced_none = [0]
        pending_pair = [None]
        direct_after_none = [0]

        def _force_none(tree, teids, used_d, cap, pnum):
            if forced_none[0] < 3:
                forced_none[0] += 1
                pending_pair[0] = True
                return None, True, 0, 0
            return orig_eval_tree(tree, teids, used_d, cap, pnum)

        def _track_apply(fi, ai, df, da, used_d, cap, pnum):
            if pending_pair[0] is not None:
                direct_after_none[0] += 1
                pending_pair[0] = None
            return orig_apply(fi, ai, df, da, used_d, cap, pnum)

        ocore._eval_tool_tree_exec = _force_none
        ocore._apply_ids = _track_apply
        for _ in range(8):
            ocore.step_period()
        rw_fb_ok = (
            forced_none[0] >= 1
            and direct_after_none[0] == forced_none[0]
            and ocore.online_uncached_rewrite_none >= forced_none[0]
            and ocore.online_uncached_rewrite_fallback_calls == ocore.online_uncached_rewrite_none
        )

        # Probe 2: forced (None, False, 0, 0) budget exhaustion -> no fallback increment, no _apply_ids
        bcore = ProtoMindCore.from_checkpoint(ckpt_p4)
        pre_none = int(bcore.online_uncached_rewrite_none)
        pre_fb = int(bcore.online_uncached_rewrite_fallback_calls)
        b_forced = [False]
        b_apply_after = [False]

        def _force_oob(tree, teids, used_d, cap, pnum):
            b_forced[0] = True
            return None, False, 0, 0

        def _track_b_apply(fi, ai, df, da, used_d, cap, pnum):
            if b_forced[0]:
                b_apply_after[0] = True
            return orig_b_apply(fi, ai, df, da, used_d, cap, pnum)

        orig_b_apply = bcore._apply_ids
        bcore._eval_tool_tree_exec = _force_oob
        bcore._apply_ids = _track_b_apply
        while not b_forced[0] and bcore.completed_periods < 12:
            bcore.step_period()
        rw_oob_ok = (
            b_forced[0]
            and (not b_apply_after[0])
            and bcore.online_uncached_rewrite_none == pre_none
            and bcore.online_uncached_rewrite_fallback_calls == pre_fb
        )
    finally:
        PersistentEndoState.update = orig_upd
        ProtoMindCore.expand_equational_knowledge = orig_exp

    zero_calls += int(refresh_eval_probe.calls)

    # MAJ-1: AST + recursive live sweep across ALL 7 ledger emitters + online_core.cost_ledger()
    ast_sites_cnt, ast_missing, ast_sites = ast_check_cost_ledgers(REPO_ROOT / "protomind_core" / "core.py")
    live_missing = []
    live_missing.extend(find_missing_boundaries(core.cost_ledger(), "core.cost_ledger", is_top_ledger=True))
    live_missing.extend(find_missing_boundaries(u_hist2, "persistent_update"))
    live_missing.extend(find_missing_boundaries(ext_res, "extract_endogenous_knowledge"))
    live_missing.extend(find_missing_boundaries(dk_res, "derive_knowledge_from_knowledge"))
    live_missing.extend(find_missing_boundaries(exp_res, "expand_equational_knowledge"))
    live_missing.extend(find_missing_boundaries(scoped_res, "discover_scoped_knowledge"))
    live_missing.extend(find_missing_boundaries(dl_res, "discover_laws"))
    live_missing.extend(find_missing_boundaries(ocore.cost_ledger(), "online_core.cost_ledger", is_top_ledger=True))

    # H1b: variable-renamed BFS self-entailment, adversarial 3-valued entailment, real update() LGG probe, lineage, edge classification
    ent_cfg = reg["entailment_check_config"]
    offset = int(reg["entailment_var_rename_offset"])
    rr = [(d["lhs"], d["rhs"]) for d in exp_res["combined_min_reducing"]]
    rb = [(d["lhs"], d["rhs"]) for d in exp_res["combined_min_balanced"]]
    ren_checked, ren_shortcuts, ren_fail = check_renamed_bfs_self(rr, rb, ent_cfg, offset=offset)

    syn_red = [([2, ["V", 0]], [3, ["V", 0]]), ([3, ["V", 0]], [4, ["V", 0]])]
    syn_bal = []
    adv_ent = check_equational_entailment([2, ["V", 0]], [4, ["V", 0]], syn_red, syn_bal, enable_countermodel=False)
    adv_ent_ok = adv_ent["status"] == "ENTAILED_VERIFIED" and verify_equational_entailment_witness([2, ["V", 0]], [4, ["V", 0]], syn_red, syn_bal, adv_ent)[0]
    te_p = [int(e) for e in core.promoted_tool_eids]
    _, lemma_db_p = build_lemma_db(core, te_p)
    adv_non = check_equational_entailment(
        [2, ["V", 0]], [5, ["V", 0]], syn_red, syn_bal, enable_countermodel=True, lemma_db=lemma_db_p,
        max_nodes=40, max_term_size=10, fwd_rewrite_steps=4,
    )
    adv_non_ok = adv_non["status"] == "NOT_ENTAILED_ESTABLISHED" and verify_birkhoff_countermodel(
        [2, ["V", 0]], [5, ["V", 0]], syn_red, adv_non["countermodel"], lemma_db=lemma_db_p
    )[0]
    adv_unest = check_equational_entailment(
        [2, ["V", 0]], [4, ["V", 0]], syn_red, syn_bal, max_nodes=1, max_term_size=6, fwd_rewrite_steps=0, enable_countermodel=False
    )
    adv_unest_ok = adv_unest["status"] == "UNESTABLISHED_WITHIN_BUDGET"

    dp_probe = run_real_update_dual_parent_probe(core)
    live_act_inv = check_active_lgg_invariants(ps_act)

    pl_miss = check_parent_laws_complete(exp_res["new_reducing_min"] + exp_res["new_balanced_min"])
    lin_map = ps_hist.build_law_lineage_map()
    lin_nonempty_proved = sum(1 for k in ps_hist.proved if lin_map.get(k))
    lift_keys = [k for k, v in ps_hist.proved.items() if v[3] == "iter_lift"]
    lift_tracked_ok = all(k in ps_hist.lift_parents and len(lin_map.get(k, ())) > 0 for k in lift_keys)
    # Round-trip track_lineage serialization check (v2 compact)
    ps_rt = PersistentEndoState.from_dict(ps_hist.to_dict(compact=True))
    rt_ok = (ps_rt.track_lineage is True) and (ps_rt.build_law_lineage_map() == lin_map)
    lineage_ok = (pl_miss == 0) and (lin_nonempty_proved == len(ps_hist.proved)) and lift_tracked_ok and rt_ok

    # Edge classification check on controlled PersistentEndoState edges
    ec_ps = PersistentEndoState(track_lineage=True)
    gk_a, gk_m, gk_o = ("a", "b"), ("c", "d"), ("e", "f")
    e_old1, e_old2, e_new1, e_new2 = (0, 0, 10), (0, 1, 11), (1, 0, 12), (1, 1, 13)
    ec_ps.edge_to_gk = {e_new1: gk_a, e_old1: gk_m, e_new2: gk_m, e_old2: gk_o}
    ec_ps.gk_refcount = Counter({gk_a: 1, gk_m: 2, gk_o: 1})
    cls_res = ec_ps.classify_new_gks(set(), {e_old1, e_old2})
    edge_cls_ok = cls_res == {"all_edges_new": [gk_a], "mixed_edges": [gk_m], "old_edges_only": [gk_o]}

    h1a_m = {
        "version": __version__,
        "sk_engine_sha256": sk_sha,
        "sk_engine_sha_match": sk_sha == reg["sk_engine_pinned_sha256"],
        "verifier_sha256": ver_sha,
        "verifier_sha_match": ver_sha == reg["verifier_pinned_sha256"],
        "stale_version_docstrings": len(stale_hits),
        "stale_hits": stale_hits,
        "fkc_imports": len(fkc_imports),
        "verifier_lazy_isolated": verifier_lazy_isolated,
        "verifier_stdlib_only": verifier_stdlib_only,
        "control_battery_passed": bat_passed,
        "control_battery_total": bat_total,
        "raw_dict_cache_rejected": raw_rejected,
        "subclass_cache_rejected": sub_rejected,
        "dual_eval_pos_ctrl": pos_ctrl,
        "dual_eval_zero_path_calls": zero_calls,
        "ast_cost_ledger_sites": ast_sites_cnt,
        "ast_cost_ledger_missing_boundary": len(ast_missing),
        "live_ledgers_missing_boundary": len(live_missing),
        "discover_laws_probe_eval_calls": dl_probe_calls,
        "discover_laws_gs_eval_calls": dl_gs_calls,
        "discover_laws_total_eval_calls": dl_tot_calls,
        "discover_laws_eval_split_exact": gs_split_exact,
        "discover_laws_unique_eval_delta_exact": dl_delta_exact,
        "rewrite_none_fallback_ok": rw_fb_ok,
        "rewrite_none_forced_count": forced_none[0],
        "rewrite_none_direct_apply_count": direct_after_none[0],
        "rewrite_budget_exhaust_no_fallback_ok": rw_oob_ok,
    }
    h1b_m = {
        "renamed_bfs_checked": ren_checked,
        "renamed_bfs_shortcut_hits": ren_shortcuts,
        "renamed_bfs_failures": ren_fail,
        "adversarial_entailed_ok": adv_ent_ok,
        "adversarial_non_entailed_ok": adv_non_ok,
        "adversarial_unestablished_ok": adv_unest_ok,
        "dual_parent_update_transition_ok": dp_probe["ok"],
        "dual_parent_update_seq": dp_probe["seq"],
        "live_active_only_superseded_lgg_pairs": live_act_inv["superseded_lgg_pairs"],
        "live_active_only_mismatches": live_act_inv["mismatches"],
        "live_active_only_bucket_superseded": live_act_inv["bucket_superseded"],
        "lineage_parent_laws_complete_ok": lineage_ok,
        "lineage_proved_count": len(ps_hist.proved),
        "lineage_lift_count": len(lift_keys),
        "lineage_roundtrip_ok": rt_ok,
        "edge_classification_synthetic_ok": edge_cls_ok,
    }
    h1a_ok, h1a_det = eval_criteria(h1a_m, reg["hypotheses"]["H1a"]["pass_criteria"])
    h1b_ok, h1b_det = eval_criteria(h1b_m, reg["hypotheses"]["H1b"]["pass_criteria"])
    return {
        "study_id": reg["study_id"],
        "wall_sec": round(time.perf_counter() - t0, 3),
        "ast_sites": [[ln, kd, ok] for ln, kd, ok in ast_sites],
        "dual_parent_probe": dp_probe,
        "H1a": {"verdict": "SUPPORTED" if h1a_ok else "NOT_SUPPORTED", "metrics": h1a_m, "criteria_check": h1a_det},
        "H1b": {"verdict": "SUPPORTED" if h1b_ok else "NOT_SUPPORTED", "metrics": h1b_m, "criteria_check": h1b_det},
    }


def _pairs(dl):
    return [(d["lhs"], d["rhs"]) for d in dl]


def _pat_key(p):
    return C._pat_to_str_key(p)


def _build_fwd_index(rules_r):
    by_h = {}
    wild = []
    for rid, (l, _r) in enumerate(rules_r):
        hk = C._leftmost_head(l)
        if hk is not None:
            by_h.setdefault(hk, []).append((rid, l, _r))
        else:
            wild.append((rid, l, _r))
    return by_h, wild


def _fwd_chain(term, by_h, wild, max_steps):
    cur = term
    steps = []
    for _ in range(int(max_steps)):
        res = C._single_fwd_step(cur, by_h, wild)
        if res is None:
            break
        nt, rid, pth, _rp = res
        steps.append({"rule_idx": int(rid), "direction": "fwd", "path": list(pth), "to": nt})
        cur = nt
    return cur, steps


def _build_ground_map(eqs):
    gm = {}
    for l, r in eqs:
        gk = C._eq_key_pair(l, r)
        kl = _pat_key(l)
        kr = _pat_key(r)
        gm.setdefault(kl, []).append((r, gk, "fwd", [l, r]))
        gm.setdefault(kr, []).append((l, gk, "bwd", [l, r]))
    for k in gm:
        gm[k].sort(key=lambda x: (_pat_key(x[0]), x[1][0], x[1][1], x[2]))
    return gm


def _iter_paths(term, pfx=()):
    yield pfx, term
    if isinstance(term, list) and len(term) == 2 and term[0] != "V":
        yield from _iter_paths(term[0], pfx + (0,))
        yield from _iter_paths(term[1], pfx + (1,))


def _mid_neighbors(term, rules_b, gm, exclude_gk, cap_bal=48, cap_g=48):
    out = []
    nb = 0
    if rules_b:
        for pth, sub in _iter_paths(term):
            for rid, (bl, br) in enumerate(rules_b):
                for dr, pl, pr in (("fwd", bl, br), ("bwd", br, bl)):
                    env = {}
                    if C._match_pat(pl, sub, env) and pat_vars(pr).issubset(env.keys()):
                        nt = C._rep_path(term, pth, C._subst_pat_int(pr, env))
                        if nt != term:
                            out.append((nt, {"kind": "bal", "rule_idx": int(rid), "direction": dr, "path": list(pth), "to": nt}))
                            nb += 1
                            if nb >= cap_bal:
                                break
                if nb >= cap_bal:
                    break
            if nb >= cap_bal:
                break
    ng = 0
    if gm:
        for pth, sub in _iter_paths(term):
            for rep, gk, dr, pair in gm.get(_pat_key(sub), ()):
                if exclude_gk is not None and gk == exclude_gk:
                    continue
                nt = C._rep_path(term, pth, rep)
                if nt != term:
                    out.append((nt, {"kind": "ground", "direction": dr, "path": list(pth), "eq": pair, "gk": list(gk), "to": nt}))
                    ng += 1
                    if ng >= cap_g:
                        break
            if ng >= cap_g:
                break
    return out


def explain_1step(tl, tr, by_h, wild, rules_b, gm, exclude_gk=None, max_fwd=6):
    l0, lf = _fwd_chain(tl, by_h, wild, max_fwd)
    r0, rf = _fwd_chain(tr, by_h, wild, max_fwd)
    if l0 == r0:
        return {"meeting": l0, "left_fwd": lf, "left_mid": None, "left_post_fwd": [], "right_fwd": rf, "right_mid": None, "right_post_fwd": []}
    lmap = {_pat_key(l0): (None, [])}
    rk0 = _pat_key(r0)
    for ln, lmid in _mid_neighbors(l0, rules_b, gm, exclude_gk):
        l1, lpf = _fwd_chain(ln, by_h, wild, max_fwd)
        lk1 = _pat_key(l1)
        if lk1 == rk0:
            return {"meeting": r0, "left_fwd": lf, "left_mid": lmid, "left_post_fwd": lpf, "right_fwd": rf, "right_mid": None, "right_post_fwd": []}
        if lk1 not in lmap:
            lmap[lk1] = (lmid, lpf)
    for rn, rmid in _mid_neighbors(r0, rules_b, gm, exclude_gk):
        r1, rpf = _fwd_chain(rn, by_h, wild, max_fwd)
        rk1 = _pat_key(r1)
        if rk1 in lmap:
            lmid, lpf = lmap[rk1]
            return {"meeting": r1, "left_fwd": lf, "left_mid": lmid, "left_post_fwd": lpf, "right_fwd": rf, "right_mid": rmid, "right_post_fwd": rpf}
    return None


def verify_1step_trace(tl, tr, trc, rules_r, rules_b, active_p16_keys, exclude_gk=None):
    """Returns (trace_failed, ground_not_active, loo_self_use)."""
    def _replay_fwd(cur, steps):
        for st in steps:
            rid = st["rule_idx"]
            if rid < 0 or rid >= len(rules_r):
                return None
            rl, rr = rules_r[rid]
            sub = C._get_sub_at_path(cur, st["path"])
            if sub is None:
                return None
            env = {}
            if not C._match_pat(rl, sub, env) or not pat_vars(rr).issubset(env.keys()):
                return None
            nxt = C._rep_path(cur, tuple(st["path"]), C._subst_pat_int(rr, env))
            if nxt != st["to"]:
                return None
            cur = nxt
        return cur

    g_bad = 0
    s_bad = 0

    def _replay_mid(cur, m):
        nonlocal g_bad, s_bad
        if m is None:
            return cur
        sub = C._get_sub_at_path(cur, m["path"])
        if sub is None:
            return None
        if m["kind"] == "bal":
            rid = m["rule_idx"]
            if rid < 0 or rid >= len(rules_b):
                return None
            bl, br = rules_b[rid]
            pl, pr = (bl, br) if m["direction"] == "fwd" else (br, bl)
            env = {}
            if not C._match_pat(pl, sub, env) or not pat_vars(pr).issubset(env.keys()):
                return None
            nxt = C._rep_path(cur, tuple(m["path"]), C._subst_pat_int(pr, env))
            return nxt if nxt == m["to"] else None
        if m["kind"] == "ground":
            gl, gr = m["eq"]
            gk = C._eq_key_pair(gl, gr)
            if gk not in active_p16_keys:
                g_bad += 1
            if exclude_gk is not None and gk == exclude_gk:
                s_bad += 1
            src_t, dst_t = (gl, gr) if m["direction"] == "fwd" else (gr, gl)
            if sub != src_t:
                return None
            nxt = C._rep_path(cur, tuple(m["path"]), dst_t)
            return nxt if nxt == m["to"] else None
        return None

    l0 = _replay_fwd(tl, trc["left_fwd"])
    r0 = _replay_fwd(tr, trc["right_fwd"])
    if l0 is None or r0 is None:
        return 1, g_bad, s_bad
    l1 = _replay_mid(l0, trc["left_mid"])
    r1 = _replay_mid(r0, trc["right_mid"])
    if l1 is None or r1 is None:
        return 1, g_bad, s_bad
    l2 = _replay_fwd(l1, trc["left_post_fwd"])
    r2 = _replay_fwd(r1, trc["right_post_fwd"])
    if l2 is None or r2 is None or l2 != trc["meeting"] or r2 != trc["meeting"]:
        return 1, g_bad, s_bad
    return 0, g_bad, s_bad


def build_derived_lineage(base_lin: dict, derived_laws: list):
    """Transitive closure from base law lineage through parent_laws, parent_ground, parent_refuted."""
    out = {k: set(v) for k, v in base_lin.items()}
    by_k = {}
    for lw in derived_laws:
        by_k[C._eq_key_pair(lw["lhs"], lw["rhs"])] = lw
    memo = {}

    def _res(k, visiting):
        if k in memo:
            return memo[k]
        acc = set(out.get(k, ()))
        if k in visiting or k not in by_k:
            return acc
        visiting.add(k)
        lw = by_k[k]
        for pl in lw.get("parent_laws", ()):
            acc.update(_res(C._eq_key_pair(pl[0], pl[1]), visiting))
        pg = lw.get("parent_ground")
        if isinstance(pg, list) and len(pg) == 2:
            acc.add(C._eq_key_pair(pg[0], pg[1]))
        pr = lw.get("parent_refuted")
        if isinstance(pr, list) and len(pr) == 2:
            acc.update(_res(C._eq_key_pair(pr[0], pr[1]), visiting))
        visiting.discard(k)
        memo[k] = acc
        return acc

    for k in by_k:
        out[k] = _res(k, set())
    return out


def uniform_sample(sorted_items, k, seed_int):
    n = len(sorted_items)
    if n <= k:
        return list(sorted_items)
    return random.Random(int(seed_int)).sample(sorted_items, int(k))


def run_e2_and_e3(reg2: dict, reg3: dict, scale: float):
    t2_0 = time.perf_counter()
    seeds = [int(s) for s in reg2["seeds"]]
    policies = list(reg2["policies"])
    p_freeze = int(reg2["freeze_period"])
    p_future = int(reg3["future_period"])
    rcfg = dict(reg2["rollout_config"])
    allocs = max(12000, int(round(rcfg["allocs_per_period"] * scale)))
    ecfg = reg2["expansion_config"]
    ent2 = reg2["entailment_check_config"]
    off2 = int(reg2["entailment_var_rename_offset"])
    ent3 = reg3["entailment_check_config"]
    scfg = reg3["sampling_config"]
    n_prosp = max(25, int(round(scfg["prospective_all_edges_new_sample_size"] * scale)))
    n_reexp = max(20, int(round(scfg["prospective_old_edges_only_sample_size"] * scale)))
    n_loo = max(25, int(round(scfg["loo_active_p16_sample_size"] * scale)))
    max_fwd = int(reg3["explanation_config"]["max_fwd_steps"])

    e2_runs = []
    e3_runs = []
    # E2 global integrity accumulators
    adm_non_pro = adm_ks = det_non_pro = det_ks = ded_ref = ref_adm = 0
    sc_fail = ent_tr_fail = cm_fail = ren_sc = ren_fail = ren_tot = pl_miss = ab_miss2 = eval2 = 0
    ded_ops = ("crit_pair", "ground_law_overlap_reduce", "ground_law_overlap_expand", "cond_detach_ground", "cond_detach_open")
    non_expand_ops = {"crit_pair", "erase_lift", "law_lgg", "ground_law_overlap_reduce"}

    # E3 global integrity accumulators
    p_tr_fail = l_tr_fail = key_leak = edge_leak = g_not_act = loo_self = ant_tr_fail = ant_cm_fail = ab_miss3 = 0

    for policy in policies:
        for seed in seeds:
            tr_start = time.perf_counter()
            cfg = CoreConfig(
                seed=seed,
                horizon=int(rcfg["horizon"]),
                periods=p_future,
                allocs_per_period=allocs,
                tool_add_schedule=list(rcfg["tool_add_schedule"]),
                max_consec_cached_eps=int(rcfg["max_consec_cached_eps"]),
                extract_mode=str(rcfg["extract_mode"]),
                policy_mode=policy,
                policy_retain=bool(rcfg["policy_retain"]) and (policy != "uniform"),
                policy_retain_decay=float(rcfg["policy_retain_decay"]),
                policy_prune_threshold=float(rcfg["policy_prune_threshold"]),
                charge_theory_to_budget=bool(rcfg["charge_theory_to_budget"]),
                limits=dict(rcfg["limits"]),
            )
            core = ProtoMindCore(cfg)
            ps = PersistentEndoState(compact_storage=False, support_policy="historical", track_lineage=True)
            for _ in range(p_freeze):
                core.step_period()
                u16 = ps.update(core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
            ab_miss2 += len(find_missing_boundaries(u16, f"{policy}:{seed}:u16"))
            ab_miss2 += len(find_missing_boundaries(core.cost_ledger(), f"{policy}:{seed}:core16", is_top_ledger=True))

            teids = [int(e) for e in core.promoted_tool_eids]
            dag, lemma_db = build_lemma_db(core, teids, dag_max_ops=ecfg["dag_max_ops"])
            base_a = u16["tier2a_reducing_min"]
            base_b = u16["tier2b_balanced_min"]
            base_pairs = _pairs(base_a) + _pairs(base_b)
            base_keys = {C._eq_key_pair(l, r) for l, r in base_pairs}
            p16_active_keys = ps.active_tier1_keys()
            p16_ever_keys = set(ps.gk_pair.keys())
            p16_seen_edges = set(ps.seen_edges)
            p16_proved_keys = set(ps.proved.keys())
            active_p16_eqs = ps.active_tier1_sorted()
            dm_eqs = [pair for pair in active_p16_eqs if C._is_direct_mult(pair[0], pair[1])]
            ref_cands = ps.refuted_candidates_list(
                min_support=int(ecfg["scoped_min_support"]),
                max_pat_sum=int(ecfg["scoped_max_pat_sum"]),
            )
            ref_keys_all = {k for k, v in ps.verified_cache.items() if v == VerifyStatus.REFUTED.value}
            base_lin_p16 = ps.build_law_lineage_map()

            common_kw = dict(
                ground_overlap_size_unit=str(ecfg["ground_overlap_size_unit"]),
                ground_overlap_max_lhs_size=int(ecfg["ground_overlap_max_lhs_size"]),
                ground_overlap_max_rhs_size=int(ecfg["ground_overlap_max_rhs_size"]),
                ground_overlap_max_out_size=int(ecfg["ground_overlap_max_out_size"]),
                ground_overlap_reduce_max_cands_per_round=int(ecfg["ground_overlap_reduce_max_cands_per_round"]),
                ground_overlap_expand_max_cands_per_round=int(ecfg["ground_overlap_expand_max_cands_per_round"]),
                verify_max_steps=int(ecfg["verify_max_steps"]),
                verify_max_depth=int(ecfg["verify_max_depth"]),
                verify_max_ops=int(ecfg["verify_max_ops"]),
                dag_max_ops=int(ecfg["dag_max_ops"]),
                classify_weak=False,
            )
            with _DualEvalProbe() as dp2:
                lo = core.expand_equational_knowledge(
                    base_a, base_b, ground_eqs=[], refuted_cands=[],
                    enable_law_ops=True, enable_ground_overlap=False, enable_refutation_spec=False,
                    max_rounds=int(ecfg["base_max_rounds"]),
                    max_pool_size_for_next_round=int(ecfg["base_max_pool_size_for_next_round"]),
                    **common_kw,
                )
                lo_ext = core.expand_equational_knowledge(
                    base_a, base_b, ground_eqs=[], refuted_cands=[],
                    enable_law_ops=True, enable_ground_overlap=False, enable_refutation_spec=False,
                    max_rounds=int(ecfg["extended_max_rounds"]),
                    max_pool_size_for_next_round=int(ecfg["extended_max_pool_size_for_next_round"]),
                    crit_pair_max_out_size=int(ecfg["extended_crit_pair_max_out_size"]),
                    **common_kw,
                )
                ur = core.expand_equational_knowledge(
                    base_a, base_b, ground_eqs=dm_eqs, refuted_cands=[],
                    enable_law_ops=True, enable_ground_overlap=True, ground_overlap_direction="reduce",
                    enable_refutation_spec=False,
                    max_rounds=int(ecfg["base_max_rounds"]),
                    max_pool_size_for_next_round=int(ecfg["base_max_pool_size_for_next_round"]),
                    **common_kw,
                )
                ub = core.expand_equational_knowledge(
                    base_a, base_b, ground_eqs=dm_eqs, refuted_cands=[],
                    enable_law_ops=True, enable_ground_overlap=True, ground_overlap_direction="both",
                    enable_refutation_spec=False,
                    max_rounds=int(ecfg["base_max_rounds"]),
                    max_pool_size_for_next_round=int(ecfg["base_max_pool_size_for_next_round"]),
                    **common_kw,
                )
                scoped = core.discover_scoped_knowledge(
                    ref_cands,
                    min_support=int(ecfg["scoped_min_support"]),
                    max_pat_sum=int(ecfg["scoped_max_pat_sum"]),
                    top_k_refuted=int(ecfg["scoped_top_k_refuted"]),
                    verify_max_ops=int(ecfg["verify_max_ops"]),
                    dag_max_ops=int(ecfg["dag_max_ops"]),
                )
                uc = core.expand_equational_knowledge(
                    base_a, base_b, ground_eqs=dm_eqs, refuted_cands=[],
                    conditional_horns=scoped["conditional_horn"],
                    bounded_domains=scoped["bounded_domain"],
                    cond_detach_max_ground=int(ecfg["cond_detach_max_ground"]),
                    cond_detach_max_open=int(ecfg["cond_detach_max_open"]),
                    cond_detach_feed_ground=bool(ecfg["cond_detach_feed_ground"]),
                    enable_law_ops=True, enable_ground_overlap=True, ground_overlap_direction="reduce",
                    enable_refutation_spec=False,
                    max_rounds=int(ecfg["base_max_rounds"]),
                    max_pool_size_for_next_round=int(ecfg["base_max_pool_size_for_next_round"]),
                    **common_kw,
                )
            eval2 += int(dp2.calls)
            arms_map = {
                "LAW_ONLY_ITER": lo,
                "LAW_ONLY_EXTENDED": lo_ext,
                "UNIFIED_GL_REDUCE": ur,
                "UNIFIED_GL_BOTH": ub,
                "UNIFIED_WITH_COND": uc,
            }
            ab_miss2 += len(find_missing_boundaries(scoped, f"{policy}:{seed}:scoped"))
            for anm, ares in arms_map.items():
                ab_miss2 += len(find_missing_boundaries(ares, f"{policy}:{seed}:{anm}"))
                for op in ded_ops:
                    ded_ref += int(ares["by_operator"][op]["refuted"])
                new_lws = ares["new_reducing_min"] + ares["new_balanced_min"]
                pl_miss += check_parent_laws_complete(new_lws)
                for lw in ares["combined_min_reducing"] + ares["combined_min_balanced"]:
                    if lw.get("status") != VerifyStatus.PROVED.value:
                        adm_non_pro += 1
                    if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                        adm_ks += 1
                    if C._eq_key_pair(lw["lhs"], lw["rhs"]) in ref_keys_all:
                        ref_adm += 1
                for dg in ares["detached_ground_records"]:
                    if dg.get("status") != VerifyStatus.PROVED.value:
                        det_non_pro += 1
                    if pat_has_primitive_ks(dg["lhs"], teids) or pat_has_primitive_ks(dg["rhs"], teids):
                        det_ks += 1

            bd_map = {C._eq_key_pair(b["lhs"], b["rhs"]): list(b["domain_proved"]) for b in scoped["bounded_domain"]}
            for cert in scoped["conditional_horn"]:
                if not verify_horn_cert_full(cert, bd_map, lemma_db, max_ops=ecfg["verify_max_ops"]):
                    sc_fail += 1

            lo_r, lo_b = _pairs(lo["combined_min_reducing"]), _pairs(lo["combined_min_balanced"])
            lo_ext_r, lo_ext_b = _pairs(lo_ext["combined_min_reducing"]), _pairs(lo_ext["combined_min_balanced"])
            ur_r, ur_b = _pairs(ur["combined_min_reducing"]), _pairs(ur["combined_min_balanced"])
            ub_r, ub_b = _pairs(ub["combined_min_reducing"]), _pairs(ub["combined_min_balanced"])
            lo_union = dedup_pairs(lo_r + lo_b + base_pairs)
            lo_ext_union = dedup_pairs(lo_ext_r + lo_ext_b + base_pairs)
            ur_union = dedup_pairs(ur_r + ur_b + base_pairs)

            # Variable-renamed BFS self-entailment on LO, UR, UB (m-1)
            run_ren = {}
            for anm, rr_p, rb_p in (("LAW_ONLY_ITER", lo_r, lo_b), ("UNIFIED_GL_REDUCE", ur_r, ur_b), ("UNIFIED_GL_BOTH", ub_r, ub_b)):
                rc, rsc, rf = check_renamed_bfs_self(rr_p, rb_p, ent2, offset=off2)
                ren_tot += rc
                ren_sc += rsc
                ren_fail += rf
                run_ren[anm] = {"checked": rc, "shortcuts": rsc, "failures": rf}

            # H2b: cond_detach_ground absent from P16 ever_seen_tier1 -> 3-valued entailment vs LAW_ONLY_ITER
            cond_audits = []
            cond_new_ever = 0
            cond_split = Counter()
            lo_rc = {}
            for dg in uc["detached_ground_records"]:
                gk = C._eq_key_pair(dg["lhs"], dg["rhs"])
                if gk in p16_ever_keys:
                    continue
                cond_new_ever += 1
                er = check_equational_entailment(
                    dg["lhs"], dg["rhs"], lo_r, lo_b,
                    lemma_db=lemma_db,
                    reinterp_cache=lo_rc,
                    **{k: ent2[k] for k in ent2},
                )
                tf, cf = verify_entailment_result(dg["lhs"], dg["rhs"], lo_r, lo_b, lo_union, er, lemma_db, ent2)
                ent_tr_fail += tf
                cm_fail += cf
                cond_split[er["status"]] += 1
                cond_audits.append({
                    "lhs": dg["lhs"], "rhs": dg["rhs"],
                    "parent_cond": dg["parent_cond"], "binding_tool": dg["binding_tool"],
                    "fed_to_ground_overlap": dg["fed_to_ground_overlap"],
                    "entailment_vs_lo": er,
                })
            cond_not_ent_ver = int(cond_split["NOT_ENTAILED_ESTABLISHED"] + cond_split["UNESTABLISHED_WITHIN_BUDGET"])

            # H2c: direct parent = ground_law_overlap_expand in round >= 2 non-expand minimal laws of UB absent from UR
            ub_expand_keys = {C._eq_key_pair(d["lhs"], d["rhs"]) for d in ub["expanding_proved_records"]}
            ur_all_keys = {C._eq_key_pair(l, r) for l, r in (ur_r + ur_b)}
            bridge_audits = []
            bridge_split = Counter()
            ur_rc = {}
            for lw in ub["new_reducing_min"] + ub["new_balanced_min"]:
                if int(lw.get("round_discovered", 0)) < 2 or lw.get("source") not in non_expand_ops:
                    continue
                lk = C._eq_key_pair(lw["lhs"], lw["rhs"])
                if lk in ur_all_keys:
                    continue
                has_exp_parent = any(C._eq_key_pair(p[0], p[1]) in ub_expand_keys for p in lw.get("parent_laws", ()))
                if not has_exp_parent:
                    continue
                er = check_equational_entailment(
                    lw["lhs"], lw["rhs"], ur_r, ur_b,
                    lemma_db=lemma_db,
                    reinterp_cache=ur_rc,
                    **{k: ent2[k] for k in ent2},
                )
                tf, cf = verify_entailment_result(lw["lhs"], lw["rhs"], ur_r, ur_b, ur_union, er, lemma_db, ent2)
                ent_tr_fail += tf
                cm_fail += cf
                bridge_split[er["status"]] += 1
                bridge_audits.append({
                    "lhs": lw["lhs"], "rhs": lw["rhs"], "nvars": lw["nvars"],
                    "source": lw["source"], "round_discovered": lw["round_discovered"],
                    "parent_laws": lw["parent_laws"],
                    "entailment_vs_ur": er,
                })

            # Also audit UR ground_law_overlap_reduce minimal laws absent from LO_EXT (descriptive continuity with FKC-041)
            lo_ext_keys = {C._eq_key_pair(l, r) for l, r in (lo_ext_r + lo_ext_b)}
            ur_glr_audits = []
            ur_glr_split = Counter()
            lo_ext_rc2 = {}
            for lw in ur["new_reducing_min"] + ur["new_balanced_min"]:
                if lw.get("source") != "ground_law_overlap_reduce":
                    continue
                if C._eq_key_pair(lw["lhs"], lw["rhs"]) in lo_ext_keys:
                    continue
                er = check_equational_entailment(
                    lw["lhs"], lw["rhs"], lo_ext_r, lo_ext_b,
                    lemma_db=lemma_db,
                    reinterp_cache=lo_ext_rc2,
                    **{k: ent2[k] for k in ent2},
                )
                tf, cf = verify_entailment_result(lw["lhs"], lw["rhs"], lo_ext_r, lo_ext_b, lo_ext_union, er, lemma_db, ent2)
                ent_tr_fail += tf
                cm_fail += cf
                ur_glr_split[er["status"]] += 1
                ur_glr_audits.append({
                    "lhs": lw["lhs"], "rhs": lw["rhs"], "nvars": lw["nvars"],
                    "parent_laws": lw["parent_laws"], "parent_ground": lw.get("parent_ground"),
                    "entailment_vs_lo_ext": er,
                })

            def _arm_summary(ares):
                return {
                    "rounds_executed": ares["rounds_executed"],
                    "stop_reason": ares["stop_reason"],
                    "base_min_total": ares["base_min_total"],
                    "new_reducing_min_count": ares["new_reducing_min_count"],
                    "new_balanced_min_count": ares["new_balanced_min_count"],
                    "new_min_total": ares["new_min_total"],
                    "combined_min_reducing_count": ares["combined_min_reducing_count"],
                    "combined_min_balanced_count": ares["combined_min_balanced_count"],
                    "new_min_by_source": ares["new_min_by_source"],
                    "by_operator": ares["by_operator"],
                    "expanding_proved_count": ares["expanding_proved_count"],
                    "detached_ground_count": ares["detached_ground_count"],
                    "detached_ground_fed_count": ares["detached_ground_fed_count"],
                    "manipulation_checks": ares["manipulation_checks"],
                    "verifier_db_ops_total": ares["cost_ledger"]["verifier_db_ops_total"],
                    "wall_sec": ares["cost_ledger"]["total_wall_sec"],
                }

            uc_keys = {C._eq_key_pair(d["lhs"], d["rhs"]) for d in (uc["combined_min_reducing"] + uc["combined_min_balanced"])}
            uc_minus_ur = len(uc_keys - ur_all_keys)
            e2_runs.append({
                "policy": policy,
                "seed": seed,
                "tool_eids": teids,
                "tool_dag": dag,
                "p16_base_count": len(base_keys),
                "p16_active_tier1_count": len(p16_active_keys),
                "p16_ever_tier1_count": len(p16_ever_keys),
                "p16_direct_mult_count": len(dm_eqs),
                "p16_refuted_eligible_count": len(ref_cands),
                "base_a_pairs": _pairs(base_a),
                "base_b_pairs": _pairs(base_b),
                "lo_r": lo_r, "lo_b": lo_b,
                "lo_ext_r": lo_ext_r, "lo_ext_b": lo_ext_b,
                "ur_r": ur_r, "ur_b": ur_b,
                "arms": {k: _arm_summary(v) for k, v in arms_map.items()},
                "scoped_summary": {
                    "bounded_domain_count": scoped["bounded_domain_count"],
                    "bounded_domain_distinct_ge2_count": scoped["bounded_domain_distinct_ge2_count"],
                    "image_guarded_universal_count": scoped["image_guarded_universal_count"],
                    "conditional_horn_count": scoped["conditional_horn_count"],
                    "verifier_db_ops_total": scoped["cost_ledger"]["verifier_db_ops_total"],
                    "wall_sec": scoped["cost_ledger"]["total_wall_sec"],
                },
                "bounded_domains_map": [[b["lhs"], b["rhs"], b["domain_proved"]] for b in scoped["bounded_domain"]],
                "conditional_horn_certs": scoped["conditional_horn"],
                "renamed_bfs": run_ren,
                "cond_detach_total_proved": len(uc["detached_ground_records"]),
                "cond_detach_new_vs_p16_ever": cond_new_ever,
                "cond_detach_split_vs_lo": dict(cond_split),
                "cond_detach_not_ent_ver_vs_lo": cond_not_ent_ver,
                "cond_detach_open_proved": int(uc["by_operator"]["cond_detach_open"]["proved"]),
                "cond_detach_fed_to_overlap": int(uc["detached_ground_fed_count"]),
                "uc_minus_ur_min_count": int(uc_minus_ur),
                "cond_detach_audits": cond_audits,
                "ub_expand_seeded_nonexpand_count": len(bridge_audits),
                "ub_expand_seeded_nonexpand_split_vs_ur": dict(bridge_split),
                "ub_expand_seeded_nonexpand_audits": bridge_audits,
                "ur_glr_absent_lo_ext_count": len(ur_glr_audits),
                "ur_glr_absent_lo_ext_split": dict(ur_glr_split),
                "ur_glr_absent_lo_ext_audits": ur_glr_audits,
                "wall_sec": round(time.perf_counter() - tr_start, 3),
            })

            # ---- Study E3: continue frozen P16 core -> P24 ----
            t3_r = time.perf_counter()
            for _ in range(p_freeze + 1, p_future + 1):
                core.step_period()
                u24 = ps.update(core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
            ab_miss3 += len(find_missing_boundaries(u24, f"{policy}:{seed}:u24"))
            ab_miss3 += len(find_missing_boundaries(core.cost_ledger(), f"{policy}:{seed}:core24", is_top_ledger=True))

            cls_gks = ps.classify_new_gks(p16_ever_keys, p16_seen_edges)
            gk_edges_24 = ps.active_gk_to_edges()
            all_new_eqs = sorted(
                (ps.gk_pair[gk] for gk in cls_gks["all_edges_new"]),
                key=lambda x: (C._stable_pat_key(x[0]), C._stable_pat_key(x[1])),
            )
            old_only_eqs = sorted(
                (ps.gk_pair[gk] for gk in cls_gks["old_edges_only"]),
                key=lambda x: (C._stable_pat_key(x[0]), C._stable_pat_key(x[1])),
            )
            pol_off = 0 if policy == "survival" else 500009
            s_prosp = seed + int(scfg["prospective_seed_offset"]) + pol_off
            s_reexp = seed + int(scfg["reexpressed_seed_offset"]) + pol_off
            s_loo = seed + int(scfg["loo_seed_offset"]) + pol_off
            prosp_samp = uniform_sample(all_new_eqs, n_prosp, s_prosp)
            reexp_samp = uniform_sample(old_only_eqs, n_reexp, s_reexp)
            loo_samp = uniform_sample(active_p16_eqs, n_loo, s_loo)

            prosp_edges_list = []
            for tl, tr in prosp_samp:
                gk = C._eq_key_pair(tl, tr)
                if gk in p16_ever_keys:
                    key_leak += 1
                es = gk_edges_24.get(gk, [])
                if any(e in p16_seen_edges for e in es):
                    edge_leak += 1
                prosp_edges_list.append([list(e) for e in es])

            # Classify P24 newly proved and newly minimal base laws by post-freeze edge provenance
            lin24 = ps.build_law_lineage_map()

            def _law_post_edge_backed(lk):
                for gk in lin24.get(lk, ()):
                    if any(e not in p16_seen_edges for e in ps.gk_ever_edges.get(gk, ())):
                        return True
                return False

            p24_new_proved = set(ps.proved.keys()) - p16_proved_keys
            p24_new_min = {C._eq_key_pair(d["lhs"], d["rhs"]) for d in (u24["tier2a_reducing_min"] + u24["tier2b_balanced_min"])} - base_keys
            p24_proved_eb = {k for k in p24_new_proved if _law_post_edge_backed(k)}
            p24_proved_re = p24_new_proved - p24_proved_eb
            p24_min_eb = {k for k in p24_new_min if _law_post_edge_backed(k)}
            p24_min_re = p24_new_min - p24_min_eb

            lo_new_ks = {C._eq_key_pair(l, r) for l, r in (lo_r + lo_b)} - base_keys
            lo_ext_new_ks = {C._eq_key_pair(l, r) for l, r in (lo_ext_r + lo_ext_b)} - base_keys
            ur_new_ks = {C._eq_key_pair(l, r) for l, r in (ur_r + ur_b)} - base_keys
            ub_new_ks = {C._eq_key_pair(l, r) for l, r in (ub_r + ub_b)} - base_keys

            def _antic_rec(ks, ops_total, ref_card):
                h_peb = len(ks & p24_proved_eb)
                h_pre = len(ks & p24_proved_re)
                h_meb = len(ks & p24_min_eb)
                h_mre = len(ks & p24_min_re)
                n_k = len(ks)
                hyp = (ref_card * h_peb / n_k) if (n_k > 0 and n_k > ref_card) else float(h_peb)
                return {
                    "pool_new_count": n_k,
                    "hits_proved_edge_backed": h_peb,
                    "hits_proved_reexp_only": h_pre,
                    "hits_min_edge_backed": h_meb,
                    "hits_min_reexp_only": h_mre,
                    "precision_proved_eb": round(h_peb / n_k, 6) if n_k else 0.0,
                    "hypergeom_expected_at_lo_ext_card": round(hyp, 4),
                    "hits_proved_eb_per_1m_ops": round(h_peb * 1e6 / ops_total, 4) if ops_total > 0 else 0.0,
                }

            ref_c = len(lo_ext_new_ks)
            anticipation = {
                "LAW_ONLY_ITER": _antic_rec(lo_new_ks, lo["cost_ledger"]["verifier_db_ops_total"], ref_c),
                "LAW_ONLY_EXTENDED": _antic_rec(lo_ext_new_ks, lo_ext["cost_ledger"]["verifier_db_ops_total"], ref_c),
                "UNIFIED_GL_REDUCE": _antic_rec(ur_new_ks, ur["cost_ledger"]["verifier_db_ops_total"], ref_c),
                "UNIFIED_GL_BOTH": _antic_rec(ub_new_ks, ub["cost_ledger"]["verifier_db_ops_total"], ref_c),
            }

            # 3-valued entailment of (UR - LO_EXT) & p24_proved_eb relative to P16 LO_EXT
            ur_only_antic_audits = []
            ur_only_antic_split = Counter()
            lo_ext_rc3 = {}
            for lw in ur["new_reducing_min"] + ur["new_balanced_min"]:
                lk = C._eq_key_pair(lw["lhs"], lw["rhs"])
                if lk in lo_ext_keys or lk not in p24_proved_eb:
                    continue
                er = check_equational_entailment(
                    lw["lhs"], lw["rhs"], lo_ext_r, lo_ext_b,
                    lemma_db=lemma_db, reinterp_cache=lo_ext_rc3, **{k: ent3[k] for k in ent3},
                )
                tf, cf = verify_entailment_result(lw["lhs"], lw["rhs"], lo_ext_r, lo_ext_b, lo_ext_union, er, lemma_db, ent3)
                ant_tr_fail += tf
                ant_cm_fail += cf
                ur_only_antic_split[er["status"]] += 1
                ur_only_antic_audits.append({
                    "lhs": lw["lhs"], "rhs": lw["rhs"], "nvars": lw["nvars"],
                    "source": lw["source"], "parent_laws": lw.get("parent_laws", []),
                    "parent_ground": lw.get("parent_ground"),
                    "entailment_vs_lo_ext": er,
                })

            # 3-valued entailment of all p24_min_eb relative to P16 LO_EXT vs UR
            meb_ent_lo_ext = Counter()
            meb_ent_ur = Counter()
            for lk in sorted(p24_min_eb):
                fl, fr = ps.proved[lk][0], ps.proved[lk][1]
                er_l = check_equational_entailment(fl, fr, lo_ext_r, lo_ext_b, lemma_db=lemma_db, enable_countermodel=False, max_nodes=int(ent3["max_nodes"]), max_term_size=int(ent3["max_term_size"]), fwd_rewrite_steps=int(ent3["fwd_rewrite_steps"]))
                tf_l, _ = verify_entailment_result(fl, fr, lo_ext_r, lo_ext_b, lo_ext_union, er_l, lemma_db, ent3)
                ant_tr_fail += tf_l
                meb_ent_lo_ext[er_l["status"]] += 1
                er_u = check_equational_entailment(fl, fr, ur_r, ur_b, lemma_db=lemma_db, enable_countermodel=False, max_nodes=int(ent3["max_nodes"]), max_term_size=int(ent3["max_term_size"]), fwd_rewrite_steps=int(ent3["fwd_rewrite_steps"]))
                tf_u, _ = verify_entailment_result(fl, fr, ur_r, ur_b, ur_union, er_u, lemma_db, ent3)
                ant_tr_fail += tf_u
                meb_ent_ur[er_u["status"]] += 1

            all_new_gk_set = set(cls_gks["all_edges_new"])
            cond_detached_new_gks = {C._eq_key_pair(d["lhs"], d["rhs"]) for d in cond_audits}
            cond_hits_p24_all_new = len(cond_detached_new_gks & all_new_gk_set)
            cond_hits_p24_active = len(cond_detached_new_gks & ps.active_tier1_keys())

            # Full transitive lineage maps for LOO audit (m-6)
            lin_lo = build_derived_lineage(base_lin_p16, lo["new_reducing_min"] + lo["new_balanced_min"])
            lin_ur = build_derived_lineage(base_lin_p16, ur["new_reducing_min"] + ur["new_balanced_min"])

            t2a, t2b = _pairs(base_a), _pairs(base_b)
            gm_t1 = _build_ground_map(active_p16_eqs)
            idx_t2 = _build_fwd_index(t2a)
            idx_lo = _build_fwd_index(lo_r)
            idx_ur = _build_fwd_index(ur_r)
            used_ground_eqs = {}

            def _run_panel(samp, is_loo=False):
                panel = {}
                regimes = (
                    ("T2ab", t2a, idx_t2, t2b, None, base_lin_p16),
                    ("LAW_ONLY_ITER", lo_r, idx_lo, lo_b, None, lin_lo),
                    ("UNIFIED_GL_REDUCE", ur_r, idx_ur, ur_b, None, lin_ur),
                    ("T2ab_T1", t2a, idx_t2, t2b, gm_t1, base_lin_p16),
                    ("UNIFIED_GL_REDUCE_T1", ur_r, idx_ur, ur_b, gm_t1, lin_ur),
                )
                for rnm, rr_p, (bh, wd), rb_p, gm, lmap in regimes:
                    traces = []
                    linked_cnt = 0
                    disj_cnt = 0
                    for ti, (tl, tr) in enumerate(samp):
                        tgk = C._eq_key_pair(tl, tr)
                        trc = explain_1step(tl, tr, bh, wd, rb_p, gm, exclude_gk=(tgk if is_loo else None), max_fwd=max_fwd)
                        if trc is None:
                            continue
                        tf, gb, sb = verify_1step_trace(tl, tr, trc, rr_p, rb_p, p16_active_keys, exclude_gk=(tgk if is_loo else None))
                        nonlocal p_tr_fail, l_tr_fail, g_not_act, loo_self
                        if is_loo:
                            l_tr_fail += tf
                        else:
                            p_tr_fail += tf
                        g_not_act += gb
                        loo_self += sb
                        for mm in (trc["left_mid"], trc["right_mid"]):
                            if mm and mm["kind"] == "ground":
                                ugk = f"{mm['gk'][0]}={mm['gk'][1]}"
                                used_ground_eqs[ugk] = mm["eq"]
                        rec = {"i": ti, "t": trc}
                        if is_loo:
                            used_lks = set()
                            for st in trc["left_fwd"] + trc["left_post_fwd"] + trc["right_fwd"] + trc["right_post_fwd"]:
                                rl_, rr_ = rr_p[st["rule_idx"]]
                                used_lks.add(C._eq_key_pair(rl_, rr_))
                            for mm in (trc["left_mid"], trc["right_mid"]):
                                if mm and mm["kind"] == "bal":
                                    rl_, rr_ = rb_p[mm["rule_idx"]]
                                    used_lks.add(C._eq_key_pair(rl_, rr_))
                            linked = any(tgk in lmap.get(lk, ()) for lk in used_lks)
                            rec["full_lineage_linked"] = bool(linked)
                            if linked:
                                linked_cnt += 1
                            else:
                                disj_cnt += 1
                        traces.append(rec)
                    out_p = {"covered": len(traces), "total": len(samp), "traces": traces}
                    if is_loo:
                        out_p["full_lineage_linked"] = linked_cnt
                        out_p["full_lineage_disjoint"] = disj_cnt
                    panel[rnm] = out_p
                return panel

            prosp_panel = _run_panel(prosp_samp, is_loo=False)
            reexp_panel = _run_panel(reexp_samp, is_loo=False)
            loo_panel = _run_panel(loo_samp, is_loo=True)

            e3_runs.append({
                "policy": policy,
                "seed": seed,
                "sampling_seeds": {"prospective": s_prosp, "reexpressed": s_reexp, "loo": s_loo},
                "p24_key_new_counts": {
                    "all_edges_new": len(cls_gks["all_edges_new"]),
                    "mixed_edges": len(cls_gks["mixed_edges"]),
                    "old_edges_only": len(cls_gks["old_edges_only"]),
                },
                "p24_new_law_counts": {
                    "proved_edge_backed": len(p24_proved_eb),
                    "proved_reexp_only": len(p24_proved_re),
                    "min_edge_backed": len(p24_min_eb),
                    "min_reexp_only": len(p24_min_re),
                },
                "p16_active_keys_sorted": [f"{a}={b}" for a, b in sorted(p16_active_keys)],
                "p16_ever_keys_sorted": [f"{a}={b}" for a, b in sorted(p16_ever_keys)],
                "p16_seen_edges_sorted": [list(e) for e in sorted(p16_seen_edges)],
                "prosp_targets": [[l, r] for l, r in prosp_samp],
                "prosp_target_edges": prosp_edges_list,
                "reexp_targets": [[l, r] for l, r in reexp_samp],
                "loo_targets": [[l, r] for l, r in loo_samp],
                "used_p16_ground_eqs": used_ground_eqs,
                "anticipation": anticipation,
                "ur_only_antic_proved_eb_count": len(ur_only_antic_audits),
                "ur_only_antic_proved_eb_split": dict(ur_only_antic_split),
                "ur_only_antic_proved_eb_audits": ur_only_antic_audits,
                "p24_min_eb_entailed_by_lo_ext": dict(meb_ent_lo_ext),
                "p24_min_eb_entailed_by_ur": dict(meb_ent_ur),
                "cond_detached_hits_p24_all_new": cond_hits_p24_all_new,
                "cond_detached_hits_p24_active": cond_hits_p24_active,
                "prospective_all_edges_new": prosp_panel,
                "prospective_old_edges_only": reexp_panel,
                "loo_active_p16": loo_panel,
                "wall_sec": round(time.perf_counter() - t3_r, 3),
            })
            print(
                f"  [E2/E3 {policy} {seed}] cond_new={cond_new_ever} (nev={cond_not_ent_ver}) "
                f"ub_bridge={len(bridge_audits)} antic_peb LO_EXT={anticipation['LAW_ONLY_EXTENDED']['hits_proved_edge_backed']} "
                f"UR={anticipation['UNIFIED_GL_REDUCE']['hits_proved_edge_backed']} "
                f"T2ab={prosp_panel['T2ab']['covered']} LO={prosp_panel['LAW_ONLY_ITER']['covered']} "
                f"T2ab+T1={prosp_panel['T2ab_T1']['covered']}",
                flush=True,
            )

    surv_e2 = [r for r in e2_runs if r["policy"] == "survival"]
    unif_e2 = [r for r in e2_runs if r["policy"] == "uniform"]
    s_cond = [r["cond_detach_not_ent_ver_vs_lo"] for r in surv_e2]
    u_cond = [r["cond_detach_not_ent_ver_vs_lo"] for r in unif_e2]
    p_h2b = wilcoxon_one_sided_gt(s_cond)
    u_br = [r["ub_expand_seeded_nonexpand_count"] for r in unif_e2]
    s_br = [r["ub_expand_seeded_nonexpand_count"] for r in surv_e2]
    p_h2c = wilcoxon_one_sided_gt(u_br)

    h2a_m = {
        "admitted_laws_non_proved": adm_non_pro,
        "admitted_laws_ks_violations": adm_ks,
        "detached_ground_non_proved": det_non_pro,
        "detached_ground_ks_violations": det_ks,
        "deductive_refuted_total": ded_ref,
        "refuted_conjectures_admitted": ref_adm,
        "scoped_certs_failed": sc_fail,
        "entailed_traces_failed": ent_tr_fail,
        "countermodels_failed": cm_fail,
        "renamed_bfs_self_checked_total": ren_tot,
        "renamed_bfs_self_shortcut_hits": ren_sc,
        "renamed_bfs_self_failures": ren_fail,
        "missing_parent_laws": pl_miss,
        "accounting_boundary_missing": ab_miss2,
        "direct_eval_demand_calls": eval2,
    }
    h2b_m = {
        "surv_counts": s_cond,
        "unif_counts": u_cond,
        "surv_cond_new_ground_not_ent_ver_ge_1_count": sum(1 for v in s_cond if v >= 1),
        "surv_cond_new_ground_not_ent_ver_wilcoxon_p": round(p_h2b, 6),
    }
    h2c_m = {
        "unif_counts": u_br,
        "surv_counts": s_br,
        "unif_expand_seeded_nonexpand_absent_from_ur_ge_1_count": sum(1 for v in u_br if v >= 1),
        "unif_expand_seeded_nonexpand_absent_from_ur_wilcoxon_p": round(p_h2c, 6),
    }
    h2a_ok, h2a_det = eval_criteria(h2a_m, reg2["hypotheses"]["H2a"]["pass_criteria"])
    h2b_ok, h2b_det = eval_criteria(h2b_m, reg2["hypotheses"]["H2b"]["pass_criteria"])
    h2c_ok, h2c_det = eval_criteria(h2c_m, reg2["hypotheses"]["H2c"]["pass_criteria"])

    e2_out = {
        "study_id": reg2["study_id"],
        "wall_sec": round(sum(r["wall_sec"] for r in e2_runs), 3),
        "runs": e2_runs,
        "H2a": {"verdict": "SUPPORTED" if h2a_ok else "NOT_SUPPORTED", "metrics": h2a_m, "criteria_check": h2a_det},
        "H2b": {"verdict": "SUPPORTED" if h2b_ok else "NOT_SUPPORTED", "metrics": h2b_m, "criteria_check": h2b_det},
        "H2c": {"verdict": "SUPPORTED" if h2c_ok else "NOT_SUPPORTED", "metrics": h2c_m, "criteria_check": h2c_det},
    }

    surv_e3 = [r for r in e3_runs if r["policy"] == "survival"]
    unif_e3 = [r for r in e3_runs if r["policy"] == "uniform"]
    s_ur = [r["anticipation"]["UNIFIED_GL_REDUCE"]["hits_proved_edge_backed"] for r in surv_e3]
    s_le = [r["anticipation"]["LAW_ONLY_EXTENDED"]["hits_proved_edge_backed"] for r in surv_e3]
    s_lo_a = [r["anticipation"]["LAW_ONLY_ITER"]["hits_proved_edge_backed"] for r in surv_e3]
    u_ur = [r["anticipation"]["UNIFIED_GL_REDUCE"]["hits_proved_edge_backed"] for r in unif_e3]
    u_le = [r["anticipation"]["LAW_ONLY_EXTENDED"]["hits_proved_edge_backed"] for r in unif_e3]
    u_lo_a = [r["anticipation"]["LAW_ONLY_ITER"]["hits_proved_edge_backed"] for r in unif_e3]
    p_h3b = wilcoxon_one_sided_gt([a - b for a, b in zip(s_ur, s_le)])

    s_t2 = [r["prospective_all_edges_new"]["T2ab"]["covered"] for r in surv_e3]
    s_lo_c = [r["prospective_all_edges_new"]["LAW_ONLY_ITER"]["covered"] for r in surv_e3]
    s_t1 = [r["prospective_all_edges_new"]["T2ab_T1"]["covered"] for r in surv_e3]
    g_t1 = [a - b for a, b in zip(s_t1, s_t2)]
    g_lo = [a - b for a, b in zip(s_lo_c, s_t2)]
    p_t1 = wilcoxon_one_sided_gt(g_t1)
    p_t1_vs_lo = wilcoxon_one_sided_gt([a - b for a, b in zip(g_t1, g_lo)])

    h3a_m = {
        "prospective_traces_failed": p_tr_fail,
        "loo_traces_failed": l_tr_fail,
        "prospective_key_leakage": key_leak,
        "prospective_edge_leakage": edge_leak,
        "ground_step_not_in_p16_active": g_not_act,
        "loo_target_self_use": loo_self,
        "anticipation_entailment_traces_failed": ant_tr_fail,
        "anticipation_countermodels_failed": ant_cm_fail,
        "accounting_boundary_missing": ab_miss3,
    }
    h3b_m = {
        "surv_ur_edge_backed_proved": s_ur,
        "surv_lo_ext_edge_backed_proved": s_le,
        "surv_lo_iter_edge_backed_proved": s_lo_a,
        "unif_ur_edge_backed_proved": u_ur,
        "unif_lo_ext_edge_backed_proved": u_le,
        "unif_lo_iter_edge_backed_proved": u_lo_a,
        "surv_ur_gt_lo_ext_edge_backed_proved_count": sum(1 for a, b in zip(s_ur, s_le) if a > b),
        "surv_ur_gt_lo_ext_edge_backed_proved_wilcoxon_p": round(p_h3b, 6),
        "unif_ur_gt_lo_ext_edge_backed_proved_count": sum(1 for a, b in zip(u_ur, u_le) if a > b),
        "unif_ur_gt_lo_ext_edge_backed_proved_wilcoxon_p": round(wilcoxon_one_sided_gt([a - b for a, b in zip(u_ur, u_le)]), 6),
        "surv_ur_gt_lo_iter_edge_backed_proved_count": sum(1 for a, b in zip(s_ur, s_lo_a) if a > b),
        "surv_ur_gt_lo_iter_edge_backed_proved_wilcoxon_p": round(wilcoxon_one_sided_gt([a - b for a, b in zip(s_ur, s_lo_a)]), 6),
    }
    h3c_m = {
        "surv_t2ab": s_t2,
        "surv_law_iter": s_lo_c,
        "surv_t2ab_t1": s_t1,
        "surv_t1_gain": g_t1,
        "surv_law_iter_gain": g_lo,
        "surv_t2ab_t1_gt_t2ab_count": sum(1 for d in g_t1 if d > 0),
        "surv_t2ab_t1_gt_t2ab_wilcoxon_p": round(p_t1, 6),
        "surv_t1_gain_gt_law_iter_gain_count": sum(1 for a, b in zip(g_t1, g_lo) if a > b),
        "surv_t1_gain_gt_law_iter_gain_wilcoxon_p": round(p_t1_vs_lo, 6),
    }
    h3a_ok, h3a_det = eval_criteria(h3a_m, reg3["hypotheses"]["H3a"]["pass_criteria"])
    h3b_ok, h3b_det = eval_criteria(h3b_m, reg3["hypotheses"]["H3b"]["pass_criteria"])
    h3c_ok, h3c_det = eval_criteria(h3c_m, reg3["hypotheses"]["H3c"]["pass_criteria"])

    e3_out = {
        "study_id": reg3["study_id"],
        "wall_sec": round(sum(r["wall_sec"] for r in e3_runs), 3),
        "runs": e3_runs,
        "H3a": {"verdict": "SUPPORTED" if h3a_ok else "NOT_SUPPORTED", "metrics": h3a_m, "criteria_check": h3a_det},
        "H3b": {"verdict": "SUPPORTED" if h3b_ok else "NOT_SUPPORTED", "metrics": h3b_m, "criteria_check": h3b_det},
        "H3c": {"verdict": "SUPPORTED" if h3c_ok else "NOT_SUPPORTED", "metrics": h3c_m, "criteria_check": h3c_det},
    }
    return e2_out, e3_out


def verify_online_traces_and_nf(core: ProtoMindCore, dag, teids_final, max_ops=500000):
    """Verify all snapshot laws (unique), every rewrite trace step, and NF equivalence."""
    db_map, ref, inv, unr = verify_sk_dag_nodes(dag, max_steps=8000, max_depth=512, max_ops=8000000)
    if ref or inv or unr:
        return len(core.online_trace_records), 0, 0, 0
    # Expand tool DAG nodes lazily to pure SK tuples (rules=None) for independent eval_demand NF parity
    sk_memo = {0: ("K", 1), 1: ("S", 1)}
    max_sk_leaves = 2048

    def _expand_eid(eid: int):
        if eid in sk_memo:
            return sk_memo[eid]
        nd = dag.get(str(eid))
        if nd is None:
            sk_memo[eid] = None
            return None
        lf = _expand_eid(int(nd["left"]))
        rg = _expand_eid(int(nd["right"]))
        if lf is None or rg is None or (lf[1] + rg[1]) > max_sk_leaves:
            sk_memo[eid] = None
            return None
        val = ((lf[0], rg[0]), lf[1] + rg[1])
        sk_memo[eid] = val
        return val

    snaps = core.online_law_snapshots
    law_ok_cache = {}
    snap_rules = []
    snap_ldb = []
    for sn in snaps:
        ste = [int(e) for e in sn["tool_eids"]]
        ldb = [db_map[e] for e in ste]
        snap_ldb.append(ldb)
        rlist = []
        for lw in sn["laws"]:
            lk = (tuple(ste), C._eq_key_pair(lw["lhs"], lw["rhs"]))
            if lk not in law_ok_cache:
                st, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=6000, max_depth=512, max_ops=int(max_ops))
                law_ok_cache[lk] = (st == VerifyStatus.PROVED)
            rlist.append((lw["lhs"], lw["rhs"], law_ok_cache[lk]))
        snap_rules.append((ste, rlist))

    def _to_exec(p, ste):
        if isinstance(p, int):
            v = _expand_eid(ste[p])
            return None if v is None else v[0]
        lf = _to_exec(p[0], ste)
        rg = _to_exec(p[1], ste)
        return None if (lf is None or rg is None) else (lf, rg)

    tr_fail = 0
    nf_mis = 0
    nf_eval = 0
    nf_fb = 0
    nf_cache = {}
    for rec in core.online_trace_records:
        si = int(rec["snapshot_idx"])
        if si < 0 or si >= len(snap_rules):
            tr_fail += 1
            continue
        ste, rlist = snap_rules[si]
        cur = rec["orig"]
        ok = True
        for st in rec["trace"]:
            li = int(st["law_idx"])
            if li < 0 or li >= len(rlist):
                ok = False
                break
            rl, rr, lok = rlist[li]
            if not lok:
                ok = False
                break
            pth = st["path"]
            sub = C._get_sub_at_path(cur, pth)
            if sub is None:
                ok = False
                break
            if st.get("direction", "fwd") != "fwd":
                ok = False
                break
            env = {}
            if not C._match_pat(rl, sub, env) or not pat_vars(rr).issubset(env.keys()):
                ok = False
                break
            if "subst" in st and {str(k): v for k, v in env.items()} != st["subst"]:
                ok = False
                break
            cur = C._rep_path(cur, tuple(pth), C._subst_pat_int(rr, env))
        if not ok or cur != rec["rewritten"]:
            tr_fail += 1
            continue
        nk = (si, _pat_key(rec["orig"]), _pat_key(rec["rewritten"]))
        if nk not in nf_cache:
            exo = _to_exec(rec["orig"], ste)
            exr = _to_exec(rec["rewritten"], ste)
            if exo is not None and exr is not None:
                oko, _, cao, _, cbo, _, _, _, _ = SK.eval_demand(exo, rules=None, need_raw=False, **NF_CHECK_LIMITS)
                okr, _, car, _, cbr, _, _, _, _ = SK.eval_demand(exr, rules=None, need_raw=False, **NF_CHECK_LIMITS)
            else:
                oko = okr = False
                cao = cbo = car = cbr = None
            if oko and okr:
                nf_eval += 1
                nf_cache[nk] = ((cao, cbo) == (car, cbr))
            else:
                nf_fb += 1
                st_eq, _ = verify_open_equiv_db(rec["orig"], rec["rewritten"], snap_ldb[si], max_steps=6000, max_depth=512, max_ops=int(max_ops))
                nf_cache[nk] = (st_eq == VerifyStatus.PROVED)
        if not nf_cache[nk]:
            nf_mis += 1
    return tr_fail, nf_mis, nf_eval, nf_fb


def run_e4(reg4: dict, scale: float):
    t0 = time.perf_counter()
    seeds = [int(s) for s in reg4["seeds"]]
    periods = int(reg4["periods"])
    ckpts = set(int(c) for c in reg4["trajectory_checkpoints"])
    bcfg = dict(reg4["base_rollout_config"])
    allocs = max(12000, int(round(bcfg["allocs_per_period"] * scale)))
    total_cap = periods * allocs
    derived_sources = set(reg4["derived_law_sources"])

    dang_err = cap_viol = tr_fail = nf_mis = fb_mis = sn_mis = ab_miss = ref_evals = 0
    runs = []

    orig_upd = PersistentEndoState.update
    orig_exp = ProtoMindCore.expand_equational_knowledge
    for arm_name, aflags in reg4["arms"].items():
        for seed in seeds:
            tr0 = time.perf_counter()
            cfg = CoreConfig(
                seed=seed,
                horizon=int(bcfg["horizon"]),
                periods=periods,
                allocs_per_period=allocs,
                tool_add_schedule=list(bcfg["tool_add_schedule"]),
                max_consec_cached_eps=int(bcfg["max_consec_cached_eps"]),
                extract_mode=str(bcfg["extract_mode"]),
                policy_mode=str(bcfg["policy_mode"]),
                policy_retain=bool(bcfg["policy_retain"]),
                policy_retain_decay=float(bcfg["policy_retain_decay"]),
                policy_prune_threshold=float(bcfg["policy_prune_threshold"]),
                online_law_feedback=bool(aflags["online_law_feedback"]),
                law_feedback_source=str(aflags["law_feedback_source"]),
                online_eval_uncached_rewrite=bool(aflags["online_eval_uncached_rewrite"]),
                online_unified_max_rounds=int(bcfg["online_unified_max_rounds"]),
                online_carry_derived_laws=bool(aflags["online_carry_derived_laws"]),
                law_refresh_periods=[int(x) for x in bcfg["law_refresh_periods"]],
                charge_theory_to_budget=bool(bcfg["charge_theory_to_budget"]),
                limits=dict(bcfg["limits"]),
            )
            core = ProtoMindCore(cfg)
            obs_ps = PersistentEndoState(compact_storage=True, support_policy="historical")
            prev_edges = 0
            traj = []
            rprobe = _DualEvalProbe()

            def _w_upd(self_ps, *a, **kw):
                with rprobe:
                    return orig_upd(self_ps, *a, **kw)

            def _w_exp(self_c, *a, **kw):
                with rprobe:
                    return orig_exp(self_c, *a, **kw)

            for p in range(1, periods + 1):
                PersistentEndoState.update = _w_upd
                ProtoMindCore.expand_equational_knowledge = _w_exp
                try:
                    core.step_period()
                finally:
                    PersistentEndoState.update = orig_upd
                    ProtoMindCore.expand_equational_knowledge = orig_exp
                if p in ckpts:
                    uo = obs_ps.update(core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
                    ab_miss += len(find_missing_boundaries(uo, f"E4:{arm_name}:{seed}:p{p}"))
                    cur_edges = len(obs_ps.seen_edges)
                    cl_p = core.cost_ledger()
                    traj.append({
                        "period": p,
                        "exec_allocs_cum": int(core.exec_allocs),
                        "discovered_unique_cum": len(core.discovered),
                        "bank_size_cum": len(core.id_key),
                        "promoted_count_cum": len(core.promoted_tool_eids),
                        "active_tier1_count": len(obs_ps.active_tier1_keys()),
                        "seen_edges_cum": cur_edges,
                        "new_edges_delta": cur_edges - prev_edges,
                        "base_reducing_min": int(uo["tier2a_reducing_min_count"]),
                        "base_balanced_min": int(uo["tier2b_balanced_min_count"]),
                        "online_law_hits_cum": int(cl_p["online_law_hits"]),
                        "online_law_evals_saved_cum": int(cl_p["online_law_evals_saved"]),
                        "online_uncached_rewrite_execs_cum": int(cl_p["online_uncached_rewrite_execs"]),
                        "online_uncached_rewrite_none_cum": int(cl_p["online_uncached_rewrite_none"]),
                        "online_uncached_rewrite_fallback_calls_cum": int(cl_p["online_uncached_rewrite_fallback_calls"]),
                        "endo_verifier_db_ops_cum": int(cl_p["endo_verifier_db_ops"]),
                    })
                    prev_edges = cur_edges

            ref_evals += int(rprobe.calls)
            cl = core.cost_ledger()
            ab_miss += len(find_missing_boundaries(cl, f"E4:{arm_name}:{seed}:final", is_top_ledger=True))
            dang_err += int(core.dangling_or_cyclic_errors)
            if int(core.exec_allocs) > total_cap:
                cap_viol += 1
            if int(cl["online_uncached_rewrite_fallback_calls"]) != int(cl["online_uncached_rewrite_none"]):
                fb_mis += 1

            # Verify snapshot cumulative + delta 5-key invariants
            prev_5 = {"tested": 0, "proved": 0, "refuted": 0, "invalid": 0, "unresolved": 0}
            compact_snaps = []
            for sn in core.online_law_snapshots:
                c5 = sn["status_5key_cum"]
                d5 = sn["status_5key_delta"]
                if c5["tested"] != (c5["proved"] + c5["refuted"] + c5["invalid"] + c5["unresolved"]):
                    sn_mis += 1
                if d5["tested"] != (d5["proved"] + d5["refuted"] + d5["invalid"] + d5["unresolved"]):
                    sn_mis += 1
                for k5 in prev_5:
                    if int(c5[k5]) - int(prev_5[k5]) != int(d5[k5]):
                        sn_mis += 1
                prev_5 = dict(c5)
                compact_snaps.append({
                    "period": int(sn["period"]),
                    "source": sn["source"],
                    "tool_eids": [int(e) for e in sn["tool_eids"]],
                    "carried_laws_in_count": int(sn.get("carried_laws_in_count", 0)),
                    "carried_laws_out_count": int(sn.get("carried_laws_out_count", 0)),
                    "status_5key_cum": c5,
                    "status_5key_delta": d5,
                    "laws": [{"lhs": lw["lhs"], "rhs": lw["rhs"], "source": lw.get("source", "")} for lw in sn["laws"]],
                })

            teids_f = [int(e) for e in core.promoted_tool_eids]
            dag_f = core.export_minimal_dag(teids_f)
            if aflags["online_law_feedback"]:
                rtf, rnm, rne, rnf = verify_online_traces_and_nf(core, dag_f, teids_f, max_ops=reg4["verify_max_ops"])
            else:
                rtf = rnm = rne = rnf = 0
            tr_fail += rtf
            nf_mis += rnm

            derived_trace_hits = sum(
                1 for rec in core.online_trace_records
                if any(s in derived_sources for s in rec.get("rule_sources", ()))
            )
            by_p = {row["period"]: row for row in traj}

            def _sat_ratio(key):
                if 4 not in by_p or 12 not in by_p or 16 not in by_p or 24 not in by_p:
                    return None
                early = by_p[12][key] - by_p[4][key]
                late = by_p[24][key] - by_p[16][key]
                return round(late / early, 4) if early > 0 else None

            runs.append({
                "arm": arm_name,
                "seed": seed,
                "exec_allocs": int(core.exec_allocs),
                "total_cap": int(total_cap),
                "dangling_or_cyclic_errors": int(core.dangling_or_cyclic_errors),
                "discovered_unique": len(core.discovered),
                "bank_size": len(core.id_key),
                "promoted_count": len(teids_f),
                "online_law_hits": int(cl["online_law_hits"]),
                "online_law_evals_saved": int(cl["online_law_evals_saved"]),
                "online_uncached_rewrite_execs": int(cl["online_uncached_rewrite_execs"]),
                "online_uncached_rewrite_none": int(cl["online_uncached_rewrite_none"]),
                "online_uncached_rewrite_fallback_calls": int(cl["online_uncached_rewrite_fallback_calls"]),
                "online_law_hits_by_source": cl["online_law_hits_by_source"],
                "derived_law_trace_hits": int(derived_trace_hits),
                "total_trace_records": len(core.online_trace_records),
                "nf_eval_checked": int(rne),
                "nf_equiv_fallback": int(rnf),
                "endo_verifier_db_ops": int(cl["endo_verifier_db_ops"]),
                "verify_dag_db_ops": int(cl["verify_dag_db_ops"]),
                "saturation_ratios_late_over_early": {
                    "discovered_unique_cum": _sat_ratio("discovered_unique_cum"),
                    "seen_edges_cum": _sat_ratio("seen_edges_cum"),
                    "base_reducing_min": _sat_ratio("base_reducing_min"),
                },
                "trajectory": traj,
                "tool_dag": dag_f if aflags["online_law_feedback"] else [],
                "online_law_snapshots": compact_snaps,
                "online_trace_records": core.online_trace_records if aflags["online_law_feedback"] else [],
                "wall_sec": round(time.perf_counter() - tr0, 3),
            })
        arm_rows = [r for r in runs if r["arm"] == arm_name]
        print(
            f"  [E4 {arm_name}] disc={[r['discovered_unique'] for r in arm_rows]} "
            f"hits={[r['online_law_hits'] for r in arm_rows]} "
            f"derived_hits={[r['derived_law_trace_hits'] for r in arm_rows]}",
            flush=True,
        )

    carry_rows = [r for r in runs if r["arm"] == "ENDO_UNIFIED_CARRY"]
    fresh_rows = [r for r in runs if r["arm"] == "ENDO_UNIFIED_FRESH"]
    carry_dh = [r["derived_law_trace_hits"] for r in carry_rows]
    fresh_dh = [r["derived_law_trace_hits"] for r in fresh_rows]
    p_h4b = wilcoxon_one_sided_gt(carry_dh)

    h4a_m = {
        "dangling_or_cyclic_errors": dang_err,
        "exec_alloc_cap_violations": cap_viol,
        "online_traces_failed": tr_fail,
        "online_nf_mismatches": nf_mis,
        "online_fallback_count_mismatches": fb_mis,
        "online_snapshot_5key_mismatches": sn_mis,
        "accounting_boundary_missing": ab_miss,
        "online_refresh_direct_eval_calls": ref_evals,
    }
    h4b_m = {
        "carry_derived_hits": carry_dh,
        "fresh_derived_hits": fresh_dh,
        "carry_derived_hit_seeds_ge_1_count": sum(1 for v in carry_dh if v >= 1),
        "carry_derived_hit_count_wilcoxon_p": round(p_h4b, 6),
        "carry_vs_fresh_derived_hits_wilcoxon_p": round(wilcoxon_one_sided_gt([a - b for a, b in zip(carry_dh, fresh_dh)]), 6),
    }
    h4a_ok, h4a_det = eval_criteria(h4a_m, reg4["hypotheses"]["H4a"]["pass_criteria"])
    h4b_ok, h4b_det = eval_criteria(h4b_m, reg4["hypotheses"]["H4b"]["pass_criteria"])

    # Open longitudinal arm summaries
    arm_cmp = {}
    by_arm = {a: [r for r in runs if r["arm"] == a] for a in reg4["arms"]}
    for a, rows in by_arm.items():
        arm_cmp[a] = {
            "discovered_unique": [r["discovered_unique"] for r in rows],
            "bank_size": [r["bank_size"] for r in rows],
            "active_tier1_p24": [r["trajectory"][-1]["active_tier1_count"] for r in rows],
            "base_min_p24": [r["trajectory"][-1]["base_reducing_min"] + r["trajectory"][-1]["base_balanced_min"] for r in rows],
            "online_law_hits": [r["online_law_hits"] for r in rows],
            "online_law_evals_saved": [r["online_law_evals_saved"] for r in rows],
            "online_uncached_rewrite_execs": [r["online_uncached_rewrite_execs"] for r in rows],
            "online_uncached_rewrite_none": [r["online_uncached_rewrite_none"] for r in rows],
            "derived_law_trace_hits": [r["derived_law_trace_hits"] for r in rows],
            "endo_verifier_db_ops": [r["endo_verifier_db_ops"] for r in rows],
        }

    return {
        "study_id": reg4["study_id"],
        "wall_sec": round(time.perf_counter() - t0, 3),
        "arm_comparison": arm_cmp,
        "runs": runs,
        "H4a": {"verdict": "SUPPORTED" if h4a_ok else "NOT_SUPPORTED", "metrics": h4a_m, "criteria_check": h4a_det},
        "H4b": {"verdict": "SUPPORTED" if h4b_ok else "NOT_SUPPORTED", "metrics": h4b_m, "criteria_check": h4b_det},
    }


def write_zip_deterministic(zip_path: Path, members: dict):
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(members):
            zi = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, dumps_strict_json(members[name], separators=(",", ":")).encode("utf-8"))


def main():
    ap = argparse.ArgumentParser(description="FKC-042 confirmatory experiment runner")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR_DEFAULT))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    t_all = time.perf_counter()
    reg1 = load_reg("E1_CORE_V1_6_INTEGRITY_AND_REMEDIATIONS.json")
    reg2 = load_reg("E2_CROSS_FORM_AND_CONDITIONAL_PARTICIPATION.json")
    reg3 = load_reg("E3_PROSPECTIVE_LAW_AND_EDGE_DEVELOPMENT.json")
    reg4 = load_reg("E4_STABLE_CONTINUOUS_DEVELOPMENT.json")

    git_head, dirty, dirty_files = git_info()
    print(f"FKC-042 run starting | version={__version__} scale={args.scale} head={git_head[:10]} dirty={dirty}", flush=True)

    e1 = run_e1(reg1, args.scale)
    print(f"E1 done ({e1['wall_sec']}s): H1a={e1['H1a']['verdict']} H1b={e1['H1b']['verdict']}", flush=True)

    e2, e3 = run_e2_and_e3(reg2, reg3, args.scale)
    print(
        f"E2 done ({e2['wall_sec']}s): H2a={e2['H2a']['verdict']} H2b={e2['H2b']['verdict']} H2c={e2['H2c']['verdict']}",
        flush=True,
    )
    if e2["H2a"]["verdict"] != "SUPPORTED":
        print(f"  H2a_FAIL_DETAIL: { {k: v for k, v in e2['H2a']['criteria_check'].items() if not v['ok']} }", flush=True)
    print(
        f"E3 done ({e3['wall_sec']}s): H3a={e3['H3a']['verdict']} H3b={e3['H3b']['verdict']} H3c={e3['H3c']['verdict']}",
        flush=True,
    )

    e4 = run_e4(reg4, args.scale)
    print(f"E4 done ({e4['wall_sec']}s): H4a={e4['H4a']['verdict']} H4b={e4['H4b']['verdict']}", flush=True)

    verdicts = {
        "H1a": e1["H1a"]["verdict"],
        "H1b": e1["H1b"]["verdict"],
        "H2a": e2["H2a"]["verdict"],
        "H2b": e2["H2b"]["verdict"],
        "H2c": e2["H2c"]["verdict"],
        "H3a": e3["H3a"]["verdict"],
        "H3b": e3["H3b"]["verdict"],
        "H3c": e3["H3c"]["verdict"],
        "H4a": e4["H4a"]["verdict"],
        "H4b": e4["H4b"]["verdict"],
    }
    supported = sum(1 for v in verdicts.values() if v == "SUPPORTED")
    total_wall = round(time.perf_counter() - t_all, 3)

    manifest = {
        "phase": "FKC-042",
        "core_version": __version__,
        "scale": float(args.scale),
        "compute_mode": "CPU_ONLY_ZERO_GRADIENT",
        "python_version": sys.version.split()[0],
        "git_head": git_head,
        "code_or_registry_dirty": dirty,
        "dirty_files": dirty_files,
        "code_sha256": {rel: sha256_file(REPO_ROOT / rel) for rel in CODE_FILES},
        "registry_sha256": {rel: sha256_file(REPO_ROOT / rel) for rel in REG_FILES},
        "seeds": reg2["seeds"],
        "excluded_pilot_seeds": reg2["excluded_pilot_seeds"],
    }
    summary = {
        "phase": "FKC-042",
        "core_version": __version__,
        "scale": float(args.scale),
        "git_head": git_head,
        "code_or_registry_dirty": dirty,
        "total_wall_sec": total_wall,
        "stage_wall_sec": {"E1": e1["wall_sec"], "E2": e2["wall_sec"], "E3": e3["wall_sec"], "E4": e4["wall_sec"]},
        "supported_count": supported,
        "total_hypotheses": len(verdicts),
        "verdicts": verdicts,
        "H1a": e1["H1a"]["metrics"],
        "H1b": e1["H1b"]["metrics"],
        "H2a": e2["H2a"]["metrics"],
        "H2b": e2["H2b"]["metrics"],
        "H2c": e2["H2c"]["metrics"],
        "H3a": e3["H3a"]["metrics"],
        "H3b": e3["H3b"]["metrics"],
        "H3c": e3["H3c"]["metrics"],
        "H4a": e4["H4a"]["metrics"],
        "H4b": e4["H4b"]["metrics"],
        "E4_arm_comparison": e4["arm_comparison"],
    }
    zip_path = out_dir / "run.zip"
    sum_path = out_dir / "summary.json"
    sha_path = out_dir / "SHA256SUMS"
    write_zip_deterministic(
        zip_path,
        {
            "manifest.json": manifest,
            "e1.json": e1,
            "e2.json": e2,
            "e3.json": e3,
            "e4.json": e4,
            "summary.json": summary,
        },
    )
    sum_bytes = (dumps_strict_json(summary, indent=2) + "\n").encode("utf-8")
    sum_path.write_bytes(sum_bytes)
    h_zip = sha256_file(zip_path)
    h_sum = sha256_bytes(sum_bytes)
    sha_path.write_bytes(f"{h_zip}  run.zip\n{h_sum}  summary.json\n".encode("utf-8"))
    print(f"DONE {supported}/{len(verdicts)} SUPPORTED | wall={total_wall}s | run.zip={h_zip} ({zip_path.stat().st_size} B) | summary={h_sum}", flush=True)


if __name__ == "__main__":
    main()
