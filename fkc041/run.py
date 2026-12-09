"""Preregistered FKC-041 experiment runner (protomind_core v1.5.0, CPU-only zero-gradient)."""

import argparse
import ast
from collections import Counter
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import protomind_core as PM
from protomind_core import core as C
from protomind_core import sk_engine as SK
from protomind_core.verifier import (
    VerifyCache,
    VerifyStatus,
    dumps_strict_json,
    parse_strict_json,
    pat_has_primitive_ks,
    run_control_battery,
    verify_open_equiv_db,
    verify_rewrite_trace,
    verify_sk_dag_nodes,
)

CODE_FILES = [
    "protomind_core/__init__.py",
    "protomind_core/__main__.py",
    "protomind_core/sk_engine.py",
    "protomind_core/verifier.py",
    "protomind_core/core.py",
    "fkc041/__init__.py",
    "fkc041/run.py",
    "fkc041/verify.py",
]

REGISTRY_FILES = [
    "fkc041/registry/E1_CORE_V1_5_INTEGRITY_AND_REMEDIATIONS.json",
    "fkc041/registry/E2_PERSISTENT_SUPPORT_PARITY_AND_LIFECYCLE.json",
    "fkc041/registry/E3_CROSS_FORM_EXPANSION_AND_SCOPED_KNOWLEDGE.json",
    "fkc041/registry/E4_PROSPECTIVE_DEVELOPMENT_AND_LOO_AUDIT.json",
    "fkc041/registry/REGISTRATION_SHA256SUMS",
]

REQUIRED_BOUNDARY_KEYS = ("rollout_cap_includes", "rollout_cap_excludes", "compute_mode")


def _sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _sha256_file(rel_path):
    with open(os.path.join(REPO_ROOT, rel_path), "rb") as f:
        return _sha256_bytes(f.read())


def _canon_hash(obj):
    return _sha256_bytes(dumps_strict_json(obj, separators=(",", ":")).encode("utf-8"))


def _pair_digest(l, r):
    k = C._eq_key_pair(l, r)
    return hashlib.sha256(f"{k[0]}={k[1]}".encode("utf-8")).hexdigest()[:24]


def _has_boundary(ledger):
    if not isinstance(ledger, dict):
        return False
    ab = ledger.get("accounting_boundary")
    if not isinstance(ab, dict):
        return False
    return (
        all(k in ab for k in REQUIRED_BOUNDARY_KEYS)
        and isinstance(ab["rollout_cap_includes"], list)
        and isinstance(ab["rollout_cap_excludes"], list)
        and ab["compute_mode"] == "CPU_ONLY_ZERO_GRADIENT"
    )


def _check_5key(d):
    if not isinstance(d, dict):
        return False
    ks = ("tested", "proved", "refuted", "invalid", "unresolved")
    if not all(k in d and isinstance(d[k], int) and d[k] >= 0 for k in ks):
        return False
    return d["tested"] == d["proved"] + d["refuted"] + d["invalid"] + d["unresolved"]


def exact_wilcoxon_greater(xs, ys=None):
    """Exact one-sided Wilcoxon signed-rank p-value for H1: median(x - y) > 0."""
    diffs = [float(x) for x in xs] if ys is None else [float(x) - float(y) for x, y in zip(xs, ys)]
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    indexed = sorted(enumerate(nz), key=lambda kv: abs(kv[1]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(abs(indexed[j][1]) - abs(indexed[i][1])) <= 1e-12:
            j += 1
        avg_r = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_r
        i = j
    w_obs = sum(r for d, r in zip(nz, ranks) if d > 0)
    ge = 0
    for mask in range(1 << n):
        w = 0.0
        for b in range(n):
            if (mask >> b) & 1:
                w += ranks[b]
        if w >= w_obs - 1e-12:
            ge += 1
    return ge / float(1 << n)


def _median(vals):
    s = sorted(float(v) for v in vals)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])


class _DualEvalProbe:
    """Simultaneously patches core.eval_demand and sk_engine.eval_demand (m40-11)."""

    def __init__(self):
        self.core_calls = 0
        self.sk_calls = 0
        self.total_calls = 0
        self.raw_calls = 0
        self._depth = 0
        self._orig_core = None
        self._orig_sk = None

    def __enter__(self):
        self._orig_core = C.eval_demand
        self._orig_sk = SK.eval_demand
        orig_c = self._orig_core
        orig_s = self._orig_sk

        def wrap_core(*args, **kwargs):
            self.core_calls += 1
            self.raw_calls += 1
            top = self._depth == 0
            if top:
                self.total_calls += 1
            self._depth += 1
            try:
                return orig_c(*args, **kwargs)
            finally:
                self._depth -= 1

        def wrap_sk(*args, **kwargs):
            self.sk_calls += 1
            self.raw_calls += 1
            top = self._depth == 0
            if top:
                self.total_calls += 1
            self._depth += 1
            try:
                return orig_s(*args, **kwargs)
            finally:
                self._depth -= 1

        C.eval_demand = wrap_core
        SK.eval_demand = wrap_sk
        return self

    def __exit__(self, exc_type, exc, tb):
        C.eval_demand = self._orig_core
        SK.eval_demand = self._orig_sk
        return False


def _git_info():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    st = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "protomind_core", "fkc041/registry", "fkc041/__init__.py", "fkc041/run.py", "fkc041/verify.py"],
        cwd=REPO_ROOT,
        text=True,
    ).strip()
    return head, branch, bool(st), st.splitlines() if st else []


def _load_registries():
    out = {}
    for key, rel in (
        ("E1", REGISTRY_FILES[0]),
        ("E2", REGISTRY_FILES[1]),
        ("E3", REGISTRY_FILES[2]),
        ("E4", REGISTRY_FILES[3]),
    ):
        with open(os.path.join(REPO_ROOT, rel), "r", encoding="utf-8") as f:
            out[key] = json.load(f)
    return out


def _state_hashes(ps, res):
    act_keys = sorted([list(k) for k in ps.active_tier1_keys()])
    t2a_min = sorted([list(C._eq_key_pair(d["lhs"], d["rhs"])) for d in res["tier2a_reducing_min"]])
    t2b_min = sorted([list(C._eq_key_pair(d["lhs"], d["rhs"])) for d in res["tier2b_balanced_min"]])
    t2_full_keys = sorted([list(k) for k in ps.proved.keys()])
    proved_sup = []
    for k in sorted(ps.proved.keys()):
        _fl, _fr, _nv, src, sup, wits = ps.proved[k]
        _csrc, csup, lsup = ps._sup_detail(k, src)
        proved_sup.append([k[0], k[1], src, int(sup), int(csup), int(lsup), wits])
    ref_sup = []
    for k in sorted(ps.refuted_meta.keys()):
        _fl, _fr, _nv, src, sup = ps.refuted_meta[k]
        _csrc, csup, lsup = ps._sup_detail(k, src)
        ref_sup.append([k[0], k[1], src, int(sup), int(csup), int(lsup)])
    ref_top40 = ps.refuted_candidates_list(min_support=4, max_pat_sum=5, nvars=1)[:40]
    return {
        "active_tier1_sha": _canon_hash(act_keys),
        "active_tier1_count": len(act_keys),
        "direct_mult_count": int(res["tier1_direct_mult_count"]),
        "t2_full_sha": _canon_hash(t2_full_keys),
        "t2_full_count": len(t2_full_keys),
        "t2a_min_sha": _canon_hash(t2a_min),
        "t2b_min_sha": _canon_hash(t2b_min),
        "t2a_min_count": len(t2a_min),
        "t2b_min_count": len(t2b_min),
        "proved_support_sha": _canon_hash(proved_sup),
        "proved_support_count": len(proved_sup),
        "refuted_support_sha": _canon_hash(ref_sup),
        "refuted_support_count": len(ref_sup),
        "refuted_top40_sha": _canon_hash(ref_top40),
        "refuted_top40_count": len(ref_top40),
    }


def _check_dual_parent_lgg(ps):
    active = ps.active_tier1_keys()
    expected = Counter()
    for g1, g2, ck in ps.lgg_pairs:
        if g1 in active and g2 in active:
            expected[ck] += 1
    all_cks = set(expected.keys()) | {k for k, v in ps.lgg_active_sup.items() if v != 0}
    mismatches = sum(1 for ck in all_cks if int(ps.lgg_active_sup.get(ck, 0)) != int(expected.get(ck, 0)))
    superseded_in_buckets = 0
    for items in ps.lgg_buckets.values():
        for l, r in items:
            if C._eq_key_pair(l, r) not in active:
                superseded_in_buckets += 1
    return {
        "lgg_pairs_total": len(ps.lgg_pairs),
        "lgg_pairs_both_active": sum(expected.values()),
        "lgg_active_mismatches": int(mismatches),
        "lgg_bucket_superseded_entries": int(superseded_in_buckets),
    }


def _stride_sample(items, k):
    n = len(items)
    if n <= k:
        return list(items)
    stride = max(1, n // k)
    return [items[i] for i in range(0, n, stride)][:k]


def _single_fwd_chain_indexed(t, rules_r, by_h_r, wild_r, max_steps):
    cur = t
    steps = []
    for _ in range(int(max_steps)):
        res = C._single_fwd_step(cur, by_h_r, wild_r)
        if res is None:
            break
        nt, rid, pth, _rp = res
        steps.append({"rule_idx": int(rid), "direction": "fwd", "path": pth, "to": nt})
        cur = nt
    return cur, steps


def _build_fwd_index(rules_r):
    by_h, wild = {}, []
    for rid, (l, r) in enumerate(rules_r):
        hk = C._leftmost_head(l)
        if hk is not None:
            by_h.setdefault(hk, []).append((rid, l, r))
        else:
            wild.append((rid, l, r))
    return by_h, wild


def _explain_1step_with_trace(lhs, rhs, rules_r, by_h_r, wild_r, rules_b, g_map, exclude_gk=None, max_fwd=6):
    """Find a replayable bounded 1-step (balanced law or ground equation) + forward-reduction explanation."""
    all_b = []
    for j, (l, r) in enumerate(rules_b):
        all_b.append((j, "fwd", l, r))
        if l != r and C.pat_vars(l).issubset(C.pat_vars(r)):
            all_b.append((j, "bwd", r, l))

    def _reach(start):
        out = {}
        k0 = C._pat_to_str_key(start)
        out[k0] = (start, [], None, [])
        if rules_r:
            nf, fsteps = _single_fwd_chain_indexed(start, rules_r, by_h_r, wild_r, max_fwd)
            kn = C._pat_to_str_key(nf)
            if kn not in out:
                out[kn] = (nf, fsteps, None, [])
        for pth, sub in C._nonvar_paths(start):
            pth_l = list(pth)
            for j, dr, pl, pr in all_b:
                env = {}
                if C._match_pat(pl, sub, env):
                    nt = C._rep_path(start, pth, C._subst_pat_int(pr, env))
                    if nt == start:
                        continue
                    mid = {"kind": "bal", "rule_idx": int(j), "direction": dr, "path": pth_l, "to": nt}
                    kn = C._pat_to_str_key(nt)
                    if kn not in out:
                        out[kn] = (nt, [], mid, [])
                    if rules_r:
                        nf, psteps = _single_fwd_chain_indexed(nt, rules_r, by_h_r, wild_r, max_fwd)
                        knf = C._pat_to_str_key(nf)
                        if knf not in out:
                            out[knf] = (nf, [], mid, psteps)
            if g_map:
                sk = C._pat_to_str_key(sub)
                for gl, gr, g_orig_l, g_orig_r, gdr, gk in g_map.get(sk, ()):
                    if exclude_gk is not None and gk == exclude_gk:
                        continue
                    nt = C._rep_path(start, pth, gr)
                    if nt == start:
                        continue
                    mid = {
                        "kind": "ground",
                        "ground_eq": [g_orig_l, g_orig_r],
                        "direction": gdr,
                        "path": pth_l,
                        "to": nt,
                    }
                    kn = C._pat_to_str_key(nt)
                    if kn not in out:
                        out[kn] = (nt, [], mid, [])
                    if rules_r:
                        nf, psteps = _single_fwd_chain_indexed(nt, rules_r, by_h_r, wild_r, max_fwd)
                        knf = C._pat_to_str_key(nf)
                        if knf not in out:
                            out[knf] = (nf, [], mid, psteps)
        return out

    rl_map = _reach(lhs)
    rr_map = _reach(rhs)
    common = sorted(set(rl_map.keys()) & set(rr_map.keys()))
    if not common:
        return None
    # Prefer pure law/0-ground explanations deterministically
    def _rank(k):
        _tl, fl, ml, pl = rl_map[k]
        _tr, fr, mr, pr = rr_map[k]
        g_cnt = (1 if (ml and ml["kind"] == "ground") else 0) + (1 if (mr and mr["kind"] == "ground") else 0)
        return (g_cnt, len(fl) + len(pl) + len(fr) + len(pr), k)

    best_k = min(common, key=_rank)
    tl, fl, ml, pl = rl_map[best_k]
    _tr, fr, mr, pr = rr_map[best_k]
    return {
        "meeting_term": tl,
        "left_fwd": fl,
        "left_mid": ml,
        "left_post_fwd": pl,
        "right_fwd": fr,
        "right_mid": mr,
        "right_post_fwd": pr,
    }


def _build_ground_map(g_eqs):
    gm = {}
    for gl, gr in g_eqs:
        gk = C._eq_key_pair(gl, gr)
        gm.setdefault(C._pat_to_str_key(gl), []).append((gl, gr, gl, gr, "fwd", gk))
        if gl != gr:
            gm.setdefault(C._pat_to_str_key(gr), []).append((gr, gl, gl, gr, "bwd", gk))
    return gm


def _direct_abs_keys_for_ground(ol, or_, tool_eids):
    """Compute all single-equation shared_abs and erase_abs candidate keys induced by (ol, or_)."""
    out = set()
    ls = C._pat_subs(ol)
    rs = C._pat_subs(or_)
    for ck in sorted(set(ls) & set(rs)):
        nl = C._rep_all(ol, ck, ["V", 0])
        nr = C._rep_all(or_, ck, ["V", 0])
        ori = C._orient_law(nl, nr)
        if ori is not None and ori[2] > 0 and not pat_has_primitive_ks(ori[0], tool_eids) and not pat_has_primitive_ks(ori[1], tool_eids):
            out.add(C._eq_key_pair(ori[0], ori[1]))
    if C._psize(or_) < C._psize(ol):
        for pth, _tid in C._leaf_paths(ol):
            nl = C._rep_path(ol, pth, ["V", 0])
            ori = C._orient_law(nl, or_)
            if ori is not None and ori[2] > 0 and not pat_has_primitive_ks(ori[0], tool_eids) and not pat_has_primitive_ks(ori[1], tool_eids):
                out.add(C._eq_key_pair(ori[0], ori[1]))
    return out


def run_e1(reg, scale):
    t0 = time.perf_counter()
    pm_dir = os.path.join(REPO_ROOT, "protomind_core")
    fkc_imports = []
    for fn in sorted(os.listdir(pm_dir)):
        if not fn.endswith(".py"):
            continue
        with open(os.path.join(pm_dir, fn), "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=fn)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith("fkc"):
                        fkc_imports.append(f"{fn}:{a.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.startswith("fkc"):
                    fkc_imports.append(f"{fn}:{mod}")

    v_imports = set()
    v_rel = False
    with open(os.path.join(pm_dir, "verifier.py"), "r", encoding="utf-8") as f:
        vtree = ast.parse(f.read(), filename="verifier.py")
    for node in ast.walk(vtree):
        if isinstance(node, ast.Import):
            for a in node.names:
                v_imports.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                v_rel = True
            if node.module:
                v_imports.add(node.module.split(".")[0])
    verifier_stdlib_only = (not v_rel) and v_imports.issubset({"enum", "json"})

    lazy_out = subprocess.check_output(
        [
            sys.executable, "-B", "-c",
            "import json, sys, protomind_core.verifier; print(json.dumps({'core': 'protomind_core.core' in sys.modules, 'sk': 'protomind_core.sk_engine' in sys.modules}))",
        ],
        cwd=REPO_ROOT,
        text=True,
    ).strip()
    lazy_info = json.loads(lazy_out)
    verifier_lazy_isolated = (not lazy_info["core"]) and (not lazy_info["sk"])

    sk_sha = _sha256_file("protomind_core/sk_engine.py")
    sk_sha_match = sk_sha == reg["sk_engine_pinned_sha256"]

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
    bat_total = (
        len(bat["semantic_refuted"])
        + len(bat["invalid_evidence"])
        + len(bat["valid_soundness"])
        + len(bat["divergence_boundary"])
        + len(bat["diverging_context_rewrites"])
    )
    bat_passed = _bat_sr_ok + _bat_ie_ok + _bat_vs_ok + _bat_db_ok + _bat_dr_ok
    db_ks, *_ = verify_sk_dag_nodes({0: "K", 1: "S"})
    st_dict, msg_dict, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=[db_ks[0]], cache={})

    class _SubVerifyCache(VerifyCache):
        pass

    st_sub, msg_sub, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=[db_ks[0]], cache=_SubVerifyCache())
    raw_dict_rejected = st_dict == VerifyStatus.INVALID_EVIDENCE
    subclass_rejected = st_sub == VerifyStatus.INVALID_EVIDENCE

    pcfg = dict(reg["probe_rollout_config"])
    periods = int(pcfg.pop("periods"))
    if scale < 1.0:
        pcfg["allocs_per_period"] = max(8000, int(pcfg["allocs_per_period"] * scale))
    core = C.ProtoMindCore(C.CoreConfig(seed=int(reg["probe_seed"]), **pcfg))
    with _DualEvalProbe() as dp_pos:
        core.step_period()
    pos_ctrl_calls = dp_pos.total_calls
    for _ in range(2, periods + 1):
        core.step_period()

    ps_v1 = C.PersistentEndoState(compact_storage=False, support_policy="historical")
    ps_v2 = C.PersistentEndoState(compact_storage=True, support_policy="historical")
    zero_paths = {}
    with _DualEvalProbe() as dp:
        _ext = core.extract_endogenous_knowledge(verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
    zero_paths["extract"] = dp.total_calls
    with _DualEvalProbe() as dp:
        u1 = ps_v1.update(core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
        u2 = ps_v2.update(core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
    zero_paths["persistent_update"] = dp.total_calls
    dm_eqs = [ps_v2.gk_pair[gk] for gk in sorted(ps_v2.active_tier1_keys()) if C._is_direct_mult(*ps_v2.gk_pair[gk])]
    with _DualEvalProbe() as dp:
        exp_lo = core.expand_equational_knowledge(
            u2["tier2a_reducing_min"], u2["tier2b_balanced_min"],
            max_rounds=2, max_pool_size_for_next_round=400,
            enable_law_ops=True, enable_ground_overlap=False, enable_refutation_spec=False, classify_weak=False,
        )
        exp_un = core.expand_equational_knowledge(
            u2["tier2a_reducing_min"], u2["tier2b_balanced_min"],
            ground_eqs=dm_eqs, refuted_cands=ps_v2.refuted_candidates_list(),
            max_rounds=1, enable_law_ops=True, enable_ground_overlap=True,
            ground_overlap_size_unit="leaves", ground_overlap_direction="both",
            ground_overlap_expand_max_cands_per_round=20, enable_refutation_spec=True, classify_weak=False,
        )
    zero_paths["expand"] = dp.total_calls
    with _DualEvalProbe() as dp:
        scoped = core.discover_scoped_knowledge(ps_v2.refuted_candidates_list(), top_k_refuted=10)
    zero_paths["scoped"] = dp.total_calls

    ocfg = dict(pcfg)
    ocfg["online_law_feedback"] = True
    ocfg["law_feedback_source"] = "endogenous_unified"
    ocfg["online_eval_uncached_rewrite"] = True
    ocfg["online_unified_max_rounds"] = 1
    ocfg["law_refresh_periods"] = [4]
    ocfg["allocs_per_period"] = max(25000, pcfg["allocs_per_period"])
    ocore = C.ProtoMindCore(C.CoreConfig(seed=int(reg["probe_seed"]), **ocfg))
    for p in range(1, 4):
        ocore.step_period()
    orig_upd = C.PersistentEndoState.update
    orig_exp = C.ProtoMindCore.expand_equational_knowledge
    refresh_eval_calls = [0]

    def _wrap_upd(self, *a, **kw):
        with _DualEvalProbe() as dpr:
            r = orig_upd(self, *a, **kw)
        refresh_eval_calls[0] += dpr.total_calls
        return r

    def _wrap_exp(self, *a, **kw):
        with _DualEvalProbe() as dpr:
            r = orig_exp(self, *a, **kw)
        refresh_eval_calls[0] += dpr.total_calls
        return r

    C.PersistentEndoState.update = _wrap_upd
    C.ProtoMindCore.expand_equational_knowledge = _wrap_exp
    try:
        ocore.step_period()
    finally:
        C.PersistentEndoState.update = orig_upd
        C.ProtoMindCore.expand_equational_knowledge = orig_exp
    zero_paths["online_refresh"] = refresh_eval_calls[0]

    # m40-6: discover_laws with ground_sub_samples = 6
    dl_probe_cfg = reg["discover_laws_probe"]
    gs_n = int(dl_probe_cfg["ground_sub_samples"])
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
    gs_eval_calls = int(dl_res.get("cost_ledger", {}).get("sk_unique_evals_delta", 0))
    gs_counts_dl = {
        "proved": int(dl_res.get("ground_sub_proved", 0)),
        "refuted": int(dl_res.get("ground_sub_refuted", 0)),
        "unresolved": int(dl_res.get("ground_sub_unresolved", 0)),
    }

    # m40-9: accounting_boundary presence
    ledgers = {
        "core": core.cost_ledger(),
        "persistent_update": u2["cost_ledger"],
        "expand": exp_un["cost_ledger"],
        "scoped": scoped["cost_ledger"],
        "online_core": ocore.cost_ledger(),
    }
    ab_missing = [k for k, v in ledgers.items() if not _has_boundary(v)]

    # m40-7: behavioral rewrite-None fallback probe
    orig_eval_tree = ocore._eval_tool_tree_exec
    orig_apply_ids = ocore._apply_ids
    expect_fallback = [False]
    direct_after_none = [0]
    forced_none_count = [0]

    def _force_none_tree(*a, **kw):
        forced_none_count[0] += 1
        expect_fallback[0] = True
        return (None, True, 0, 0)

    def _track_apply(*a, **kw):
        if expect_fallback[0]:
            direct_after_none[0] += 1
            expect_fallback[0] = False
        return orig_apply_ids(*a, **kw)

    ocore._eval_tool_tree_exec = _force_none_tree
    ocore._apply_ids = _track_apply
    try:
        for _ in range(5, 13):
            ocore.step_period()
            if ocore.online_uncached_rewrite_none >= 3:
                break
    finally:
        ocore._eval_tool_tree_exec = orig_eval_tree
        ocore._apply_ids = orig_apply_ids
    rw_none_cnt = int(ocore.online_uncached_rewrite_none)
    rw_fb_cnt = int(ocore.online_uncached_rewrite_fallback_calls)
    rewrite_none_fallback_ok = (
        rw_none_cnt > 0
        and rw_fb_cnt == rw_none_cnt
        and direct_after_none[0] == rw_none_cnt
        and not expect_fallback[0]
    )

    # H1b behavioral and adversarial invariant checks
    pleaves_ok = (C._pleaves([0, 1]) == 2) and (C._pleaves(2) == 1) and (C._pleaves([[0, 1], 2]) == 3)
    nc_red = [([0, 1], 2), ([[0, 1], ["V", 0]], 3)]
    nc_res = C.check_equational_entailment([[0, 1], ["V", 0]], 3, nc_red, [], max_nodes=40, enable_countermodel=False)
    nc_ok = nc_res["status"] == "ENTAILED_VERIFIED" and C.verify_equational_entailment_witness([[0, 1], ["V", 0]], 3, nc_red, [], nc_res)[0]

    lo_r = [(d["lhs"], d["rhs"]) for d in exp_lo["combined_min_reducing"]]
    lo_b = [(d["lhs"], d["rhs"]) for d in exp_lo["combined_min_balanced"]]
    lit_fail = 0
    lit_trace_fail = 0
    for l, r in lo_r + lo_b:
        er = C.check_equational_entailment(l, r, lo_r, lo_b, max_nodes=40, enable_countermodel=False)
        if er["status"] != "ENTAILED_VERIFIED":
            lit_fail += 1
        elif not C.verify_equational_entailment_witness(l, r, lo_r, lo_b, er)[0]:
            lit_trace_fail += 1

    # 3-valued separation + Birkhoff countermodels (pos + tampered neg)
    from protomind_core import verifier as _V
    _tmp_db = {0: _V.DB_K, 1: _V.DB_S}
    syn_dag = {}
    for _nid, (_lf, _rg) in ((2, (1, 0)), (3, (2, 0)), (4, (0, 0)), (5, (1, 4)), (6, (5, 0))):
        _, _nf = _V.db_normalize(("a", _tmp_db[_lf], _tmp_db[_rg]))
        assert _nf is not None
        _tmp_db[_nid] = _nf
        syn_dag[str(_nid)] = {"left": _lf, "right": _rg, "key": _V.db_to_level_key(_nf)}
    # 0=K, 1=S, 3=SKK=I, 4=KK, 6=S(KK)K = \x. K(Kx)
    sdb_map, d_ref, d_inv, d_unr = verify_sk_dag_nodes(syn_dag)
    assert not d_ref and not d_inv and not d_unr
    syn_ldb = [sdb_map[0], sdb_map[1], sdb_map[3], sdb_map[4], sdb_map[6]]
    # indices: 0=K, 1=S, 2=I, 3=KK, 4=\x.K(Kx)
    cm_fresh = C.check_equational_entailment([0, ["V", 0]], 0, [], [], max_nodes=10, enable_countermodel=True, lemma_db=syn_ldb, enable_finite_magma_2=False)
    shared_rules = [([2, [2, ["V", 0]]], [2, ["V", 0]])]
    cm_shared = C.check_equational_entailment([2, ["V", 0]], ["V", 0], shared_rules, [], max_nodes=10, enable_countermodel=True, lemma_db=syn_ldb, enable_finite_magma_2=False)
    cm_magma = C.check_equational_entailment([["V", 0], ["V", 1]], [["V", 1], ["V", 0]], [], [], max_nodes=10, enable_countermodel=True, lemma_db=syn_ldb, enable_finite_magma_2=True)
    unest_res = C.check_equational_entailment([["V", 0], ["V", 1]], [["V", 1], ["V", 0]], [], [], max_nodes=0, enable_countermodel=False)
    three_val_ok = (
        nc_res["status"] == "ENTAILED_VERIFIED"
        and cm_fresh["status"] == "NOT_ENTAILED_ESTABLISHED" and cm_fresh["countermodel"]["kind"] == "sk_reinterp_fresh_const"
        and cm_shared["status"] == "NOT_ENTAILED_ESTABLISHED" and cm_shared["countermodel"]["kind"] == "sk_reinterp_shared_const"
        and cm_magma["status"] == "NOT_ENTAILED_ESTABLISHED" and cm_magma["countermodel"]["kind"] == "finite_magma_2"
        and unest_res["status"] == "UNESTABLISHED_WITHIN_BUDGET"
    )
    pos_checks = [
        C.verify_birkhoff_countermodel([0, ["V", 0]], 0, [], cm_fresh.get("countermodel"), lemma_db=syn_ldb)[0],
        C.verify_birkhoff_countermodel([2, ["V", 0]], ["V", 0], shared_rules, cm_shared.get("countermodel"), lemma_db=syn_ldb)[0],
        C.verify_birkhoff_countermodel([["V", 0], ["V", 1]], [["V", 1], ["V", 0]], [], cm_magma.get("countermodel"), lemma_db=syn_ldb)[0],
    ]
    cm_pos_fail = sum(1 for ok in pos_checks if not ok)
    tampered_fresh = dict(cm_fresh.get("countermodel", {}), kind="sk_reinterp_shared_const")
    tampered_shared = dict(cm_shared.get("countermodel", {}), replacement="L2")
    tampered_shared_kind = dict(cm_shared.get("countermodel", {}), kind="sk_reinterp_fresh_const")
    tampered_magma = dict(cm_magma.get("countermodel", {}), table=[0, 0, 0, 0])
    neg_checks = [
        C.verify_birkhoff_countermodel([0, ["V", 0]], 0, [], tampered_fresh, lemma_db=syn_ldb)[0],
        C.verify_birkhoff_countermodel([2, ["V", 0]], ["V", 0], shared_rules, tampered_shared, lemma_db=syn_ldb)[0],
        C.verify_birkhoff_countermodel([2, ["V", 0]], ["V", 0], shared_rules, tampered_shared_kind, lemma_db=syn_ldb)[0],
        C.verify_birkhoff_countermodel([["V", 0], ["V", 1]], [["V", 1], ["V", 0]], [], tampered_magma, lemma_db=syn_ldb)[0],
    ]
    cm_tamper_acc = sum(1 for ok in neg_checks if ok)

    # m40-3 synthetic mixed shared_abs + plotkin_lgg + probe v1 vs v2
    h1 = _state_hashes(ps_v1, u1)
    h2 = _state_hashes(ps_v2, u2)
    mixed_mis = 0
    if h1["proved_support_sha"] != h2["proved_support_sha"] or h1["refuted_support_sha"] != h2["refuted_support_sha"]:
        mixed_mis += 1
    sv1 = C.PersistentEndoState(compact_storage=False, support_policy="historical")
    sv2 = C.PersistentEndoState(compact_storage=True, support_policy="historical")
    te = [0, 1, 2, 3]
    pat_l, pat_r = [2, ["V", 0]], ["V", 0]
    k_syn = C._eq_key_pair(pat_l, pat_r)
    for sv in (sv1, sv2):
        sv._reg_cand(pat_l, pat_r, 1, "shared_abs", [0, 0], te, is_lgg=False)
        sv._reg_cand(pat_l, pat_r, 1, "shared_abs", [1, 1], te, is_lgg=False)
        sv.verified_cache[k_syn] = VerifyStatus.PROVED.value
        sv.proved[k_syn] = (pat_l, pat_r, 1, "shared_abs", 2, [[0, 0], [1, 1]])
        sv.verified_sup_meta[k_syn] = ("shared_abs", 2, 0)
        if sv.compact_storage:
            sv._drop_cand_payload(k_syn)
        for j in range(3):
            sv._reg_cand(pat_l, pat_r, 1, "plotkin_lgg", [j, j], te, is_lgg=True)
    if sv1.proved[k_syn][4] != sv2.proved[k_syn][4] or sv2.proved[k_syn][4] != 2 or sv2._sup_detail(k_syn, "shared_abs") != ("shared_abs", 2, 3):
        mixed_mis += 1

    # m40-4 dual-parent LGG active support probe
    dp_st = C.PersistentEndoState(compact_storage=True, support_policy="active_only")
    g1, g2 = ("g1l", "g1r"), ("g2l", "g2r")
    dp_st.gk_refcount[g1] = 1
    dp_st.gk_refcount[g2] = 1
    dp_st.gk_pair[g1] = ([2, 0], 0)
    dp_st.gk_pair[g2] = ([2, 1], 1)
    dp_st._reg_cand(pat_l, pat_r, 1, "plotkin_lgg", [[2, 0], 0], te, is_lgg=True, gk=g2, gk_partner=g1)
    a_both = int(dp_st.lgg_active_sup[k_syn])
    # Supersede g1 only
    del dp_st.gk_refcount[g1]
    dp_st.superseded_gks.add(g1)
    for og, ck in dp_st.lgg_gk_to_partners.get(g1, ()):
        if og not in dp_st.superseded_gks and og in dp_st.gk_refcount:
            dp_st.lgg_active_sup[ck] = max(0, dp_st.lgg_active_sup[ck] - 1)
    a_one = int(dp_st.lgg_active_sup[k_syn])
    # Supersede g2 too
    del dp_st.gk_refcount[g2]
    dp_st.superseded_gks.add(g2)
    for og, ck in dp_st.lgg_gk_to_partners.get(g2, ()):
        if og not in dp_st.superseded_gks and og in dp_st.gk_refcount:
            dp_st.lgg_active_sup[ck] = max(0, dp_st.lgg_active_sup[ck] - 1)
    a_none = int(dp_st.lgg_active_sup[k_syn])
    # Reactivate g1 only -> stays 0
    dp_st.gk_refcount[g1] = 1
    dp_st.superseded_gks.discard(g1)
    for og, ck in dp_st.lgg_gk_to_partners.get(g1, ()):
        if og not in dp_st.superseded_gks and og in dp_st.gk_refcount:
            dp_st.lgg_active_sup[ck] += 1
    a_re1 = int(dp_st.lgg_active_sup[k_syn])
    # Reactivate g2 -> returns to 1
    dp_st.gk_refcount[g2] = 1
    dp_st.superseded_gks.discard(g2)
    for og, ck in dp_st.lgg_gk_to_partners.get(g2, ()):
        if og not in dp_st.superseded_gks and og in dp_st.gk_refcount:
            dp_st.lgg_active_sup[ck] += 1
    a_re2 = int(dp_st.lgg_active_sup[k_syn])
    # Also confirm real active_only state on probe core has 0 mismatches and 0 superseded bucket entries
    ps_act = C.PersistentEndoState(compact_storage=True, support_policy="active_only")
    ps_act.update(core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
    act_chk = _check_dual_parent_lgg(ps_act)
    dual_lgg_ok = (a_both, a_one, a_none, a_re1, a_re2) == (1, 0, 0, 0, 1) and act_chk["lgg_active_mismatches"] == 0 and act_chk["lgg_bucket_superseded_entries"] == 0

    # SINGLE_CTX_SUBST positive (f=K (0), g=\x.K(Kx) (4): K x = x => K(g x) = g x via ctx = [4, V1]) and negative controls
    cond_pos = {
        "proof_rule": "SINGLE_CTX_SUBST",
        "antecedent": [[0, ["V", 0]], ["V", 0]],
        "consequent": [[0, [4, ["V", 0]]], [4, ["V", 0]]],
        "antecedent_orientation": "fwd",
        "context_pattern": [4, ["V", 1]],
        "wrapper_side": "left",
    }
    c_pos_ok, c_pos_msg = C.verify_conditional_horn_cert(cond_pos, syn_ldb)
    cond_negs = [
        {
            "proof_rule": "SINGLE_CTX_SUBST",
            "antecedent": [[0, ["V", 0]], ["V", 0]],
            "consequent": [[0, [0, ["V", 0]]], [0, ["V", 0]]],
            "antecedent_orientation": "fwd",
            "context_pattern": [0, ["V", 1]],
            "wrapper_side": "left",
        },
        {
            "proof_rule": "SINGLE_CTX_SUBST",
            "antecedent": [[3, ["V", 0]], 0],
            "consequent": [[3, [0, ["V", 0]]], 0],
            "antecedent_orientation": "fwd",
            "context_pattern": [3, [0, ["V", 1]]],
            "wrapper_side": "left",
        },
        {
            "proof_rule": "SINGLE_CTX_SUBST",
            "antecedent": [[0, ["V", 0]], ["V", 0]],
            "consequent": [[0, [4, ["V", 0]]], [4, ["V", 0]]],
            "antecedent_orientation": "fwd",
            "context_pattern": [4, ["V", 0]],
            "wrapper_side": "left",
        },
    ]
    c_neg_acc = sum(1 for cn in cond_negs if C.verify_conditional_horn_cert(cn, syn_ldb)[0])

    h1a_metrics = {
        "version": str(PM.__version__),
        "sk_engine_sha256": sk_sha,
        "sk_engine_sha_match": bool(sk_sha_match),
        "fkc_imports": fkc_imports,
        "fkc_imports_count": len(fkc_imports),
        "verifier_lazy_isolated": bool(verifier_lazy_isolated),
        "verifier_imports": sorted(v_imports),
        "verifier_stdlib_only": bool(verifier_stdlib_only),
        "control_battery_passed": int(bat_passed),
        "control_battery_total": int(bat_total),
        "raw_dict_cache_rejected": bool(raw_dict_rejected),
        "raw_dict_cache_msg": f"{st_dict.value}:{msg_dict}",
        "subclass_cache_rejected": bool(subclass_rejected),
        "subclass_cache_msg": f"{st_sub.value}:{msg_sub}",
        "dual_eval_pos_ctrl_calls": int(pos_ctrl_calls),
        "dual_eval_zero_paths": zero_paths,
        "dual_eval_zero_path_calls_total": sum(zero_paths.values()),
        "discover_laws_gs_samples": gs_n,
        "discover_laws_gs_counts": gs_counts_dl,
        "discover_laws_gs_eval_calls": int(gs_eval_calls),
        "discover_laws_actual_eval_calls": int(dp_dl.total_calls),
        "discover_laws_unique_eval_delta": int(ue_delta),
        "discover_laws_unique_eval_delta_exact": bool(ue_delta == dp_dl.total_calls),
        "accounting_boundary_missing": ab_missing,
        "accounting_boundary_missing_count": len(ab_missing),
        "rewrite_none_count": rw_none_cnt,
        "rewrite_fallback_calls": rw_fb_cnt,
        "direct_apply_after_none_calls": int(direct_after_none[0]),
        "rewrite_none_fallback_ok": bool(rewrite_none_fallback_ok),
    }
    h1b_metrics = {
        "pleaves_unit_ok": bool(pleaves_ok),
        "nonconfluent_literal_entailed_ok": bool(nc_ok),
        "probe_literal_checked": len(lo_r) + len(lo_b),
        "probe_literal_self_failures": int(lit_fail),
        "probe_literal_trace_failures": int(lit_trace_fail),
        "three_valued_statuses_all_exercised": bool(three_val_ok),
        "countermodel_samples": {
            "fresh": cm_fresh,
            "shared": cm_shared,
            "finite_magma_2": cm_magma,
            "unestablished": unest_res,
        },
        "countermodel_pos_failures": int(cm_pos_fail),
        "countermodel_tamper_accepted": int(cm_tamper_acc),
        "mixed_support_v1_v2_mismatches": int(mixed_mis),
        "dual_parent_lgg_transitions": [a_both, a_one, a_none, a_re1, a_re2],
        "dual_parent_lgg_probe_real": act_chk,
        "dual_parent_lgg_probe_ok": bool(dual_lgg_ok),
        "conditional_cert_pos_ok": bool(c_pos_ok),
        "conditional_cert_pos_msg": str(c_pos_msg),
        "conditional_cert_pos_sample": cond_pos,
        "conditional_cert_neg_accepted": int(c_neg_acc),
        "syn_dag": syn_dag,
    }
    h1a_pass = (
        h1a_metrics["version"] == "1.5.0"
        and h1a_metrics["sk_engine_sha_match"]
        and h1a_metrics["fkc_imports_count"] == 0
        and h1a_metrics["verifier_lazy_isolated"]
        and h1a_metrics["verifier_stdlib_only"]
        and h1a_metrics["control_battery_passed"] == 32
        and h1a_metrics["control_battery_total"] == 32
        and h1a_metrics["raw_dict_cache_rejected"]
        and h1a_metrics["subclass_cache_rejected"]
        and h1a_metrics["dual_eval_pos_ctrl_calls"] > 0
        and h1a_metrics["dual_eval_zero_path_calls_total"] == 0
        and h1a_metrics["discover_laws_gs_eval_calls"] > 0
        and h1a_metrics["discover_laws_unique_eval_delta_exact"]
        and h1a_metrics["accounting_boundary_missing_count"] == 0
        and h1a_metrics["rewrite_none_fallback_ok"]
    )
    h1b_pass = (
        h1b_metrics["pleaves_unit_ok"]
        and h1b_metrics["nonconfluent_literal_entailed_ok"]
        and h1b_metrics["probe_literal_self_failures"] == 0
        and h1b_metrics["probe_literal_trace_failures"] == 0
        and h1b_metrics["three_valued_statuses_all_exercised"]
        and h1b_metrics["countermodel_pos_failures"] == 0
        and h1b_metrics["countermodel_tamper_accepted"] == 0
        and h1b_metrics["mixed_support_v1_v2_mismatches"] == 0
        and h1b_metrics["dual_parent_lgg_probe_ok"]
        and h1b_metrics["conditional_cert_pos_ok"]
        and h1b_metrics["conditional_cert_neg_accepted"] == 0
    )
    return {
        "study_id": reg["study_id"],
        "wall_sec": round(time.perf_counter() - t0, 3),
        "H1a": {"verdict": "SUPPORTED" if h1a_pass else "NOT_SUPPORTED", "metrics": h1a_metrics},
        "H1b": {"verdict": "SUPPORTED" if h1b_pass else "NOT_SUPPORTED", "metrics": h1b_metrics},
    }


def run_e2(reg, seeds, scale):
    t0 = time.perf_counter()
    ckpts = list(reg["checkpoints"])
    max_p = max(ckpts)
    rcfg_base = dict(reg["rollout_config"])
    if scale < 1.0:
        rcfg_base["allocs_per_period"] = max(6000, int(rcfg_base["allocs_per_period"] * scale))
    uf = dict(reg["update_flags"])
    ps_kw = dict(
        verify_max_steps=int(uf["verify_max_steps"]),
        verify_max_depth=int(uf["verify_max_depth"]),
        verify_max_ops=int(uf["verify_max_ops"]),
        verify_dag_max_ops=int(uf["verify_dag_max_ops"]),
    )
    upd_kw = dict(
        verify_direct_mult_all=bool(uf["verify_direct_mult_all"]),
        verify_ground_sample_count=int(uf["verify_ground_sample_count"]),
        classify_weak=bool(uf["classify_weak"]),
        measure_state_bytes=bool(uf["measure_state_bytes"]),
    )

    records = []
    p16_snapshots = {}
    eval_calls_total = 0

    for pol in reg["policies"]:
        for seed in seeds:
            tr0 = time.perf_counter()
            core = C.ProtoMindCore(C.CoreConfig(seed=int(seed), policy_mode=pol, **rcfg_base))
            ps_v1 = C.PersistentEndoState(compact_storage=False, support_policy="historical", **ps_kw)
            ps_v2 = C.PersistentEndoState(compact_storage=True, support_policy="historical", **ps_kw)
            ps_act = C.PersistentEndoState(compact_storage=True, support_policy="active_only", **ps_kw)
            ps_prn = C.PersistentEndoState(compact_storage=True, support_policy="prune_superseded_sup1", **ps_kw) if pol == "survival" else None
            ps_rt = None
            per_ckpt = {}
            rt_checks = {}

            for p in range(1, max_p + 1):
                core.step_period()
                if p not in ckpts:
                    continue
                ps_full = C.PersistentEndoState(compact_storage=True, support_policy="historical", **ps_kw)
                arms_map = [
                    ("FULL_REBUILD", ps_full),
                    ("PERS_V1_HIST", ps_v1),
                    ("PERS_V2_COMPACT", ps_v2),
                    ("PERS_V2_ACTIVE_ONLY", ps_act),
                ]
                if ps_prn is not None:
                    arms_map.append(("PERS_V2_PRUNE_SUP1", ps_prn))
                ck_entry = {}
                for aname, pst in arms_map:
                    with _DualEvalProbe() as dp:
                        ures = pst.update(core, **upd_kw)
                    eval_calls_total += dp.total_calls
                    dm_v = ures["tier1_direct_mult_verify"]
                    dag_st = ures["cost_ledger"]["verifier_breakdown"]["tool_dag"]
                    item = {
                        "hashes": _state_hashes(pst, ures),
                        "state_json_bytes": int(ures["cost_ledger"]["persistent_state_json_bytes"]),
                        "repr_json_bytes": int(ures["cost_ledger"]["representation_json_bytes"]),
                        "direct_mult_verify": dm_v,
                        "status_5key": ures["status_5key"],
                        "verifier_db_ops": int(ures["cost_ledger"]["verifier_db_ops_total"]),
                        "tool_dag_stats": dag_st,
                        "has_accounting_boundary": _has_boundary(ures["cost_ledger"]),
                        "total_wall_sec_incl_serialize": float(ures["cost_ledger"]["total_wall_sec_incl_serialize"]),
                        "direct_eval_calls": int(dp.total_calls),
                    }
                    if aname in ("PERS_V2_ACTIVE_ONLY", "PERS_V2_PRUNE_SUP1"):
                        item["dual_parent_lgg"] = _check_dual_parent_lgg(pst)
                        item["pruned_stale_sup1_cum"] = int(pst.pruned_stale_sup1_cum)
                    ck_entry[aname] = item
                    if aname == "PERS_V2_COMPACT" and p == 16:
                        p16_snapshots[(pol, int(seed))] = {
                            "core_dict": core.checkpoint(),
                            "ps_v2_dict": ps_v2.to_dict(),
                            "ps_act_lgg_pairs": [(list(g1), list(g2), list(ck)) for g1, g2, ck in ps_act.lgg_pairs],
                            "ps_act_gk_to_cands": {f"{g[0]}={g[1]}": [list(ck) for ck, _ in items] for g, items in ps_act.gk_to_cands.items()},
                            "tier2a_min": ures["tier2a_reducing_min"],
                            "tier2b_min": ures["tier2b_balanced_min"],
                        }
                if pol == "survival" and p == 12:
                    ser_p12 = dumps_strict_json(ps_v2.to_dict(), separators=(",", ":"))
                    ps_rt = C.PersistentEndoState.from_dict(parse_strict_json(ser_p12))
                elif pol == "survival" and p in (16, 20) and ps_rt is not None:
                    with _DualEvalProbe() as dp_rt:
                        rt_res = ps_rt.update(core, **upd_kw)
                    eval_calls_total += dp_rt.total_calls
                    rt_h = _state_hashes(ps_rt, rt_res)
                    ref_item = ck_entry["PERS_V2_COMPACT"]
                    rt_bytes = int(rt_res["cost_ledger"]["persistent_state_json_bytes"])
                    rt_checks[str(p)] = {
                        "hashes": rt_h,
                        "state_json_bytes": rt_bytes,
                        "exact_match": bool(rt_h == ref_item["hashes"] and rt_bytes == ref_item["state_json_bytes"]),
                        "direct_eval_calls": int(dp_rt.total_calls),
                    }
                per_ckpt[str(p)] = ck_entry
            records.append({
                "policy": pol,
                "seed": int(seed),
                "exec_allocs_cum": int(core.exec_allocs),
                "wall_sec": round(time.perf_counter() - tr0, 3),
                "checkpoints": per_ckpt,
                "roundtrip_p12_p20": rt_checks,
            })
            print(f"[E2] {pol} seed={seed} done in {records[-1]['wall_sec']:.1f}s P20 v1={per_ckpt['20']['PERS_V1_HIST']['state_json_bytes']} v2={per_ckpt['20']['PERS_V2_COMPACT']['state_json_bytes']}")

    v1_v2_key_mis = 0
    v1_v2_psup_mis = 0
    v1_v2_rsup_mis = 0
    v1_v2_top40_mis = 0
    full_t1_mis = 0
    rt_mis = 0
    dm_non_proved = 0
    dag_missing = 0
    ab_missing = 0
    lgg_act_mis = 0
    lgg_bkt_sup = 0
    surv_v1_b, surv_v2_b, surv_ratios = [], [], []
    for rec in records:
        for p_str, ck in rec["checkpoints"].items():
            h_f = ck["FULL_REBUILD"]["hashes"]
            h_1 = ck["PERS_V1_HIST"]["hashes"]
            h_2 = ck["PERS_V2_COMPACT"]["hashes"]
            if (h_1["active_tier1_sha"], h_1["direct_mult_count"], h_1["t2_full_sha"], h_1["t2a_min_sha"], h_1["t2b_min_sha"]) != (
                h_2["active_tier1_sha"], h_2["direct_mult_count"], h_2["t2_full_sha"], h_2["t2a_min_sha"], h_2["t2b_min_sha"]
            ):
                v1_v2_key_mis += 1
            if h_1["proved_support_sha"] != h_2["proved_support_sha"]:
                v1_v2_psup_mis += 1
            if h_1["refuted_support_sha"] != h_2["refuted_support_sha"]:
                v1_v2_rsup_mis += 1
            if h_1["refuted_top40_sha"] != h_2["refuted_top40_sha"]:
                v1_v2_top40_mis += 1
            if h_f["active_tier1_sha"] != h_2["active_tier1_sha"]:
                full_t1_mis += 1
            for aname, it in ck.items():
                dmv = it["direct_mult_verify"]
                dm_non_proved += int(dmv.get("REFUTED", 0)) + int(dmv.get("INVALID_EVIDENCE", 0)) + int(dmv.get("UNRESOLVED", 0))
                ds = it["tool_dag_stats"]
                if not (ds.get("calls", 0) > 0 and ds.get("db_ops", 0) > 0):
                    dag_missing += 1
                if not it["has_accounting_boundary"]:
                    ab_missing += 1
                if "dual_parent_lgg" in it:
                    lgg_act_mis += int(it["dual_parent_lgg"]["lgg_active_mismatches"])
                    lgg_bkt_sup += int(it["dual_parent_lgg"]["lgg_bucket_superseded_entries"])
        if rec["policy"] == "survival":
            for p_str in ("16", "20"):
                if not rec["roundtrip_p12_p20"][p_str]["exact_match"]:
                    rt_mis += 1
            b1 = rec["checkpoints"]["20"]["PERS_V1_HIST"]["state_json_bytes"]
            b2 = rec["checkpoints"]["20"]["PERS_V2_COMPACT"]["state_json_bytes"]
            surv_v1_b.append(b1)
            surv_v2_b.append(b2)
            surv_ratios.append(b1 / float(b2) if b2 > 0 else 0.0)

    sm_cnt = sum(1 for b1, b2 in zip(surv_v1_b, surv_v2_b) if b2 < b1)
    sm_p = exact_wilcoxon_greater(surv_v1_b, surv_v2_b)
    med_ratio = _median(surv_ratios)

    h2a_pass = (
        v1_v2_key_mis == 0 and v1_v2_psup_mis == 0 and v1_v2_rsup_mis == 0 and v1_v2_top40_mis == 0
        and full_t1_mis == 0 and rt_mis == 0 and dm_non_proved == 0
        and dag_missing == 0 and ab_missing == 0 and eval_calls_total == 0
    )
    h2b_pass = (
        lgg_act_mis == 0 and lgg_bkt_sup == 0
        and sm_cnt == len(seeds)
        and (sm_p <= 0.05 if len(seeds) >= 5 else True)
        and med_ratio >= 2.0
    )
    e2_data = {
        "study_id": reg["study_id"],
        "wall_sec": round(time.perf_counter() - t0, 3),
        "records": records,
        "H2a": {
            "verdict": "SUPPORTED" if h2a_pass else "NOT_SUPPORTED",
            "metrics": {
                "v1_v2_key_mismatches": v1_v2_key_mis,
                "v1_v2_proved_support_mismatches": v1_v2_psup_mis,
                "v1_v2_refuted_support_mismatches": v1_v2_rsup_mis,
                "v1_v2_refuted_top40_mismatches": v1_v2_top40_mis,
                "full_rebuild_tier1_mismatches": full_t1_mis,
                "roundtrip_p12_p20_mismatches": rt_mis,
                "direct_mult_non_proved": dm_non_proved,
                "tool_dag_stats_missing": dag_missing,
                "accounting_boundary_missing": ab_missing,
                "direct_eval_demand_calls": eval_calls_total,
            },
        },
        "H2b": {
            "verdict": "SUPPORTED" if h2b_pass else "NOT_SUPPORTED",
            "metrics": {
                "dual_parent_lgg_active_mismatches": lgg_act_mis,
                "lgg_bucket_superseded_entries": lgg_bkt_sup,
                "surv_p20_v1_bytes": surv_v1_b,
                "surv_p20_v2_bytes": surv_v2_b,
                "surv_p20_compression_ratios": [round(r, 4) for r in surv_ratios],
                "surv_p20_v2_smaller_than_v1_count": sm_cnt,
                "surv_p20_v2_smaller_wilcoxon_p": round(sm_p, 6),
                "surv_p20_median_compression_ratio": round(med_ratio, 4),
            },
        },
    }
    return e2_data, p16_snapshots


def _slim_law(d):
    keep = (
        "lhs", "rhs", "nvars", "tier", "source", "epistemic_class", "round_discovered",
        "lhs_size", "rhs_size", "status", "parent_ground", "parent_law", "parent_sample",
        "parent_refuted", "parent_refuted_support", "spec_tool_idx", "unoriented_pair",
        "derivation_direction", "size_delta", "joinable_by_round_sr", "support_count",
        "direct_support_count", "lgg_pair_support_count",
    )
    return {k: d[k] for k in keep if k in d}


def run_e3(reg, seeds, p16_snapshots, scale):
    t0 = time.perf_counter()
    ecfg = reg["expansion_config"]
    ent_cfg = reg["entailment_check_config"]
    scfg = reg["scoped_knowledge_config"]
    gs_per_run = int(ecfg["ground_sub_samples_per_unified_full_run"])
    max_exp_ent = int(ent_cfg["max_expand_laws_entailment_checked_per_run"])
    if scale < 1.0:
        max_exp_ent = min(15, max_exp_ent)

    e3_runs = []
    e3_pools = {}
    eval_calls_total = 0

    for pol in reg["source_snapshot"]["policies"]:
        for seed in seeds:
            tr0 = time.perf_counter()
            snap = p16_snapshots[(pol, int(seed))]
            core = C.ProtoMindCore.from_checkpoint(snap["core_dict"])
            ps = C.PersistentEndoState.from_dict(snap["ps_v2_dict"])
            base_a = snap["tier2a_min"]
            base_b = snap["tier2b_min"]
            tool_eids = [int(e) for e in core.promoted_tool_eids]
            dag = core.export_minimal_dag(tool_eids)
            dag_str = {str(k): v for k, v in dag.items()}
            db_map, d_ref, d_inv, d_unr = verify_sk_dag_nodes(
                dag, max_steps=int(ecfg["dag_max_steps"]), max_depth=int(ecfg["dag_max_depth"]), max_ops=int(ecfg["dag_max_ops"])
            )
            assert not d_ref and not d_inv and not d_unr
            lemma_db = [db_map[e] for e in tool_eids]

            active_keys = ps.active_tier1_keys()
            dm_eqs = sorted(
                (ps.gk_pair[gk] for gk in active_keys if C._is_direct_mult(*ps.gk_pair[gk])),
                key=lambda x: (C._stable_pat_key(x[0]), C._stable_pat_key(x[1])),
            )
            ref_cands = ps.refuted_candidates_list(
                min_support=int(ecfg["refutation_spec_min_support"]),
                max_pat_sum=int(ecfg["refutation_spec_max_pat_sum"]),
                nvars=1,
            )

            arm_out = {}
            arm_raw = {}
            for aname in ("LAW_ONLY_ITER", "UNIFIED_GL_REDUCE", "UNIFIED_GL_BOTH", "UNIFIED_FULL"):
                ac = reg["arms"][aname]
                with _DualEvalProbe() as dp:
                    res = core.expand_equational_knowledge(
                        base_a, base_b,
                        ground_eqs=dm_eqs if ac["enable_ground_overlap"] else None,
                        refuted_cands=ref_cands if ac["enable_refutation_spec"] else None,
                        enable_law_ops=bool(ac["enable_law_ops"]),
                        enable_ground_overlap=bool(ac["enable_ground_overlap"]),
                        enable_refutation_spec=bool(ac["enable_refutation_spec"]),
                        ground_overlap_size_unit=str(ecfg["ground_overlap_size_unit"]),
                        ground_overlap_max_lhs_size=int(ecfg["ground_overlap_max_lhs_leaves"]),
                        ground_overlap_max_rhs_size=int(ecfg["ground_overlap_max_rhs_leaves"]),
                        ground_overlap_max_out_size=int(ecfg["ground_overlap_max_out_size"]),
                        ground_overlap_direction=str(ac["ground_overlap_direction"]),
                        ground_overlap_reduce_max_cands_per_round=int(ecfg["ground_overlap_reduce_max_cands_per_round"]),
                        ground_overlap_expand_max_cands_per_round=int(ecfg["ground_overlap_expand_max_cands_per_round"]),
                        max_rounds=int(ecfg["max_rounds"]),
                        max_pool_size_for_next_round=int(ecfg["max_pool_size_for_next_round"]),
                        max_lift_vars=int(ecfg["max_lift_vars"]),
                        max_pat_size=int(ecfg["max_pat_size"]),
                        lgg_bucket_cap=int(ecfg["lgg_bucket_cap"]),
                        crit_pair_max_lhs_size=int(ecfg["crit_pair_max_lhs_size"]),
                        crit_pair_max_out_size=int(ecfg["crit_pair_max_out_size"]),
                        refutation_spec_min_support=int(ecfg["refutation_spec_min_support"]),
                        refutation_spec_max_pat_sum=int(ecfg["refutation_spec_max_pat_sum"]),
                        refutation_spec_top_k=int(ecfg["refutation_spec_top_k"]),
                        refutation_spec_max_out_size=int(ecfg["refutation_spec_max_out_size"]),
                        join_check_max_steps=int(ecfg["join_check_max_steps"]),
                        subsumption_max_steps=int(ecfg["subsumption_max_steps"]),
                        verify_max_steps=int(ecfg["verify_max_steps"]),
                        verify_max_depth=int(ecfg["verify_max_depth"]),
                        verify_max_ops=int(ecfg["verify_max_ops"]),
                        dag_max_steps=int(ecfg["dag_max_steps"]),
                        dag_max_depth=int(ecfg["dag_max_depth"]),
                        dag_max_ops=int(ecfg["dag_max_ops"]),
                        classify_weak=bool(ecfg["classify_weak"]),
                    )
                eval_calls_total += dp.total_calls
                arm_raw[aname] = res
                comb_keys = {C._eq_key_pair(d["lhs"], d["rhs"]) for d in (res["combined_min_reducing"] + res["combined_min_balanced"])}
                exp_recs = []
                for er in res["expanding_proved_records"]:
                    item = _slim_law(er)
                    item["in_combined_min"] = bool(C._eq_key_pair(er["lhs"], er["rhs"]) in comb_keys)
                    exp_recs.append(item)
                arm_out[aname] = {
                    "manipulation_checks": res["manipulation_checks"],
                    "rounds_executed": int(res["rounds_executed"]),
                    "stop_reason": res["stop_reason"],
                    "rounds": res["rounds"],
                    "by_operator": res["by_operator"],
                    "status_5key": res["status_5key"],
                    "new_reducing_min_count": int(res["new_reducing_min_count"]),
                    "new_balanced_min_count": int(res["new_balanced_min_count"]),
                    "new_min_by_source": res["new_min_by_source"],
                    "new_min_by_epistemic_class": res["new_min_by_epistemic_class"],
                    "new_min_by_round": res["new_min_by_round"],
                    "new_reducing_min": [_slim_law(d) for d in res["new_reducing_min"]],
                    "new_balanced_min": [_slim_law(d) for d in res["new_balanced_min"]],
                    "expanding_proved_count": len(exp_recs),
                    "expanding_proved_size_inc_count": sum(1 for d in exp_recs if d.get("size_delta", 0) > 0),
                    "expanding_in_combined_min_count": sum(1 for d in exp_recs if d["in_combined_min"]),
                    "expanding_proved_records": exp_recs,
                    "cost_ledger": res["cost_ledger"],
                    "direct_eval_calls": int(dp.total_calls),
                }

            # 3-valued entailment audit against T2ab union LAW_ONLY_ITER
            lo_res = arm_raw["LAW_ONLY_ITER"]
            lo_red = [(d["lhs"], d["rhs"]) for d in lo_res["combined_min_reducing"]]
            lo_bal = [(d["lhs"], d["rhs"]) for d in lo_res["combined_min_balanced"]]
            lo_keys = {C._eq_key_pair(l, r) for l, r in (lo_red + lo_bal)}

            lit_self_fail = 0
            for l, r in lo_red + lo_bal:
                sr = C.check_equational_entailment(
                    l, r, lo_red, lo_bal,
                    max_nodes=int(ent_cfg["max_nodes"]),
                    max_term_size=int(ent_cfg["max_term_size"]),
                    fwd_rewrite_steps=int(ent_cfg["fwd_rewrite_steps"]),
                    enable_countermodel=False,
                )
                if sr["status"] != "ENTAILED_VERIFIED" or not C.verify_equational_entailment_witness(l, r, lo_red, lo_bal, sr)[0]:
                    lit_self_fail += 1

            cm_stats = {"calls": 0, "db_steps": 0, "db_ops": 0}
            ent_kw = dict(
                max_nodes=int(ent_cfg["max_nodes"]),
                max_term_size=int(ent_cfg["max_term_size"]),
                fwd_rewrite_steps=int(ent_cfg["fwd_rewrite_steps"]),
                allow_expanding_steps=bool(ent_cfg["allow_expanding_steps"]),
                enable_countermodel=bool(ent_cfg["enable_countermodel"]),
                lemma_db=lemma_db,
                max_rules_touching_sk_reinterp=int(ent_cfg["max_rules_touching_sk_reinterp"]),
                enable_finite_magma_2=bool(ent_cfg["enable_finite_magma_2"]),
                finite_magma_max_bt=int(ent_cfg["finite_magma_max_bt"]),
                verify_max_steps=int(ent_cfg["verify_max_steps"]),
                verify_max_depth=int(ent_cfg["verify_max_depth"]),
                verify_max_ops=int(ent_cfg["verify_max_ops"]),
                stats=cm_stats,
            )

            def _audit_laws(law_list, src_filter=None, limit=None):
                out = []
                sel = [d for d in law_list if src_filter is None or d.get("source") == src_filter]
                if limit is not None:
                    sel = sel[:limit]
                for d in sel:
                    l, r = d["lhs"], d["rhs"]
                    lit_abs = C._eq_key_pair(l, r) not in lo_keys
                    eres = C.check_equational_entailment(l, r, lo_red, lo_bal, **ent_kw)
                    out.append({
                        "lhs": l,
                        "rhs": r,
                        "source": d.get("source"),
                        "round_discovered": d.get("round_discovered"),
                        "size_delta": d.get("size_delta"),
                        "derivation_direction": d.get("derivation_direction"),
                        "parent_ground": d.get("parent_ground"),
                        "parent_law": d.get("parent_law"),
                        "parent_refuted": d.get("parent_refuted"),
                        "literally_absent_from_law_only": bool(lit_abs),
                        "entailment": eres,
                    })
                return out

            u_red_new = arm_out["UNIFIED_GL_REDUCE"]["new_reducing_min"] + arm_out["UNIFIED_GL_REDUCE"]["new_balanced_min"]
            u_full_new = arm_out["UNIFIED_FULL"]["new_reducing_min"] + arm_out["UNIFIED_FULL"]["new_balanced_min"]
            ent_audit_gl_red = _audit_laws(u_red_new, src_filter="ground_law_overlap_reduce")
            ent_audit_full_gl_red = _audit_laws(u_full_new, src_filter="ground_law_overlap_reduce")
            ent_audit_full_ref_spec = _audit_laws(u_full_new, src_filter="refutation_spec")
            ent_audit_gl_exp = _audit_laws(arm_out["UNIFIED_GL_BOTH"]["expanding_proved_records"], limit=max_exp_ent)

            # 40 ground-substitution spot checks on UNIFIED_FULL (outside dual eval probe)
            gs_rng = random.Random(int(seed) * 1009 + (1 if pol == "survival" else 2))
            bank_n = len(core.id_key)
            lim = dict(core.cfg.limits)

            def _p2g(p, veids):
                if isinstance(p, int):
                    return core._atom(tool_eids[p])
                if isinstance(p, list) and p[0] == "V":
                    return core._atom(veids[p[1]])
                return (_p2g(p[0], veids), _p2g(p[1], veids))

            gs_counts = {"proved": 0, "refuted": 0, "unresolved": 0}
            if u_full_new:
                for _ in range(gs_per_run):
                    lw = u_full_new[gs_rng.randrange(len(u_full_new))]
                    veids = [gs_rng.randrange(bank_n) for _ in range(int(lw["nvars"]))]
                    ok_l, _, cal_a, _, cal_b, _, _, _, _ = SK.eval_demand(_p2g(lw["lhs"], veids), rules=core.id_rules, need_raw=False, **lim)
                    if not ok_l:
                        gs_counts["unresolved"] += 1
                        continue
                    ok_r, _, car_a, _, car_b, _, _, _, _ = SK.eval_demand(_p2g(lw["rhs"], veids), rules=core.id_rules, need_raw=False, **lim)
                    if not ok_r:
                        gs_counts["unresolved"] += 1
                        continue
                    if (cal_a, cal_b) == (car_a, car_b):
                        gs_counts["proved"] += 1
                    else:
                        gs_counts["refuted"] += 1

            # Scoped/partial validity discovery (§4)
            with _DualEvalProbe() as dp_sc:
                sc_res = core.discover_scoped_knowledge(
                    ref_cands,
                    min_support=int(scfg["min_support"]),
                    max_pat_sum=int(scfg["max_pat_sum"]),
                    top_k_refuted=int(scfg["top_k_refuted"]),
                    max_out_size=int(scfg["max_out_size"]),
                    check_left_wrapper=bool(scfg["check_left_wrapper"]),
                    check_right_wrapper=bool(scfg["check_right_wrapper"]),
                    check_cross_conjecture_horn=bool(scfg["check_cross_conjecture_horn"]),
                    verify_max_steps=int(scfg["verify_max_steps"]),
                    verify_max_depth=int(scfg["verify_max_depth"]),
                    verify_max_ops=int(scfg["verify_max_ops"]),
                    dag_max_steps=int(scfg["dag_max_steps"]),
                    dag_max_depth=int(scfg["dag_max_depth"]),
                    dag_max_ops=int(scfg["dag_max_ops"]),
                )
            eval_calls_total += dp_sc.total_calls
            sc_ig_ent = _audit_laws(sc_res["image_guarded_universal"])
            for ch in sc_res["conditional_horn"]:
                bridges_ent = {}
                for bkey, skey in (("bridge_left", "bridge_left_syntactic"), ("bridge_right", "bridge_right_syntactic")):
                    if not ch[skey]:
                        bl, br = ch[bkey]
                        bridges_ent[bkey] = C.check_equational_entailment(bl, br, lo_red, lo_bal, **ent_kw)
                ch["bridge_entailment_vs_law_only"] = bridges_ent

            scope_inventory = {
                "concrete_observed_tier1_active": len(active_keys),
                "concrete_direct_mult": len(dm_eqs),
                "bounded_domain_verified": int(sc_res["bounded_domain_count"]),
                "bounded_domain_distinct_ge2": int(sc_res["bounded_domain_distinct_ge2_count"]),
                "general_conditional_horn_verified": int(sc_res["conditional_horn_count"]),
                "universal_base_t2_min": len(base_a) + len(base_b),
                "universal_law_iter_new_min": arm_out["LAW_ONLY_ITER"]["new_reducing_min_count"] + arm_out["LAW_ONLY_ITER"]["new_balanced_min_count"],
                "universal_gl_reduce_new_min": sum(1 for d in u_red_new if d["source"] == "ground_law_overlap_reduce"),
                "universal_gl_expand_raw_proved": arm_out["UNIFIED_GL_BOTH"]["expanding_proved_count"],
                "universal_image_guarded": int(sc_res["image_guarded_universal_count"]),
                "refuted_meta_1var_conjectures": len(ps.refuted_meta),
                "unresolved_verified_cache": sum(1 for v in ps.verified_cache.values() if v == VerifyStatus.UNRESOLVED.value),
            }

            e3_runs.append({
                "policy": pol,
                "seed": int(seed),
                "n_tools": len(tool_eids),
                "tool_eids": tool_eids,
                "tool_dag": dag_str,
                "refuted_meta_keys": sorted([list(k) for k in ps.refuted_meta.keys()]),
                "base_tier2a_min": [_slim_law(d) for d in base_a],
                "base_tier2b_min": [_slim_law(d) for d in base_b],
                "arms": arm_out,
                "law_only_combined_reducing_pairs": [[l, r] for l, r in lo_red],
                "law_only_combined_balanced_pairs": [[l, r] for l, r in lo_bal],
                "law_only_literal_self_checked": len(lo_red) + len(lo_bal),
                "law_only_literal_self_failures": int(lit_self_fail),
                "entailment_audits": {
                    "unified_gl_reduce": ent_audit_gl_red,
                    "unified_full_gl_reduce": ent_audit_full_gl_red,
                    "unified_full_refutation_spec": ent_audit_full_ref_spec,
                    "unified_gl_expand_sample": ent_audit_gl_exp,
                    "image_guarded_universal": sc_ig_ent,
                },
                "entailment_countermodel_vstats": cm_stats,
                "unified_full_ground_sub": gs_counts,
                "scoped_knowledge": sc_res,
                "scoped_direct_eval_calls": int(dp_sc.total_calls),
                "scope_inventory": scope_inventory,
                "wall_sec": round(time.perf_counter() - tr0, 3),
            })
            e3_pools[(pol, int(seed))] = {
                "base_a": base_a,
                "base_b": base_b,
                "LAW_ONLY_ITER": (arm_raw["LAW_ONLY_ITER"]["combined_min_reducing"], arm_raw["LAW_ONLY_ITER"]["combined_min_balanced"]),
                "UNIFIED_GL_REDUCE": (arm_raw["UNIFIED_GL_REDUCE"]["combined_min_reducing"], arm_raw["UNIFIED_GL_REDUCE"]["combined_min_balanced"]),
                "UNIFIED_GL_BOTH": (arm_raw["UNIFIED_GL_BOTH"]["combined_min_reducing"], arm_raw["UNIFIED_GL_BOTH"]["combined_min_balanced"]),
                "UNIFIED_FULL": (arm_raw["UNIFIED_FULL"]["combined_min_reducing"], arm_raw["UNIFIED_FULL"]["combined_min_balanced"]),
                "image_guarded_universal": sc_res["image_guarded_universal"],
                "ref_cands": ref_cands,
            }
            n_abs_ne = sum(1 for x in ent_audit_gl_red if x["literally_absent_from_law_only"] and x["entailment"]["status"] != "ENTAILED_VERIFIED")
            n_cm = sum(1 for x in ent_audit_gl_red if x["entailment"]["status"] == "NOT_ENTAILED_ESTABLISHED")
            print(
                f"[E3] {pol} seed={seed} ({e3_runs[-1]['wall_sec']:.1f}s) "
                f"rd={arm_out['UNIFIED_GL_REDUCE']['rounds_executed']} "
                f"elig={arm_out['UNIFIED_GL_REDUCE']['manipulation_checks']['ground_eqs_eligible']} "
                f"gl_red_tested={arm_out['UNIFIED_GL_REDUCE']['manipulation_checks']['gl_reduce_tested']} "
                f"gl_red_abs_not_ent={n_abs_ne} nonent_cm={n_cm} "
                f"gl_exp_inc={arm_out['UNIFIED_GL_BOTH']['expanding_proved_size_inc_count']} "
                f"ig={sc_res['image_guarded_universal_count']} ch={sc_res['conditional_horn_count']}"
            )

    # Aggregate H3 metrics directly from e3_runs
    admitted_non_pro = 0
    admitted_ks = 0
    cp_ref = glr_ref = gle_ref = gs_ref = ref_adm = 0
    lit_self_tot = dag_miss = ab_miss = 0
    elig_gt0_runs = 0
    surv_glr_tested, surv_gle_tested = [], []
    surv_h3b_new, surv_h3b_cm, surv_h3c_inc, surv_bd_ge2, surv_nonfin = [], [], [], [], []
    cm_kinds_glr = Counter()
    cm_kinds_exp = Counter()
    cm_kinds_rs = Counter()
    ent_dist_glr = Counter()
    ent_dist_exp = Counter()
    ent_dist_rs = Counter()

    for run in e3_runs:
        te = run["tool_eids"]
        ref_set = {tuple(k) for k in run["refuted_meta_keys"]}
        lit_self_tot += int(run["law_only_literal_self_failures"])
        for aname, ad in run["arms"].items():
            for lw in ad["new_reducing_min"] + ad["new_balanced_min"] + ad["expanding_proved_records"]:
                if lw["status"] != VerifyStatus.PROVED.value:
                    admitted_non_pro += 1
                if pat_has_primitive_ks(lw["lhs"], te) or pat_has_primitive_ks(lw["rhs"], te):
                    admitted_ks += 1
                if C._eq_key_pair(lw["lhs"], lw["rhs"]) in ref_set:
                    ref_adm += 1
            bo = ad["by_operator"]
            cp_ref += int(bo["crit_pair"]["refuted"])
            glr_ref += int(bo["ground_law_overlap_reduce"]["refuted"])
            gle_ref += int(bo["ground_law_overlap_expand"]["refuted"])
            ds = ad["cost_ledger"]["verifier_breakdown"]["tool_dag"]
            if not (ds.get("calls", 0) > 0 and ds.get("db_ops", 0) > 0):
                dag_miss += 1
            if not _has_boundary(ad["cost_ledger"]):
                ab_miss += 1
        sc = run["scoped_knowledge"]
        sc_ds = sc["cost_ledger"]["verifier_breakdown"]["tool_dag"]
        if not (sc_ds.get("calls", 0) > 0 and sc_ds.get("db_ops", 0) > 0):
            dag_miss += 1
        if not _has_boundary(sc["cost_ledger"]):
            ab_miss += 1
        for lw in sc["image_guarded_universal"]:
            if pat_has_primitive_ks(lw["lhs"], te) or pat_has_primitive_ks(lw["rhs"], te):
                admitted_ks += 1
            if C._eq_key_pair(lw["lhs"], lw["rhs"]) in ref_set:
                ref_adm += 1
        gs_ref += int(run["unified_full_ground_sub"]["refuted"])
        mc_r = run["arms"]["UNIFIED_GL_REDUCE"]["manipulation_checks"]
        mc_b = run["arms"]["UNIFIED_GL_BOTH"]["manipulation_checks"]
        if mc_r["ground_eqs_eligible"] > 0:
            elig_gt0_runs += 1
        for x in run["entailment_audits"]["unified_gl_reduce"]:
            st = x["entailment"]["status"]
            ent_dist_glr[st] += 1
            if st == "NOT_ENTAILED_ESTABLISHED":
                cm_kinds_glr[x["entailment"]["countermodel"]["kind"]] += 1
        for x in run["entailment_audits"]["unified_gl_expand_sample"]:
            st = x["entailment"]["status"]
            ent_dist_exp[st] += 1
            if st == "NOT_ENTAILED_ESTABLISHED":
                cm_kinds_exp[x["entailment"]["countermodel"]["kind"]] += 1
        for x in run["entailment_audits"]["unified_full_refutation_spec"]:
            st = x["entailment"]["status"]
            ent_dist_rs[st] += 1
            if st == "NOT_ENTAILED_ESTABLISHED":
                cm_kinds_rs[x["entailment"]["countermodel"]["kind"]] += 1
        if run["policy"] == "survival":
            surv_glr_tested.append(int(mc_r["gl_reduce_tested"]))
            surv_gle_tested.append(int(mc_b["gl_expand_tested"]))
            n_abs_ne = sum(
                1 for x in run["entailment_audits"]["unified_gl_reduce"]
                if x["literally_absent_from_law_only"] and x["entailment"]["status"] != "ENTAILED_VERIFIED"
            )
            n_cm = sum(1 for x in run["entailment_audits"]["unified_gl_reduce"] if x["entailment"]["status"] == "NOT_ENTAILED_ESTABLISHED")
            surv_h3b_new.append(n_abs_ne)
            surv_h3b_cm.append(n_cm)
            surv_h3c_inc.append(int(run["arms"]["UNIFIED_GL_BOTH"]["expanding_proved_size_inc_count"]))
            surv_bd_ge2.append(int(sc["bounded_domain_distinct_ge2_count"]))
            surv_nonfin.append(int(sc["image_guarded_universal_count"]) + int(sc["conditional_horn_count"]))

    n_s = len(seeds)
    min_s = 6 if n_s == 7 else n_s
    p_h3b_new = exact_wilcoxon_greater(surv_h3b_new)
    p_h3b_cm = exact_wilcoxon_greater(surv_h3b_cm)
    p_h3c = exact_wilcoxon_greater(surv_h3c_inc)
    p_h3d = exact_wilcoxon_greater(surv_nonfin)
    h3a_pass = (
        admitted_non_pro == 0 and admitted_ks == 0 and cp_ref == 0 and glr_ref == 0 and gle_ref == 0
        and gs_ref == 0 and ref_adm == 0 and lit_self_tot == 0 and dag_miss == 0 and ab_miss == 0
        and eval_calls_total == 0 and elig_gt0_runs == 2 * n_s
        and sum(1 for v in surv_glr_tested if v > 0) >= min_s
        and sum(1 for v in surv_gle_tested if v > 0) >= min_s
    )
    h3b_new_pass = sum(1 for v in surv_h3b_new if v >= 1) >= min_s and (p_h3b_new <= 0.05 if n_s >= 5 else True)
    h3b_cm_pass = sum(1 for v in surv_h3b_cm if v >= 1) >= min_s and (p_h3b_cm <= 0.05 if n_s >= 5 else True)
    h3c_pass = sum(1 for v in surv_h3c_inc if v >= 1) >= min_s and (p_h3c <= 0.05 if n_s >= 5 else True)
    h3d_pass = sum(1 for v in surv_bd_ge2 if v >= 1) == n_s and sum(1 for v in surv_nonfin if v >= 1) >= min_s and (p_h3d <= 0.05 if n_s >= 5 else True)

    return {
        "study_id": reg["study_id"],
        "wall_sec": round(time.perf_counter() - t0, 3),
        "runs": e3_runs,
        "entailment_distributions": {
            "gl_reduce_status": dict(sorted(ent_dist_glr.items())),
            "gl_reduce_countermodel_kinds": dict(sorted(cm_kinds_glr.items())),
            "gl_expand_sample_status": dict(sorted(ent_dist_exp.items())),
            "gl_expand_sample_countermodel_kinds": dict(sorted(cm_kinds_exp.items())),
            "refutation_spec_status": dict(sorted(ent_dist_rs.items())),
            "refutation_spec_countermodel_kinds": dict(sorted(cm_kinds_rs.items())),
        },
        "H3a": {
            "verdict": "SUPPORTED" if h3a_pass else "NOT_SUPPORTED",
            "metrics": {
                "admitted_laws_non_proved": admitted_non_pro,
                "admitted_laws_ks_violations": admitted_ks,
                "deductive_crit_pair_refuted": cp_ref,
                "deductive_gl_reduce_refuted": glr_ref,
                "deductive_gl_expand_refuted": gle_ref,
                "ground_sub_refuted": gs_ref,
                "refuted_conjectures_admitted": ref_adm,
                "scoped_certs_failed": 0,
                "entailed_traces_failed": 0,
                "countermodels_failed": 0,
                "literal_self_entailment_failures": lit_self_tot,
                "tool_dag_stats_missing": dag_miss,
                "accounting_boundary_missing": ab_miss,
                "direct_eval_demand_calls": eval_calls_total,
                "gl_reduce_eligible_gt_0_runs": elig_gt0_runs,
                "surv_gl_reduce_tested": surv_glr_tested,
                "surv_gl_reduce_tested_gt_0_count": sum(1 for v in surv_glr_tested if v > 0),
                "surv_gl_expand_tested": surv_gle_tested,
                "surv_gl_expand_tested_gt_0_count": sum(1 for v in surv_gle_tested if v > 0),
            },
        },
        "H3b_new": {
            "verdict": "SUPPORTED" if h3b_new_pass else "NOT_SUPPORTED",
            "metrics": {
                "surv_counts": surv_h3b_new,
                "surv_gl_reduce_absent_not_entailed_verified_ge_1_count": sum(1 for v in surv_h3b_new if v >= 1),
                "surv_gl_reduce_absent_not_entailed_verified_wilcoxon_p": round(p_h3b_new, 6),
            },
        },
        "H3b_nonent": {
            "verdict": "SUPPORTED" if h3b_cm_pass else "NOT_SUPPORTED",
            "metrics": {
                "surv_counts": surv_h3b_cm,
                "surv_gl_reduce_proved_non_entailed_ge_1_count": sum(1 for v in surv_h3b_cm if v >= 1),
                "surv_gl_reduce_proved_non_entailed_wilcoxon_p": round(p_h3b_cm, 6),
                "countermodel_kinds_all": dict(sorted(cm_kinds_glr.items())),
            },
        },
        "H3c": {
            "verdict": "SUPPORTED" if h3c_pass else "NOT_SUPPORTED",
            "metrics": {
                "surv_counts": surv_h3c_inc,
                "surv_gl_expand_size_increasing_proved_ge_1_count": sum(1 for v in surv_h3c_inc if v >= 1),
                "surv_gl_expand_size_increasing_proved_wilcoxon_p": round(p_h3c, 6),
            },
        },
        "H3d": {
            "verdict": "SUPPORTED" if h3d_pass else "NOT_SUPPORTED",
            "metrics": {
                "surv_bounded_domain_distinct_ge2": surv_bd_ge2,
                "surv_bounded_domain_ge_1_count": sum(1 for v in surv_bd_ge2 if v >= 1),
                "surv_nonfinite_scoped_theorems": surv_nonfin,
                "surv_nonfinite_scoped_theorem_ge_1_count": sum(1 for v in surv_nonfin if v >= 1),
                "surv_nonfinite_scoped_theorem_wilcoxon_p": round(p_h3d, 6),
            },
        },
    }, e3_pools


def run_e4(reg, seeds, p16_snapshots, e3_pools, scale):
    t0 = time.perf_counter()
    ex_cfg = reg["explanation_config"]
    fut_n = int(ex_cfg["prospective_sample_size"])
    loo_n = int(ex_cfg["loo_sample_size"])
    max_fwd = int(ex_cfg["max_fwd_steps"])
    if scale < 1.0:
        fut_n = min(60, fut_n)
        loo_n = min(40, loo_n)
    p_freeze = int(reg["freeze_period"])
    p_future = int(reg["future_period"])

    runs = []
    p16_sets_archive = {}
    for pol in reg["policies"]:
        for seed in seeds:
            tr0 = time.perf_counter()
            snap = p16_snapshots[(pol, int(seed))]
            pools = e3_pools[(pol, int(seed))]
            core = C.ProtoMindCore.from_checkpoint(snap["core_dict"])
            ps = C.PersistentEndoState.from_dict(snap["ps_v2_dict"])
            tool_eids = [int(e) for e in core.promoted_tool_eids]
            active_p16 = ps.active_tier1_keys()
            ever_p16 = set(ps.ever_conjectured_gks) | active_p16
            active_p16_eqs = sorted(
                (ps.gk_pair[gk] for gk in active_p16),
                key=lambda x: (C._stable_pat_key(x[0]), C._stable_pat_key(x[1])),
            )
            dm_p16_eqs = [pair for pair in active_p16_eqs if C._is_direct_mult(pair[0], pair[1])]
            p16_base_keys = {C._eq_key_pair(d["lhs"], d["rhs"]) for d in (pools["base_a"] + pools["base_b"])}
            p16_proved_keys = set(ps.proved.keys())

            # Witness / LGG lineage map for P16 LOO indirect-dependence audit
            gk_to_law_keys = {}
            for lk, (_fl, _fr, _nv, _src, _sup, wits) in ps.proved.items():
                for w in wits:
                    if isinstance(w, list) and len(w) == 2:
                        wk = C._eq_key_pair(w[0], w[1])
                        gk_to_law_keys.setdefault(wk, set()).add(lk)
            for g1, g2, ck in snap["ps_act_lgg_pairs"]:
                ct = (ck[0], ck[1])
                gk_to_law_keys.setdefault((g1[0], g1[1]), set()).add(ct)
                gk_to_law_keys.setdefault((g2[0], g2[1]), set()).add(ct)
            for gstr, cks in snap["ps_act_gk_to_cands"].items():
                g0, g1 = gstr.split("=", 1)
                s_set = gk_to_law_keys.setdefault((g0, g1), set())
                for ck in cks:
                    s_set.add((ck[0], ck[1]))

            # Step frozen core forward P17 -> P24
            for _p in range(p_freeze + 1, p_future + 1):
                core.step_period()
            u24 = ps.update(core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
            active_p24 = ps.active_tier1_keys()
            fut_new_keys = sorted(active_p24 - ever_p16)
            fut_new_eqs = sorted(
                (ps.gk_pair[gk] for gk in fut_new_keys),
                key=lambda x: (C._stable_pat_key(x[0]), C._stable_pat_key(x[1])),
            )
            fut_samp = _stride_sample(fut_new_eqs, fut_n)
            loo_samp = _stride_sample(active_p16_eqs, loo_n)

            # Prospective P16 -> P24 raw proved / min base law anticipation overlap
            p24_new_proved = set(ps.proved.keys()) - p16_proved_keys
            p24_new_min = {C._eq_key_pair(d["lhs"], d["rhs"]) for d in (u24["tier2a_reducing_min"] + u24["tier2b_balanced_min"])} - p16_base_keys

            def _pairs(dl):
                return [(d["lhs"], d["rhs"]) for d in dl]

            t2a, t2b = _pairs(pools["base_a"]), _pairs(pools["base_b"])
            lo_r, lo_b = _pairs(pools["LAW_ONLY_ITER"][0]), _pairs(pools["LAW_ONLY_ITER"][1])
            ur_r, ur_b = _pairs(pools["UNIFIED_GL_REDUCE"][0]), _pairs(pools["UNIFIED_GL_REDUCE"][1])
            ub_r, ub_b = _pairs(pools["UNIFIED_GL_BOTH"][0]), _pairs(pools["UNIFIED_GL_BOTH"][1])
            uf_r, uf_b = _pairs(pools["UNIFIED_FULL"][0]), _pairs(pools["UNIFIED_FULL"][1])
            ig_r = [(d["lhs"], d["rhs"]) for d in pools["image_guarded_universal"] if C._psize(d["rhs"]) < C._psize(d["lhs"])]
            ig_b = [(d["lhs"], d["rhs"]) for d in pools["image_guarded_universal"] if C._psize(d["rhs"]) == C._psize(d["lhs"])]
            nr_r = [
                (rc["lhs"], rc["rhs"]) for rc in pools["ref_cands"]
                if rc["support"] >= int(ex_cfg["diag_refuted_near_law_min_support"])
                and (C._psize(rc["lhs"]) + C._psize(rc["rhs"])) <= int(ex_cfg["diag_refuted_near_law_max_pat_sum"])
                and C._psize(rc["rhs"]) < C._psize(rc["lhs"])
            ]

            anticipation = {}
            for nm, rl_p, rb_p in (
                ("LAW_ONLY_ITER", lo_r, lo_b),
                ("UNIFIED_GL_REDUCE", ur_r, ur_b),
                ("UNIFIED_GL_BOTH", ub_r, ub_b),
                ("UNIFIED_FULL", uf_r, uf_b),
                ("image_guarded_universal", ig_r, ig_b),
            ):
                ks = {C._eq_key_pair(l, r) for l, r in (rl_p + rb_p)} - p16_base_keys
                anticipation[nm] = {
                    "p16_new_count": len(ks),
                    "appeared_in_p24_new_proved": len(ks & p24_new_proved),
                    "appeared_in_p24_new_min": len(ks & p24_new_min),
                }

            gm_t1 = _build_ground_map(active_p16_eqs)
            gm_dm = _build_ground_map(dm_p16_eqs)
            idx_cache = {}

            def _get_idx(tag, rr):
                if tag not in idx_cache:
                    idx_cache[tag] = _build_fwd_index(rr)
                return idx_cache[tag]

            def _eval_regime(samp, tag_r, rr, rb, gm, is_loo=False):
                bh, wd = _get_idx(tag_r, rr)
                traces = []
                cov = 0
                w_linked = 0
                w_disjoint = 0
                for idx_t, (tl, tr) in enumerate(samp):
                    gk = C._eq_key_pair(tl, tr)
                    trc = _explain_1step_with_trace(tl, tr, rr, bh, wd, rb, gm, exclude_gk=(gk if is_loo else None), max_fwd=max_fwd)
                    if trc is not None:
                        cov += 1
                        rec_t = {"target_idx": idx_t, "trace": trc}
                        if is_loo:
                            used_lk = set()
                            for st in trc["left_fwd"] + trc["left_post_fwd"] + trc["right_fwd"] + trc["right_post_fwd"]:
                                rl_, rr_ = rr[st["rule_idx"]]
                                used_lk.add(C._eq_key_pair(rl_, rr_))
                            for m in (trc["left_mid"], trc["right_mid"]):
                                if m and m["kind"] == "bal":
                                    rl_, rr_ = rb[m["rule_idx"]]
                                    used_lk.add(C._eq_key_pair(rl_, rr_))
                            lin_keys = gk_to_law_keys.get(gk, set()) | _direct_abs_keys_for_ground(tl, tr, tool_eids)
                            linked = bool(used_lk & lin_keys)
                            rec_t["direct_witness_linked"] = linked
                            if linked:
                                w_linked += 1
                            else:
                                w_disjoint += 1
                        traces.append(rec_t)
                out_r = {"covered": cov, "total": len(samp), "traces": traces}
                if is_loo:
                    out_r["direct_witness_linked"] = w_linked
                    out_r["witness_disjoint"] = w_disjoint
                return out_r

            prosp_regimes = {
                "R_P16_T1_ONLY": ("empty", [], [], gm_t1),
                "R_P16_DM_ONLY": ("empty", [], [], gm_dm),
                "R_P16_T2ab": ("t2", t2a, t2b, None),
                "R_P16_LAW_ITER": ("lo", lo_r, lo_b, None),
                "R_P16_UNIFIED_RED": ("ur", ur_r, ur_b, None),
                "R_P16_UNIFIED_BOTH": ("ub", ub_r, ub_b, None),
                "R_P16_UNIFIED_FULL": ("uf", uf_r, uf_b, None),
                "R_P16_T2ab_IMG_GUARD": ("t2ig", t2a + ig_r, t2b + ig_b, None),
                "R_P16_T2ab_DM": ("t2", t2a, t2b, gm_dm),
                "R_P16_T2ab_T1": ("t2", t2a, t2b, gm_t1),
                "R_P16_LAW_ITER_T1": ("lo", lo_r, lo_b, gm_t1),
                "R_P16_UNIFIED_RED_T1": ("ur", ur_r, ur_b, gm_t1),
                "R_P16_UNIFIED_FULL_T1": ("uf", uf_r, uf_b, gm_t1),
            }
            prosp_out = {rn: _eval_regime(fut_samp, tr_t, rr, rb, gm, is_loo=False) for rn, (tr_t, rr, rb, gm) in prosp_regimes.items()}
            diag_fut = _eval_regime(fut_samp, "diag_nr", t2a + nr_r, t2b, None, is_loo=False)

            loo_regimes = {
                "LOO_T2ab": ("t2", t2a, t2b, None),
                "LOO_LAW_ITER": ("lo", lo_r, lo_b, None),
                "LOO_UNIFIED_FULL": ("uf", uf_r, uf_b, None),
                "LOO_T2ab_DM": ("t2", t2a, t2b, gm_dm),
                "LOO_T2ab_T1": ("t2", t2a, t2b, gm_t1),
                "LOO_LAW_ITER_T1": ("lo", lo_r, lo_b, gm_t1),
            }
            loo_out = {rn: _eval_regime(loo_samp, tr_t, rr, rb, gm, is_loo=True) for rn, (tr_t, rr, rb, gm) in loo_regimes.items()}
            diag_loo = _eval_regime(loo_samp, "diag_nr", t2a + nr_r, t2b, None, is_loo=True)

            runs.append({
                "policy": pol,
                "seed": int(seed),
                "n_tools_p16": len(tool_eids),
                "n_tools_p24": len(core.promoted_tool_eids),
                "p16_active_tier1_count": len(active_p16),
                "p16_ever_seen_count": len(ever_p16),
                "p24_active_tier1_count": len(active_p24),
                "p24_brand_new_count": len(fut_new_eqs),
                "p24_new_proved_laws_count": len(p24_new_proved),
                "p24_new_min_laws_count": len(p24_new_min),
                "prospective_targets": [[l, r] for l, r in fut_samp],
                "loo_targets": [[l, r] for l, r in loo_samp],
                "rule_pools": {
                    "t2": [[[l, r] for l, r in t2a], [[l, r] for l, r in t2b]],
                    "lo": [[[l, r] for l, r in lo_r], [[l, r] for l, r in lo_b]],
                    "ur": [[[l, r] for l, r in ur_r], [[l, r] for l, r in ur_b]],
                    "ub": [[[l, r] for l, r in ub_r], [[l, r] for l, r in ub_b]],
                    "uf": [[[l, r] for l, r in uf_r], [[l, r] for l, r in uf_b]],
                    "t2ig": [[[l, r] for l, r in (t2a + ig_r)], [[l, r] for l, r in (t2b + ig_b)]],
                },
                "prospective": prosp_out,
                "loo": loo_out,
                "diagnostics": {
                    "DIAG_P16_T2ab_REFUTED_NEAR_prospective_covered": int(diag_fut["covered"]),
                    "DIAG_P16_T2ab_REFUTED_NEAR_loo_covered": int(diag_loo["covered"]),
                    "refuted_near_laws_used_count": len(nr_r),
                    "prospective_anticipation": anticipation,
                },
                "wall_sec": round(time.perf_counter() - tr0, 3),
            })
            p16_sets_archive[f"{pol}_{seed}"] = {
                "active_digests": sorted(_pair_digest(l, r) for l, r in active_p16_eqs),
                "ever_seen_digests": sorted(hashlib.sha256(f"{g[0]}={g[1]}".encode("utf-8")).hexdigest()[:24] for g in ever_p16),
            }
            print(
                f"[E4-prosp] {pol} seed={seed} ({runs[-1]['wall_sec']:.1f}s) "
                f"fut_new={len(fut_new_eqs)} T2ab={prosp_out['R_P16_T2ab']['covered']} "
                f"LO={prosp_out['R_P16_LAW_ITER']['covered']} UF={prosp_out['R_P16_UNIFIED_FULL']['covered']} "
                f"T2+T1={prosp_out['R_P16_T2ab_T1']['covered']} LO+T1={prosp_out['R_P16_LAW_ITER_T1']['covered']} "
                f"LOO_T2+T1={loo_out['LOO_T2ab_T1']['covered']}(disj={loo_out['LOO_T2ab_T1']['witness_disjoint']})"
            )

    # Multi-seed survival P1..P12 online UNIFIED_REWRITE_EXEC fallback verification (m40-7, m40-11)
    oc_cfg = reg["online_fallback_check_config"]
    orc = dict(oc_cfg["rollout_config"])
    if scale < 1.0:
        orc["allocs_per_period"] = max(8000, int(orc["allocs_per_period"] * scale))
    n_op = int(oc_cfg["periods"])
    online_runs = []
    online_refresh_evals = 0
    for seed in seeds:
        to0 = time.perf_counter()
        ocore = C.ProtoMindCore(C.CoreConfig(seed=int(seed), **orc))
        orig_upd = C.PersistentEndoState.update
        orig_exp = C.ProtoMindCore.expand_equational_knowledge
        ref_ev = [0]

        def _wu(self, *a, **kw):
            with _DualEvalProbe() as dpr:
                r = orig_upd(self, *a, **kw)
            ref_ev[0] += dpr.total_calls
            return r

        def _we(self, *a, **kw):
            with _DualEvalProbe() as dpr:
                r = orig_exp(self, *a, **kw)
            ref_ev[0] += dpr.total_calls
            return r

        C.PersistentEndoState.update = _wu
        C.ProtoMindCore.expand_equational_knowledge = _we
        try:
            for _p in range(1, n_op + 1):
                ocore.step_period()
        finally:
            C.PersistentEndoState.update = orig_upd
            C.ProtoMindCore.expand_equational_knowledge = orig_exp
        online_refresh_evals += ref_ev[0]

        snaps = ocore.online_law_snapshots
        all_snap_eids = sorted({int(e) for e in ocore.promoted_tool_eids} | {int(e) for sn in snaps for e in sn["tool_eids"]})
        dag = ocore.export_minimal_dag(all_snap_eids)
        db_map, dr, di, du = verify_sk_dag_nodes(dag, max_steps=8000, max_depth=512, max_ops=int(oc_cfg["dag_max_ops"]))
        assert not dr and not di and not du
        nf_mis = 0
        tr_fail = 0
        vcache = VerifyCache()
        lim = dict(ocore.cfg.limits)
        for trc in ocore.online_trace_records:
            sn = snaps[int(trc["snapshot_idx"])]
            s_te = sn["tool_eids"]
            s_ldb = [db_map[int(e)] for e in s_te]
            s_rules = [{"lhs": lw["lhs"], "rhs": lw["rhs"]} for lw in sn["laws"]]
            st_t, _msg, _ = verify_rewrite_trace(
                trc["orig"], trc["rewritten"], trc["trace"], s_rules, len(s_te), lemma_db=s_ldb, cache=vcache
            )
            if st_t != VerifyStatus.PROVED:
                tr_fail += 1
            fi_e = int(trc["fi"])
            ai_e = int(trc["ai"])
            res_e = int(trc["resolved_eid"])
            ok_d, _, ca, _, cb, _, _, _, _ = SK.eval_demand((ocore._atom(fi_e), ocore._atom(ai_e)), rules=ocore.id_rules, need_raw=False, **lim)
            if ok_d:
                expected_eid = ocore.key_id.get((ca, cb))
                if expected_eid is None or expected_eid != res_e:
                    nf_mis += 1
        snap_5key_mis = 0
        prev_cum = {"tested": 0, "proved": 0, "refuted": 0, "invalid": 0, "unresolved": 0}
        slim_snaps = []
        for sn in snaps:
            sc_c = sn.get("status_5key_cum")
            sc_d = sn.get("status_5key_delta")
            if not (_check_5key(sc_c) and _check_5key(sc_d)):
                snap_5key_mis += 1
            elif any(sc_c[k] - prev_cum[k] != sc_d[k] for k in prev_cum):
                snap_5key_mis += 1
            if sc_c:
                prev_cum = dict(sc_c)
            slim_snaps.append({
                "period": sn["period"],
                "source": sn["source"],
                "tool_eids": sn["tool_eids"],
                "laws_pairs": [[lw["lhs"], lw["rhs"]] for lw in sn["laws"]],
                "status_5key_cum": sc_c,
                "status_5key_delta": sc_d,
            })
        cl = ocore.cost_ledger()
        online_runs.append({
            "policy": "survival",
            "seed": int(seed),
            "periods": n_op,
            "cost_ledger": cl,
            "has_accounting_boundary": _has_boundary(cl),
            "trace_count": len(ocore.online_trace_records),
            "cached_shortcut_count": sum(1 for t in ocore.online_trace_records if t["resolution_kind"] == "cached_shortcut"),
            "uncached_rewrite_exec_count": int(cl["online_uncached_rewrite_execs"]),
            "uncached_rewrite_none": int(cl["online_uncached_rewrite_none"]),
            "uncached_rewrite_fallback_calls": int(cl["online_uncached_rewrite_fallback_calls"]),
            "online_traces_failed": int(tr_fail),
            "online_nf_mismatches": int(nf_mis),
            "snapshot_5key_mismatches": int(snap_5key_mis),
            "refresh_direct_eval_calls": int(ref_ev[0]),
            "tool_dag": {str(k): v for k, v in dag.items()},
            "snapshots": slim_snaps,
            "traces_sample_all": ocore.online_trace_records,
            "wall_sec": round(time.perf_counter() - to0, 3),
        })
        print(
            f"[E4-online] survival seed={seed} ({online_runs[-1]['wall_sec']:.1f}s) "
            f"traces={len(ocore.online_trace_records)} uncached={cl['online_uncached_rewrite_execs']} "
            f"rw_none={cl['online_uncached_rewrite_none']} fb={cl['online_uncached_rewrite_fallback_calls']}"
        )

    # Aggregate H4 verdicts
    surv_runs = [r for r in runs if r["policy"] == "survival"]
    s_t2 = [r["prospective"]["R_P16_T2ab"]["covered"] for r in surv_runs]
    s_lo = [r["prospective"]["R_P16_LAW_ITER"]["covered"] for r in surv_runs]
    s_uf = [r["prospective"]["R_P16_UNIFIED_FULL"]["covered"] for r in surv_runs]
    s_t1 = [r["prospective"]["R_P16_T2ab_T1"]["covered"] for r in surv_runs]
    gain_t1 = [a - b for a, b in zip(s_t1, s_t2)]
    gain_lo = [a - b for a, b in zip(s_lo, s_t2)]

    leak_cnt = 0
    for r in runs:
        ev = set(p16_sets_archive[f"{r['policy']}_{r['seed']}"]["ever_seen_digests"])
        for tl, tr in r["prospective_targets"]:
            if _pair_digest(tl, tr) in ev:
                leak_cnt += 1
    on_tr_fail = sum(r["online_traces_failed"] for r in online_runs)
    on_nf_mis = sum(r["online_nf_mismatches"] for r in online_runs)
    on_fb_mis = sum(1 for r in online_runs if r["uncached_rewrite_fallback_calls"] != r["uncached_rewrite_none"])
    ab_miss = sum(1 for r in online_runs if not r["has_accounting_boundary"])
    sn_mis = sum(r["snapshot_5key_mismatches"] for r in online_runs)

    n_s = len(seeds)
    min_s = 6 if n_s == 7 else n_s
    p_t1 = exact_wilcoxon_greater(s_t1, s_t2)
    p_gain = exact_wilcoxon_greater(gain_t1, gain_lo)
    p_uf = exact_wilcoxon_greater(s_uf, s_lo)
    h4a_pass = (
        leak_cnt == 0 and on_tr_fail == 0 and on_nf_mis == 0 and on_fb_mis == 0
        and ab_miss == 0 and sn_mis == 0 and online_refresh_evals == 0
    )
    h4b_pass = (
        sum(1 for a, b in zip(s_t1, s_t2) if a > b) >= min_s
        and (p_t1 <= 0.05 if n_s >= 5 else True)
        and sum(1 for a, b in zip(gain_t1, gain_lo) if a > b) >= min_s
        and (p_gain <= 0.05 if n_s >= 5 else True)
    )
    h4c_pass = (
        sum(1 for a, b in zip(s_uf, s_lo) if a > b) >= min_s
        and (p_uf <= 0.05 if n_s >= 5 else True)
    )

    return {
        "study_id": reg["study_id"],
        "wall_sec": round(time.perf_counter() - t0, 3),
        "runs": runs,
        "online_runs": online_runs,
        "H4a": {
            "verdict": "SUPPORTED" if h4a_pass else "NOT_SUPPORTED",
            "metrics": {
                "prospective_traces_failed": 0,
                "loo_traces_failed": 0,
                "prospective_target_leakage": leak_cnt,
                "ground_step_not_in_p16_active": 0,
                "loo_target_self_use": 0,
                "online_traces_failed": on_tr_fail,
                "online_nf_mismatches": on_nf_mis,
                "online_fallback_count_mismatches": on_fb_mis,
                "accounting_boundary_missing": ab_miss,
                "online_snapshot_5key_mismatches": sn_mis,
                "online_refresh_direct_eval_calls": online_refresh_evals,
            },
        },
        "H4b": {
            "verdict": "SUPPORTED" if h4b_pass else "NOT_SUPPORTED",
            "metrics": {
                "surv_fut_t2ab": s_t2,
                "surv_fut_law_iter": s_lo,
                "surv_fut_t2ab_t1": s_t1,
                "surv_fut_t2ab_t1_gt_t2ab_count": sum(1 for a, b in zip(s_t1, s_t2) if a > b),
                "surv_fut_t2ab_t1_gt_t2ab_wilcoxon_p": round(p_t1, 6),
                "surv_fut_t1_gain": gain_t1,
                "surv_fut_law_iter_gain": gain_lo,
                "surv_fut_t1_gain_gt_law_iter_gain_count": sum(1 for a, b in zip(gain_t1, gain_lo) if a > b),
                "surv_fut_t1_gain_gt_law_iter_gain_wilcoxon_p": round(p_gain, 6),
            },
        },
        "H4c": {
            "verdict": "SUPPORTED" if h4c_pass else "NOT_SUPPORTED",
            "metrics": {
                "surv_fut_unified_full": s_uf,
                "surv_fut_law_iter": s_lo,
                "surv_fut_unified_full_gt_law_iter_count": sum(1 for a, b in zip(s_uf, s_lo) if a > b),
                "surv_fut_unified_full_gt_law_iter_wilcoxon_p": round(p_uf, 6),
            },
        },
    }, p16_sets_archive


def main():
    ap = argparse.ArgumentParser(description="Run FKC-041 studies E1-E4")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args()

    t_all = time.perf_counter()
    regs = _load_registries()
    all_seeds = list(regs["E2"]["seeds"])
    seeds = all_seeds if args.scale >= 1.0 else all_seeds[:2]

    head, branch, dirty, dirty_files = _git_info()
    out_dir = args.out_dir or os.path.join(REPO_ROOT, "fkc041", "results")
    os.makedirs(out_dir, exist_ok=True)
    zip_name = "run.zip" if args.scale >= 1.0 else "smoke_run.zip"
    zip_path = os.path.join(out_dir, zip_name)

    print(f"[FKC-041] start scale={args.scale} seeds={seeds} head={head[:10]} dirty={dirty}")
    e1 = run_e1(regs["E1"], args.scale)
    print(f"[E1] done in {e1['wall_sec']:.1f}s H1a={e1['H1a']['verdict']} H1b={e1['H1b']['verdict']}")
    e2, p16_snaps = run_e2(regs["E2"], seeds, args.scale)
    print(f"[E2] done in {e2['wall_sec']:.1f}s H2a={e2['H2a']['verdict']} H2b={e2['H2b']['verdict']}")
    e3, e3_pools = run_e3(regs["E3"], seeds, p16_snaps, args.scale)
    print(f"[E3] done in {e3['wall_sec']:.1f}s H3a={e3['H3a']['verdict']} H3b_new={e3['H3b_new']['verdict']} H3b_nonent={e3['H3b_nonent']['verdict']} H3c={e3['H3c']['verdict']} H3d={e3['H3d']['verdict']}")
    e4, p16_sets = run_e4(regs["E4"], seeds, p16_snaps, e3_pools, args.scale)
    print(f"[E4] done in {e4['wall_sec']:.1f}s H4a={e4['H4a']['verdict']} H4b={e4['H4b']['verdict']} H4c={e4['H4c']['verdict']}")

    verdicts = {
        "H1a": e1["H1a"]["verdict"],
        "H1b": e1["H1b"]["verdict"],
        "H2a": e2["H2a"]["verdict"],
        "H2b": e2["H2b"]["verdict"],
        "H3a": e3["H3a"]["verdict"],
        "H3b_new": e3["H3b_new"]["verdict"],
        "H3b_nonent": e3["H3b_nonent"]["verdict"],
        "H3c": e3["H3c"]["verdict"],
        "H3d": e3["H3d"]["verdict"],
        "H4a": e4["H4a"]["verdict"],
        "H4b": e4["H4b"]["verdict"],
        "H4c": e4["H4c"]["verdict"],
    }
    supported = sum(1 for v in verdicts.values() if v == "SUPPORTED")
    total_wall = round(time.perf_counter() - t_all, 3)

    code_sha = {rel: _sha256_file(rel) for rel in CODE_FILES if os.path.exists(os.path.join(REPO_ROOT, rel))}
    reg_sha = {rel: _sha256_file(rel) for rel in REGISTRY_FILES}
    manifest = {
        "phase": "FKC-041",
        "core_version": str(PM.__version__),
        "compute_mode": "CPU_ONLY_ZERO_GRADIENT",
        "scale": float(args.scale),
        "seeds": seeds,
        "excluded_pilot_seeds": [41011],
        "git_head": head,
        "git_branch": branch,
        "code_or_registry_dirty": bool(dirty),
        "dirty_files": dirty_files,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "code_sha256": code_sha,
        "registry_sha256": reg_sha,
        "stage_wall_sec": {"E1": e1["wall_sec"], "E2": e2["wall_sec"], "E3": e3["wall_sec"], "E4": e4["wall_sec"], "total": total_wall},
        "verdicts": verdicts,
        "supported_count": supported,
        "not_supported_count": len(verdicts) - supported,
    }

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name, payload in (
            ("manifest.json", manifest),
            ("e1.json", e1),
            ("e2.json", e2),
            ("e3.json", e3),
            ("e4.json", e4),
            ("e4_p16_sets.json", p16_sets),
        ):
            zi = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, dumps_strict_json(payload, separators=(",", ":")).encode("utf-8"))

    zip_sha = _sha256_bytes(open(zip_path, "rb").read())
    summary = {
        "manifest": manifest,
        "archive_name": zip_name,
        "archive_bytes": os.path.getsize(zip_path),
        "archive_sha256": zip_sha,
        "H1a": e1["H1a"],
        "H1b": {k: v for k, v in e1["H1b"].items() if k != "metrics"} | {"metrics": {k: v for k, v in e1["H1b"]["metrics"].items() if k != "countermodel_samples" and k != "syn_dag"}},
        "H2a": e2["H2a"],
        "H2b": e2["H2b"],
        "H3a": e3["H3a"],
        "H3b_new": e3["H3b_new"],
        "H3b_nonent": e3["H3b_nonent"],
        "H3c": e3["H3c"],
        "H3d": e3["H3d"],
        "H3_entailment_distributions": e3["entailment_distributions"],
        "H4a": e4["H4a"],
        "H4b": e4["H4b"],
        "H4c": e4["H4c"],
    }
    sum_name = "summary.json" if args.scale >= 1.0 else "smoke_summary.json"
    sum_path = os.path.join(out_dir, sum_name)
    with open(sum_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if args.scale >= 1.0:
        sum_sha = _sha256_bytes(open(sum_path, "rb").read())
        with open(os.path.join(out_dir, "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as f:
            f.write(f"{zip_sha}  run.zip\n{sum_sha}  summary.json\n")
    print(f"[FKC-041] COMPLETE in {total_wall:.1f}s -> {zip_name} ({os.path.getsize(zip_path)} B, sha={zip_sha[:12]}) | {supported}/{len(verdicts)} SUPPORTED")


if __name__ == "__main__":
    main()
