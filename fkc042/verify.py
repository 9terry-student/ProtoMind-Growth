"""Strictly independent verifier for FKC-042 artifacts (m-4).

Imports ZERO symbols from `fkc042` (enforced by AST self-check). Re-runs E1
integrity and behavioral remediation probes live, validates archive checksums
and registration locks, verifies all emitted proof traces, Birkhoff
countermodels (minimal + union), conditional Horn certs (including recomputed
`wrapper_extends_finite_domain` and `domain_extension_witness`), E3 ground
equations via `verify_open_equiv_db`, E3 key/edge leakage, E3 explanation
traces, E4 snapshot 5-key invariants and online rewrite traces + eval_demand NF
parity, exact one-sided Wilcoxon p-values, all registered pass_criteria
predicates, and a full live deterministic replay of confirmatory seed
`survival 42017` (E2, E3, and E4 `ENDO_UNIFIED_CARRY`).
"""

import argparse
import ast
from collections import Counter
import hashlib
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
NF_LIMITS = {
    "max_steps": 4000,
    "max_allocs": 20000,
    "max_visits": 80000,
    "max_arity": 6,
    "max_lambda_depth": 24,
    "max_canon_tree": 4000,
}
NON_EXPAND_OPS = ("crit_pair", "erase_lift", "law_lgg", "ground_law_overlap_reduce")
EXPECTED_PARENT_LEN = {
    "erase_lift": 1,
    "law_lgg": 2,
    "crit_pair": 2,
    "ground_law_overlap_reduce": 1,
    "ground_law_overlap_expand": 1,
    "refutation_spec": 0,
    "cond_detach_open": 1,
}


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_reg(name: str) -> dict:
    return parse_strict_json((REG_DIR / name).read_text(encoding="utf-8"))


def _self_assert_no_fkc_imports(errors: list):
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Import):
            for al in nd.names:
                if al.name.startswith("fkc"):
                    errors.append(f"verify.py imports forbidden module: {al.name}")
        elif isinstance(nd, ast.ImportFrom) and nd.module and nd.module.startswith("fkc"):
            errors.append(f"verify.py from-imports forbidden module: {nd.module}")


def _wilcoxon_gt(diffs) -> float:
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
    w_obs = sum(ranks[idx] for idx, v in enumerate(nz) if v > 0)
    ge = 0
    total = 1 << n
    for mask in range(total):
        w = 0.0
        for bit in range(n):
            if (mask >> bit) & 1:
                w += ranks[bit]
        if w + 1e-12 >= w_obs:
            ge += 1
    return ge / total


def _eval_criteria(metrics: dict, criteria: dict) -> bool:
    for ck, target in criteria.items():
        if ck.endswith("_eq"):
            mk = ck[:-3]
            if mk not in metrics or metrics[mk] != target:
                return False
        elif ck.endswith("_gt"):
            mk = ck[:-3]
            if mk not in metrics or not (metrics[mk] > target):
                return False
        elif ck.endswith("_gte"):
            mk = ck[:-4]
            if mk not in metrics or not (metrics[mk] >= target):
                return False
        elif ck.endswith("_lt"):
            mk = ck[:-3]
            if mk not in metrics or not (metrics[mk] < target):
                return False
        elif ck.endswith("_lte"):
            mk = ck[:-4]
            if mk not in metrics or not (metrics[mk] <= target):
                return False
        else:
            if ck not in metrics or metrics[ck] != target:
                return False
    return True


def _valid_ab(ab) -> bool:
    return (
        isinstance(ab, dict)
        and isinstance(ab.get("rollout_cap_includes"), list)
        and len(ab["rollout_cap_includes"]) >= 1
        and isinstance(ab.get("rollout_cap_excludes"), list)
        and len(ab["rollout_cap_excludes"]) >= 1
        and ab.get("compute_mode") == "CPU_ONLY_ZERO_GRADIENT"
    )


def _sweep_missing_ab(obj, prefix="root", top_ledger=False) -> list:
    miss = []
    if isinstance(obj, dict):
        if top_ledger and not _valid_ab(obj.get("accounting_boundary")):
            miss.append(prefix)
        for k, v in obj.items():
            if k == "cost_ledger" and isinstance(v, dict):
                if not _valid_ab(v.get("accounting_boundary")):
                    miss.append(f"{prefix}.cost_ledger")
            elif isinstance(v, (dict, list)):
                miss.extend(_sweep_missing_ab(v, f"{prefix}.{k}", False))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, (dict, list)):
                miss.extend(_sweep_missing_ab(v, f"{prefix}[{i}]", False))
    return miss


def _ast_cost_ledger_sites(core_path: Path):
    tree = ast.parse(core_path.read_text(encoding="utf-8"))
    sites = []

    def _has_ab(dnode: ast.Dict) -> bool:
        return any(isinstance(k, ast.Constant) and k.value == "accounting_boundary" for k in dnode.keys)

    for nd in ast.walk(tree):
        if isinstance(nd, ast.Dict):
            for k, v in zip(nd.keys, nd.values):
                if isinstance(k, ast.Constant) and k.value == "cost_ledger" and isinstance(v, ast.Dict):
                    sites.append((v.lineno, "dict_entry", _has_ab(v)))
        elif isinstance(nd, ast.ClassDef) and nd.name == "ProtoMindCore":
            for item in nd.body:
                if isinstance(item, ast.FunctionDef) and item.name == "cost_ledger":
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Dict):
                            sites.append((sub.lineno, "method_return", _has_ab(sub.value)))
    sites.sort()
    return sites


class _EvalSpy:
    def __init__(self):
        self.calls = 0
        self._depth = 0
        self._o_sk = None
        self._o_c = None

    def __enter__(self):
        self._o_sk = SK.eval_demand
        self._o_c = C.eval_demand
        orig = self._o_sk
        spy = self

        def _wrap(*a, **kw):
            if spy._depth == 0:
                spy.calls += 1
            spy._depth += 1
            try:
                return orig(*a, **kw)
            finally:
                spy._depth -= 1

        SK.eval_demand = _wrap
        C.eval_demand = _wrap
        return self

    def __exit__(self, et, ev, tb):
        SK.eval_demand = self._o_sk
        C.eval_demand = self._o_c
        return False


def _shift(p, off: int):
    if isinstance(p, list) and len(p) == 2:
        if p[0] == "V":
            return ["V", int(p[1]) + off]
        return [_shift(p[0], off), _shift(p[1], off)]
    return p


def _eq_key_str(l, r) -> str:
    a, b = C._eq_key_pair(l, r)
    return f"{a}={b}"


def _dedup_pairs(pairs):
    seen = set()
    out = []
    for l, r in pairs:
        k = C._eq_key_pair(l, r)
        if k not in seen:
            seen.add(k)
            out.append((l, r))
    return out


def _check_entailment(lhs, rhs, r_red, r_bal, union_pairs, res, ldb, ent_cfg) -> bool:
    st = res.get("status")
    if st == "ENTAILED_VERIFIED":
        ok, _ = verify_equational_entailment_witness(lhs, rhs, r_red, r_bal, res)
        return bool(ok)
    if st == "NOT_ENTAILED_ESTABLISHED":
        wit = res.get("countermodel")
        kw = {
            "lemma_db": ldb,
            "max_steps": int(ent_cfg["verify_max_steps"]),
            "max_depth": int(ent_cfg["verify_max_depth"]),
            "max_ops": int(ent_cfg["verify_max_ops"]),
        }
        wit_u = wit
        if isinstance(wit, dict) and wit.get("kind") in ("sk_reinterp_fresh_const", "sk_reinterp_shared_const"):
            c_idx = wit.get("const_idx")
            n_touch_u = sum(1 for rl, rr in union_pairs if c_idx in (C._pat_consts(rl) | C._pat_consts(rr)))
            wit_u = dict(wit)
            wit_u["rules_rechecked"] = n_touch_u
            wit_u["kind"] = "sk_reinterp_fresh_const" if n_touch_u == 0 else "sk_reinterp_shared_const"
        ok1, _ = verify_birkhoff_countermodel(lhs, rhs, list(r_red) + list(r_bal), wit, **kw)
        ok2, _ = verify_birkhoff_countermodel(lhs, rhs, union_pairs, wit_u, **kw)
        return bool(ok1 and ok2)
    return st == "UNESTABLISHED_WITHIN_BUDGET"


def _check_renamed_self(r_red, r_bal, ent_cfg, off: int):
    checked = shortcuts = failures = 0
    for l, r in list(r_red) + list(r_bal):
        if not (pat_vars(l) or pat_vars(r)):
            continue
        checked += 1
        sl, sr = _shift(l, off), _shift(r, off)
        res = check_equational_entailment(
            sl, sr, r_red, r_bal,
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
        else:
            ok, _ = verify_equational_entailment_witness(sl, sr, r_red, r_bal, res)
            if not ok:
                failures += 1
    return checked, shortcuts, failures


def _check_horn_cert(cert: dict, bd_map: dict, ldb: list, max_ops: int) -> bool:
    ok, _ = verify_conditional_horn_cert(cert, ldb, max_steps=4000, max_depth=512, max_ops=int(max_ops))
    if not ok:
        return False
    if "wrapper_extends_finite_domain" in cert:
        ak = C._eq_key_pair(cert["antecedent"][0], cert["antecedent"][1])
        d_pro = [int(x) for x in bd_map.get(ak, ())]
        if list(cert.get("antecedent_domain_proved", d_pro)) != d_pro:
            return False
        wt = cert.get("wrapper_tool")
        ws = cert.get("wrapper_side")
        extends = False
        ext_wit = None
        if wt is not None and ws in ("left", "right"):
            for g in d_pro[:6]:
                cand = [int(wt), int(g)] if ws == "left" else [int(g), int(wt)]
                all_diff = True
                for h in d_pro:
                    st, _ = verify_open_equiv_db(cand, int(h), ldb, max_steps=4000, max_depth=512, max_ops=int(max_ops))
                    if st != VerifyStatus.REFUTED:
                        all_diff = False
                        break
                if all_diff:
                    extends = True
                    ext_wit = cand
                    break
        if bool(cert["wrapper_extends_finite_domain"]) != bool(extends):
            return False
        if cert.get("domain_extension_witness") != ext_wit:
            return False
    return True


def _check_active_lgg_inv(ps: PersistentEndoState):
    active = ps.active_tier1_keys()
    exp = Counter()
    sup_pairs = 0
    for g1, g2, ck in ps.lgg_pairs:
        if g1 in active and g2 in active:
            exp[ck] += 1
        else:
            sup_pairs += 1
    keys = set(exp) | {k for k, v in ps.lgg_active_sup.items() if v > 0}
    mis = sum(1 for k in keys if int(ps.lgg_active_sup.get(k, 0)) != int(exp.get(k, 0)))
    bkt_sup = sum(1 for items in ps.lgg_buckets.values() for l, r in items if C._eq_key_pair(l, r) not in active)
    return sup_pairs, mis, bkt_sup


def _verify_live_e1(reg1: dict, scale: float, arch_e1: dict, errors: list):
    sk_sha = _sha_file(REPO_ROOT / "protomind_core" / "sk_engine.py")
    ver_sha = _sha_file(REPO_ROOT / "protomind_core" / "verifier.py")
    stale = 0
    for rel in ("protomind_core/__init__.py", "protomind_core/__main__.py", "protomind_core/core.py"):
        stale += len(re.findall(r"1\.[45]\.0", (REPO_ROOT / rel).read_text(encoding="utf-8")))
    fkc_imp = 0
    for rel in (
        "protomind_core/__init__.py",
        "protomind_core/__main__.py",
        "protomind_core/core.py",
        "protomind_core/sk_engine.py",
        "protomind_core/verifier.py",
    ):
        tr = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for nd in ast.walk(tr):
            if isinstance(nd, ast.Import):
                fkc_imp += sum(1 for al in nd.names if al.name.startswith("fkc"))
            elif isinstance(nd, ast.ImportFrom) and nd.module and nd.module.startswith("fkc"):
                fkc_imp += 1
    lazy_out = subprocess.check_output(
        [sys.executable, "-B", "-c", "import sys, protomind_core.verifier; print(('protomind_core.core' in sys.modules), ('protomind_core.sk_engine' in sys.modules))"],
        cwd=str(REPO_ROOT),
        text=True,
    ).strip()
    lazy_ok = lazy_out == "False False"

    v_mods = set()
    for nd in ast.walk(ast.parse((REPO_ROOT / "protomind_core" / "verifier.py").read_text(encoding="utf-8"))):
        if isinstance(nd, ast.Import):
            for al in nd.names:
                v_mods.add(al.name.split(".")[0])
        elif isinstance(nd, ast.ImportFrom):
            v_mods.add(nd.module.split(".")[0] if nd.module else ".")

    bat = run_control_battery()
    _bat_vs_exp = {
        "ipc_valid_non_principal_instance_m4": ("PROVED", "proved_instance"),
        "infer_witness_forged_proved_law_rejected_m1": ("UNRESOLVED", "no_single_step_witness_found"),
        "deep_dag_node_resolved_high_max_depth_d1": ("PROVED", "proved_within_depth"),
    }
    bat_ok = int(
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
    bat_tot = int(sum(len(bat[k]) for k in ("semantic_refuted", "invalid_evidence", "valid_soundness", "divergence_boundary", "diverging_context_rewrites")))

    db_ks, *_ = verify_sk_dag_nodes({0: "K", 1: "S"})
    st_r, msg_r, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=[db_ks[0]], cache={})
    raw_rej = st_r == VerifyStatus.INVALID_EVIDENCE
    try:
        class _BadCache(VerifyCache):
            pass
        st_s, msg_s, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=[db_ks[0]], cache=_BadCache())
        sub_rej = st_s == VerifyStatus.INVALID_EVIDENCE
    except TypeError:
        sub_rej = True

    pcfg = dict(reg1["probe_rollout_config"])
    allocs = max(12000, int(round(pcfg["allocs_per_period"] * scale)))
    cfg = CoreConfig(
        seed=int(reg1["probe_seed"]),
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
    ps_h = PersistentEndoState(compact_storage=True, support_policy="historical", track_lineage=True)
    ps_a = PersistentEndoState(compact_storage=True, support_policy="active_only", propagate_old_edges=True)
    with _EvalSpy() as sp_pos:
        for _ in range(cfg.periods):
            core.step_period()
            ps_a.update(core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
            uh = ps_h.update(core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)

    dm = [p for p in ps_h.active_tier1_sorted() if C._is_direct_mult(p[0], p[1])]
    refs = ps_h.refuted_candidates_list()
    with _EvalSpy() as sp_zero:
        ext = core.extract_endogenous_knowledge(verify_ground_sample_count=10, classify_weak=False)
        uh2 = ps_h.update(core, verify_direct_mult_all=False, verify_ground_sample_count=10, classify_weak=False)
        dk = core.derive_knowledge_from_knowledge(uh["tier2a_reducing_min"], uh["tier2b_balanced_min"], classify_weak=False)
        sc = core.discover_scoped_knowledge(refs, top_k_refuted=10)
        ex = core.expand_equational_knowledge(
            uh["tier2a_reducing_min"], uh["tier2b_balanced_min"],
            ground_eqs=dm, refuted_cands=refs,
            conditional_horns=sc["conditional_horn"], bounded_domains=sc["bounded_domain"],
            cond_detach_feed_ground=True, max_rounds=2, classify_weak=False,
        )
    zero_calls = sp_zero.calls

    dl_cfg = reg1["discover_laws_probe"]
    pre_u = int(core.unique_eval_calls)
    with _EvalSpy() as sp_dl:
        dl = core.discover_laws(
            rng_seed=int(reg1["probe_seed"]),
            max_tools_2var=8,
            max_tools_3var=6,
            ground_sub_samples=int(dl_cfg["ground_sub_samples"]),
            run_shuffled_ctrl=bool(dl_cfg["run_shuffled_ctrl"]),
        )
    post_u = int(core.unique_eval_calls)
    dl_cl = dl["cost_ledger"]
    pe = int(dl_cl.get("probe_eval_calls", -1))
    gse = int(dl_cl.get("ground_sub_eval_calls", -1))
    ud = int(dl_cl.get("sk_unique_evals_delta", -1))
    split_exact = (pe + gse == ud == sp_dl.calls)
    delta_exact = (post_u - pre_u == ud == sp_dl.calls)

    # Online rewrite None fallback + OOB probes + refresh zero-eval spy
    ocfg = CoreConfig(
        seed=int(reg1["probe_seed"]),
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
        online_carry_derived_laws=True,
        online_unified_max_rounds=1,
        law_refresh_periods=[4, 8],
        charge_theory_to_budget=False,
        limits=dict(pcfg["limits"]),
    )
    ocore = ProtoMindCore(ocfg)
    orig_upd = PersistentEndoState.update
    orig_exp = ProtoMindCore.expand_equational_knowledge
    ref_calls = [0]

    def _w_u(self_, *a, **kw):
        with _EvalSpy() as sp:
            r = orig_upd(self_, *a, **kw)
        ref_calls[0] += sp.calls
        return r

    def _w_e(self_, *a, **kw):
        with _EvalSpy() as sp:
            r = orig_exp(self_, *a, **kw)
        ref_calls[0] += sp.calls
        return r

    try:
        PersistentEndoState.update = _w_u
        ProtoMindCore.expand_equational_knowledge = _w_e
        for _ in range(4):
            ocore.step_period()
        ck4 = ocore.checkpoint()
        o_et = ocore._eval_tool_tree_exec
        o_ap = ocore._apply_ids
        fn = [0]
        pend = [False]
        da_n = [0]

        def _f_none(tree, teids, used_d, cap, pnum):
            if fn[0] < 3:
                fn[0] += 1
                pend[0] = True
                return None, True, 0, 0
            return o_et(tree, teids, used_d, cap, pnum)

        def _t_ap(fi, ai, df, da, used_d, cap, pnum):
            if pend[0]:
                da_n[0] += 1
                pend[0] = False
            return o_ap(fi, ai, df, da, used_d, cap, pnum)

        ocore._eval_tool_tree_exec = _f_none
        ocore._apply_ids = _t_ap
        for _ in range(8):
            ocore.step_period()
        rw_fb_ok = (
            fn[0] >= 1
            and da_n[0] == fn[0]
            and ocore.online_uncached_rewrite_none >= fn[0]
            and ocore.online_uncached_rewrite_fallback_calls == ocore.online_uncached_rewrite_none
        )

        bcore = ProtoMindCore.from_checkpoint(ck4)
        p_n = int(bcore.online_uncached_rewrite_none)
        p_f = int(bcore.online_uncached_rewrite_fallback_calls)
        bf = [False]
        ba = [False]
        bo_ap = bcore._apply_ids

        def _f_oob(tree, teids, used_d, cap, pnum):
            bf[0] = True
            return None, False, 0, 0

        def _tb_ap(fi, ai, df, da, used_d, cap, pnum):
            if bf[0]:
                ba[0] = True
            return bo_ap(fi, ai, df, da, used_d, cap, pnum)

        bcore._eval_tool_tree_exec = _f_oob
        bcore._apply_ids = _tb_ap
        while not bf[0] and bcore.completed_periods < 12:
            bcore.step_period()
        rw_oob_ok = (
            bf[0]
            and not ba[0]
            and bcore.online_uncached_rewrite_none == p_n
            and bcore.online_uncached_rewrite_fallback_calls == p_f
        )
    finally:
        PersistentEndoState.update = orig_upd
        ProtoMindCore.expand_equational_knowledge = orig_exp
    zero_calls += ref_calls[0]

    sites = _ast_cost_ledger_sites(REPO_ROOT / "protomind_core" / "core.py")
    live_miss = []
    for name, obj, top in (
        ("core.cost_ledger", core.cost_ledger(), True),
        ("uh2", uh2, False),
        ("ext", ext, False),
        ("dk", dk, False),
        ("sc", sc, False),
        ("ex", ex, False),
        ("dl", dl, False),
        ("ocore.cost_ledger", ocore.cost_ledger(), True),
    ):
        live_miss.extend(_sweep_missing_ab(obj, name, top_ledger=top))

    h1a_live = {
        "version": __version__,
        "sk_engine_sha_match": sk_sha == reg1["sk_engine_pinned_sha256"],
        "verifier_sha_match": ver_sha == reg1["verifier_pinned_sha256"],
        "stale_version_docstrings": stale,
        "fkc_imports": fkc_imp,
        "verifier_lazy_isolated": lazy_ok,
        "verifier_stdlib_only": v_mods == {"enum", "json"},
        "control_battery_passed": bat_ok,
        "control_battery_total": bat_tot,
        "raw_dict_cache_rejected": raw_rej,
        "subclass_cache_rejected": sub_rej,
        "dual_eval_pos_ctrl": sp_pos.calls,
        "dual_eval_zero_path_calls": zero_calls,
        "ast_cost_ledger_sites": len(sites),
        "ast_cost_ledger_missing_boundary": sum(1 for _, _, ok in sites if not ok),
        "live_ledgers_missing_boundary": len(live_miss),
        "discover_laws_probe_eval_calls": pe,
        "discover_laws_gs_eval_calls": gse,
        "discover_laws_eval_split_exact": split_exact,
        "discover_laws_unique_eval_delta_exact": delta_exact,
        "rewrite_none_fallback_ok": rw_fb_ok,
        "rewrite_budget_exhaust_no_fallback_ok": rw_oob_ok,
    }
    h1a_v = "SUPPORTED" if _eval_criteria(h1a_live, reg1["hypotheses"]["H1a"]["pass_criteria"]) else "NOT_SUPPORTED"
    if h1a_v != "SUPPORTED" or h1a_v != arch_e1["H1a"]["verdict"]:
        errors.append(f"E1 live H1a mismatch/fail: live={h1a_v} arch={arch_e1['H1a']['verdict']} metrics={h1a_live}")

    # H1b live probes
    ent1 = reg1["entailment_check_config"]
    off1 = int(reg1["entailment_var_rename_offset"])
    ba = [(d["lhs"], d["rhs"]) for d in uh["tier2a_reducing_min"]]
    bb = [(d["lhs"], d["rhs"]) for d in uh["tier2b_balanced_min"]]
    rc, rsc, rf = _check_renamed_self(ba, bb, ent1, off1)

    r_adv_e = check_equational_entailment([0, [1, ["V", 0]]], [2, ["V", 0]], [([0, ["V", 0]], [1, ["V", 0]]), ([1, [1, ["V", 0]]], [2, ["V", 0]])], [], enable_countermodel=False)
    adv_e_ok = r_adv_e["status"] == "ENTAILED_VERIFIED" and verify_equational_entailment_witness([0, [1, ["V", 0]]], [2, ["V", 0]], [([0, ["V", 0]], [1, ["V", 0]]), ([1, [1, ["V", 0]]], [2, ["V", 0]])], [], r_adv_e)[0]
    r_adv_n = check_equational_entailment([0, ["V", 0]], [1, ["V", 0]], [([2, ["V", 0]], [2, ["V", 0]])], [], enable_countermodel=True, enable_finite_magma_2=True)
    adv_n_ok = r_adv_n["status"] == "NOT_ENTAILED_ESTABLISHED" and verify_birkhoff_countermodel([0, ["V", 0]], [1, ["V", 0]], [([2, ["V", 0]], [2, ["V", 0]])], r_adv_n["countermodel"])[0]
    r_adv_u = check_equational_entailment([0, [1, ["V", 0]]], [2, ["V", 0]], [([0, ["V", 0]], [1, ["V", 0]]), ([1, [1, ["V", 0]]], [2, ["V", 0]])], [], max_nodes=1, fwd_rewrite_steps=0, enable_countermodel=False)
    adv_u_ok = r_adv_u["status"] == "UNESTABLISHED_WITHIN_BUDGET"

    # Real update()-driven dual-parent LGG transition [1, 0, 0, 0, 1]
    te = [int(e) for e in core.promoted_tool_eids[:10]]
    mx = max(te) + 100
    em1, em2 = mx + 1, mx + 2

    class _SCfg:
        charge_theory_to_budget = False

    class _SCore:
        def __init__(self, teids, ac):
            self.promoted_tool_eids = list(teids)
            self.app_cache = dict(ac)
            self.exec_allocs = 0
            self.theory_allocs = 0
            self.unique_eval_calls = 0
            self.cfg = _SCfg()

        def export_minimal_dag(self, target_eids):
            return core.export_minimal_dag(target_eids)

    t0, t1, t2, t3, t4, t5, t6, t7, t8, t9 = te
    psd = PersistentEndoState(support_policy="active_only", propagate_old_edges=True, min_lgg_support=99, min_shared_support=99, min_erase_support=99)
    stub = _SCore(te[:8], {(t2, t4): t8, (t2, t5): t9, (t8, t6): t3, (t9, t7): t3})
    psd.update(stub, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
    g1 = C._eq_key_pair([[2, 4], 6], 3)
    pl, pr, _ = C._orient_law([[2, ["V", 0]], ["V", 1]], 3)
    ck = C._eq_key_pair(pl, pr)
    seq = [int(psd.lgg_active_sup.get(ck, 0))]
    stub.promoted_tool_eids.append(t8)
    psd.update(stub, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
    seq.append(int(psd.lgg_active_sup.get(ck, 0)))
    evicted = all(C._eq_key_pair(l, r) != g1 for items in psd.lgg_buckets.values() for l, r in items)
    stub.promoted_tool_eids.append(t9)
    psd.update(stub, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
    seq.append(int(psd.lgg_active_sup.get(ck, 0)))
    stub.app_cache[(t2, t4)] = em1
    stub.app_cache[(em1, t6)] = t3
    psd.update(stub, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
    seq.append(int(psd.lgg_active_sup.get(ck, 0)))
    stub.app_cache[(t2, t5)] = em2
    stub.app_cache[(em2, t7)] = t3
    psd.update(stub, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
    seq.append(int(psd.lgg_active_sup.get(ck, 0)))
    _, dp_mis, dp_bkt = _check_active_lgg_inv(psd)
    dp_ok = (seq == [1, 0, 0, 0, 1] and evicted and dp_mis == 0 and dp_bkt == 0)

    sup_p, a_mis, a_bkt = _check_active_lgg_inv(ps_a)
    pl_ok = True
    for lw in ex["new_reducing_min"] + ex["new_balanced_min"]:
        src = lw.get("source", "")
        pl_list = lw.get("parent_laws")
        if src not in EXPECTED_PARENT_LEN or not isinstance(pl_list, list) or len(pl_list) != EXPECTED_PARENT_LEN[src]:
            pl_ok = False
            break
    lin_map = ps_h.build_law_lineage_map()
    if len(lin_map) == 0:
        pl_ok = False

    # Synthetic classify_new_gks check
    pse = PersistentEndoState(support_policy="historical", track_lineage=True)
    e_old1, e_old2, e_new1, e_new2 = (1, 2, 10), (1, 3, 11), (1, 4, 12), (1, 5, 13)
    ga, gm, go = ("a1", "a2"), ("m1", "m2"), ("o1", "o2")
    pse.gk_pair = {ga: [1, 4], gm: [1, 2], go: [1, 3]}
    pse.edge_to_gk = {e_new1: ga, e_old1: gm, e_new2: gm, e_old2: go}
    pse.gk_refcount = Counter({ga: 1, gm: 2, go: 1})
    cls = pse.classify_new_gks(set(), {e_old1, e_old2})
    edge_ok = (cls["all_edges_new"] == [ga] and cls["mixed_edges"] == [gm] and cls["old_edges_only"] == [go])

    h1b_live = {
        "renamed_bfs_checked": rc,
        "renamed_bfs_shortcut_hits": rsc,
        "renamed_bfs_failures": rf,
        "adversarial_entailed_ok": adv_e_ok,
        "adversarial_non_entailed_ok": adv_n_ok,
        "adversarial_unestablished_ok": adv_u_ok,
        "dual_parent_update_transition_ok": dp_ok,
        "live_active_only_superseded_lgg_pairs": sup_p,
        "live_active_only_mismatches": a_mis,
        "live_active_only_bucket_superseded": a_bkt,
        "lineage_parent_laws_complete_ok": pl_ok,
        "edge_classification_synthetic_ok": edge_ok,
    }
    h1b_v = "SUPPORTED" if _eval_criteria(h1b_live, reg1["hypotheses"]["H1b"]["pass_criteria"]) else "NOT_SUPPORTED"
    if h1b_v != "SUPPORTED" or h1b_v != arch_e1["H1b"]["verdict"]:
        errors.append(f"E1 live H1b mismatch/fail: live={h1b_v} arch={arch_e1['H1b']['verdict']} metrics={h1b_live}")


def _replay_e3_trace(tl, tr, trc, rr_p, rb_p, active_set, exclude_gk):
    def _rfwd(cur, steps):
        for st in steps:
            rid = int(st["rule_idx"])
            if rid < 0 or rid >= len(rr_p):
                return None
            rl, rr = rr_p[rid]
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

    def _rmid(cur, m):
        nonlocal g_bad, s_bad
        if m is None:
            return cur
        sub = C._get_sub_at_path(cur, m["path"])
        if sub is None:
            return None
        if m["kind"] == "bal":
            rid = int(m["rule_idx"])
            if rid < 0 or rid >= len(rb_p):
                return None
            bl, br = rb_p[rid]
            pl, pr = (bl, br) if m["direction"] == "fwd" else (br, bl)
            env = {}
            if not C._match_pat(pl, sub, env) or not pat_vars(pr).issubset(env.keys()):
                return None
            nxt = C._rep_path(cur, tuple(m["path"]), C._subst_pat_int(pr, env))
            return nxt if nxt == m["to"] else None
        if m["kind"] == "ground":
            gl, gr = m["eq"]
            gks = _eq_key_str(gl, gr)
            if gks not in active_set:
                g_bad += 1
            if exclude_gk is not None and gks == exclude_gk:
                s_bad += 1
            src_t, dst_t = (gl, gr) if m["direction"] == "fwd" else (gr, gl)
            if sub != src_t:
                return None
            nxt = C._rep_path(cur, tuple(m["path"]), dst_t)
            return nxt if nxt == m["to"] else None
        return None

    l0 = _rfwd(tl, trc["left_fwd"])
    r0 = _rfwd(tr, trc["right_fwd"])
    if l0 is None or r0 is None:
        return False, g_bad, s_bad
    l1 = _rmid(l0, trc["left_mid"])
    r1 = _rmid(r0, trc["right_mid"])
    if l1 is None or r1 is None:
        return False, g_bad, s_bad
    l2 = _rfwd(l1, trc["left_post_fwd"])
    r2 = _rfwd(r1, trc["right_post_fwd"])
    ok = (l2 is not None and r2 is not None and l2 == trc["meeting"] and r2 == trc["meeting"])
    return ok, g_bad, s_bad


def _verify_live_replay(reg2: dict, reg3: dict, reg4: dict, scale: float, e2_runs: list, e3_runs: list, e4_runs: list, errors: list):
    policy, seed = "survival", int(reg2["seeds"][0])
    rcfg = reg2["rollout_config"]
    ecfg = reg2["expansion_config"]
    ent2 = reg2["entailment_check_config"]
    allocs = max(12000, int(round(rcfg["allocs_per_period"] * scale)))
    p_freeze = int(reg2["freeze_period"])
    p_future = int(reg3["future_period"])
    cfg = CoreConfig(
        seed=seed,
        horizon=int(rcfg["horizon"]),
        periods=p_future,
        allocs_per_period=allocs,
        tool_add_schedule=list(rcfg["tool_add_schedule"]),
        max_consec_cached_eps=int(rcfg["max_consec_cached_eps"]),
        extract_mode=str(rcfg["extract_mode"]),
        policy_mode=policy,
        policy_retain=bool(rcfg["policy_retain"]),
        policy_retain_decay=float(rcfg["policy_retain_decay"]),
        policy_prune_threshold=float(rcfg["policy_prune_threshold"]),
        charge_theory_to_budget=bool(rcfg["charge_theory_to_budget"]),
        limits=dict(rcfg["limits"]),
    )
    core = ProtoMindCore(cfg)
    ps = PersistentEndoState(compact_storage=True, support_policy="historical", track_lineage=True)
    for _ in range(p_freeze):
        core.step_period()
        u16 = ps.update(core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
    e2_ref = next(r for r in e2_runs if r["policy"] == policy and r["seed"] == seed)
    if [int(e) for e in core.promoted_tool_eids] != e2_ref["tool_eids"]:
        errors.append("replay E2 tool_eids mismatch")
        return
    base_a, base_b = u16["tier2a_reducing_min"], u16["tier2b_balanced_min"]
    p16_ever = set(ps.gk_pair.keys())
    p16_edges = set(ps.seen_edges)
    p16_proved = set(ps.proved.keys())
    dm = [p for p in ps.active_tier1_sorted() if C._is_direct_mult(p[0], p[1])]
    refs = ps.refuted_candidates_list()
    ckw = {
        "ground_overlap_size_unit": str(ecfg["ground_overlap_size_unit"]),
        "ground_overlap_max_lhs_size": int(ecfg["ground_overlap_max_lhs_size"]),
        "ground_overlap_max_rhs_size": int(ecfg["ground_overlap_max_rhs_size"]),
        "ground_overlap_max_out_size": int(ecfg["ground_overlap_max_out_size"]),
        "ground_overlap_reduce_max_cands_per_round": int(ecfg["ground_overlap_reduce_max_cands_per_round"]),
        "ground_overlap_expand_max_cands_per_round": int(ecfg["ground_overlap_expand_max_cands_per_round"]),
        "verify_max_steps": int(ecfg["verify_max_steps"]),
        "verify_max_depth": int(ecfg["verify_max_depth"]),
        "verify_max_ops": int(ecfg["verify_max_ops"]),
        "dag_max_ops": int(ecfg["dag_max_ops"]),
        "classify_weak": False,
    }
    ur = core.expand_equational_knowledge(
        base_a, base_b, ground_eqs=dm, refuted_cands=[],
        enable_law_ops=True, enable_ground_overlap=True, ground_overlap_direction="reduce",
        enable_refutation_spec=False,
        max_rounds=int(ecfg["base_max_rounds"]),
        max_pool_size_for_next_round=int(ecfg["base_max_pool_size_for_next_round"]),
        **ckw,
    )
    ub = core.expand_equational_knowledge(
        base_a, base_b, ground_eqs=dm, refuted_cands=[],
        enable_law_ops=True, enable_ground_overlap=True, ground_overlap_direction="both",
        enable_refutation_spec=False,
        max_rounds=int(ecfg["base_max_rounds"]),
        max_pool_size_for_next_round=int(ecfg["base_max_pool_size_for_next_round"]),
        **ckw,
    )
    scoped = core.discover_scoped_knowledge(
        refs,
        min_support=int(ecfg["scoped_min_support"]),
        max_pat_sum=int(ecfg["scoped_max_pat_sum"]),
        top_k_refuted=int(ecfg["scoped_top_k_refuted"]),
        verify_max_ops=int(ecfg["verify_max_ops"]),
        dag_max_ops=int(ecfg["dag_max_ops"]),
    )
    uc = core.expand_equational_knowledge(
        base_a, base_b, ground_eqs=dm, refuted_cands=[],
        conditional_horns=scoped["conditional_horn"], bounded_domains=scoped["bounded_domain"],
        cond_detach_max_ground=int(ecfg["cond_detach_max_ground"]),
        cond_detach_max_open=int(ecfg["cond_detach_max_open"]),
        cond_detach_feed_ground=bool(ecfg["cond_detach_feed_ground"]),
        enable_law_ops=True, enable_ground_overlap=True, ground_overlap_direction="reduce",
        enable_refutation_spec=False,
        max_rounds=int(ecfg["base_max_rounds"]),
        max_pool_size_for_next_round=int(ecfg["base_max_pool_size_for_next_round"]),
        **ckw,
    )
    if ur["new_min_total"] != e2_ref["arms"]["UNIFIED_GL_REDUCE"]["new_min_total"]:
        errors.append("replay E2 UR new_min_total mismatch")
    if ub["new_min_total"] != e2_ref["arms"]["UNIFIED_GL_BOTH"]["new_min_total"]:
        errors.append("replay E2 UB new_min_total mismatch")
    if uc["new_min_total"] != e2_ref["arms"]["UNIFIED_WITH_COND"]["new_min_total"]:
        errors.append("replay E2 UC new_min_total mismatch")
    if len(uc["detached_ground_records"]) != e2_ref["cond_detach_total_proved"]:
        errors.append("replay E2 cond_detach_total_proved mismatch")

    # Verify UB renamed BFS self-entailment on live replay (m-1/m-4)
    ub_r = [(d["lhs"], d["rhs"]) for d in ub["combined_min_reducing"]]
    ub_b = [(d["lhs"], d["rhs"]) for d in ub["combined_min_balanced"]]
    uc_chk, uc_sc, uc_fl = _check_renamed_self(ub_r, ub_b, ent2, int(reg2["entailment_var_rename_offset"]))
    if uc_sc != 0 or uc_fl != 0 or uc_chk != e2_ref["renamed_bfs"]["UNIFIED_GL_BOTH"]["checked"]:
        errors.append(f"replay E2 UB renamed BFS mismatch/fail: {(uc_chk, uc_sc, uc_fl)}")

    # Verify UB bridge parent_laws really come from expanding_proved_records
    ub_exp_ks = {C._eq_key_pair(d["lhs"], d["rhs"]) for d in ub["expanding_proved_records"]}
    ur_ks = {C._eq_key_pair(d["lhs"], d["rhs"]) for d in (ur["combined_min_reducing"] + ur["combined_min_balanced"])}
    br_cnt = 0
    for lw in ub["new_reducing_min"] + ub["new_balanced_min"]:
        if int(lw.get("round_discovered", 0)) >= 2 and lw.get("source") in NON_EXPAND_OPS:
            if C._eq_key_pair(lw["lhs"], lw["rhs"]) not in ur_ks:
                if any(C._eq_key_pair(p[0], p[1]) in ub_exp_ks for p in lw.get("parent_laws", ())):
                    br_cnt += 1
    if br_cnt != e2_ref["ub_expand_seeded_nonexpand_count"]:
        errors.append(f"replay E2 UB bridge count mismatch: {br_cnt} vs {e2_ref['ub_expand_seeded_nonexpand_count']}")

    # E3 replay
    for _ in range(p_freeze + 1, p_future + 1):
        core.step_period()
        ps.update(core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
    cls = ps.classify_new_gks(p16_ever, p16_edges)
    e3_ref = next(r for r in e3_runs if r["policy"] == policy and r["seed"] == seed)
    got_kn = {k: len(cls[k]) for k in ("all_edges_new", "mixed_edges", "old_edges_only")}
    if got_kn != e3_ref["p24_key_new_counts"]:
        errors.append(f"replay E3 p24_key_new_counts mismatch: {got_kn} vs {e3_ref['p24_key_new_counts']}")
    lin24 = ps.build_law_lineage_map()
    peb = {k for k in (set(ps.proved.keys()) - p16_proved) if any(e not in p16_edges for gk in lin24.get(k, ()) for e in ps.gk_ever_edges.get(gk, ()))}
    base_ks = {C._eq_key_pair(d["lhs"], d["rhs"]) for d in (base_a + base_b)}
    ur_hits = len((ur_ks - base_ks) & peb)
    if ur_hits != e3_ref["anticipation"]["UNIFIED_GL_REDUCE"]["hits_proved_edge_backed"]:
        errors.append(f"replay E3 UR anticipation mismatch: {ur_hits}")

    # E4 ENDO_UNIFIED_CARRY replay
    bcfg = reg4["base_rollout_config"]
    aflags = reg4["arms"]["ENDO_UNIFIED_CARRY"]
    allocs4 = max(12000, int(round(bcfg["allocs_per_period"] * scale)))
    cfg4 = CoreConfig(
        seed=seed,
        horizon=int(bcfg["horizon"]),
        periods=int(bcfg["periods"]),
        allocs_per_period=allocs4,
        tool_add_schedule=list(bcfg["tool_add_schedule"]),
        max_consec_cached_eps=int(bcfg["max_consec_cached_eps"]),
        extract_mode=str(bcfg["extract_mode"]),
        policy_mode=str(bcfg["policy_mode"]),
        policy_retain=bool(bcfg["policy_retain"]),
        policy_retain_decay=float(bcfg["policy_retain_decay"]),
        policy_prune_threshold=float(bcfg["policy_prune_threshold"]),
        online_unified_max_rounds=int(bcfg["online_unified_max_rounds"]),
        law_refresh_periods=list(bcfg["law_refresh_periods"]),
        charge_theory_to_budget=bool(bcfg["charge_theory_to_budget"]),
        online_law_feedback=bool(aflags["online_law_feedback"]),
        law_feedback_source=str(aflags["law_feedback_source"]),
        online_eval_uncached_rewrite=bool(aflags["online_eval_uncached_rewrite"]),
        online_carry_derived_laws=bool(aflags["online_carry_derived_laws"]),
        limits=dict(bcfg["limits"]),
    )
    c4 = ProtoMindCore(cfg4)
    for _ in range(cfg4.periods):
        c4.step_period()
    e4_ref = next(r for r in e4_runs if r["arm"] == "ENDO_UNIFIED_CARRY" and r["seed"] == seed)
    ds = set(reg4["derived_law_sources"])
    dh = sum(1 for rec in c4.online_trace_records if any(s in ds for s in rec.get("rule_sources", ())))
    if (
        len(c4.discovered) != e4_ref["discovered_unique"]
        or len(c4.id_key) != e4_ref["bank_size"]
        or int(c4.exec_allocs) != e4_ref["exec_allocs"]
        or int(c4.online_law_hits) != e4_ref["online_law_hits"]
        or int(c4.online_uncached_rewrite_none) != e4_ref["online_uncached_rewrite_none"]
        or int(c4.online_uncached_rewrite_fallback_calls) != e4_ref["online_uncached_rewrite_fallback_calls"]
        or dh != e4_ref["derived_law_trace_hits"]
    ):
        errors.append("replay E4 ENDO_UNIFIED_CARRY mismatch")


def main():
    ap = argparse.ArgumentParser(description="Strictly independent FKC-042 verifier")
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR_DEFAULT))
    ap.add_argument("--require-clean", action="store_true")
    ap.add_argument("--skip-replay", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    errors = []
    _self_assert_no_fkc_imports(errors)

    out_dir = Path(args.out_dir)
    zip_path = out_dir / "run.zip"
    sum_path = out_dir / "summary.json"
    sha_path = out_dir / "SHA256SUMS"
    for p in (zip_path, sum_path, sha_path):
        if not p.is_file():
            print(f"FAIL missing artifact: {p}", flush=True)
            sys.exit(1)

    # Check SHA256SUMS
    sha_lines = [ln.strip() for ln in sha_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    sha_map = {}
    for ln in sha_lines:
        h, nm = ln.split(None, 1)
        sha_map[nm.strip()] = h.strip()
    if sha_map.get("run.zip") != _sha_file(zip_path):
        errors.append("SHA256SUMS mismatch for run.zip")
    if sha_map.get("summary.json") != _sha_file(sum_path):
        errors.append("SHA256SUMS mismatch for summary.json")

    # Check REGISTRATION_SHA256SUMS
    for ln in (REG_DIR / "REGISTRATION_SHA256SUMS").read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        h, nm = ln.split(None, 1)
        if _sha_file(REG_DIR / nm.strip()) != h.strip():
            errors.append(f"REGISTRATION_SHA256SUMS mismatch for {nm.strip()}")

    reg1 = _load_reg("E1_CORE_V1_6_INTEGRITY_AND_REMEDIATIONS.json")
    reg2 = _load_reg("E2_CROSS_FORM_AND_CONDITIONAL_PARTICIPATION.json")
    reg3 = _load_reg("E3_PROSPECTIVE_LAW_AND_EDGE_DEVELOPMENT.json")
    reg4 = _load_reg("E4_STABLE_CONTINUOUS_DEVELOPMENT.json")

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        req = {"manifest.json", "e1.json", "e2.json", "e3.json", "e4.json", "summary.json"}
        if names != req:
            errors.append(f"unexpected run.zip members: {sorted(names)}")
        manifest = parse_strict_json(zf.read("manifest.json").decode("utf-8"))
        e1 = parse_strict_json(zf.read("e1.json").decode("utf-8"))
        e2 = parse_strict_json(zf.read("e2.json").decode("utf-8"))
        e3 = parse_strict_json(zf.read("e3.json").decode("utf-8"))
        e4 = parse_strict_json(zf.read("e4.json").decode("utf-8"))
        zsum = parse_strict_json(zf.read("summary.json").decode("utf-8"))

    dsum = parse_strict_json(sum_path.read_text(encoding="utf-8"))
    if dsum != zsum:
        errors.append("summary.json on disk differs from summary.json inside run.zip")
    if args.require_clean and manifest.get("code_or_registry_dirty") is not False:
        errors.append(f"manifest reports code_or_registry_dirty={manifest.get('code_or_registry_dirty')}")
    if manifest.get("code_sha256", {}).get("protomind_core/sk_engine.py") != reg1["sk_engine_pinned_sha256"]:
        errors.append("manifest sk_engine.py hash mismatch")
    if manifest.get("code_sha256", {}).get("protomind_core/verifier.py") != reg1["verifier_pinned_sha256"]:
        errors.append("manifest verifier.py hash mismatch")
    for rel, h in manifest.get("code_sha256", {}).items():
        if _sha_file(REPO_ROOT / rel) != h:
            errors.append(f"live file hash differs from manifest: {rel}")
    for rel, h in manifest.get("registry_sha256", {}).items():
        if _sha_file(REPO_ROOT / rel) != h:
            errors.append(f"live registry hash differs from manifest: {rel}")

    scale = float(manifest["scale"])
    _verify_live_e1(reg1, scale, e1, errors)

    # E2 verification
    ent2 = reg2["entailment_check_config"]
    off2 = int(reg2["entailment_var_rename_offset"])
    max_ops2 = int(reg2["expansion_config"]["verify_max_ops"])
    dag_ops2 = int(reg2["expansion_config"]["dag_max_ops"])
    e3_by_key = {(r["policy"], r["seed"]): r for r in e3["runs"]}
    if len(e2["runs"]) != 14 or len(e3["runs"]) != 14 or len(e4["runs"]) != 28:
        errors.append(f"unexpected run counts: E2={len(e2['runs'])} E3={len(e3['runs'])} E4={len(e4['runs'])}")

    ldb_cache = {}
    e2_counts = {"horns": 0, "cond_audits": 0, "bridge_audits": 0, "glr_audits": 0, "ren_bfs": 0}
    for r in e2["runs"]:
        key = (r["policy"], r["seed"])
        te = [int(e) for e in r["tool_eids"]]
        db_map, dref, dinv, dunr = verify_sk_dag_nodes(r["tool_dag"], max_steps=8000, max_depth=512, max_ops=dag_ops2)
        if dref or dinv or dunr:
            errors.append(f"E2 {key} tool_dag invalid")
            continue
        ldb = [db_map[e] for e in te]
        ldb_cache[key] = ldb

        base_p = r["base_a_pairs"] + r["base_b_pairs"]
        lo_u = _dedup_pairs(r["lo_r"] + r["lo_b"] + base_p)
        lo_eu = _dedup_pairs(r["lo_ext_r"] + r["lo_ext_b"] + base_p)
        ur_u = _dedup_pairs(r["ur_r"] + r["ur_b"] + base_p)

        for anm, pairs in (("lo_r", r["lo_r"]), ("lo_b", r["lo_b"]), ("lo_ext_r", r["lo_ext_r"]), ("lo_ext_b", r["lo_ext_b"]), ("ur_r", r["ur_r"]), ("ur_b", r["ur_b"])):
            for l, rr_ in pairs:
                if pat_has_primitive_ks(l, te) or pat_has_primitive_ks(rr_, te):
                    errors.append(f"E2 {key} {anm} primitive K/S leak")

        for anm, rr_p, rb_p in (("LAW_ONLY_ITER", r["lo_r"], r["lo_b"]), ("UNIFIED_GL_REDUCE", r["ur_r"], r["ur_b"])):
            rc, rsc, rf = _check_renamed_self(rr_p, rb_p, ent2, off2)
            e2_counts["ren_bfs"] += rc
            if rsc != 0 or rf != 0 or rc != r["renamed_bfs"][anm]["checked"]:
                errors.append(f"E2 {key} {anm} renamed BFS fail/mismatch: {(rc, rsc, rf)}")
        ub_rb = r["renamed_bfs"]["UNIFIED_GL_BOTH"]
        if ub_rb["shortcuts"] != 0 or ub_rb["failures"] != 0:
            errors.append(f"E2 {key} UB renamed BFS nonzero shortcut/fail")

        bd_map = {C._eq_key_pair(b[0], b[1]): list(b[2]) for b in r["bounded_domains_map"]}
        for cert in r["conditional_horn_certs"]:
            e2_counts["horns"] += 1
            if not _check_horn_cert(cert, bd_map, ldb, max_ops2):
                errors.append(f"E2 {key} conditional horn cert failed")

        p16_ever_set = set(e3_by_key[key]["p16_ever_keys_sorted"]) if key in e3_by_key else set()
        nev = 0
        for ca in r["cond_detach_audits"]:
            e2_counts["cond_audits"] += 1
            if pat_has_primitive_ks(ca["lhs"], te) or pat_has_primitive_ks(ca["rhs"], te):
                errors.append(f"E2 {key} cond_detach primitive K/S")
            if _eq_key_str(ca["lhs"], ca["rhs"]) in p16_ever_set:
                errors.append(f"E2 {key} cond_detach already in p16_ever")
            st_g, _ = verify_open_equiv_db(ca["lhs"], ca["rhs"], ldb, max_steps=6000, max_depth=512, max_ops=max_ops2)
            if st_g != VerifyStatus.PROVED:
                errors.append(f"E2 {key} cond_detach ground eq not PROVED")
            if not _check_entailment(ca["lhs"], ca["rhs"], r["lo_r"], r["lo_b"], lo_u, ca["entailment_vs_lo"], ldb, ent2):
                errors.append(f"E2 {key} cond_detach entailment witness failed")
            if ca["entailment_vs_lo"]["status"] in ("NOT_ENTAILED_ESTABLISHED", "UNESTABLISHED_WITHIN_BUDGET"):
                nev += 1
        if nev != r["cond_detach_not_ent_ver_vs_lo"]:
            errors.append(f"E2 {key} cond_detach_not_ent_ver mismatch")

        ur_ks = {_eq_key_str(l, rr_) for l, rr_ in (r["ur_r"] + r["ur_b"])}
        for ba in r["ub_expand_seeded_nonexpand_audits"]:
            e2_counts["bridge_audits"] += 1
            if int(ba["round_discovered"]) < 2 or ba["source"] not in NON_EXPAND_OPS:
                errors.append(f"E2 {key} invalid bridge law metadata")
            if _eq_key_str(ba["lhs"], ba["rhs"]) in ur_ks:
                errors.append(f"E2 {key} bridge law present in UR")
            if not ba.get("parent_laws"):
                errors.append(f"E2 {key} bridge law missing parent_laws")
            if not _check_entailment(ba["lhs"], ba["rhs"], r["ur_r"], r["ur_b"], ur_u, ba["entailment_vs_ur"], ldb, ent2):
                errors.append(f"E2 {key} bridge entailment witness failed")
        if len(r["ub_expand_seeded_nonexpand_audits"]) != r["ub_expand_seeded_nonexpand_count"]:
            errors.append(f"E2 {key} bridge count mismatch")

        for ga in r["ur_glr_absent_lo_ext_audits"]:
            e2_counts["glr_audits"] += 1
            if not _check_entailment(ga["lhs"], ga["rhs"], r["lo_ext_r"], r["lo_ext_b"], lo_eu, ga["entailment_vs_lo_ext"], ldb, ent2):
                errors.append(f"E2 {key} ur_glr entailment witness failed")

    # E2 Wilcoxon & verdict recomputation
    s_e2 = [r for r in e2["runs"] if r["policy"] == "survival"]
    u_e2 = [r for r in e2["runs"] if r["policy"] == "uniform"]
    s_c = [r["cond_detach_not_ent_ver_vs_lo"] for r in s_e2]
    u_b = [r["ub_expand_seeded_nonexpand_count"] for r in u_e2]
    if sum(1 for v in s_c if v >= 1) != e2["H2b"]["metrics"]["surv_cond_new_ground_not_ent_ver_ge_1_count"]:
        errors.append("H2b seed count mismatch")
    if round(_wilcoxon_gt(s_c), 6) != e2["H2b"]["metrics"]["surv_cond_new_ground_not_ent_ver_wilcoxon_p"]:
        errors.append("H2b Wilcoxon p mismatch")
    if sum(1 for v in u_b if v >= 1) != e2["H2c"]["metrics"]["unif_expand_seeded_nonexpand_absent_from_ur_ge_1_count"]:
        errors.append("H2c seed count mismatch")
    if round(_wilcoxon_gt(u_b), 6) != e2["H2c"]["metrics"]["unif_expand_seeded_nonexpand_absent_from_ur_wilcoxon_p"]:
        errors.append("H2c Wilcoxon p mismatch")

    # E3 verification
    ent3 = reg3["entailment_check_config"]
    max_ops3 = int(reg3["explanation_config"]["law_max_ops"])
    e2_by_key = {(r["policy"], r["seed"]): r for r in e2["runs"]}
    e3_counts = {"ground_eqs": 0, "traces": 0, "antic_audits": 0}
    for r in e3["runs"]:
        key = (r["policy"], r["seed"])
        r2 = e2_by_key[key]
        ldb = ldb_cache.get(key)
        if ldb is None:
            continue
        te = [int(e) for e in r2["tool_eids"]]
        act_set = set(r["p16_active_keys_sorted"])
        ever_set = set(r["p16_ever_keys_sorted"])
        edge_set = {tuple(e) for e in r["p16_seen_edges_sorted"]}
        for (tl, tr), es in zip(r["prosp_targets"], r["prosp_target_edges"]):
            if _eq_key_str(tl, tr) in ever_set:
                errors.append(f"E3 {key} prospective key leak")
            if any(tuple(e) in edge_set for e in es):
                errors.append(f"E3 {key} prospective edge leak")
        for gks, (gl, gr) in r["used_p16_ground_eqs"].items():
            e3_counts["ground_eqs"] += 1
            if gks not in act_set or _eq_key_str(gl, gr) != gks:
                errors.append(f"E3 {key} used ground eq not in p16_active")
            if pat_has_primitive_ks(gl, te) or pat_has_primitive_ks(gr, te):
                errors.append(f"E3 {key} used ground eq primitive K/S")
            st_g, _ = verify_open_equiv_db(gl, gr, ldb, max_steps=6000, max_depth=512, max_ops=max_ops3)
            if st_g != VerifyStatus.PROVED:
                errors.append(f"E3 {key} used ground eq not PROVED")

        regimes = {
            "T2ab": (r2["base_a_pairs"], r2["base_b_pairs"]),
            "LAW_ONLY_ITER": (r2["lo_r"], r2["lo_b"]),
            "UNIFIED_GL_REDUCE": (r2["ur_r"], r2["ur_b"]),
            "T2ab_T1": (r2["base_a_pairs"], r2["base_b_pairs"]),
            "UNIFIED_GL_REDUCE_T1": (r2["ur_r"], r2["ur_b"]),
        }
        for pnm, tkey, is_loo in (
            ("prospective_all_edges_new", "prosp_targets", False),
            ("prospective_old_edges_only", "reexp_targets", False),
            ("loo_active_p16", "loo_targets", True),
        ):
            targs = r[tkey]
            panel = r[pnm]
            for rnm, (rr_p, rb_p) in regimes.items():
                pr = panel[rnm]
                if pr["covered"] != len(pr["traces"]) or pr["total"] != len(targs):
                    errors.append(f"E3 {key} {pnm}.{rnm} count mismatch")
                for rec in pr["traces"]:
                    e3_counts["traces"] += 1
                    tl, tr = targs[int(rec["i"])]
                    ex_k = _eq_key_str(tl, tr) if is_loo else None
                    ok, gb, sb = _replay_e3_trace(tl, tr, rec["t"], rr_p, rb_p, act_set, ex_k)
                    if not ok or gb or sb:
                        errors.append(f"E3 {key} {pnm}.{rnm}[{rec['i']}] trace fail ok={ok} gb={gb} sb={sb}")

        base_p = r2["base_a_pairs"] + r2["base_b_pairs"]
        lo_eu = _dedup_pairs(r2["lo_ext_r"] + r2["lo_ext_b"] + base_p)
        for aa in r["ur_only_antic_proved_eb_audits"]:
            e3_counts["antic_audits"] += 1
            if not _check_entailment(aa["lhs"], aa["rhs"], r2["lo_ext_r"], r2["lo_ext_b"], lo_eu, aa["entailment_vs_lo_ext"], ldb, ent3):
                errors.append(f"E3 {key} anticipation entailment witness failed")

    s_e3 = [r for r in e3["runs"] if r["policy"] == "survival"]
    s_ur = [r["anticipation"]["UNIFIED_GL_REDUCE"]["hits_proved_edge_backed"] for r in s_e3]
    s_le = [r["anticipation"]["LAW_ONLY_EXTENDED"]["hits_proved_edge_backed"] for r in s_e3]
    if sum(1 for a, b in zip(s_ur, s_le) if a > b) != e3["H3b"]["metrics"]["surv_ur_gt_lo_ext_edge_backed_proved_count"]:
        errors.append("H3b seed count mismatch")
    if round(_wilcoxon_gt([a - b for a, b in zip(s_ur, s_le)]), 6) != e3["H3b"]["metrics"]["surv_ur_gt_lo_ext_edge_backed_proved_wilcoxon_p"]:
        errors.append("H3b Wilcoxon p mismatch")
    s_t2 = [r["prospective_all_edges_new"]["T2ab"]["covered"] for r in s_e3]
    s_lo = [r["prospective_all_edges_new"]["LAW_ONLY_ITER"]["covered"] for r in s_e3]
    s_t1 = [r["prospective_all_edges_new"]["T2ab_T1"]["covered"] for r in s_e3]
    if sum(1 for a, b in zip(s_t1, s_t2) if a > b) != e3["H3c"]["metrics"]["surv_t2ab_t1_gt_t2ab_count"]:
        errors.append("H3c T1 seed count mismatch")
    if round(_wilcoxon_gt([a - b for a, b in zip(s_t1, s_t2)]), 6) != e3["H3c"]["metrics"]["surv_t2ab_t1_gt_t2ab_wilcoxon_p"]:
        errors.append("H3c T1 Wilcoxon p mismatch")
    if sum(1 for a, b, c in zip(s_t1, s_t2, s_lo) if (a - b) > (c - b)) != e3["H3c"]["metrics"]["surv_t1_gain_gt_law_iter_gain_count"]:
        errors.append("H3c T1 vs LO seed count mismatch")
    if round(_wilcoxon_gt([(a - b) - (c - b) for a, b, c in zip(s_t1, s_t2, s_lo)]), 6) != e3["H3c"]["metrics"]["surv_t1_gain_gt_law_iter_gain_wilcoxon_p"]:
        errors.append("H3c T1 vs LO Wilcoxon p mismatch")

    # E4 verification
    ds = set(reg4["derived_law_sources"])
    max_ops4 = int(reg4["verify_max_ops"])
    dag_ops4 = int(reg4["dag_max_ops"])
    e4_counts = {"traces": 0, "nf_eval": 0, "nf_fb": 0, "unique_laws": 0}
    for r in e4["runs"]:
        tag = f"{r['arm']}:{r['seed']}"
        if r["dangling_or_cyclic_errors"] != 0:
            errors.append(f"E4 {tag} dangling_or_cyclic_errors != 0")
        if r["exec_allocs"] > r["total_cap"]:
            errors.append(f"E4 {tag} exec_allocs > total_cap")
        if r["online_uncached_rewrite_fallback_calls"] != r["online_uncached_rewrite_none"]:
            errors.append(f"E4 {tag} fallback != none")
        prev5 = {"tested": 0, "proved": 0, "refuted": 0, "invalid": 0, "unresolved": 0}
        for sn in r["online_law_snapshots"]:
            c5, d5 = sn["status_5key_cum"], sn["status_5key_delta"]
            if c5["tested"] != c5["proved"] + c5["refuted"] + c5["invalid"] + c5["unresolved"]:
                errors.append(f"E4 {tag} snap cum 5-key mismatch")
            if d5["tested"] != d5["proved"] + d5["refuted"] + d5["invalid"] + d5["unresolved"]:
                errors.append(f"E4 {tag} snap delta 5-key mismatch")
            for k5 in prev5:
                if int(c5[k5]) - int(prev5[k5]) != int(d5[k5]):
                    errors.append(f"E4 {tag} snap delta diff mismatch on {k5}")
            prev5 = dict(c5)
        if not reg4["arms"][r["arm"]]["online_law_feedback"]:
            continue
        dag = r["tool_dag"]
        db_map, dref, dinv, dunr = verify_sk_dag_nodes(dag, max_steps=8000, max_depth=512, max_ops=dag_ops4)
        if dref or dinv or dunr:
            errors.append(f"E4 {tag} tool_dag invalid")
            continue
        sk_memo = {0: ("K", 1), 1: ("S", 1)}

        def _exp_eid(eid: int):
            if eid in sk_memo:
                return sk_memo[eid]
            nd = dag.get(str(eid))
            if nd is None:
                sk_memo[eid] = None
                return None
            lf = _exp_eid(int(nd["left"]))
            rg = _exp_eid(int(nd["right"]))
            if lf is None or rg is None or (lf[1] + rg[1]) > 2048:
                sk_memo[eid] = None
                return None
            val = ((lf[0], rg[0]), lf[1] + rg[1])
            sk_memo[eid] = val
            return val

        law_ok = {}
        sn_rules = []
        sn_ldb = []
        for sn in r["online_law_snapshots"]:
            ste = [int(e) for e in sn["tool_eids"]]
            ldb = [db_map[e] for e in ste]
            sn_ldb.append(ldb)
            rl_list = []
            for lw in sn["laws"]:
                lk = (tuple(ste), C._eq_key_pair(lw["lhs"], lw["rhs"]))
                if lk not in law_ok:
                    e4_counts["unique_laws"] += 1
                    st_l, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=6000, max_depth=512, max_ops=max_ops4)
                    law_ok[lk] = (st_l == VerifyStatus.PROVED)
                rl_list.append((lw["lhs"], lw["rhs"], lw.get("source", ""), law_ok[lk]))
            sn_rules.append((ste, rl_list))

        def _to_ex(p, ste):
            if isinstance(p, int):
                v = _exp_eid(ste[p])
                return None if v is None else v[0]
            lf = _to_ex(p[0], ste)
            rg = _to_ex(p[1], ste)
            return None if (lf is None or rg is None) else (lf, rg)

        nf_cache = {}
        dh_recount = 0
        for rec in r["online_trace_records"]:
            e4_counts["traces"] += 1
            si = int(rec["snapshot_idx"])
            ste, rl_list = sn_rules[si]
            cur = rec["orig"]
            step_srcs = []
            for st in rec["trace"]:
                rl_, rr_, rsrc, lok = rl_list[int(st["law_idx"])]
                if not lok:
                    errors.append(f"E4 {tag} unproved law used")
                    break
                step_srcs.append(rsrc)
                if st.get("direction", "fwd") != "fwd":
                    errors.append(f"E4 {tag} trace step direction mismatch")
                    break
                sub = C._get_sub_at_path(cur, st["path"])
                env = {}
                if sub is None or not C._match_pat(rl_, sub, env) or not pat_vars(rr_).issubset(env.keys()):
                    errors.append(f"E4 {tag} trace step match fail")
                    break
                if "subst" in st and {str(k): v for k, v in env.items()} != st["subst"]:
                    errors.append(f"E4 {tag} trace step subst mismatch")
                    break
                cur = C._rep_path(cur, tuple(st["path"]), C._subst_pat_int(rr_, env))
            if cur != rec["rewritten"]:
                errors.append(f"E4 {tag} trace endpoint mismatch")
            if any(s in ds for s in step_srcs):
                dh_recount += 1
            nk = (si, C._pat_to_str_key(rec["orig"]), C._pat_to_str_key(rec["rewritten"]))
            if nk not in nf_cache:
                exo = _to_ex(rec["orig"], ste)
                exr = _to_ex(rec["rewritten"], ste)
                if exo is not None and exr is not None:
                    oko, _, cao, _, cbo, _, _, _, _ = SK.eval_demand(exo, rules=None, need_raw=False, **NF_LIMITS)
                    okr, _, car, _, cbr, _, _, _, _ = SK.eval_demand(exr, rules=None, need_raw=False, **NF_LIMITS)
                else:
                    oko = okr = False
                    cao = cbo = car = cbr = None
                if oko and okr:
                    e4_counts["nf_eval"] += 1
                    nf_cache[nk] = ((cao, cbo) == (car, cbr))
                else:
                    e4_counts["nf_fb"] += 1
                    st_e, _ = verify_open_equiv_db(rec["orig"], rec["rewritten"], sn_ldb[si], max_steps=6000, max_depth=512, max_ops=max_ops4)
                    nf_cache[nk] = (st_e == VerifyStatus.PROVED)
            if not nf_cache[nk]:
                errors.append(f"E4 {tag} NF mismatch")
        if dh_recount != r["derived_law_trace_hits"]:
            errors.append(f"E4 {tag} derived_law_trace_hits mismatch: {dh_recount} vs {r['derived_law_trace_hits']}")

    carry_dh = [r["derived_law_trace_hits"] for r in e4["runs"] if r["arm"] == "ENDO_UNIFIED_CARRY"]
    if sum(1 for v in carry_dh if v >= 1) != e4["H4b"]["metrics"]["carry_derived_hit_seeds_ge_1_count"]:
        errors.append("H4b seed count mismatch")
    if round(_wilcoxon_gt(carry_dh), 6) != e4["H4b"]["metrics"]["carry_derived_hit_count_wilcoxon_p"]:
        errors.append("H4b Wilcoxon p mismatch")

    # Re-evaluate all 10 registered hypothesis verdicts strictly from pass_criteria
    reg_pairs = [
        ("H1a", e1["H1a"], reg1["hypotheses"]["H1a"]["pass_criteria"]),
        ("H1b", e1["H1b"], reg1["hypotheses"]["H1b"]["pass_criteria"]),
        ("H2a", e2["H2a"], reg2["hypotheses"]["H2a"]["pass_criteria"]),
        ("H2b", e2["H2b"], reg2["hypotheses"]["H2b"]["pass_criteria"]),
        ("H2c", e2["H2c"], reg2["hypotheses"]["H2c"]["pass_criteria"]),
        ("H3a", e3["H3a"], reg3["hypotheses"]["H3a"]["pass_criteria"]),
        ("H3b", e3["H3b"], reg3["hypotheses"]["H3b"]["pass_criteria"]),
        ("H3c", e3["H3c"], reg3["hypotheses"]["H3c"]["pass_criteria"]),
        ("H4a", e4["H4a"], reg4["hypotheses"]["H4a"]["pass_criteria"]),
        ("H4b", e4["H4b"], reg4["hypotheses"]["H4b"]["pass_criteria"]),
    ]
    sup_cnt = 0
    for hid, blk, crit in reg_pairs:
        exp_v = "SUPPORTED" if _eval_criteria(blk["metrics"], crit) else "NOT_SUPPORTED"
        if exp_v != blk["verdict"] or exp_v != dsum["verdicts"].get(hid):
            errors.append(f"verdict mismatch for {hid}: recomputed={exp_v} block={blk['verdict']} summary={dsum['verdicts'].get(hid)}")
        if exp_v == "SUPPORTED":
            sup_cnt += 1
    if sup_cnt != dsum.get("supported_count"):
        errors.append(f"supported_count mismatch: {sup_cnt} vs {dsum.get('supported_count')}")

    if not args.skip_replay:
        _verify_live_replay(reg2, reg3, reg4, scale, e2["runs"], e3["runs"], e4["runs"], errors)

    wall = round(time.perf_counter() - t0, 3)
    if errors:
        print(f"FAIL ({len(errors)} errors, {wall}s):", flush=True)
        for e in errors[:40]:
            print(f"  - {e}", flush=True)
        sys.exit(1)
    print(
        f"PASS FKC-042 independent verifier | scale={scale} tally={sup_cnt}/10 "
        f"clean={not manifest.get('code_or_registry_dirty')} replay={not args.skip_replay} "
        f"e2={e2_counts} e3={e3_counts} e4={e4_counts} wall={wall}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
