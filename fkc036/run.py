"""FKC-036 prospectively registered experiment runner.

Executes three cleanly separated studies on CPU only (zero gradient):
  - E1: 3-valued verifier isolation, control battery, sk_engine vs fkc031 equivalence,
        and separate read-only re-audit of frozen FKC-035 `run.zip`.
  - E2: Standalone `protomind_core` v1.0.0 autonomous knowledge expansion in pure {S, K}
        (4 matched-alloc arms, zero episode cap + cache-stall rollover, strict d x d laws
        with full-bank ground substitution, random & observed contextual RewriteTrace
        simplification, external naive uniform solver transfer vs WITH_RAND_TOOLS and
        nontrivial PRIM_ONLY_H15, and JSON checkpoint round-trip determinism).
  - E3: Independent Curry-Howard IPC(->) reference replication with strict non-subsumption
        `strict_mg_beyond_raw7` (zero cross-world fusion with E2).

EVALUATOR_ONLY reference panels are read strictly post-hoc inside this runner and are
never exposed to `protomind_core`.
"""

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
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
    dumps_strict_json,
    parse_strict_json,
    run_control_battery,
    run_external_uniform_solver,
    verify_ipc_lemma_library,
    verify_open_equiv_db,
    verify_rewrite_trace,
    verify_sk_dag_nodes,
)
from protomind_core.sk_engine import eval_demand as core_eval_demand
from protomind_core.verifier import (
    infer_single_step_witness,
    pat_has_primitive_ks,
)

from fkc031.sk_core import eval_demand as ref_fkc031_eval_demand
from fkc034.sk_core import build_panels
from fkc035.ipc_stack import (
    TYPE_K,
    TYPE_S,
    _count_bench_subsumed,
    _expand_to_prim_rpn,
    _stack_sig,
    _type_sig,
    build_ipc_panels,
    filter_most_general,
    format_type,
    hm_infer_canon_key,
    mp_unify,
    stable_type_key,
    subsumes,
    type_nvars,
    type_size,
    type_to_json,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FKC_DIR = REPO_ROOT / "fkc036"
REG_DIR = FKC_DIR / "registry"
CORE_DIR = REPO_ROOT / "protomind_core"

CODE_FILES_TO_HASH = [
    "protomind_core/__init__.py",
    "protomind_core/__main__.py",
    "protomind_core/sk_engine.py",
    "protomind_core/verifier.py",
    "protomind_core/core.py",
    "fkc036/__init__.py",
    "fkc036/run.py",
    "fkc036/verify.py",
]

REGISTRY_FILES = [
    "E1_RELIABLE_VERIFICATION.json",
    "E2_PROTOMIND_CORE_V1.json",
    "E3_IPC_REFERENCE.json",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info():
    def run_git(args):
        cp = subprocess.run(
            ["git", "-C", str(REPO_ROOT)] + args,
            capture_output=True,
            text=True,
            check=False,
        )
        return cp.stdout.strip() if cp.returncode == 0 else None

    head = run_git(["rev-parse", "HEAD"])
    branch = run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    st = run_git(["status", "--porcelain", "--", "protomind_core", "fkc036"]) or ""
    dirty_lines = []
    for ln in st.splitlines():
        p = ln[3:].strip().strip('"')
        if p.startswith("fkc036/results") or "__pycache__" in p:
            continue
        dirty_lines.append(ln)
    return {
        "head": head,
        "branch": branch,
        "code_or_registry_dirty": bool(dirty_lines),
        "dirty_entries": dirty_lines,
    }


def load_and_check_registry():
    sums_path = REG_DIR / "REGISTRATION_SHA256SUMS"
    expected = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, fn = line.split(None, 1)
        expected[fn.strip()] = digest.strip()
    if sorted(expected.keys()) != sorted(REGISTRY_FILES):
        raise RuntimeError(f"Unexpected REGISTRATION_SHA256SUMS entries: {sorted(expected.keys())}")

    regs = {}
    hashes = {"REGISTRATION_SHA256SUMS": sha256_file(sums_path)}
    for fn in REGISTRY_FILES:
        p = REG_DIR / fn
        got = sha256_file(p)
        if got != expected[fn]:
            raise RuntimeError(f"Registry SHA-256 mismatch on {fn}: {got} != {expected[fn]}")
        hashes[fn] = got
        regs[fn] = parse_strict_json(p.read_bytes())
    return regs, hashes


def exact_wilcoxon_onesided_gt(diffs):
    """Exact one-sided Wilcoxon signed-rank p-value for H1: median(diffs) > 0."""
    nz = [d for d in diffs if d != 0]
    m = len(nz)
    if m == 0:
        return 1.0
    indexed = sorted(enumerate(nz), key=lambda kv: abs(kv[1]))
    ranks = [0.0] * m
    i = 0
    while i < m:
        j = i
        ai = abs(indexed[i][1])
        while j + 1 < m and abs(indexed[j + 1][1]) == ai:
            j += 1
        avg_r = 0.5 * (i + 1 + j + 1)
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    obs = sum(r for d, r in zip(nz, ranks) if d > 0)
    ge = 0
    total = 1 << m
    for mask in range(total):
        w = 0.0
        for b in range(m):
            if (mask >> b) & 1:
                w += ranks[b]
        if w >= obs - 1e-12:
            ge += 1
    return ge / float(total)


def safe_ratio(treat, ctrl):
    if ctrl == 0:
        return None
    return round(treat / float(ctrl), 6)


def check_ast_isolation():
    fkc_imports = []
    for p in sorted(CORE_DIR.glob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name == "fkc" or a.name.startswith("fkc"):
                        fkc_imports.append({"file": p.name, "module": a.name})
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "fkc" or mod.startswith("fkc"):
                    fkc_imports.append({"file": p.name, "module": mod})

    v_mods = []
    v_rel = []
    vtree = ast.parse((CORE_DIR / "verifier.py").read_text(encoding="utf-8"))
    for node in ast.walk(vtree):
        if isinstance(node, ast.Import):
            for a in node.names:
                v_mods.append(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                v_rel.append(node.module or ".")
            elif node.module:
                v_mods.append(node.module.split(".")[0])
    uniq_v = sorted(set(v_mods))
    stdlib_ok = (len(v_rel) == 0) and all(m in sys.stdlib_module_names for m in uniq_v)
    return {
        "protomind_core_zero_fkc_imports": len(fkc_imports) == 0,
        "fkc_imports_found": fkc_imports,
        "verifier_imports": uniq_v,
        "verifier_relative_imports": v_rel,
        "verifier_stdlib_only_imports": stdlib_ok,
    }


def _sk_abstract(var, expr):
    """Standard {S, K} bracket abstraction (with I = S K K) for equivalence probing."""
    if expr == var:
        return (("S", "K"), "K")
    if isinstance(expr, tuple):
        return (("S", _sk_abstract(var, expr[0])), _sk_abstract(var, expr[1]))
    return ("K", expr)


def _canon_key_to_sk(key):
    """Convert canonical key (arity, body) without nested 'L' (or with 'L') to pure {S, K}."""
    arity, body = key

    def to_sk(node, cur_level):
        if isinstance(node, int):
            return node
        if isinstance(node, tuple) and node[0] == "L":
            sub_a, sub_b = node[1], node[2]
            inner = to_sk(sub_b, cur_level + sub_a)
            for v in range(cur_level + sub_a - 1, cur_level - 1, -1):
                inner = _sk_abstract(v, inner)
            return inner
        return (to_sk(node[0], cur_level), to_sk(node[1], cur_level))

    res = to_sk(body, arity)
    for v in range(arity - 1, -1, -1):
        res = _sk_abstract(v, res)
    return res


def run_engine_equivalence(sk_panels, limits):
    t0 = time.perf_counter()
    by_l = {1: ["K", "S"]}
    seen_keys = set()
    trees_checked = 0
    raw_mismatches = 0
    for L in range(1, 8):
        if L > 1:
            cur = []
            for l1 in range(1, L):
                for a in by_l[l1]:
                    for b in by_l[L - l1]:
                        cur.append((a, b))
            by_l[L] = cur
        for t in by_l[L]:
            cr = core_eval_demand(t, need_raw=False, **limits)
            fr = ref_fkc031_eval_demand(t, need_raw=False, **limits)
            trees_checked += 1
            if cr != fr:
                raw_mismatches += 1
            if cr[0]:
                seen_keys.add((cr[2], cr[4]))

    set_exact = seen_keys == sk_panels["raw_sk_7"]

    u_ext_checked = 0
    u_ext_mismatches = 0
    u_ext_normalized = 0
    for key in sorted(sk_panels["u_ext"], key=repr):
        arity, body = key
        # Check open canonical body directly AND bracket-abstracted SK term
        cr_o = core_eval_demand(body, base_level=arity, need_raw=False, **limits)
        fr_o = ref_fkc031_eval_demand(body, base_level=arity, need_raw=False, **limits)
        u_ext_checked += 1
        if cr_o != fr_o:
            u_ext_mismatches += 1
        if cr_o[0]:
            u_ext_normalized += 1
        sk_t = _canon_key_to_sk(key)
        cr_s = core_eval_demand(sk_t, need_raw=False, **limits)
        fr_s = ref_fkc031_eval_demand(sk_t, need_raw=False, **limits)
        if cr_s != fr_s:
            u_ext_mismatches += 1

    return {
        "raw_sk_7_trees_checked": trees_checked,
        "raw_sk_7_unique_keys": len(seen_keys),
        "raw_sk_7_matches_panel_set": set_exact,
        "raw_sk_7_mismatches": raw_mismatches,
        "u_ext_keys_checked": u_ext_checked,
        "u_ext_open_normalized": u_ext_normalized,
        "u_ext_mismatches": u_ext_mismatches,
        "total_mismatches": raw_mismatches + u_ext_mismatches + (0 if set_exact else 1),
        "wall_sec": round(time.perf_counter() - t0, 4),
    }


def run_fkc035_readonly_reaudit(reg_e1):
    t0 = time.perf_counter()
    zpath = REPO_ROOT / reg_e1["parent_archive_path_readonly"]
    exp_sha = reg_e1["parent_archive_sha256"]
    sha_before = sha256_file(zpath)

    with zipfile.ZipFile(zpath, "r") as zf:
        e1 = parse_strict_json(zf.read("e1.json"))
        e2 = parse_strict_json(zf.read("e2.json"))
        e3 = parse_strict_json(zf.read("e3.json"))

    e1_proved = e1_ref = e1_unr = 0
    for arm, lst in e1["arms"].items():
        for rec in lst:
            p, r, u = verify_ipc_lemma_library(rec["extracted_lemmas"], max_nodes=128)
            e1_proved += p
            e1_ref += len(r)
            e1_unr += len(u)

    e2_proved = e2_ref = e2_unr = 0
    db_maps = {}
    for arm, lst in e2["arms"].items():
        for rec in lst:
            dm, r, u = verify_sk_dag_nodes(rec["extracted_dag"], max_steps=8000)
            e2_proved += max(0, len(dm) - 2)
            e2_ref += len(r)
            e2_unr += len(u)
            db_maps[(arm, rec["seed"])] = dm

    e3a_proved = e3a_ref = e3a_unr = e3a_prim_viol = 0
    for arm, lst in e3["e3a"].items():
        for rec in lst:
            leids = rec["lemma_eids"]
            ldb = [db_maps[(arm, rec["seed"])][e] for e in leids]
            for lw in rec["t_min_laws"]:
                if pat_has_primitive_ks(lw["lhs"], leids) or pat_has_primitive_ks(lw["rhs"], leids):
                    e3a_prim_viol += 1
                st, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=8000)
                if st == VerifyStatus.PROVED:
                    e3a_proved += 1
                elif st == VerifyStatus.REFUTED:
                    e3a_ref += 1
                else:
                    e3a_unr += 1

    e3ac = {r["seed"]: r for r in e3["e3a"]["SK_COMPACT_REL"]}
    e3c_nf = {"PROVED": 0, "REFUTED": 0, "UNRESOLVED": 0}
    e3c_struct = {"PROVED": 0, "REFUTED": 0, "UNRESOLVED": 0}
    e3c_pairs = []
    for s_str in sorted(e3["e3c"].keys(), key=int):
        rec = e3["e3c"][s_str]
        s = int(s_str)
        leids = e3ac[s]["lemma_eids"]
        ldb = [db_maps[("SK_COMPACT_REL", s)][e] for e in leids]
        v_laws = [
            {
                "lhs": lw["lhs"],
                "rhs": lw["rhs"],
                "status": VerifyStatus.PROVED.value,
                "weak_class": lw.get("weak_class", "weak_beta"),
            }
            for lw in e3ac[s]["t_min_laws"]
        ]
        for idx, pair in enumerate(rec["simplified_pairs"]):
            st_n, rsn_n = verify_open_equiv_db(pair["orig"], pair["rewritten"], ldb, max_steps=10000)
            e3c_nf[st_n.value] += 1
            st_s, rsn_s, tr_s, _ = infer_single_step_witness(
                pair["orig"], pair["rewritten"], v_laws, len(leids)
            )
            e3c_struct[st_s.value] += 1
            e3c_pairs.append({
                "seed": s,
                "pair_idx": idx,
                "orig": pair["orig"],
                "rewritten": pair["rewritten"],
                "nf_status": st_n.value,
                "nf_reason": rsn_n,
                "structural_status": st_s.value,
                "structural_reason": rsn_s,
                "witness_trace": tr_s,
            })

    sha_after = sha256_file(zpath)
    return {
        "parent_archive_path_readonly": reg_e1["parent_archive_path_readonly"],
        "expected_sha256": exp_sha,
        "sha256_before": sha_before,
        "sha256_after": sha_after,
        "sha256_intact": (sha_before == exp_sha and sha_after == exp_sha),
        "e1_lemmas": {"proved": e1_proved, "refuted": e1_ref, "unresolved": e1_unr},
        "e2_dag_nodes": {"proved": e2_proved, "refuted": e2_ref, "unresolved": e2_unr},
        "e3a_laws": {
            "proved": e3a_proved,
            "refuted": e3a_ref,
            "unresolved": e3a_unr,
            "prim_ks_violations": e3a_prim_viol,
        },
        "e3c_total_pairs": len(e3c_pairs),
        "e3c_nf": e3c_nf,
        "e3c_structural": e3c_struct,
        "e3c_pairs": e3c_pairs,
        "wall_sec": round(time.perf_counter() - t0, 4),
    }


def _score_keys_posthoc(keys_set, sk_panels, u_hard_typable_set, u_hard_untypable_set):
    uh = keys_set & sk_panels["u_hard"]
    return {
        "beyond_sk7": len(keys_set - sk_panels["raw_sk_7"]),
        "u_core": len(keys_set & sk_panels["u_core"]),
        "u_ext": len(keys_set & sk_panels["u_ext"]),
        "u_hard": len(uh),
        "u_hard_typable": len(uh & u_hard_typable_set),
        "u_hard_untypable": len(uh & u_hard_untypable_set),
        "u5_a3": len(keys_set & sk_panels["u5_a3"]),
    }


def _make_core_config(arm_cfg, seed, core_cfg_reg, limits, scale):
    base_alloc = int(core_cfg_reg["allocs_per_period"])
    base_stall = int(core_cfg_reg["max_consec_cached_eps"])
    base_sched = list(core_cfg_reg["tool_add_schedule"])
    if scale < 1.0:
        alloc_p = max(2400, int(round(base_alloc * scale)))
        stall = max(500, int(round(base_stall * scale)))
        sched = [max(1, int(round(x * max(0.4, scale)))) if x > 0 else 0 for x in base_sched]
    else:
        alloc_p = base_alloc
        stall = base_stall
        sched = base_sched
    hs = core_cfg_reg["hindsight_ablation_config"]
    return CoreConfig(
        seed=int(seed),
        periods=int(core_cfg_reg["periods"]),
        allocs_per_period=alloc_p,
        max_consec_cached_eps=stall,
        horizon=int(arm_cfg["horizon"]),
        policy_mode=str(arm_cfg["policy_mode"]),
        expand=bool(arm_cfg["expand"]),
        extract_mode=str(arm_cfg["extract_mode"]),
        tool_add_schedule=sched,
        limits=dict(limits),
        hindsight_update_every_eps=int(hs["update_every_eps"]),
        hindsight_iter_decay=float(hs["iter_decay"]),
        hindsight_epsilon_explore=float(hs["epsilon_explore"]),
        hindsight_backoff_weights=dict(hs["backoff_weights"]),
    )


def run_e2_arm_seed(arm_cfg, seed, reg_e2, sk_panels, u_hard_typ, u_hard_untyp, scale):
    t0 = time.perf_counter()
    core_cfg_reg = reg_e2["core_config"]
    limits = reg_e2["limits"]
    law_cfg = reg_e2["law_synthesis_config"]
    cfg = _make_core_config(arm_cfg, seed, core_cfg_reg, limits, scale)
    core = ProtoMindCore(cfg)

    is_main_uniform = arm_cfg["name"] == "CORE_V1_UNIFORM"
    period_eval_logs = []
    law_trajectory = []
    prev_uh = 0
    prev_b7 = 0

    for p_idx in range(cfg.periods):
        plog = core.step_period()
        # EVALUATOR_ONLY read-only post-hoc scoring
        disc_keys = {core.id_key[e] for e in core.discovered}
        sc = _score_keys_posthoc(disc_keys, sk_panels, u_hard_typ, u_hard_untyp)
        merged = dict(plog)
        merged["eval_only"] = dict(
            sc,
            u_hard_delta=sc["u_hard"] - prev_uh,
            beyond_sk7_delta=sc["beyond_sk7"] - prev_b7,
        )
        prev_uh = sc["u_hard"]
        prev_b7 = sc["beyond_sk7"]
        period_eval_logs.append(merged)

        # Observational law trajectory at P2, P4, P6 on CORE_V1_UNIFORM (P8 added from final laws)
        if is_main_uniform and plog["period"] in (2, 4, 6) and core.promoted_tool_eids:
            saved_th = core.theory_allocs
            snap = core.discover_laws(
                rng_seed=91000 + int(seed) + plog["period"],
                max_tools_2var=int(law_cfg["max_tools_2var"]),
                max_tools_3var=int(law_cfg["max_tools_3var"]),
                rewrite_max_steps=int(law_cfg["rewrite_max_steps"]),
                ground_sub_samples=0,
                run_shuffled_ctrl=False,
            )
            core.theory_allocs = saved_th
            law_trajectory.append({
                "period": plog["period"],
                "n_tools": snap["n_tools"],
                "t_full_count": snap["t_full_count"],
                "t_min_count": snap["t_min_count"],
                "t_min_non_degen_count": snap["t_min_non_degen_count"],
                "t_min_non_degen_frac": snap["t_min_non_degen_frac"],
                "t_min_ge2var_non_degen": snap["t_min_ge2var_non_degen"],
                "t_min_3var_non_degen": snap["t_min_3var_non_degen"],
                "theory_allocs_probe": snap["theory_allocs"],
            })

    disc_keys_final = {core.id_key[e] for e in core.discovered}
    final_sc = _score_keys_posthoc(disc_keys_final, sk_panels, u_hard_typ, u_hard_untyp)
    tool_eids = list(core.promoted_tool_eids)
    dag = core.export_minimal_dag(tool_eids)

    # Archive up to 12 discovered untypable u_hard keys (eval-only summary)
    untyp_eids = sorted(
        e for e in core.discovered if core.id_key[e] in u_hard_untyp
    )
    untyp_sample = [
        {"eid": int(e), "dl": int(core.id_dl[e]), "prim_leaves": int(core.id_leaves[e]), "key": [core.id_key[e][0], _tuple_to_list(core.id_key[e][1])]}
        for e in untyp_eids[:12]
    ]

    derived_med_total = sum(1 for e in range(2, len(core.id_key)) if core.id_derived_mediated[e])
    non_prim_bank = max(0, len(core.id_key) - 2)

    rec = {
        "arm": arm_cfg["name"],
        "seed": int(seed),
        "core_version": CORE_VERSION,
        "config": cfg.to_dict(),
        "wall_sec": round(time.perf_counter() - t0, 4),
        "core_wall_sec": round(core.wall_sec, 4),
        "final": {
            "exec_allocs": int(core.exec_allocs),
            "unique_eval_calls": int(core.unique_eval_calls),
            "cache_hits": int(core.cache_hits),
            "alternative_constructions": int(core.alternative_constructions),
            "abstains": int(core.abstains),
            "abstain_reasons": dict(sorted(core.abstain_reasons.items())),
            "dangling_or_cyclic_errors": int(core.dangling_or_cyclic_errors),
            "total_episodes": int(core.total_episodes),
            "total_steps": int(core.total_steps),
            "discovered_unique": len(core.discovered),
            "bank_size": len(core.id_key),
            "derived_mediated_bank_nodes": derived_med_total,
            "derived_mediated_frac": round(derived_med_total / non_prim_bank, 6) if non_prim_bank > 0 else None,
            "promoted_tool_count": len(tool_eids),
            "observed_tool_trees_count": len(core.observed_tool_trees),
            "max_reuse_depth": max((m["reuse_depth"] for m in core.promoted_meta), default=0),
            "max_prim_leaves": max((m["prim_leaves"] for m in core.promoted_meta), default=1),
            **final_sc,
        },
        "periods": period_eval_logs,
        "promoted_meta": core.promoted_meta,
        "promoted_tool_eids": tool_eids,
        "extracted_dag": dag,
        "untypable_u_hard_sample": untyp_sample,
    }
    if is_main_uniform:
        rec["law_trajectory_obs"] = law_trajectory
    return rec, core


def _tuple_to_list(x):
    if isinstance(x, tuple):
        return [_tuple_to_list(v) for v in x]
    return x


def run_checkpoint_determinism(reg_e2, sk_panels, u_hard_typ, u_hard_untyp, scale, ref_rec=None):
    t0 = time.perf_counter()
    ck_cfg = reg_e2["checkpoint_determinism_check"]
    seed = int(ck_cfg["seed"])
    split_p = int(ck_cfg["split_after_period"])
    arm_cfg = next(a for a in reg_e2["arms"] if a["name"] == ck_cfg["arm"])
    cfg = _make_core_config(arm_cfg, seed, reg_e2["core_config"], reg_e2["limits"], scale)

    c_full = ProtoMindCore(cfg)
    c_full.run_all_periods()

    c_a = ProtoMindCore(cfg)
    for _ in range(split_p):
        c_a.step_period()
    raw_json = dumps_strict_json(c_a.checkpoint())
    loaded_dict = parse_strict_json(raw_json)
    state_only = {k: v for k, v in loaded_dict.items() if k != "wall_sec"}
    state_only["period_logs"] = [
        {k: v for k, v in p.items() if k != "wall_sec"} for p in loaded_dict["period_logs"]
    ]
    state_json = dumps_strict_json(state_only).encode("utf-8")
    c_b = ProtoMindCore.from_checkpoint(loaded_dict)
    while c_b.completed_periods < cfg.periods:
        c_b.step_period()

    dag_full = c_full.export_minimal_dag(c_full.promoted_tool_eids)
    dag_b = c_b.export_minimal_dag(c_b.promoted_tool_eids)
    uh_full = len({c_full.id_key[e] for e in c_full.discovered} & sk_panels["u_hard"])
    uh_b = len({c_b.id_key[e] for e in c_b.discovered} & sk_panels["u_hard"])

    checks = {
        "promoted_tool_eids_eq": c_full.promoted_tool_eids == c_b.promoted_tool_eids,
        "promoted_tool_dag_eq": dag_full == dag_b,
        "bank_size_eq": len(c_full.id_key) == len(c_b.id_key),
        "bank_keys_eq": c_full.id_key == c_b.id_key,
        "exec_allocs_eq": c_full.exec_allocs == c_b.exec_allocs,
        "total_episodes_eq": c_full.total_episodes == c_b.total_episodes,
        "total_steps_eq": c_full.total_steps == c_b.total_steps,
        "discovered_exact_eq": c_full.discovered == c_b.discovered,
        "u_hard_eq": uh_full == uh_b,
    }
    if ref_rec is not None:
        checks["matches_main_e2_run"] = (
            dag_b == ref_rec["extracted_dag"]
            and c_b.exec_allocs == ref_rec["final"]["exec_allocs"]
            and c_b.total_episodes == ref_rec["final"]["total_episodes"]
            and c_b.total_steps == ref_rec["final"]["total_steps"]
            and len(c_b.id_key) == ref_rec["final"]["bank_size"]
            and uh_b == ref_rec["final"]["u_hard"]
        )
    return {
        "seed": seed,
        "arm": ck_cfg["arm"],
        "split_after_period": split_p,
        "checkpoint_json_bytes": len(state_json),
        "checkpoint_sha256": hashlib.sha256(state_json).hexdigest(),
        "checks": checks,
        "exact_match": all(checks.values()),
        "wall_sec": round(time.perf_counter() - t0, 4),
    }


def _count_strict_mg_beyond_raw7(mg_list, mg_raw_sized):
    cnt = 0
    for t in mg_list:
        ts = type_size(t)
        sub = False
        for m, ms in mg_raw_sized:
            if ms > ts:
                break
            if subsumes(m, t):
                sub = True
                break
        if not sub:
            cnt += 1
    return cnt


def run_ipc_arm_strict(arm_cfg, seed, cfg, ipc_panels, scale=1.0):
    """Independent IPC(->) stack machine reusing unmodified fkc035.ipc_stack primitives,
    reporting strict non-subsumed `strict_mg_beyond_raw7`."""
    t0 = time.perf_counter()
    rng = random.Random(int(seed))
    max_nodes = int(cfg["max_type_nodes"])
    gens = int(cfg["generations"])
    iters_per_gen = int(cfg["iters_per_gen"])
    horizon = int(arm_cfg["horizon"])
    base_eps = (
        int(cfg["eps_per_iter_long_no_reuse"])
        if horizon == int(cfg["horizon_long_no_reuse"])
        else int(cfg["eps_per_iter_short"])
    )
    eps_per_iter = max(8, int(round(base_eps * scale)))
    add_sched = list(cfg["lemma_add_schedule"])
    if scale < 1.0:
        add_sched = [max(1, int(round(x * max(0.4, scale)))) if x > 0 else 0 for x in add_sched]
    eps_explore = float(cfg["policy_epsilon_explore"])
    decay = float(cfg["policy_iter_decay"])
    bw = cfg["policy_backoff_weights"]
    w_stk = float(bw["stack_sig"])
    w_goal = float(bw["goal_sig"])
    w_sg = float(bw["stack_x_goal_sig"])
    w_exact = float(bw["stack_x_exact_goal"])

    use_pol = bool(arm_cfg["use_policy"])
    shuf_goal = bool(arm_cfg["shuffle_goal"])
    do_expand = bool(arm_cfg["expand"])
    extract_mode = str(arm_cfg["extract_mode"])

    actions = [TYPE_K, TYPE_S]
    action_labels = ["K", "S"]
    action_leaves = [1, 1]
    action_depth = [0, 0]

    gbuf = [TYPE_K, TYPE_S]
    gset = {TYPE_K, TYPE_S}
    g_proof_dag = {TYPE_K: ["K"], TYPE_S: ["S"]}
    g_min_leaves = {TYPE_K: 1, TYPE_S: 1}
    g_depth = {TYPE_K: 0, TYPE_S: 0}

    extracted_records = []
    lemma_prim_map = {}

    mp_cache = {}
    unique_mp_calls = 0
    total_stack_steps = 0
    total_episodes = 0

    def cached_mp(ft, at):
        nonlocal unique_mp_calls
        k = (ft, at)
        if k in mp_cache:
            return mp_cache[k]
        unique_mp_calls += 1
        r = mp_unify(ft, at, max_nodes=max_nodes)
        mp_cache[k] = r
        return r

    raw7 = ipc_panels["raw_ipc_7"]
    mg_raw_sized = sorted(
        ((m, type_size(m)) for m in ipc_panels["mg_raw_ipc_7"]),
        key=lambda kv: kv[1],
    )
    ipc_hard_ns = ipc_panels["ipc_hard_ns"]
    ipc_bench_ns = ipc_panels["ipc_bench_ns"]

    gen_logs = []
    for gi in range(gens):
        na = 1 + len(actions)
        c_exact = defaultdict(lambda: [0.0] * na)
        c_full = defaultdict(lambda: [0.0] * na)
        c_goal = defaultdict(lambda: [0.0] * na)
        c_stk = defaultdict(lambda: [0.0] * na)
        c_marg = [0.5] * na

        att = Counter()
        suc = Counter()
        gen_hits = 0
        gen_eps = 0

        for it in range(iters_per_gen):
            obs = []
            for _ in range(eps_per_iter):
                goal = gbuf[rng.randrange(len(gbuf))]
                cond_goal = gbuf[rng.randrange(len(gbuf))] if shuf_goal else goal
                gsig = _type_sig(cond_goal)
                att[goal] += 1
                gen_eps += 1
                total_episodes += 1

                stk = []
                lstk = []
                dstk = []
                tok_seq = []
                traj = []
                hit = False

                for t in range(horizon):
                    rem = horizon - t
                    legal = []
                    mpr = cached_mp(stk[-1], stk[-2]) if len(stk) >= 2 else None
                    if mpr is not None:
                        legal.append(0)
                    if len(stk) + 1 <= rem:
                        legal.extend(range(1, na))
                    if not legal:
                        break
                    ss = _stack_sig(stk, rem)
                    if (not use_pol) or (gi == 0 and it == 0) or (rng.random() < eps_explore):
                        act = legal[rng.randrange(len(legal))]
                    else:
                        ve = c_exact.get((ss, cond_goal))
                        vf = c_full.get((ss, gsig))
                        vg = c_goal.get(gsig)
                        vs = c_stk.get(ss)
                        ws = []
                        tw = 0.0
                        for a in legal:
                            w = c_marg[a]
                            if vs is not None:
                                w += w_stk * vs[a]
                            if vg is not None:
                                w += w_goal * vg[a]
                            if vf is not None:
                                w += w_sg * vf[a]
                            if ve is not None:
                                w += w_exact * ve[a]
                            ws.append(w)
                            tw += w
                        u = rng.random() * tw
                        acc = 0.0
                        act = legal[-1]
                        for a, w in zip(legal, ws):
                            acc += w
                            if u <= acc:
                                act = a
                                break

                    total_stack_steps += 1
                    traj.append((ss, act))
                    if act == 0:
                        stk.pop()
                        stk.pop()
                        stk.append(mpr)
                        la = lstk.pop()
                        lb = lstk.pop()
                        lstk.append(la + lb)
                        da = dstk.pop()
                        db = dstk.pop()
                        dstk.append(max(da, db))
                        tok_seq.append("MP")
                    else:
                        idx_a = act - 1
                        stk.append(actions[idx_a])
                        lstk.append(action_leaves[idx_a])
                        dstk.append(action_depth[idx_a] + (1 if act >= 3 else 0))
                        tok_seq.append(action_labels[idx_a])

                    if len(stk) == 1:
                        ft = stk[0]
                        fl = lstk[0]
                        fd = dstk[0]
                        if ft == goal and not hit:
                            hit = True
                            suc[goal] += 1
                            gen_hits += 1
                        if ft not in gset:
                            gset.add(ft)
                            gbuf.append(ft)
                            g_proof_dag[ft] = list(tok_seq)
                            g_min_leaves[ft] = fl
                            g_depth[ft] = fd
                        elif fl < g_min_leaves[ft]:
                            g_min_leaves[ft] = fl
                            g_proof_dag[ft] = list(tok_seq)
                            g_depth[ft] = fd
                        if use_pol and t >= 1:
                            obs.append((ft, _type_sig(ft), list(traj)))

            if use_pol:
                for dct in (c_exact, c_full, c_goal, c_stk):
                    for arr_c in dct.values():
                        for i in range(na):
                            arr_c[i] *= decay
                for ft, fs, tr in obs:
                    for ss, a in tr:
                        c_exact[(ss, ft)][a] += 1.0
                        c_full[(ss, fs)][a] += 1.0
                        c_goal[fs][a] += 1.0
                        c_stk[ss][a] += 1.0
                        c_marg[a] += 0.05

        mg_now = filter_most_general(gset)
        k_add = add_sched[gi] if do_expand and gi < len(add_sched) else 0
        added_this_gen = 0
        if k_add > 0:
            existing = set(actions)
            pool = [t for t in mg_now if t not in existing]
            if extract_mode == "low_reprov_mg":
                pool.sort(key=lambda t: ((suc[t] + 1.0) / (att[t] + 2.0), type_size(t), stable_type_key(t)))
            elif extract_mode == "high_reprov_mg":
                pool.sort(key=lambda t: (-(suc[t] + 1.0) / (att[t] + 2.0), type_size(t), stable_type_key(t)))
            else:
                raise ValueError(f"Unknown IPC extract_mode: {extract_mode}")
            for ch in pool[:k_add]:
                lbl = f"L{len(extracted_records)}"
                dag_act = list(g_proof_dag[ch])
                prim_rpn = _expand_to_prim_rpn(dag_act, lemma_prim_map, max_tokens=2048)
                if prim_rpn is not None:
                    lemma_prim_map[lbl] = prim_rpn
                extracted_records.append({
                    "label": lbl,
                    "gen_added": gi + 1,
                    "type": type_to_json(ch),
                    "type_pretty_eval_only": format_type(ch),
                    "type_size": type_size(ch),
                    "type_nvars": type_nvars(ch),
                    "prim_leaves": g_min_leaves[ch],
                    "reuse_depth": g_depth[ch],
                    "reprov_post": round((suc[ch] + 1.0) / (att[ch] + 2.0), 6),
                    "reprov_attempts": int(att[ch]),
                    "reprov_successes": int(suc[ch]),
                    "dag_actions": dag_act,
                    "prim_rpn": prim_rpn,
                })
                actions.append(ch)
                action_labels.append(lbl)
                action_leaves.append(g_min_leaves[ch])
                action_depth.append(g_depth[ch] + 1)
                added_this_gen += 1

        naive_mg_b7 = sum(1 for t in mg_now if t not in raw7)
        strict_mg_b7 = _count_strict_mg_beyond_raw7(mg_now, mg_raw_sized)
        gen_logs.append({
            "gen": gi + 1,
            "total_theorems": len(gset),
            "mg_theorems": len(mg_now),
            "beyond_raw7": sum(1 for t in gset if t not in raw7),
            "mg_beyond_raw7_naive": naive_mg_b7,
            "strict_mg_beyond_raw7": strict_mg_b7,
            "reprov_rate": round(gen_hits / float(max(1, gen_eps)), 6),
            "added_lemmas": added_this_gen,
            "unique_mp_calls": unique_mp_calls,
            "total_stack_steps": total_stack_steps,
        })

    mg_final = filter_most_general(gset)
    strict_final = _count_strict_mg_beyond_raw7(mg_final, mg_raw_sized)
    naive_final = sum(1 for t in mg_final if t not in raw7)
    s_seq = [g["strict_mg_beyond_raw7"] for g in gen_logs]
    mono = sum(1 for i in range(len(s_seq) - 1) if s_seq[i + 1] > s_seq[i])

    return {
        "arm": arm_cfg["name"],
        "seed": int(seed),
        "horizon": horizon,
        "wall_sec": round(time.perf_counter() - t0, 4),
        "total_episodes": total_episodes,
        "total_stack_steps": total_stack_steps,
        "unique_mp_calls": unique_mp_calls,
        "final": {
            "total_theorems": len(gset),
            "mg_theorems": len(mg_final),
            "beyond_raw7": sum(1 for t in gset if t not in raw7),
            "mg_beyond_raw7_naive": naive_final,
            "strict_mg_beyond_raw7": strict_final,
            "max_prim_leaves": max(g_min_leaves.values()),
            "max_reuse_depth": max(g_depth.values()),
            "mean_reprov_rate": round(sum(g["reprov_rate"] for g in gen_logs) / float(len(gen_logs)), 6),
            "monotone_strict_transitions": mono,
            "extracted_lemma_count": len(extracted_records),
            "prim_rpn_expanded_count": sum(1 for r in extracted_records if r["prim_rpn"] is not None),
            "ipc_hard_ns_exact": len(gset & ipc_hard_ns),
            "ipc_hard_ns_subsumed": _count_bench_subsumed(mg_final, ipc_hard_ns),
            "ipc_bench_ns_exact": len(gset & ipc_bench_ns),
            "ipc_bench_ns_subsumed": _count_bench_subsumed(mg_final, ipc_bench_ns),
        },
        "generations": gen_logs,
        "extracted_lemmas": extracted_records,
    }


def run_independent_audit(e2_data, e3_data):
    e2_dag_proved = e2_dag_ref = e2_dag_unr = 0
    db_maps = {}
    for arm, lst in e2_data["arms"].items():
        for rec in lst:
            dm, ref, unr = verify_sk_dag_nodes(rec["extracted_dag"], max_steps=8000)
            e2_dag_proved += max(0, len(dm) - 2)
            e2_dag_ref += len(ref)
            e2_dag_unr += len(unr)
            db_maps[(arm, rec["seed"])] = dm

    e2_law_proved = e2_law_ref = e2_law_unr = e2_law_ks_viol = 0
    for arm, lst in e2_data["laws"].items():
        for rec in lst:
            teids = rec["tool_eids"]
            dm = db_maps[(arm, rec["seed"])]
            if any(e not in dm for e in teids):
                e2_law_ref += len(rec["t_min_laws"])
                continue
            ldb = [dm[e] for e in teids]
            for lw in rec["t_min_laws"]:
                if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                    e2_law_ks_viol += 1
                st, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=8000)
                if st == VerifyStatus.PROVED:
                    e2_law_proved += 1
                elif st == VerifyStatus.REFUTED:
                    e2_law_ref += 1
                else:
                    e2_law_unr += 1

    law_map = {r["seed"]: r for r in e2_data["laws"]["CORE_V1_UNIFORM"]}
    simp_struct_proved = simp_struct_not_proved = 0
    simp_nf_proved = simp_nf_unr = simp_nf_ref = 0
    for s_str, srec in e2_data["simplification"].items():
        s = int(s_str)
        lrec = law_map[s]
        teids = lrec["tool_eids"]
        n_tools = len(teids)
        v_laws = lrec["t_min_laws"]
        ldb = [db_maps[("CORE_V1_UNIFORM", s)][e] for e in teids]
        for cname in ("random_corpus", "observed_corpus"):
            for item in srec[cname]["records"]:
                st_s, _, _ = verify_rewrite_trace(
                    item["orig"], item["rewritten"], item["trace"], v_laws, n_tools
                )
                if st_s == VerifyStatus.PROVED:
                    simp_struct_proved += 1
                else:
                    simp_struct_not_proved += 1
                st_n, _ = verify_open_equiv_db(item["orig"], item["rewritten"], ldb, max_steps=8000)
                if st_n == VerifyStatus.PROVED:
                    simp_nf_proved += 1
                elif st_n == VerifyStatus.UNRESOLVED:
                    simp_nf_unr += 1
                else:
                    simp_nf_ref += 1

    e3_lem_proved = e3_lem_ref = e3_lem_unr = 0
    for arm, lst in e3_data["arms"].items():
        for rec in lst:
            p, ref, unr = verify_ipc_lemma_library(rec["extracted_lemmas"], max_nodes=128)
            e3_lem_proved += p
            e3_lem_ref += len(ref)
            e3_lem_unr += len(unr)

    return {
        "e2_dag_nodes_proved": e2_dag_proved,
        "e2_dag_nodes_refuted": e2_dag_ref,
        "e2_dag_nodes_unresolved": e2_dag_unr,
        "e2_t_min_laws_proved": e2_law_proved,
        "e2_t_min_laws_refuted": e2_law_ref,
        "e2_t_min_laws_unresolved": e2_law_unr,
        "e2_law_prim_ks_violations": e2_law_ks_viol,
        "e2_simp_traces_proved_structural": simp_struct_proved,
        "e2_simp_traces_not_proved_structural": simp_struct_not_proved,
        "e2_simp_nf_proved": simp_nf_proved,
        "e2_simp_nf_unresolved": simp_nf_unr,
        "e2_simp_nf_refuted": simp_nf_ref,
        "e3_ipc_lemmas_proved": e3_lem_proved,
        "e3_ipc_lemmas_refuted": e3_lem_ref,
        "e3_ipc_lemmas_unresolved": e3_lem_unr,
    }


def eval_all_verdicts(reg_e1, reg_e2, reg_e3, e1_data, e2_data, e3_data, audit):
    seeds = list(reg_e2["seeds"])
    verdicts = {}

    # ---------------- H1a ----------------
    iso = e1_data["isolation"]
    bat = e1_data["control_battery"]
    eq = e1_data["engine_equivalence"]
    neg_keys = reg_e1["control_battery"]["negative_controls_must_refute"]
    div_keys = reg_e1["control_battery"]["divergence_boundary_must_be_unresolved_under_nf"]
    drw_keys = reg_e1["control_battery"]["diverging_context_rewrites_must_be_nf_unresolved_and_struct_proved_weak"]

    neg_ok = sum(1 for k in neg_keys if bat["negative_controls"].get(k) == "REFUTED")
    div_ok = sum(1 for k in div_keys if bat["divergence_boundary"].get(k) == "UNRESOLVED")
    drw_ok = sum(
        1
        for k in drw_keys
        if bat["diverging_context_rewrites"].get(k, {}).get("nf_status") == "UNRESOLVED"
        and bat["diverging_context_rewrites"].get(k, {}).get("structural_status") == "PROVED"
        and bat["diverging_context_rewrites"].get(k, {}).get("structural_reason") == "proved_structural_weak"
    )
    h1a_c = {
        "protomind_core_zero_fkc_imports": bool(iso["protomind_core_zero_fkc_imports"]),
        "verifier_stdlib_only_imports": bool(iso["verifier_stdlib_only_imports"]),
        "sk_engine_raw_sk_7_mismatches": eq["raw_sk_7_mismatches"] == 0 and eq["raw_sk_7_matches_panel_set"] and eq["u_ext_mismatches"] == 0,
        "negative_controls_refuted": neg_ok == 8,
        "divergence_terms_nf_unresolved": div_ok == 2,
        "diverging_rewrites_nf_unresolved_and_struct_proved": drw_ok == 2,
    }
    verdicts["H1a"] = {
        "verdict": "SUPPORTED" if all(h1a_c.values()) else "NOT_SUPPORTED",
        "criteria_pass": h1a_c,
        "metrics": {
            "verifier_imports": iso["verifier_imports"],
            "raw_sk_7_trees_checked": eq["raw_sk_7_trees_checked"],
            "raw_sk_7_mismatches": eq["raw_sk_7_mismatches"],
            "u_ext_mismatches": eq["u_ext_mismatches"],
            "negative_controls_refuted": neg_ok,
            "divergence_terms_nf_unresolved": div_ok,
            "diverging_rewrites_proved": drw_ok,
        },
    }

    # ---------------- H1b ----------------
    ra = e1_data["fkc035_readonly_reaudit"]
    h1b_c = {
        "fkc035_run_zip_sha256_intact": bool(ra["sha256_intact"]),
        "fkc035_e1_lemmas_proved_all": (
            ra["e1_lemmas"]["proved"] == 1176
            and ra["e1_lemmas"]["refuted"] == 0
            and ra["e1_lemmas"]["unresolved"] == 0
        ),
        "fkc035_e2_dag_nodes_proved_all": (
            ra["e2_dag_nodes"]["proved"] == 1812
            and ra["e2_dag_nodes"]["refuted"] == 0
            and ra["e2_dag_nodes"]["unresolved"] == 0
        ),
        "fkc035_e3a_laws_proved_all": (
            ra["e3a_laws"]["proved"] == 3346
            and ra["e3a_laws"]["refuted"] == 0
            and ra["e3a_laws"]["unresolved"] == 0
        ),
        "fkc035_e3a_prim_ks_violations": ra["e3a_laws"]["prim_ks_violations"] == 0,
        "fkc035_e3c_nf_refuted": ra["e3c_nf"]["REFUTED"] == 0,
        "fkc035_e3c_nf_proved": ra["e3c_nf"]["PROVED"] == 19,
        "fkc035_e3c_nf_unresolved": ra["e3c_nf"]["UNRESOLVED"] == 2,
        "fkc035_e3c_structural_proved_all": (
            ra["e3c_structural"]["PROVED"] == 21
            and ra["e3c_structural"]["REFUTED"] == 0
            and ra["e3c_structural"]["UNRESOLVED"] == 0
        ),
    }
    verdicts["H1b"] = {
        "verdict": "SUPPORTED" if all(h1b_c.values()) else "NOT_SUPPORTED",
        "criteria_pass": h1b_c,
        "metrics": {
            "sha256_intact": ra["sha256_intact"],
            "e1_lemmas": ra["e1_lemmas"],
            "e2_dag_nodes": ra["e2_dag_nodes"],
            "e3a_laws": ra["e3a_laws"],
            "e3c_nf": ra["e3c_nf"],
            "e3c_structural": ra["e3c_structural"],
        },
    }

    # ---------------- H2a ----------------
    def by_seed(lst):
        return {r["seed"]: r for r in lst}

    cu = by_seed(e2_data["arms"]["CORE_V1_UNIFORM"])
    ch = by_seed(e2_data["arms"]["CORE_V1_HINDSIGHT"])
    nr = by_seed(e2_data["arms"]["NO_REUSE_LONG_MATCHED"])
    rt = by_seed(e2_data["arms"]["RAND_TOOL_MATCHED"])

    dag_not_proved = audit["e2_dag_nodes_refuted"] + audit["e2_dag_nodes_unresolved"]
    dangling_all = sum(
        r["final"]["dangling_or_cyclic_errors"]
        for lst in e2_data["arms"].values()
        for r in lst
    )
    tol = int(reg_e2["core_config"]["alloc_parity_tolerance"])
    alloc_diffs_nr = [cu[s]["final"]["exec_allocs"] - nr[s]["final"]["exec_allocs"] for s in seeds]
    alloc_parity_n = sum(1 for d in alloc_diffs_nr if abs(d) <= tol)
    uh_cu = [cu[s]["final"]["u_hard"] for s in seeds]
    uh_nr = [nr[s]["final"]["u_hard"] for s in seeds]
    diff_cu_nr = [a - b for a, b in zip(uh_cu, uh_nr)]
    p_cu_nr = exact_wilcoxon_onesided_gt(diff_cu_nr)
    untyp_cu = [cu[s]["final"]["u_hard_untypable"] for s in seeds]
    ckpt_ok = bool(e2_data["checkpoint_determinism"]["exact_match"])

    h2a_c = {
        "indep_dag_nodes_not_proved_all_arms": dag_not_proved == 0,
        "dangling_or_cyclic_errors_all_arms": dangling_all == 0,
        "checkpoint_roundtrip_exact_match": ckpt_ok,
        "alloc_parity_within_2400_seeds": alloc_parity_n == 7,
        "core_minus_no_reuse_u_hard_gte_6_seeds": sum(1 for d in diff_cu_nr if d >= 6) >= 6,
        "wilcoxon_onesided_p_vs_no_reuse": p_cu_nr <= 0.015625,
        "core_untypable_u_hard_gte_6_seeds": sum(1 for x in untyp_cu if x >= 6) >= 6,
    }
    verdicts["H2a"] = {
        "verdict": "SUPPORTED" if all(h2a_c.values()) else "NOT_SUPPORTED",
        "criteria_pass": h2a_c,
        "metrics": {
            "indep_dag_nodes_proved": audit["e2_dag_nodes_proved"],
            "indep_dag_nodes_not_proved": dag_not_proved,
            "dangling_or_cyclic_errors_all_arms": dangling_all,
            "checkpoint_roundtrip_exact_match": ckpt_ok,
            "alloc_diffs_core_minus_no_reuse": alloc_diffs_nr,
            "alloc_parity_within_2400_seeds": alloc_parity_n,
            "core_u_hard": uh_cu,
            "no_reuse_u_hard": uh_nr,
            "diff_core_minus_no_reuse": diff_cu_nr,
            "median_diff": statistics.median(diff_cu_nr),
            "ratio_sum_diag": safe_ratio(sum(uh_cu), sum(uh_nr)),
            "wilcoxon_onesided_p": p_cu_nr,
            "core_untypable_u_hard": untyp_cu,
            "hindsight_u_hard_diag": [ch[s]["final"]["u_hard"] for s in seeds],
            "diff_hindsight_minus_uniform_diag": [ch[s]["final"]["u_hard"] - cu[s]["final"]["u_hard"] for s in seeds],
        },
    }

    # ---------------- H2b ----------------
    uh_rt = [rt[s]["final"]["u_hard"] for s in seeds]
    diff_cu_rt = [a - b for a, b in zip(uh_cu, uh_rt)]
    p_cu_rt = exact_wilcoxon_onesided_gt(diff_cu_rt)

    l_cu = by_seed(e2_data["laws"]["CORE_V1_UNIFORM"])
    l_rt = by_seed(e2_data["laws"]["RAND_TOOL_MATCHED"])
    laws_not_proved = audit["e2_t_min_laws_refuted"] + audit["e2_t_min_laws_unresolved"]
    gs_refuted_all = sum(
        r["ground_sub_refuted"]
        for lst in e2_data["laws"].values()
        for r in lst
    )
    frac_cu = [l_cu[s]["t_min_non_degen_frac"] for s in seeds]
    frac_rt = [l_rt[s]["t_min_non_degen_frac"] for s in seeds]
    valid_frac = all(x is not None for x in frac_cu) and all(x is not None for x in frac_rt)
    diff_frac = [round(a - b, 6) for a, b in zip(frac_cu, frac_rt)] if valid_frac else [0.0] * len(seeds)
    frac_gt_n = sum(1 for a, b in zip(frac_cu, frac_rt) if a is not None and b is not None and a > b)
    p_frac = exact_wilcoxon_onesided_gt(diff_frac) if valid_frac else 1.0
    ge2_nd_cu = [l_cu[s]["t_min_ge2var_non_degen"] for s in seeds]

    ret_rand = [e2_data["simplification"][str(s)]["random_corpus"]["retention_min_over_full"] for s in seeds]
    ret_obs = [e2_data["simplification"][str(s)]["observed_corpus"]["retention_min_over_full"] for s in seeds]
    ret_ok_n = sum(1 for rr, ro in zip(ret_rand, ret_obs) if rr >= 0.95 and ro >= 0.95)

    h2b_c = {
        "core_minus_rand_tool_u_hard_gte_10_seeds": sum(1 for d in diff_cu_rt if d >= 10) >= 6,
        "wilcoxon_onesided_p_u_hard_vs_rand_tool": p_cu_rt <= 0.015625,
        "indep_t_min_laws_not_proved_all_arms": laws_not_proved == 0,
        "zero_primitive_ks_atoms_all_laws": audit["e2_law_prim_ks_violations"] == 0,
        "full_bank_ground_sub_refuted": gs_refuted_all == 0,
        "core_non_degen_frac_gt_rand_seeds": frac_gt_n >= 6,
        "wilcoxon_onesided_p_non_degen_frac": p_frac <= 0.015625,
        "core_non_degen_ge2var_gte_1_seeds": sum(1 for x in ge2_nd_cu if x >= 1) >= 6,
        "simplification_traces_not_proved_structural": audit["e2_simp_traces_not_proved_structural"] == 0,
        "t_min_over_t_full_retention_gte_0_95_seeds": ret_ok_n == 7,
    }
    verdicts["H2b"] = {
        "verdict": "SUPPORTED" if all(h2b_c.values()) else "NOT_SUPPORTED",
        "criteria_pass": h2b_c,
        "metrics": {
            "core_u_hard": uh_cu,
            "rand_tool_u_hard": uh_rt,
            "diff_core_minus_rand_tool": diff_cu_rt,
            "wilcoxon_p_u_hard": p_cu_rt,
            "indep_t_min_laws_proved": audit["e2_t_min_laws_proved"],
            "indep_t_min_laws_not_proved": laws_not_proved,
            "prim_ks_violations": audit["e2_law_prim_ks_violations"],
            "full_bank_ground_sub_refuted": gs_refuted_all,
            "core_t_min_counts": [l_cu[s]["t_min_count"] for s in seeds],
            "rand_t_min_counts": [l_rt[s]["t_min_count"] for s in seeds],
            "core_non_degen_frac": frac_cu,
            "rand_non_degen_frac": frac_rt,
            "diff_non_degen_frac": diff_frac,
            "core_non_degen_frac_gt_rand_seeds": frac_gt_n,
            "wilcoxon_p_non_degen_frac": p_frac,
            "core_non_degen_ge2var": ge2_nd_cu,
            "core_non_degen_3var": [l_cu[s]["t_min_3var_non_degen"] for s in seeds],
            "simp_traces_proved_structural": audit["e2_simp_traces_proved_structural"],
            "simp_traces_not_proved_structural": audit["e2_simp_traces_not_proved_structural"],
            "simp_nf_unresolved": audit["e2_simp_nf_unresolved"],
            "simp_nf_refuted": audit["e2_simp_nf_refuted"],
            "retention_random": ret_rand,
            "retention_observed": ret_obs,
            "retention_ok_seeds": ret_ok_n,
        },
    }

    # ---------------- H2c ----------------
    sol = e2_data["external_solver_transfer"]
    nc_core = [sol[str(s)]["WITH_CORE_V1_TOOLS"]["u_hard_newly_composed"] for s in seeds]
    nc_rand = [sol[str(s)]["WITH_RAND_TOOLS"]["u_hard_newly_composed"] for s in seeds]
    nc_p15 = [sol[str(s)]["PRIM_ONLY_H15"]["u_hard_newly_composed"] for s in seeds]
    nc_p17 = [sol[str(s)]["PRIM_ONLY_H17_DIAG"]["u_hard_newly_composed"] for s in seeds]
    d_sr = [a - b for a, b in zip(nc_core, nc_rand)]
    d_sp = [a - b for a, b in zip(nc_core, nc_p15)]
    p_sr = exact_wilcoxon_onesided_gt(d_sr)
    p_sp = exact_wilcoxon_onesided_gt(d_sp)

    h2c_c = {
        "core_minus_rand_newly_composed_gte_3_seeds": sum(1 for d in d_sr if d >= 3) >= 6,
        "wilcoxon_onesided_p_vs_rand_tools": p_sr <= 0.015625,
        "core_minus_prim_h15_newly_composed_gte_1_seeds": sum(1 for d in d_sp if d >= 1) >= 6,
        "wilcoxon_onesided_p_vs_prim_h15": p_sp <= 0.015625,
    }
    verdicts["H2c"] = {
        "verdict": "SUPPORTED" if all(h2c_c.values()) else "NOT_SUPPORTED",
        "criteria_pass": h2c_c,
        "metrics": {
            "with_core_newly_composed": nc_core,
            "with_rand_newly_composed": nc_rand,
            "prim_h15_newly_composed": nc_p15,
            "prim_h17_diag_newly_composed": nc_p17,
            "diff_vs_rand": d_sr,
            "wilcoxon_p_vs_rand": p_sr,
            "diff_vs_prim_h15": d_sp,
            "wilcoxon_p_vs_prim_h15": p_sp,
        },
    }

    # ---------------- H3a ----------------
    ihh = by_seed(e3_data["arms"]["IPC_HINDSIGHT_HIGH_REPROV"])
    ihl = by_seed(e3_data["arms"]["IPC_HINDSIGHT_LOW_REPROV"])
    iuh = by_seed(e3_data["arms"]["IPC_UNIFORM_HIGH_REPROV"])
    inr = by_seed(e3_data["arms"]["IPC_NO_REUSE_LONG"])

    s_hh = [ihh[s]["final"]["strict_mg_beyond_raw7"] for s in seeds]
    s_hl = [ihl[s]["final"]["strict_mg_beyond_raw7"] for s in seeds]
    s_uh = [iuh[s]["final"]["strict_mg_beyond_raw7"] for s in seeds]
    s_nr = [inr[s]["final"]["strict_mg_beyond_raw7"] for s in seeds]
    d_hh_nr = [a - b for a, b in zip(s_hh, s_nr)]
    d_uh_nr = [a - b for a, b in zip(s_uh, s_nr)]
    p_hh_nr = exact_wilcoxon_onesided_gt(d_hh_nr)
    p_uh_nr = exact_wilcoxon_onesided_gt(d_uh_nr)
    ipc_not_proved = audit["e3_ipc_lemmas_refuted"] + audit["e3_ipc_lemmas_unresolved"]
    ipc_neg_ok = bat["negative_controls"].get("corrupted_ipc_lemma_via_verify_ipc_lemma_library") == "REFUTED"

    h3a_c = {
        "indep_ipc_lemmas_not_proved_all_arms": ipc_not_proved == 0,
        "genuine_ipc_negative_control_refuted": ipc_neg_ok,
        "hindsight_high_minus_no_reuse_strict_gte_150_seeds": sum(1 for d in d_hh_nr if d >= 150) >= 6,
        "wilcoxon_onesided_p_hindsight_vs_no_reuse": p_hh_nr <= 0.015625,
        "uniform_high_minus_no_reuse_strict_gte_50_seeds": sum(1 for d in d_uh_nr if d >= 50) >= 6,
        "wilcoxon_onesided_p_uniform_vs_no_reuse": p_uh_nr <= 0.015625,
    }
    d_hh_hl = [a - b for a, b in zip(s_hh, s_hl)]
    d_hh_uh = [a - b for a, b in zip(s_hh, s_uh)]
    verdicts["H3a"] = {
        "verdict": "SUPPORTED" if all(h3a_c.values()) else "NOT_SUPPORTED",
        "criteria_pass": h3a_c,
        "metrics": {
            "indep_ipc_lemmas_proved": audit["e3_ipc_lemmas_proved"],
            "indep_ipc_lemmas_not_proved": ipc_not_proved,
            "genuine_ipc_negative_control_refuted": ipc_neg_ok,
            "hindsight_high_strict": s_hh,
            "hindsight_low_strict": s_hl,
            "uniform_high_strict": s_uh,
            "no_reuse_strict": s_nr,
            "diff_hindsight_high_minus_no_reuse": d_hh_nr,
            "wilcoxon_p_hindsight_vs_no_reuse": p_hh_nr,
            "diff_uniform_high_minus_no_reuse": d_uh_nr,
            "wilcoxon_p_uniform_vs_no_reuse": p_uh_nr,
            "diag_diff_high_minus_low": d_hh_hl,
            "diag_wilcoxon_p_high_gt_low": exact_wilcoxon_onesided_gt(d_hh_hl),
            "diag_diff_hindsight_minus_uniform": d_hh_uh,
            "diag_wilcoxon_p_hindsight_gt_uniform": exact_wilcoxon_onesided_gt(d_hh_uh),
        },
    }

    sup = sum(1 for v in verdicts.values() if v["verdict"] == "SUPPORTED")
    nsup = len(verdicts) - sup
    return verdicts, {"SUPPORTED": sup, "NOT_SUPPORTED": nsup, "TOTAL": len(verdicts)}


def main():
    ap = argparse.ArgumentParser(description="Run FKC-036 prospectively registered suite.")
    ap.add_argument("--scale", type=float, default=1.0, help="Budget scale (1.0=confirmatory, 0.05=smoke)")
    ap.add_argument("--out-dir", type=str, required=True, help="Directory for raw JSON outputs")
    ap.add_argument("--package", type=str, default=None, help="Directory for packaged run.zip + summary.json + SHA256SUMS")
    args = ap.parse_args()

    t_start = time.perf_counter()
    regs, reg_hashes = load_and_check_registry()
    reg_e1 = regs["E1_RELIABLE_VERIFICATION.json"]
    reg_e2 = regs["E2_PROTOMIND_CORE_V1.json"]
    reg_e3 = regs["E3_IPC_REFERENCE.json"]

    code_sha = {rel: sha256_file(REPO_ROOT / rel) for rel in CODE_FILES_TO_HASH}
    ginfo = git_info()
    print(
        f"[FKC-036] core=v{CORE_VERSION} scale={args.scale} "
        f"head={ginfo['head']} dirty={ginfo['code_or_registry_dirty']}"
    )

    t_pan = time.perf_counter()
    sk_panels, _ = build_panels(reg_e2["limits"])
    u_hard_typ = {k for k in sk_panels["u_hard"] if hm_infer_canon_key(k) is not None}
    u_hard_untyp = sk_panels["u_hard"] - u_hard_typ
    ipc_panels = build_ipc_panels(
        sk_panels, max_nodes=int(reg_e3["stack_machine_config"]["max_type_nodes"])
    )
    pan_sec = round(time.perf_counter() - t_pan, 4)
    print(
        f"[FKC-036] Panels ready in {pan_sec}s: raw_sk_7={len(sk_panels['raw_sk_7'])}, "
        f"u_hard={len(sk_panels['u_hard'])} (typ={len(u_hard_typ)}, untyp={len(u_hard_untyp)}), "
        f"raw_ipc_7={ipc_panels['meta']['raw_ipc_7_count']}"
    )

    # ---------------- E1 ----------------
    t_e1 = time.perf_counter()
    iso = check_ast_isolation()
    bat = run_control_battery()
    eq = run_engine_equivalence(sk_panels, reg_e2["limits"])
    reaudit = run_fkc035_readonly_reaudit(reg_e1)
    e1_sec = round(time.perf_counter() - t_e1, 4)
    e1_data = {
        "study": "FKC-036-E1",
        "phase": "FKC-036",
        "core_version": CORE_VERSION,
        "scale": args.scale,
        "isolation": iso,
        "control_battery": bat,
        "engine_equivalence": eq,
        "fkc035_readonly_reaudit": reaudit,
        "wall_sec": e1_sec,
    }
    print(
        f"[FKC-036] E1 done in {e1_sec}s: zero_fkc={iso['protomind_core_zero_fkc_imports']}, "
        f"eq_mm={eq['total_mismatches']}, fkc035_e1={reaudit['e1_lemmas']['proved']}, "
        f"e2={reaudit['e2_dag_nodes']['proved']}, e3a={reaudit['e3a_laws']['proved']}, "
        f"e3c_nf={reaudit['e3c_nf']}, e3c_struct={reaudit['e3c_structural']['PROVED']}"
    )

    # ---------------- E2 ----------------
    t_e2 = time.perf_counter()
    seeds = list(reg_e2["seeds"])
    assert seeds == list(reg_e3["seeds"])

    e2_arms_out = {a["name"]: [] for a in reg_e2["arms"]}
    cores_mem = {}
    for arm_cfg in reg_e2["arms"]:
        aname = arm_cfg["name"]
        for s in seeds:
            rec, core_obj = run_e2_arm_seed(
                arm_cfg, s, reg_e2, sk_panels, u_hard_typ, u_hard_untyp, args.scale
            )
            e2_arms_out[aname].append(rec)
            if aname in ("CORE_V1_UNIFORM", "RAND_TOOL_MATCHED"):
                cores_mem[(aname, s)] = core_obj
        uhs = [r["final"]["u_hard"] for r in e2_arms_out[aname]]
        als = [r["final"]["exec_allocs"] for r in e2_arms_out[aname]]
        utp = [r["final"]["u_hard_untypable"] for r in e2_arms_out[aname]]
        print(f"  [E2] {aname:22s} u_hard={uhs} untyp={utp} allocs={als}")

    # Strict d x d law synthesis on CORE_V1_UNIFORM and RAND_TOOL_MATCHED
    law_cfg = reg_e2["law_synthesis_config"]
    e2_laws_out = {"CORE_V1_UNIFORM": [], "RAND_TOOL_MATCHED": []}
    law_full_mem = {}
    for aname in ("CORE_V1_UNIFORM", "RAND_TOOL_MATCHED"):
        is_core = aname == "CORE_V1_UNIFORM"
        for s in seeds:
            cobj = cores_mem[(aname, s)]
            lres = cobj.discover_laws(
                rng_seed=91000 + int(s),
                max_tools_2var=int(law_cfg["max_tools_2var"]),
                max_tools_3var=int(law_cfg["max_tools_3var"]),
                rewrite_max_steps=int(law_cfg["rewrite_max_steps"]),
                ground_sub_samples=int(law_cfg["full_bank_ground_sub_samples_per_law"]),
                run_shuffled_ctrl=is_core,
            )
            if is_core:
                law_full_mem[s] = (
                    lres["t_min_laws"],
                    lres["t_full_laws"],
                    lres["shuffled_rhs_control"]["laws"],
                )
                arm_rec = next(r for r in e2_arms_out["CORE_V1_UNIFORM"] if r["seed"] == s)
                arm_rec["law_trajectory_obs"].append({
                    "period": int(reg_e2["core_config"]["periods"]),
                    "n_tools": lres["n_tools"],
                    "t_full_count": lres["t_full_count"],
                    "t_min_count": lres["t_min_count"],
                    "t_min_non_degen_count": lres["t_min_non_degen_count"],
                    "t_min_non_degen_frac": lres["t_min_non_degen_frac"],
                    "t_min_ge2var_non_degen": lres["t_min_ge2var_non_degen"],
                    "t_min_3var_non_degen": lres["t_min_3var_non_degen"],
                    "theory_allocs_probe": lres["theory_allocs"],
                })
            stored = {k: v for k, v in lres.items() if k != "t_full_laws"}
            if stored["shuffled_rhs_control"] is not None:
                stored["shuffled_rhs_control"] = {
                    k: v for k, v in stored["shuffled_rhs_control"].items() if k != "laws"
                }
            stored["seed"] = int(s)
            stored["arm"] = aname
            e2_laws_out[aname].append(stored)
        tms = [r["t_min_count"] for r in e2_laws_out[aname]]
        nds = [r["t_min_non_degen_frac"] for r in e2_laws_out[aname]]
        g2s = [r["t_min_ge2var_non_degen"] for r in e2_laws_out[aname]]
        print(f"  [E2-laws] {aname:18s} t_min={tms} non_degen_frac={nds} ge2var_nd={g2s}")

    # Simplification with explicit RewriteTrace on both random & observed corpora
    scfg = reg_e2["simplification_config"]
    rc_sz = int(scfg["random_corpus_size"]) if args.scale >= 1.0 else max(25, int(round(scfg["random_corpus_size"] * args.scale)))
    oc_sz = int(scfg["observed_corpus_size"]) if args.scale >= 1.0 else max(25, int(round(scfg["observed_corpus_size"] * args.scale)))
    e2_simp_out = {}
    for s in seeds:
        cobj = cores_mem[("CORE_V1_UNIFORM", s)]
        t_min_l, t_full_l, shuf_l = law_full_mem[s]
        rcorp = cobj.build_random_open_corpus(rc_sz, scfg["leaf_count_range"], 98000 + int(s))
        ocorp = cobj.build_observed_open_corpus(oc_sz, 98000 + int(s))
        sr = cobj.simplify_corpus_with_traces(
            rcorp, t_min_l, t_full_l, shuf_l, max_steps=int(scfg["rewrite_max_steps"])
        )
        so = cobj.simplify_corpus_with_traces(
            ocorp, t_min_l, t_full_l, shuf_l, max_steps=int(scfg["rewrite_max_steps"])
        )
        e2_simp_out[str(s)] = {
            "seed": int(s),
            "random_corpus": sr,
            "observed_corpus": so,
        }
    print(
        f"  [E2-simp] rand={[e2_simp_out[str(s)]['random_corpus']['t_min_simplified'] for s in seeds]} "
        f"obs={[e2_simp_out[str(s)]['observed_corpus']['t_min_simplified'] for s in seeds]}"
    )

    # External naive uniform solver transfer
    tcfg = reg_e2["external_solver_transfer_config"]
    s_alloc = int(tcfg["max_exec_allocs"]) if args.scale >= 1.0 else max(4800, int(round(tcfg["max_exec_allocs"] * args.scale)))
    s_stall = int(tcfg["max_consec_cached_eps"]) if args.scale >= 1.0 else max(500, int(round(tcfg["max_consec_cached_eps"] * args.scale)))
    e2_sol_out = {}
    for s in seeds:
        row = {}
        rseed = 95000 + int(s)
        for cond in tcfg["conditions"]:
            cname = cond["name"]
            src = cond["source"]
            if src == "PRIMITIVE_ONLY":
                tdag, teids = None, None
            else:
                arec = next(r for r in e2_arms_out[src] if r["seed"] == s)
                tdag, teids = arec["extracted_dag"], arec["promoted_tool_eids"]
            res = run_external_uniform_solver(
                tdag,
                teids,
                rng_seed=rseed,
                horizon=int(cond["horizon"]),
                max_exec_allocs=s_alloc,
                max_consec_cached_eps=s_stall,
                limits=reg_e2["limits"],
            )
            nc_keys = res["newly_composed_keys"]
            all_keys = res["all_keys"]
            sup_keys = res["supplied_keys"]
            row[cname] = {
                "horizon": int(cond["horizon"]),
                "source": src,
                "exec_allocs": int(res["exec_allocs"]),
                "unique_evals": int(res["unique_evals"]),
                "cache_hits": int(res["cache_hits"]),
                "episodes": int(res["episodes"]),
                "steps": int(res["steps"]),
                "stop_reason": res["stop_reason"],
                "wall_sec": res["wall_sec"],
                "all_unique": len(all_keys),
                "newly_composed_unique": len(nc_keys),
                "u_hard_supplied": len(sup_keys & sk_panels["u_hard"]),
                "u_hard_total": len(all_keys & sk_panels["u_hard"]),
                "u_hard_newly_composed": len(nc_keys & sk_panels["u_hard"]),
                "u_hard_untypable_newly_composed": len(nc_keys & u_hard_untyp),
                "beyond_sk7_newly_composed": len(nc_keys - sk_panels["raw_sk_7"]),
            }
        e2_sol_out[str(s)] = row
    print(
        f"  [E2-transfer] core={[e2_sol_out[str(s)]['WITH_CORE_V1_TOOLS']['u_hard_newly_composed'] for s in seeds]} "
        f"rand={[e2_sol_out[str(s)]['WITH_RAND_TOOLS']['u_hard_newly_composed'] for s in seeds]} "
        f"p15={[e2_sol_out[str(s)]['PRIM_ONLY_H15']['u_hard_newly_composed'] for s in seeds]} "
        f"p17={[e2_sol_out[str(s)]['PRIM_ONLY_H17_DIAG']['u_hard_newly_composed'] for s in seeds]}"
    )

    # Checkpoint determinism check
    ck_seed = int(reg_e2["checkpoint_determinism_check"]["seed"])
    ref_main = next(r for r in e2_arms_out["CORE_V1_UNIFORM"] if r["seed"] == ck_seed)
    ckpt_res = run_checkpoint_determinism(
        reg_e2, sk_panels, u_hard_typ, u_hard_untyp, args.scale, ref_rec=ref_main
    )
    print(f"  [E2-ckpt] seed={ck_seed} exact_match={ckpt_res['exact_match']} bytes={ckpt_res['checkpoint_json_bytes']}")

    e2_sec = round(time.perf_counter() - t_e2, 4)
    e2_data = {
        "study": "FKC-036-E2",
        "phase": "FKC-036",
        "core_version": CORE_VERSION,
        "scale": args.scale,
        "seeds": seeds,
        "sk_panel_meta": {
            "u_core": len(sk_panels["u_core"]),
            "u_ext": len(sk_panels["u_ext"]),
            "raw_sk_7": len(sk_panels["raw_sk_7"]),
            "u_hard": len(sk_panels["u_hard"]),
            "u_hard_typable": len(u_hard_typ),
            "u_hard_untypable": len(u_hard_untyp),
            "u5_a3": len(sk_panels["u5_a3"]),
        },
        "arms": e2_arms_out,
        "laws": e2_laws_out,
        "simplification": e2_simp_out,
        "external_solver_transfer": e2_sol_out,
        "checkpoint_determinism": ckpt_res,
        "wall_sec": e2_sec,
    }
    print(f"[FKC-036] E2 done in {e2_sec}s")

    # ---------------- E3 ----------------
    t_e3 = time.perf_counter()
    e3_arms_out = {a["name"]: [] for a in reg_e3["arms"]}
    for arm_cfg in reg_e3["arms"]:
        aname = arm_cfg["name"]
        for s in seeds:
            rec = run_ipc_arm_strict(
                arm_cfg, s, reg_e3["stack_machine_config"], ipc_panels, scale=args.scale
            )
            e3_arms_out[aname].append(rec)
        vals = [r["final"]["strict_mg_beyond_raw7"] for r in e3_arms_out[aname]]
        print(f"  [E3] {aname:26s} strict_mg_b7={vals}")
    e3_sec = round(time.perf_counter() - t_e3, 4)
    e3_data = {
        "study": "FKC-036-E3",
        "phase": "FKC-036",
        "scale": args.scale,
        "seeds": seeds,
        "ipc_panel_meta": ipc_panels["meta"],
        "arms": e3_arms_out,
        "wall_sec": e3_sec,
    }
    print(f"[FKC-036] E3 done in {e3_sec}s")

    # ---------------- Independent Audit & Verdicts ----------------
    t_aud = time.perf_counter()
    audit = run_independent_audit(e2_data, e3_data)
    aud_sec = round(time.perf_counter() - t_aud, 4)
    verdicts, counts = eval_all_verdicts(reg_e1, reg_e2, reg_e3, e1_data, e2_data, e3_data, audit)
    total_sec = round(time.perf_counter() - t_start, 4)

    summary = {
        "phase": "FKC-036",
        "title": "Standalone ProtoMindCore v1.0.0 and 3-Valued Structural Verification",
        "core_package": "protomind_core",
        "core_version": CORE_VERSION,
        "scale": args.scale,
        "compute_mode": "CPU_ONLY_ZERO_GRADIENT",
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "git": ginfo,
        "parent_fkc035_archive_sha256": reaudit["sha256_after"],
        "registration_sha256": reg_hashes,
        "code_sha256": code_sha,
        "clocks_sec": {
            "panels": pan_sec,
            "e1": e1_sec,
            "e2": e2_sec,
            "e3": e3_sec,
            "indep_audit": aud_sec,
            "total": total_sec,
        },
        "independent_audit": audit,
        "verdict_counts": counts,
        "verdicts": verdicts,
    }

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn, obj in (("e1.json", e1_data), ("e2.json", e2_data), ("e3.json", e3_data)):
        (out_dir / fn).write_bytes(
            (dumps_strict_json(obj, separators=(",", ":")) + "\n").encode("utf-8")
        )
    summary_bytes = (dumps_strict_json(summary, indent=2) + "\n").encode("utf-8")
    (out_dir / "summary.json").write_bytes(summary_bytes)

    if args.package:
        pkg = pathlib.Path(args.package)
        pkg.mkdir(parents=True, exist_ok=True)
        zpath = pkg / "run.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for fn in ("e1.json", "e2.json", "e3.json"):
                zi = zipfile.ZipInfo(fn, date_time=(2026, 12, 9, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(zi, (out_dir / fn).read_bytes())
        spath = pkg / "summary.json"
        spath.write_bytes(summary_bytes)
        zh = sha256_file(zpath)
        sh = sha256_file(spath)
        (pkg / "SHA256SUMS").write_bytes(
            f"{zh}  run.zip\n{sh}  summary.json\n".encode("utf-8")
        )
        print(
            f"[FKC-036] Packaged {pkg}: run.zip={zh[:16]}... ({zpath.stat().st_size} B), "
            f"summary.json={sh[:16]}..."
        )

    print(
        f"[FKC-036] Verdicts ({total_sec}s): "
        f"{counts['SUPPORTED']} SUPPORTED / {counts['NOT_SUPPORTED']} NOT_SUPPORTED"
    )
    for hid in ("H1a", "H1b", "H2a", "H2b", "H2c", "H3a"):
        print(f"  {hid}: {verdicts[hid]['verdict']}")


if __name__ == "__main__":
    main()
