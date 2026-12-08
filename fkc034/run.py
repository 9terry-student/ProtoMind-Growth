"""Confirmatory and smoke runner for FKC-034: Autonomous Knowledge Development.

Usage (from repo/):
  python -u -m fkc034.run <raw_out_dir> [--package <pkg_dir>] [--scale 1.0]
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import pathlib
import platform
from random import Random
import statistics
import subprocess
import sys
import time
import zipfile

import numpy as np

from fkc034.sk_core import DEFAULT_LIMITS, build_panels
from fkc034.sk_learner import (
    SKLearner,
    replay_proof_dag,
    run_prim_bfs_windows,
    run_strict_dd_probe,
)
from fkc034.theory import (
    TheoryBuilder,
    evaluate_prospective_e3a_e3b,
    make_prim_theory,
    translate_and_eval_shared_corpus,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FKC034_DIR = REPO_ROOT / "fkc034"
REG_DIR = FKC034_DIR / "registry"
PARENT_ZIP = REPO_ROOT / "fkc033" / "results" / "run.zip"

CODE_DEPS = [
    "fkc034/sk_core.py",
    "fkc034/sk_learner.py",
    "fkc034/theory.py",
    "fkc034/run.py",
    "fkc034/verify.py",
    "fkc033/sk_learner.py",
    "fkc032/sk_core.py",
    "fkc031/sk_core.py",
]

E1_SEEDS = [33107, 33113, 33119, 33149, 33151]
E2_SEEDS = [34123, 34127, 34129, 34141, 34147]

E1_ARMS = [
    ("BOUNDED_DL_COMPACT", dict(compiled_exec=True, lazy_compile_at=2, k_cap=2000, evict_policy="dl_compact"), True),
    ("BOUNDED_DUAL_TIER", dict(compiled_exec=True, lazy_compile_at=2, k_cap=2000, evict_policy="dual_tier", core_frac=0.75), True),
    ("BOUNDED_BACKBONE_TENURED", dict(compiled_exec=True, lazy_compile_at=2, k_cap=2000, evict_policy="backbone_tenured", tenure_grace=500), True),
    ("BOUNDED_FIFO_RECENT", dict(compiled_exec=True, lazy_compile_at=2, k_cap=2000, evict_policy="fifo_recent"), True),
    ("BOUNDED_RANDOM_EVICT", dict(compiled_exec=True, lazy_compile_at=2, k_cap=2000, evict_policy="random_evict"), True),
    ("BOUNDED_STATIC_SMALL", dict(compiled_exec=True, lazy_compile_at=2, k_cap=2000, evict_policy="static_small"), False),
    ("UNBOUNDED_LAZY_EXEC", dict(compiled_exec=True, lazy_compile_at=2, k_cap=None, evict_policy=None), False),
    ("LITERAL_DL_COMPACT", dict(compiled_exec=False, lazy_compile_at=None, k_cap=2000, evict_policy="dl_compact"), False),
]

E2_ARMS = [
    ("BOUNDED_DL_COMPACT", dict(compiled_exec=True, lazy_compile_at=2, k_cap=2000, evict_policy="dl_compact")),
    ("LITERAL_DL_COMPACT", dict(compiled_exec=False, lazy_compile_at=None, k_cap=2000, evict_policy="dl_compact")),
    ("UNBOUNDED_LAZY_EXEC", dict(compiled_exec=True, lazy_compile_at=2, k_cap=None, evict_policy=None)),
    ("LITERAL_PRIMSIZE", dict(compiled_exec=False, lazy_compile_at=None, k_cap=None, evict_policy=None)),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def collect_provenance():
    try:
        head = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
        dirty_paths = subprocess.check_output(
            [
                "git", "-C", str(REPO_ROOT), "status", "--porcelain", "--",
                "fkc034/registry", "fkc034/sk_core.py", "fkc034/sk_learner.py",
                "fkc034/theory.py", "fkc034/run.py", "fkc034/verify.py",
                "fkc033/sk_learner.py", "fkc032/sk_core.py", "fkc031/sk_core.py",
            ],
            text=True,
        ).strip()
        dirty = bool(dirty_paths)
    except Exception:
        head = "unknown"
        dirty = True
        dirty_paths = "git_error"

    code_sha = {rel: sha256_file(REPO_ROOT / rel) for rel in CODE_DEPS}
    reg_sha = {}
    for p in sorted(REG_DIR.glob("*.json")):
        reg_sha[p.name] = sha256_file(p)
    reg_sha["REGISTRATION_SHA256SUMS"] = sha256_file(REG_DIR / "REGISTRATION_SHA256SUMS")
    return {
        "git_head": head,
        "code_or_registry_dirty": dirty,
        "dirty_paths": dirty_paths.splitlines() if dirty_paths else [],
        "code_sha256": code_sha,
        "registry_sha256": reg_sha,
        "parent_fkc033_zip_sha256": sha256_file(PARENT_ZIP),
    }


def load_frozen_fkc033_metrics():
    """Read-only extraction of frozen FKC-033 metrics for paired E1 sensitivity comparison."""
    out = {}
    with zipfile.ZipFile(PARENT_ZIP, "r") as zf:
        fe1 = json.loads(zf.read("e1.json"))
        fe2 = json.loads(zf.read("e2.json"))
    for src in (fe1["arms"], fe2["arms"]):
        for nm, recs in src.items():
            if not isinstance(recs, list):
                continue
            by_seed = {}
            for r in recs:
                f = r["final"]
                by_seed[r["seed"]] = {
                    "lambda_depth": f["abstain_reasons"]["lambda_depth"],
                    "abstains": f["abstains"],
                    "attempts": f["attempts"],
                    "u_hard_gen": f["u_hard_gen"],
                    "u_hard_adm": f["u_hard_adm"],
                    "u_hard_ret": f["u_hard_ret"],
                    "u5_a4_gen": f["u5_a4_gen"],
                    "bsk7_gen": f["proper_beyond_sk7_gen"],
                    "rel_ge6_gen": f["rel_proper_ge6_gen"],
                    "rel_ge8_gen": f["rel_proper_ge8_gen"],
                    "peak_effective_retention_nodes": f["peak_effective_retention_nodes"],
                    "tombstone_pointer_nodes": f["tombstone_pointer_nodes"],
                    "evictions": f["evictions"],
                    "reconstructions": f["reconstructions"],
                }
            out[nm] = by_seed
    return out


def _med(xs):
    return float(statistics.median(xs))


def _ratio_ok(treat, ctrl, min_ratio, zero_ok_treat):
    if ctrl == 0:
        return treat >= zero_ok_treat
    return (treat / ctrl) >= min_ratio


def compute_verdicts(e1, e2, e3):
    """Exact pre-registered confirmatory verdict evaluation across all 10 hypotheses."""
    verdicts = {}

    # H1a: transitive_integrity_and_artifact_elimination
    ev_arms = [
        "BOUNDED_DL_COMPACT", "BOUNDED_DUAL_TIER", "BOUNDED_BACKBONE_TENURED",
        "BOUNDED_FIFO_RECENT", "BOUNDED_RANDOM_EVICT",
    ]
    integ_ok = 0
    tot_dang = 0
    tot_leak = 0
    tot_rt_dang = 0
    for nm in ev_arms:
        for r in e1["arms"][nm]:
            if r["integrity_all_windows_ok"]:
                integ_ok += 1
            tot_rt_dang += r["runtime_dangling_hits"]
            for w in r["windows"]:
                ig = w["integrity"]
                tot_dang += ig["dangling_refs"]
                tot_leak += ig["leaked_dead_rules"]

    def _ld_reductions(nm):
        reds = []
        for s_row in e1["paired_deltas_vs_fkc033"][nm]:
            old_ld = s_row["fkc033_lambda_depth"]
            new_ld = s_row["repaired_lambda_depth"]
            reds.append(1.0 - (new_ld / old_ld) if old_ld > 0 else 1.0)
        return reds

    rand_red = _med(_ld_reductions("BOUNDED_RANDOM_EVICT"))
    fifo_red = _med(_ld_reductions("BOUNDED_FIFO_RECENT"))
    dl_lds = [r["final"]["abstain_reasons"]["lambda_depth"] for r in e1["arms"]["BOUNDED_DL_COMPACT"]]
    h1a_ok = (
        integ_ok == 25
        and tot_dang == 0
        and tot_leak == 0
        and tot_rt_dang == 0
        and rand_red >= 0.90
        and fifo_red >= 0.90
        and all(x <= 15 for x in dl_lds)
    )
    verdicts["H1a"] = {
        "name": "transitive_integrity_and_artifact_elimination",
        "verdict": "SUPPORTED" if h1a_ok else "NOT_SUPPORTED",
        "integrity_ok_count": integ_ok,
        "total_dangling_refs": tot_dang,
        "total_leaked_dead_rules": tot_leak,
        "total_runtime_dangling_hits": tot_rt_dang,
        "random_evict_ld_med_reduction": round(rand_red, 6),
        "fifo_recent_ld_med_reduction": round(fifo_red, 6),
        "dl_compact_lambda_depth_per_seed": dl_lds,
    }

    # H1b: sensitivity_order_and_memory_stability
    dl_r = e1["arms"]["BOUNDED_DL_COMPACT"]
    lz_r = e1["arms"]["UNBOUNDED_LAZY_EXEC"]
    rn_r = e1["arms"]["BOUNDED_RANDOM_EVICT"]
    ff_r = e1["arms"]["BOUNDED_FIFO_RECENT"]
    diff_lz = [a["final"]["u_hard_adm"] - b["final"]["u_hard_adm"] for a, b in zip(dl_r, lz_r)]
    mem_sav = [
        round(1.0 - a["final"]["peak_effective_retention_nodes"] / b["final"]["peak_effective_retention_nodes"], 6)
        for a, b in zip(dl_r, lz_r)
    ]
    diff_rn = [a["final"]["u_hard_adm"] - b["final"]["u_hard_adm"] for a, b in zip(dl_r, rn_r)]
    diff_ff = [a["final"]["u_hard_adm"] - b["final"]["u_hard_adm"] for a, b in zip(dl_r, ff_r)]
    h1b_ok = (
        all(d >= 10 for d in diff_lz)
        and all(m >= 0.60 for m in mem_sav)
        and all(d >= 15 for d in diff_rn)
        and all(d >= 15 for d in diff_ff)
    )
    verdicts["H1b"] = {
        "name": "sensitivity_order_and_memory_stability",
        "verdict": "SUPPORTED" if h1b_ok else "NOT_SUPPORTED",
        "dl_minus_lazy_u_hard_adm": diff_lz,
        "dl_vs_lazy_peak_mem_savings": mem_sav,
        "dl_minus_random_u_hard_adm": diff_rn,
        "dl_minus_fifo_u_hard_adm": diff_ff,
    }

    # H2a: sound_derived_and_extensional_law_discovery
    tot_sf = 0
    tot_gm = 0
    for nm, recs in e2["arms"].items():
        if isinstance(recs, list):
            for r in recs:
                tot_sf += r["theory"]["soundness_failures"]
                tot_gm += r["theory"]["ground_sub_mismatches"]
        else:
            tot_sf += recs["theory"]["soundness_failures"]
            tot_gm += recs["theory"]["ground_sub_mismatches"]
    dl2 = e2["arms"]["BOUNDED_DL_COMPACT"]
    act_v = [r["theory"]["n_active_derived_min"] for r in dl2]
    ext_v = [r["theory"]["n_ext_active_derived_min"] for r in dl2]
    h2a_ok = (tot_sf == 0 and tot_gm == 0 and all(x >= 40 for x in act_v) and all(x >= 10 for x in ext_v))
    verdicts["H2a"] = {
        "name": "sound_derived_and_extensional_law_discovery",
        "verdict": "SUPPORTED" if h2a_ok else "NOT_SUPPORTED",
        "total_soundness_failures_all_arms": tot_sf,
        "total_ground_sub_mismatches_all_arms": tot_gm,
        "n_active_derived_min": act_v,
        "n_ext_active_derived_min": ext_v,
    }

    # H2b: structured_discovery_beats_shuffled_and_primitive
    sh2 = e2["arms"]["SHUFFLED_CONJ_CONTROL"]
    pb2 = e2["arms"]["PRIM_BFS"]
    sh_act = [r["theory"]["n_active_derived_min"] for r in sh2]
    b7_dl = [r["theory"]["n_beyond_sk7_laws_min"] for r in dl2]
    b7_pb = pb2["theory"]["n_beyond_sk7_laws_min"]
    h2b_sh_ok = all(
        _ratio_ok(t, c, 5.0, 30) and (t - c) >= 30 for t, c in zip(act_v, sh_act)
    )
    h2b_pb_ok = all(
        _ratio_ok(t, b7_pb, 3.0, 15) and (t - b7_pb) >= 15 for t in b7_dl
    )
    verdicts["H2b"] = {
        "name": "structured_discovery_beats_shuffled_and_primitive",
        "verdict": "SUPPORTED" if (h2b_sh_ok and h2b_pb_ok) else "NOT_SUPPORTED",
        "dl_active_derived_min": act_v,
        "shuffled_active_derived_min": sh_act,
        "dl_beyond_sk7_laws_min": b7_dl,
        "prim_bfs_beyond_sk7_laws_min": b7_pb,
        "prim_bfs_active_derived_min_context": pb2["theory"]["n_active_derived_min"],
    }

    # H2c: falsification_driven_revision_recovers_laws
    rp = [r["theory"]["rev_proved"] for r in dl2]
    rprec = [r["theory"]["rev_precision"] for r in dl2]
    rpa = [r["theory"]["rev_proved_active"] for r in dl2]
    h2c_ok = (all(x >= 80 for x in rp) and all(x >= 0.10 for x in rprec) and all(x >= 15 for x in rpa))
    verdicts["H2c"] = {
        "name": "falsification_driven_revision_recovers_laws",
        "verdict": "SUPPORTED" if h2c_ok else "NOT_SUPPORTED",
        "rev_proved": rp,
        "rev_precision": rprec,
        "rev_proved_active": rpa,
    }

    # H2d: meta_consolidation_compresses_theory
    m2p = [r["theory"]["meta2_proved_derived"] for r in dl2]
    m2s = [r["theory"]["meta2_subsumed"] for r in dl2]
    comp_r = [r["theory"]["compression_ratio"] for r in dl2]
    h2d_ok = (all(x >= 3 for x in m2p) and all(x >= 25 for x in m2s) and all(x >= 1.80 for x in comp_r))
    verdicts["H2d"] = {
        "name": "meta_consolidation_compresses_theory",
        "verdict": "SUPPORTED" if h2d_ok else "NOT_SUPPORTED",
        "meta2_proved_derived": m2p,
        "meta2_subsumed": m2s,
        "compression_ratio": comp_r,
    }

    # H2e: compact_organization_expands_law_breadth
    lz2 = e2["arms"]["UNBOUNDED_LAZY_EXEC"]
    lz_act = [r["theory"]["n_active_derived_min"] for r in lz2]
    lz_b7 = [r["theory"]["n_beyond_sk7_laws_min"] for r in lz2]
    act_ratios = [round(t / c, 4) if c > 0 else float("inf") for t, c in zip(act_v, lz_act)]
    act_diffs = [t - c for t, c in zip(act_v, lz_act)]
    b7_ratios = [round(t / c, 4) if c > 0 else float("inf") for t, c in zip(b7_dl, lz_b7)]
    h2e_ok = (
        all((c > 0 and t / c >= 1.25 or c == 0 and t > 0) and (t - c) >= 15 for t, c in zip(act_v, lz_act))
        and all((c > 0 and t / c >= 1.25 or c == 0 and t > 0) for t, c in zip(b7_dl, lz_b7))
    )
    verdicts["H2e"] = {
        "name": "compact_organization_expands_law_breadth",
        "verdict": "SUPPORTED" if h2e_ok else "NOT_SUPPORTED",
        "dl_active_derived_min": act_v,
        "lazy_active_derived_min": lz_act,
        "active_diffs": act_diffs,
        "active_ratios": act_ratios,
        "dl_beyond_sk7_laws_min": b7_dl,
        "lazy_beyond_sk7_laws_min": lz_b7,
        "beyond_sk7_ratios": b7_ratios,
    }

    # H3a: prospective_unseen_collision_explanation
    dl3a = e3["e3a_own_w56"]["BOUNDED_DL_COMPACT"]
    fps = [r["false_positives"] for r in dl3a]
    f_m_p_frac = [r["full_minus_prim_frac"] for r in dl3a]
    f_m_p_cnt = [r["full_minus_prim_count"] for r in dl3a]
    f_m_c_cnt = [r["full_minus_prim_plus_const_count"] for r in dl3a]
    h3a_ok = (
        all(x == 0 for x in fps)
        and all(x >= 0.03 for x in f_m_p_frac)
        and all(x >= 200 for x in f_m_p_cnt)
        and all(x >= 50 for x in f_m_c_cnt)
    )
    verdicts["H3a"] = {
        "name": "prospective_unseen_collision_explanation",
        "verdict": "SUPPORTED" if h3a_ok else "NOT_SUPPORTED",
        "false_positives": fps,
        "full_minus_prim_frac": f_m_p_frac,
        "full_minus_prim_count": f_m_p_cnt,
        "full_minus_prim_plus_const_count": f_m_c_cnt,
    }

    # H3b: law_guided_derivation_simplification
    sm = [r["simplification"]["semantic_mismatches"] for r in dl3a]
    ex_s = [r["simplification"]["extra_strictly_simplified_beyond_prim"] for r in dl3a]
    h3b_ok = (all(x == 0 for x in sm) and all(x >= 25 for x in ex_s))
    verdicts["H3b"] = {
        "name": "law_guided_derivation_simplification",
        "verdict": "SUPPORTED" if h3b_ok else "NOT_SUPPORTED",
        "semantic_mismatches": sm,
        "extra_strictly_simplified_beyond_prim": ex_s,
    }

    # H3c: online_law_shortcut_total_cost_payback
    c_rows = e3["e3c_online_continuation"]["per_seed"]
    wrong_sk = [r["charged_wrong_skips"] + r["amortized_wrong_skips"] for r in c_rows]
    ch_diffs = [r["charged_u_hard_adm"] - r["direct_u_hard_adm"] for r in c_rows]
    am_diffs = [r["amortized_u_hard_adm"] - r["direct_u_hard_adm"] for r in c_rows]
    h3c_ok = (all(x == 0 for x in wrong_sk) and all(d >= 3 for d in ch_diffs) and _med(ch_diffs) >= 3)
    verdicts["H3c"] = {
        "name": "online_law_shortcut_total_cost_payback",
        "verdict": "SUPPORTED" if h3c_ok else "NOT_SUPPORTED",
        "online_skip_wrong": wrong_sk,
        "charged_minus_direct_u_hard_adm": ch_diffs,
        "charged_minus_direct_med": _med(ch_diffs),
        "amortized_minus_direct_u_hard_adm_diag": am_diffs,
    }
    return verdicts


def _scaled(val, scale, floor=1):
    return max(floor, int(round(val * scale)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_out", help="Output directory for e1.json, e2.json, e3.json, summary.json")
    ap.add_argument("--package", default=None, help="Optional archive directory for run.zip, summary.json, SHA256SUMS")
    ap.add_argument("--scale", type=float, default=1.0, help="Budget/cap scale factor for fast smoke tests")
    args = ap.parse_args()

    t_all = time.perf_counter()
    scale = args.scale
    out_dir = pathlib.Path(args.raw_out)
    out_dir.mkdir(parents=True, exist_ok=True)

    win_exec = _scaled(300000, scale, floor=DEFAULT_LIMITS["max_allocs"] * 2)
    win_targets = [win_exec * w for w in range(1, 7)]
    total_exec = win_targets[-1]
    k_cap_scaled = _scaled(2000, scale, floor=40)
    grace_scaled = _scaled(500, scale, floor=10)
    probe_budget = _scaled(300000, scale, floor=DEFAULT_LIMITS["max_allocs"] * 2)

    win_theory = _scaled(60000, scale, floor=DEFAULT_LIMITS["max_allocs"] * 4)
    win_direct = _scaled(50000, scale, floor=DEFAULT_LIMITS["max_allocs"] * 3)
    win_chain = _scaled(5000, scale, floor=DEFAULT_LIMITS["max_allocs"] * 2)

    prov = collect_provenance()
    print(f"[FKC-034] head={prov['git_head'][:12]} dirty={prov['code_or_registry_dirty']} scale={scale}", flush=True)

    tp0 = time.perf_counter()
    panels, cat_meta = build_panels(DEFAULT_LIMITS)
    tp_sec = round(time.perf_counter() - tp0, 4)
    panel_sizes = {k: len(v) for k, v in panels.items()}
    print(f"[Panels] {tp_sec:.2f}s sizes={panel_sizes}", flush=True)

    # =========================================================================
    # STUDY E1: P2-3 Structural Integrity & Paired FKC-033 Sensitivity
    # =========================================================================
    te1 = time.perf_counter()
    frozen33 = load_frozen_fkc033_metrics()
    e1_arm_recs = {}
    e1_learners = {}
    for nm, kw_base, _ev_flag in E1_ARMS:
        kw = dict(kw_base)
        if kw.get("k_cap") is not None:
            kw["k_cap"] = k_cap_scaled
        if "tenure_grace" in kw:
            kw["tenure_grace"] = grace_scaled
        recs = []
        lrs = []
        for idx, s in enumerate(E1_SEEDS):
            lr = SKLearner(nm, panels, DEFAULT_LIMITS, total_exec, seed=s, **kw)
            for wi, tb in enumerate(win_targets, 1):
                lr.run_window(wi, tb)
            recs.append(lr.export_record(include_proof_dag=(idx == 0 and nm in ("BOUNDED_DL_COMPACT", "UNBOUNDED_LAZY_EXEC"))))
            lrs.append(lr)
        e1_arm_recs[nm] = recs
        e1_learners[nm] = lrs
        lds = [r["final"]["abstain_reasons"]["lambda_depth"] for r in recs]
        uhs = [r["final"]["u_hard_adm"] for r in recs]
        ct = [r["final"]["peak_tombstone_comp_count"] for r in recs]
        ok_n = sum(1 for r in recs if r["integrity_all_windows_ok"])
        print(f"  [E1] {nm:26s} ok={ok_n}/5 u_hard={uhs} ld_abs={lds} peak_comp_tomb={ct}", flush=True)

    paired_deltas = {}
    for nm, _, _ in E1_ARMS:
        rows = []
        for r in e1_arm_recs[nm]:
            s = r["seed"]
            f = r["final"]
            o = frozen33[nm][s]
            rows.append({
                "seed": s,
                "fkc033_lambda_depth": o["lambda_depth"],
                "repaired_lambda_depth": f["abstain_reasons"]["lambda_depth"],
                "delta_lambda_depth": f["abstain_reasons"]["lambda_depth"] - o["lambda_depth"],
                "fkc033_u_hard_adm": o["u_hard_adm"],
                "repaired_u_hard_adm": f["u_hard_adm"],
                "delta_u_hard_adm": f["u_hard_adm"] - o["u_hard_adm"],
                "fkc033_u5_a4_gen": o["u5_a4_gen"],
                "repaired_u5_a4_gen": f["u5_a4_gen"],
                "delta_u5_a4_gen": f["u5_a4_gen"] - o["u5_a4_gen"],
                "fkc033_bsk7_gen": o["bsk7_gen"],
                "repaired_bsk7_gen": f["proper_beyond_sk7_gen"],
                "delta_bsk7_gen": f["proper_beyond_sk7_gen"] - o["bsk7_gen"],
                "fkc033_rel_ge6_gen": o["rel_ge6_gen"],
                "repaired_rel_ge6_gen": f["rel_proper_ge6_gen"],
                "delta_rel_ge6_gen": f["rel_proper_ge6_gen"] - o["rel_ge6_gen"],
                "fkc033_rel_ge8_gen": o["rel_ge8_gen"],
                "repaired_rel_ge8_gen": f["rel_proper_ge8_gen"],
                "delta_rel_ge8_gen": f["rel_proper_ge8_gen"] - o["rel_ge8_gen"],
                "fkc033_attempts": o["attempts"],
                "repaired_attempts": f["attempts"],
                "delta_attempts": f["attempts"] - o["attempts"],
                "fkc033_peak_eff_nodes": o["peak_effective_retention_nodes"],
                "repaired_peak_eff_nodes": f["peak_effective_retention_nodes"],
                "delta_peak_eff_nodes": f["peak_effective_retention_nodes"] - o["peak_effective_retention_nodes"],
                "final_tomb_uncomp": f["tombstone_uncomp_count"],
                "final_tomb_comp": f["tombstone_comp_count"],
                "final_tomb_comp_raw": f["tombstone_comp_raw_nodes"],
                "peak_tomb_comp": f["peak_tombstone_comp_count"],
                "peak_tomb_comp_raw": f["peak_tombstone_comp_raw_nodes"],
            })
        paired_deltas[nm] = rows

    # Diagnostic E3a sensitivity probe on repaired FKC-033 banks
    sens_arms = ["BOUNDED_DL_COMPACT", "LITERAL_DL_COMPACT", "BOUNDED_DUAL_TIER", "BOUNDED_STATIC_SMALL", "UNBOUNDED_LAZY_EXEC"]
    union_sets = []
    for i in range(len(E1_SEEDS)):
        u = set()
        for nm in sens_arms:
            u |= e1_learners[nm][i].all_generated_keys
        union_sets.append(u)
    e1_sens_e3a = {}
    for a_idx, nm in enumerate(sens_arms):
        precs = []
        for i, s in enumerate(E1_SEEDS):
            rp, _, _ = run_strict_dd_probe(
                e1_learners[nm][i], union_sets[i], probe_budget,
                rng_seed=s * 409 + a_idx * 17 + 3, label=f"E1_sens_E3a_{nm}",
            )
            precs.append(rp)
        e1_sens_e3a[nm] = precs

    # Replay seed-0 proof DAGs
    dag_checks = {}
    for nm in ("BOUNDED_DL_COMPACT", "UNBOUNDED_LAZY_EXEC"):
        dag = e1_arm_recs[nm][0]["u_hard_proof_dag"]
        ok_d, msg_d, va_d = replay_proof_dag(dag, DEFAULT_LIMITS)
        assert ok_d, f"Proof DAG replay failed for {nm}: {msg_d}"
        dag_checks[nm] = {"ok": ok_d, "nodes": len(dag["nodes"]), "targets": len(dag["targets"]), "ver_allocs": va_d}

    del e1_learners
    e1_wall = round(time.perf_counter() - te1, 4)
    print(f"[E1 done] {e1_wall:.2f}s", flush=True)

    e1_json = {
        "study": "FKC-034-E1",
        "phase": "FKC-034",
        "scale": scale,
        "code_provenance": prov,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
        "limits": DEFAULT_LIMITS,
        "win_targets": win_targets,
        "seeds": E1_SEEDS,
        "panel_sizes": panel_sizes,
        "raw_sk_7_meta": {k: v for k, v in cat_meta.items() if k != "keys"},
        "arms": e1_arm_recs,
        "paired_deltas_vs_fkc033": paired_deltas,
        "diagnostic_e3a_sensitivity": e1_sens_e3a,
        "proof_dag_replay": dag_checks,
        "clocks": {"panels_sec": tp_sec, "e1_wall_sec": e1_wall},
    }

    # =========================================================================
    # STUDY E2: Autonomous Law Discovery, Revision, and Consolidation
    # =========================================================================
    te2 = time.perf_counter()
    e2_arms_out = {}
    frozen_w4 = {}       # arm -> list of frozen snapshots at end of W4
    w4_dl_clones = []    # exact cloned W4 SKLearners of BOUNDED_DL_COMPACT for E3c
    e2_learners = {}     # arm -> list of final W6 SKLearners (for E3a/E3b + strict dxd)
    dl_w_streams = []    # per-seed (admits_by_w, dups_by_w) for paired SHUFFLED_CONJ_CONTROL

    for nm, kw_base in E2_ARMS:
        kw = dict(kw_base)
        if kw.get("k_cap") is not None:
            kw["k_cap"] = k_cap_scaled
        arm_recs = []
        snaps_4 = []
        lrs = []
        for idx, s in enumerate(E2_SEEDS):
            lr = SKLearner(nm, panels, DEFAULT_LIMITS, total_exec, seed=s, record_stream=True, **kw)
            tb_eng = TheoryBuilder(
                pure_sk_fn=lr.pure_sk_expr,
                key_fn=lambda cid, _lr=lr: _lr.bank[cid].key,
                bsk7_fn=lambda cid, _lr=lr: _lr.bank[cid].is_beyond_sk7,
                pl_fn=lambda cid, _lr=lr: _lr.bank[cid].prim_leaves,
                limits=DEFAULT_LIMITS,
            )
            for wi, tb_bud in enumerate(win_targets, 1):
                lr.run_window(wi, tb_bud)
                tb_eng.ingest_window(
                    wi,
                    lr.admits_by_window[wi],
                    lr.dups_by_window[wi],
                    direct_cap=win_direct,
                    total_win_cap=win_theory,
                    chain_cap=win_chain,
                )
                if wi == 4:
                    snaps_4.append(tb_eng.snapshot_frozen())
                    if nm == "BOUNDED_DL_COMPACT":
                        w4_dl_clones.append(lr.clone_state())
            pool = sorted(set(lr.id_to_canon))
            th_sum = tb_eng.verify_and_summarize(
                pool_ids=pool,
                rng_seed=s * 919 + 7,
                include_catalog=(idx == 0 and nm in ("BOUNDED_DL_COMPACT", "UNBOUNDED_LAZY_EXEC")),
            )
            rec = lr.export_record(include_proof_dag=(idx == 0 and nm == "BOUNDED_DL_COMPACT"))
            rec["theory"] = th_sum
            arm_recs.append(rec)
            lrs.append(lr)
            if nm == "BOUNDED_DL_COMPACT":
                dl_w_streams.append((lr.admits_by_window, lr.dups_by_window, lr))
        e2_arms_out[nm] = arm_recs
        frozen_w4[nm] = snaps_4
        e2_learners[nm] = lrs
        av = [r["theory"]["n_active_derived_min"] for r in arm_recs]
        ev = [r["theory"]["n_ext_active_derived_min"] for r in arm_recs]
        b7 = [r["theory"]["n_beyond_sk7_laws_min"] for r in arm_recs]
        rv = [r["theory"]["rev_proved"] for r in arm_recs]
        m2 = [r["theory"]["meta2_proved_derived"] for r in arm_recs]
        cr = [r["theory"]["compression_ratio"] for r in arm_recs]
        print(f"  [E2] {nm:22s} act={av} ext_act={ev} b7={b7} rev={rv} m2={m2} comp={cr}", flush=True)

    # SHUFFLED_CONJ_CONTROL paired with BOUNDED_DL_COMPACT collision stream
    shuf_recs = []
    for idx, s in enumerate(E2_SEEDS):
        adms_w, dups_w, lr_ref = dl_w_streams[idx]
        tb_sh = TheoryBuilder(
            pure_sk_fn=lr_ref.pure_sk_expr,
            key_fn=lambda cid, _lr=lr_ref: _lr.bank[cid].key,
            bsk7_fn=lambda cid, _lr=lr_ref: _lr.bank[cid].is_beyond_sk7,
            pl_fn=lambda cid, _lr=lr_ref: _lr.bank[cid].prim_leaves,
            limits=DEFAULT_LIMITS,
        )
        for wi in range(1, 7):
            tb_sh.ingest_window(
                wi, adms_w[wi], dups_w[wi],
                direct_cap=win_direct, total_win_cap=win_theory, chain_cap=0,
                shuffle_rng=Random(s * 307 + wi),
            )
        th_sum = tb_sh.verify_and_summarize(sorted(set(lr_ref.id_to_canon)), rng_seed=s * 977 + 13)
        shuf_recs.append({"arm": "SHUFFLED_CONJ_CONTROL", "seed": s, "theory": th_sum})
    e2_arms_out["SHUFFLED_CONJ_CONTROL"] = shuf_recs
    print(f"  [E2] {'SHUFFLED_CONJ_CONTROL':22s} act={[r['theory']['n_active_derived_min'] for r in shuf_recs]}", flush=True)

    # PRIM_BFS deterministic baseline (identical 1.8M exec + 6 x 60k theory)
    pbfs = run_prim_bfs_windows(win_targets, DEFAULT_LIMITS, panels)
    tb_pb = TheoryBuilder(
        pure_sk_fn=lambda cid, _m, _bs=pbfs["bank_sk"]: _bs[cid],
        key_fn=lambda cid, _bk=pbfs["bank_keys"]: _bk[cid],
        bsk7_fn=lambda cid, _bb=pbfs["bank_bsk7"]: _bb[cid],
        pl_fn=lambda cid, _bp=pbfs["bank_pl"]: _bp[cid],
        limits=DEFAULT_LIMITS,
    )
    pbfs_w4_snap = None
    for wi in range(1, 7):
        tb_pb.ingest_window(
            wi, pbfs["admits_by_win"][wi], pbfs["dups_by_win"][wi],
            direct_cap=win_direct, total_win_cap=win_theory, chain_cap=win_chain,
        )
        if wi == 4:
            pbfs_w4_snap = tb_pb.snapshot_frozen()
    pb_sum = tb_pb.verify_and_summarize(list(range(len(pbfs["bank_sk"]))), rng_seed=34999)
    e2_arms_out["PRIM_BFS"] = {
        "arm": "PRIM_BFS",
        "windows": pbfs["windows"],
        "final": pbfs["windows"][-1],
        "wall_sec": pbfs["wall_sec"],
        "theory": pb_sum,
    }
    print(
        f"  [E2] {'PRIM_BFS':22s} act={pb_sum['n_active_derived_min']} ext_act={pb_sum['n_ext_active_derived_min']} "
        f"b7={pb_sum['n_beyond_sk7_laws_min']} rev={pb_sum['rev_proved']} m2={pb_sum['meta2_proved_derived']}",
        flush=True,
    )

    e2_wall = round(time.perf_counter() - te2, 4)
    print(f"[E2 done] {e2_wall:.2f}s", flush=True)

    e2_json = {
        "study": "FKC-034-E2",
        "phase": "FKC-034",
        "scale": scale,
        "seeds": E2_SEEDS,
        "win_targets": win_targets,
        "theory_budget": {
            "window_theory_allocs": win_theory,
            "window_direct_and_rev_cap": win_direct,
            "window_chain_allocs": win_chain,
            "total_theory_allocs": win_theory * 6,
        },
        "arms": e2_arms_out,
        "clocks": {"e2_wall_sec": e2_wall},
    }

    # =========================================================================
    # STUDY E3: Prospective Generalization, Simplification, & Online Payback
    # =========================================================================
    te3 = time.perf_counter()
    e3a_own = {}
    for nm, _ in E2_ARMS:
        rows = []
        for idx, s in enumerate(E2_SEEDS):
            lr = e2_learners[nm][idx]
            dups56 = lr.dups_by_window[5] + lr.dups_by_window[6]
            novs56 = lr.novs_by_window[5] + lr.novs_by_window[6]
            res = evaluate_prospective_e3a_e3b(
                frozen_w4[nm][idx],
                dups56,
                novs56,
                key_fn=lambda cid, _lr=lr: _lr.bank[cid].key,
                pl_fn=lambda cid, _lr=lr: _lr.bank[cid].prim_leaves,
                pure_sk_fn=lr.pure_sk_expr,
                limits=DEFAULT_LIMITS,
                check_simplification=True,
            )
            res["seed"] = s
            rows.append(res)
        e3a_own[nm] = rows
        print(
            f"  [E3a own] {nm:22s} prim={_med([r['prim_frac'] for r in rows]):.3f} "
            f"full={_med([r['full_frac'] for r in rows]):.3f} "
            f"+prim={[r['full_minus_prim_count'] for r in rows]} "
            f"+const={[r['full_minus_prim_plus_const_count'] for r in rows]} "
            f"simp={[r['simplification']['extra_strictly_simplified_beyond_prim'] for r in rows]} "
            f"fp={[r['false_positives'] for r in rows]}",
            flush=True,
        )

    # PRIM_BFS own W5-W6 evaluation
    pb_dups56 = pbfs["dups_by_win"][5] + pbfs["dups_by_win"][6]
    pb_novs56 = pbfs["novs_by_win"][5] + pbfs["novs_by_win"][6]
    e3a_own["PRIM_BFS"] = evaluate_prospective_e3a_e3b(
        pbfs_w4_snap,
        pb_dups56,
        pb_novs56,
        key_fn=lambda cid, _bk=pbfs["bank_keys"]: _bk[cid],
        pl_fn=lambda cid, _bp=pbfs["bank_pl"]: _bp[cid],
        pure_sk_fn=lambda cid, _m, _bs=pbfs["bank_sk"]: _bs[cid],
        limits=DEFAULT_LIMITS,
        check_simplification=True,
    )

    # Diagnostic E3a: frozen strict dxd probe (0 K/S pairs) on W4-cloned BOUNDED_DL_COMPACT & final banks
    e3a_dd = {}
    for nm in ("BOUNDED_DL_COMPACT", "UNBOUNDED_LAZY_EXEC"):
        rows = []
        for idx, s in enumerate(E2_SEEDS):
            lr = e2_learners[nm][idx]
            prec, d_dups, d_novs = run_strict_dd_probe(
                lr, lr.all_generated_keys, probe_budget,
                rng_seed=s * 613 + (1 if nm == "BOUNDED_DL_COMPACT" else 2),
                record_pairs=True, label=f"E3a_dd_{nm}",
            )
            ev = evaluate_prospective_e3a_e3b(
                frozen_w4[nm][idx],
                d_dups, d_novs,
                key_fn=lambda cid, _lr=lr: _lr.bank[cid].key,
                pl_fn=lambda cid, _lr=lr: _lr.bank[cid].prim_leaves,
                pure_sk_fn=lr.pure_sk_expr,
                limits=DEFAULT_LIMITS,
                check_simplification=False,
            )
            rows.append({"seed": s, "probe": prec, "theory_eval": ev})
        e3a_dd[nm] = rows

    # Diagnostic E3a: shared cross-arm canonical key-indexed W5-W6 collision corpus (per seed)
    e3a_shared = {nm: [] for nm, _ in E2_ARMS}
    e3a_shared["PRIM_BFS"] = []
    for idx, s in enumerate(E2_SEEDS):
        shared_set = set()
        for nm, _ in E2_ARMS:
            lr = e2_learners[nm][idx]
            for a, b, c in lr.dups_by_window[5] + lr.dups_by_window[6]:
                shared_set.add((lr.bank[a].key, lr.bank[b].key, lr.bank[c].key))
        shared_list = list(shared_set)
        for nm, _ in E2_ARMS:
            lr = e2_learners[nm][idx]
            sr = translate_and_eval_shared_corpus(
                frozen_w4[nm][idx], lambda cid, _lr=lr: _lr.bank[cid].key, shared_list
            )
            sr["seed"] = s
            e3a_shared[nm].append(sr)
        psr = translate_and_eval_shared_corpus(
            pbfs_w4_snap, lambda cid, _bk=pbfs["bank_keys"]: _bk[cid], shared_list
        )
        psr["seed"] = s
        e3a_shared["PRIM_BFS"].append(psr)

    # E3c: Online law-shortcutting W5-W6 continuation (DIRECT vs CHARGED vs AMORTIZED)
    e3c_rows = []
    for idx, s in enumerate(E2_SEEDS):
        snap4 = frozen_w4["BOUNDED_DL_COMPACT"][idx]
        t_cost_14 = snap4["theory_allocs"]
        full_skip_th = make_prim_theory(snap4["eq_defs"])
        for k, m in snap4["t_min"].rules.items():
            full_skip_th.add(*k, m)

        dir_final = e2_arms_out["BOUNDED_DL_COMPACT"][idx]["final"]
        dir_w4_wall = e2_arms_out["BOUNDED_DL_COMPACT"][idx]["windows"][3]["wall_sec"]
        dir_w56_wall = round(dir_final["wall_sec"] - dir_w4_wall, 4)

        # Charged: remaining W5-W6 budget = total_exec - t_cost_14 (total = exec + theory <= 1.8M)
        lr_ch = w4_dl_clones[idx].clone_state()
        lr_ch.record_stream = False
        lr_ch.skip_theory = full_skip_th
        lr_ch.charge_rewrite_steps = True
        lr_ch.verify_skips = True
        ch_w6_target = max(lr_ch.exec_allocs, total_exec - t_cost_14)
        ch_w5_target = min(win_targets[4], ch_w6_target)
        tch0 = time.perf_counter()
        lr_ch.run_window(5, ch_w5_target)
        lr_ch.run_window(6, ch_w6_target)
        ch_w56_wall = round(time.perf_counter() - tch0, 4)

        # Amortized (diagnostic upper bound): full 600k W5-W6 exec_allocs, charging only rewrite steps
        lr_am = w4_dl_clones[idx].clone_state()
        lr_am.record_stream = False
        lr_am.skip_theory = full_skip_th
        lr_am.charge_rewrite_steps = True
        lr_am.verify_skips = True
        tam0 = time.perf_counter()
        lr_am.run_window(5, win_targets[4])
        lr_am.run_window(6, win_targets[5])
        am_w56_wall = round(time.perf_counter() - tam0, 4)

        e3c_rows.append({
            "seed": s,
            "w14_theory_allocs": t_cost_14,
            "direct_exec_allocs": dir_final["exec_allocs"],
            "direct_attempts": dir_final["attempts"],
            "direct_u_hard_adm": dir_final["u_hard_adm"],
            "direct_u5_a4_gen": dir_final["u5_a4_gen"],
            "direct_w56_wall_sec": dir_w56_wall,
            "charged_target_exec": ch_w6_target,
            "charged_exec_allocs": lr_ch.exec_allocs,
            "charged_total_allocs": lr_ch.exec_allocs + t_cost_14,
            "charged_rewrite_allocs": lr_ch.rewrite_allocs,
            "charged_attempts": lr_ch.attempts,
            "charged_skips": lr_ch.online_skips,
            "charged_wrong_skips": lr_ch.online_skip_wrong,
            "charged_u_hard_adm": len(lr_ch.adm_u_hard),
            "charged_u5_a4_gen": len(lr_ch.gen_u5_a4),
            "charged_w56_wall_sec": ch_w56_wall,
            "amortized_exec_allocs": lr_am.exec_allocs,
            "amortized_rewrite_allocs": lr_am.rewrite_allocs,
            "amortized_attempts": lr_am.attempts,
            "amortized_skips": lr_am.online_skips,
            "amortized_wrong_skips": lr_am.online_skip_wrong,
            "amortized_u_hard_adm": len(lr_am.adm_u_hard),
            "amortized_u5_a4_gen": len(lr_am.gen_u5_a4),
            "amortized_w56_wall_sec": am_w56_wall,
        })
    print(
        f"  [E3c] direct={[r['direct_u_hard_adm'] for r in e3c_rows]} "
        f"charged={[r['charged_u_hard_adm'] for r in e3c_rows]} "
        f"amort={[r['amortized_u_hard_adm'] for r in e3c_rows]} "
        f"skips_am={[r['amortized_skips'] for r in e3c_rows]}",
        flush=True,
    )

    e3_wall = round(time.perf_counter() - te3, 4)
    print(f"[E3 done] {e3_wall:.2f}s", flush=True)

    e3_json = {
        "study": "FKC-034-E3",
        "phase": "FKC-034",
        "scale": scale,
        "seeds": E2_SEEDS,
        "e3a_own_w56": e3a_own,
        "e3a_strict_dd_diag": e3a_dd,
        "e3a_shared_corpus_diag": e3a_shared,
        "e3c_online_continuation": {"per_seed": e3c_rows},
        "clocks": {"e3_wall_sec": e3_wall},
    }

    verdicts = compute_verdicts(e1_json, e2_json, e3_json)
    sup_n = sum(1 for v in verdicts.values() if v["verdict"] == "SUPPORTED")
    nsup_n = sum(1 for v in verdicts.values() if v["verdict"] == "NOT_SUPPORTED")
    total_wall = round(time.perf_counter() - t_all, 4)

    summary = {
        "phase": "FKC-034",
        "title": "Autonomous Knowledge Development",
        "scale": scale,
        "code_provenance": prov,
        "environment": e1_json["environment"],
        "panel_sizes": panel_sizes,
        "proof_dag_replay": dag_checks,
        "verdict_counts": {"SUPPORTED": sup_n, "NOT_SUPPORTED": nsup_n, "UNINFORMATIVE": 0, "total": len(verdicts)},
        "verdicts": verdicts,
        "clocks": {
            "panels_sec": tp_sec,
            "e1_wall_sec": e1_wall,
            "e2_wall_sec": e2_wall,
            "e3_wall_sec": e3_wall,
            "total_wall_sec": total_wall,
        },
    }

    def _dump(path, obj):
        path.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    _dump(out_dir / "e1.json", e1_json)
    _dump(out_dir / "e2.json", e2_json)
    _dump(out_dir / "e3.json", e3_json)
    _dump(out_dir / "summary.json", summary)

    if args.package:
        pkg = pathlib.Path(args.package)
        pkg.mkdir(parents=True, exist_ok=True)
        zpath = pkg / "run.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for fn in ("e1.json", "e2.json", "e3.json"):
                zi = zipfile.ZipInfo(fn, date_time=(2026, 12, 8, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(zi, (out_dir / fn).read_bytes())
        spath = pkg / "summary.json"
        spath.write_bytes((out_dir / "summary.json").read_bytes())
        lines = [
            f"{sha256_file(zpath)}  run.zip",
            f"{sha256_file(spath)}  summary.json",
        ]
        (pkg / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[PACKAGED] {pkg} | run.zip={zpath.stat().st_size}B | summary.json={spath.stat().st_size}B", flush=True)

    print(f"[FKC-034 DONE] {total_wall:.2f}s | SUPPORTED={sup_n} NOT_SUPPORTED={nsup_n}", flush=True)
    for hid, vd in verdicts.items():
        print(f"  {hid}: {vd['verdict']:13s} ({vd['name']})", flush=True)


if __name__ == "__main__":
    main()
