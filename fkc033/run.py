"""Deterministic runner for PROJECT PROTOMIND — FKC-033.

Executes E1 (knowledge organization decomposition + interleaved 2.0s wall-clock),
E2 (evicted stepping-stone provenance, retention controls, disjoint W1 lineage KOs),
E3 (strict derived x derived zero-K/S frozen probes + W7 continuation), Theorem T3,
and diagnostics D1-D4. Packages deterministic run.zip, summary.json, and SHA256SUMS.
"""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
import zipfile

from .sk_core import verify_theorem_t3_panels, verify_theorem_t3_runs
from .sk_learner import (
    SKLearner,
    build_panels,
    compute_d4_classics,
    compute_late_and_direct_u_hard_deps,
    compute_stepping_stone_provenance,
    replay_proof_dag,
    run_knockout_from_snapshot,
    run_prim_bfs,
    run_prim_bfs_wall,
    run_strict_dd_probe,
    run_wall_interleaved,
    sample_disjoint_hist_ctrl,
    select_w1_contrast_roots,
)

REGISTRY_FILES = (
    "E1_ORGANIZATION_DECOMPOSITION.json",
    "E2_FORGETTING_AND_LINEAGES.json",
    "E3_CUMULATIVE_CAPABILITY.json",
)

CODE_FILES = (
    "fkc033/sk_core.py",
    "fkc033/sk_learner.py",
    "fkc033/run.py",
    "fkc033/verify.py",
    "fkc032/sk_core.py",
    "fkc031/sk_core.py",
)

# Fixed normalization timestamp for deterministic zip bytes (provenance is git_head + code_sha256)
DETERMINISTIC_ZIP_DT = (2026, 12, 8, 0, 0, 0)


def pkg_root():
    return os.path.dirname(os.path.abspath(__file__))


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def load_registries():
    rdir = os.path.join(pkg_root(), "registry")
    specs = []
    hashes = {}
    for name in REGISTRY_FILES:
        p = os.path.join(rdir, name)
        raw = open(p, "rb").read()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        specs.append(json.loads(raw.decode("utf-8")))
    expected = {}
    with open(os.path.join(rdir, "REGISTRATION_SHA256SUMS"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            h, n = line.split("  ", 1)
            expected[n] = h
    assert expected == hashes, f"REGISTRATION_SHA256SUMS mismatch: {expected} != {hashes}"
    return specs[0], specs[1], specs[2], hashes


def code_provenance():
    repo_root = os.path.dirname(pkg_root())
    code_hashes = {rel: _sha256_file(os.path.join(repo_root, rel.replace("/", os.sep))) for rel in CODE_FILES}
    head = None
    dirty = None
    try:
        head = subprocess.check_output(
            ["git", "-C", repo_root, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        st = subprocess.check_output(
            ["git", "-C", repo_root, "status", "--porcelain", "--", *CODE_FILES, "fkc033/registry"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        dirty = bool(st)
    except Exception:
        pass
    return {"git_head": head, "code_or_registry_dirty": dirty, "code_sha256": code_hashes}


def limits_from_spec(e1_spec):
    el = e1_spec["evaluator_limits"]
    return {k: el[k] for k in ("max_steps", "max_allocs", "max_visits", "max_arity", "max_lambda_depth", "max_canon_tree")}


def _ratio(a, b):
    if b > 0:
        return a / b
    return float("inf") if a > 0 else 1.0


def _verdict(cond):
    return "SUPPORTED" if cond else "NOT_SUPPORTED"


def _verdict_3way(informative, cond):
    if not informative:
        return "UNINFORMATIVE"
    return "SUPPORTED" if cond else "NOT_SUPPORTED"


def compute_verdicts(e1, e2, e3):
    def vals(src, arm, key):
        return [r["final"][key] for r in src["arms"][arm]]

    # H1a: BOUNDED_DL_COMPACT > BOTH UNBOUNDED_LAZY_EXEC and BOUNDED_STATIC_SMALL on
    # u_hard_gen (5/5, med >= +10), u_hard_adm (5/5, med >= +10), u5_a4_gen (5/5, med >= 1.50x),
    # AND peak_effective_retention_nodes savings >= 60% vs UNBOUNDED_LAZY_EXEC (5/5).
    dlc_uhg = vals(e1, "BOUNDED_DL_COMPACT", "u_hard_gen")
    dlc_uha = vals(e1, "BOUNDED_DL_COMPACT", "u_hard_adm")
    dlc_u5g = vals(e1, "BOUNDED_DL_COMPACT", "u5_a4_gen")
    dlc_pk = vals(e1, "BOUNDED_DL_COMPACT", "peak_effective_retention_nodes")
    laz_pk = vals(e1, "UNBOUNDED_LAZY_EXEC", "peak_effective_retention_nodes")

    h1a_cmp_ok = True
    for ref in ("UNBOUNDED_LAZY_EXEC", "BOUNDED_STATIC_SMALL"):
        rg = vals(e1, ref, "u_hard_gen")
        ra = vals(e1, ref, "u_hard_adm")
        r5 = vals(e1, ref, "u5_a4_gen")
        ok_ref = (
            all(a > b for a, b in zip(dlc_uhg, rg))
            and statistics.median([a - b for a, b in zip(dlc_uhg, rg)]) >= 10
            and all(a > b for a, b in zip(dlc_uha, ra))
            and statistics.median([a - b for a, b in zip(dlc_uha, ra)]) >= 10
            and all(a > b for a, b in zip(dlc_u5g, r5))
            and statistics.median([_ratio(a, b) for a, b in zip(dlc_u5g, r5)]) >= 1.50
        )
        h1a_cmp_ok = h1a_cmp_ok and ok_ref
    h1a_mem_ok = all(((lp - dp) / lp if lp > 0 else 0.0) >= 0.60 for dp, lp in zip(dlc_pk, laz_pk))
    h1a = h1a_cmp_ok and h1a_mem_ok

    # H1b: Exact attempt-matched snapshot of BOUNDED_DL_COMPACT > EXEC_PRIMSIZE on u_hard_adm (5/5, med >= +6)
    ex_uha = vals(e1, "EXEC_PRIMSIZE", "u_hard_adm")
    am_snaps = [r.get("attempt_snapshot") for r in e1["arms"]["BOUNDED_DL_COMPACT"]]
    if all(s is not None for s in am_snaps):
        am_uha = [s["u_hard_adm"] for s in am_snaps]
        h1b = (
            all(a > b for a, b in zip(am_uha, ex_uha))
            and statistics.median([a - b for a, b in zip(am_uha, ex_uha)]) >= 6
        )
    else:
        h1b = False

    # H1c: BOUNDED_DL_COMPACT > BOTH SCHED_DL_UNBOUNDED and FIXED_DL11_UNBOUNDED on
    # u_hard_adm (5/5, med >= +10) AND rel_proper_ge6_gen (5/5, med >= 3.0x).
    dlc_r6g = vals(e1, "BOUNDED_DL_COMPACT", "rel_proper_ge6_gen")
    h1c = True
    for ref in ("SCHED_DL_UNBOUNDED", "FIXED_DL11_UNBOUNDED"):
        ra = vals(e1, ref, "u_hard_adm")
        rr = vals(e1, ref, "rel_proper_ge6_gen")
        ok_ref = (
            all(a > b for a, b in zip(dlc_uha, ra))
            and statistics.median([a - b for a, b in zip(dlc_uha, ra)]) >= 10
            and all(a > b for a, b in zip(dlc_r6g, rr))
            and statistics.median([_ratio(a, b) for a, b in zip(dlc_r6g, rr)]) >= 3.0
        )
        h1c = h1c and ok_ref

    # H1d: (i) LITERAL_DL_COMPACT > LITERAL_PRIMSIZE on u_hard_adm (5/5, med >= +8);
    # (ii) under interleaved 2.0s wall-clock matching, >= 1 of BOUNDED_DL_COMPACT or
    # LITERAL_DL_COMPACT > LITERAL_PRIMSIZE on u_hard_adm (5/5, med >= +6).
    ldc_uha = vals(e1, "LITERAL_DL_COMPACT", "u_hard_adm")
    lit_uha = vals(e1, "LITERAL_PRIMSIZE", "u_hard_adm")
    h1d_alloc = (
        all(a > b for a, b in zip(ldc_uha, lit_uha))
        and statistics.median([a - b for a, b in zip(ldc_uha, lit_uha)]) >= 8
    )
    wb = e1["e1b_wall_clock_matching"]
    if wb["skipped"]:
        h1d_wall = False
    else:
        w_lit = [r["u_hard_adm"] for r in wb["arms"]["LITERAL_PRIMSIZE"]]
        h1d_wall = False
        for cand in ("BOUNDED_DL_COMPACT", "LITERAL_DL_COMPACT"):
            wc = [r["u_hard_adm"] for r in wb["arms"][cand]]
            if all(a > b for a, b in zip(wc, w_lit)) and statistics.median([a - b for a, b in zip(wc, w_lit)]) >= 6:
                h1d_wall = True
    h1d = h1d_alloc and h1d_wall

    # H2a: >= 35% of BOUNDED_DL_COMPACT u_hard_adm have >= 1 evicted high-dl (> final_w6_dl_max) ancestor (5/5)
    prov_rows = e2["e2a_stepping_stone_provenance"]["BOUNDED_DL_COMPACT"]
    h2a = all(
        (r["u_hard"]["total_adm"] > 0) and (r["u_hard"]["evicted_high_dl_anc_count"] / r["u_hard"]["total_adm"] >= 0.35)
        for r in prov_rows
    )

    # H2b: BOUNDED_DUAL_TIER > BOUNDED_DL_COMPACT on rel_proper_ge8_gen (5/5, med >= +40),
    # rel_proper_ge6_ret >= 100 in 5/5 seeds, AND > UNBOUNDED_LAZY_EXEC on u_hard_adm (5/5, med >= +5).
    dt_r8g = vals(e2, "BOUNDED_DUAL_TIER", "rel_proper_ge8_gen")
    dlc_r8g = vals(e1, "BOUNDED_DL_COMPACT", "rel_proper_ge8_gen")
    dt_r6r = vals(e2, "BOUNDED_DUAL_TIER", "rel_proper_ge6_ret")
    dt_uha = vals(e2, "BOUNDED_DUAL_TIER", "u_hard_adm")
    laz_uha = vals(e1, "UNBOUNDED_LAZY_EXEC", "u_hard_adm")
    h2b = (
        all(a > b for a, b in zip(dt_r8g, dlc_r8g))
        and statistics.median([a - b for a, b in zip(dt_r8g, dlc_r8g)]) >= 40
        and all(x >= 100 for x in dt_r6r)
        and all(a > b for a, b in zip(dt_uha, laz_uha))
        and statistics.median([a - b for a, b in zip(dt_uha, laz_uha)]) >= 5
    )

    # H2c: SUBTREE_BAN(R_COMPACT) u_hard_drop > SUBTREE_BAN(R_BLOAT) u_hard_drop (5/5, med diff >= +5)
    d_comp = [r["u_hard_drop"] for r in e2["e2b_disjoint_lineage_knockouts"]["R_COMPACT"]["SUBTREE_BAN"]]
    d_bloat = [r["u_hard_drop"] for r in e2["e2b_disjoint_lineage_knockouts"]["R_BLOAT"]["SUBTREE_BAN"]]
    h2c = (
        all(a > b for a, b in zip(d_comp, d_bloat))
        and statistics.median([a - b for a, b in zip(d_comp, d_bloat)]) >= 5
    )

    # H3a: On E3a shared union-history strict d×d probe, BOUNDED_DL_COMPACT > BOTH
    # UNBOUNDED_LAZY_EXEC and BOUNDED_STATIC_SMALL on new_proper_beyond_sk7 (5/5, med >= 3.0x, med gain >= +20)
    e3a = e3["E3a_CROSS_BANK_SHARED_SEEN"]["arms"]
    dd_dlc = [r["new_proper_beyond_sk7"] for r in e3a["BOUNDED_DL_COMPACT"]]
    h3a = True
    for ref in ("UNBOUNDED_LAZY_EXEC", "BOUNDED_STATIC_SMALL"):
        dd_ref = [r["new_proper_beyond_sk7"] for r in e3a[ref]]
        ok_ref = (
            all(a > b for a, b in zip(dd_dlc, dd_ref))
            and statistics.median([_ratio(a, b) for a, b in zip(dd_dlc, dd_ref)]) >= 3.0
            and statistics.median([a - b for a, b in zip(dd_dlc, dd_ref)]) >= 20
        )
        h3a = h3a and ok_ref

    # H3b: Exact per-attempt yield (new_proper_beyond_sk7 / attempts) BOUNDED_DL_COMPACT > UNBOUNDED_LAZY_EXEC (5/5, med >= 1.50x)
    y_dlc = [r["new_proper_beyond_sk7"] / r["attempts"] if r["attempts"] else 0.0 for r in e3a["BOUNDED_DL_COMPACT"]]
    y_laz = [r["new_proper_beyond_sk7"] / r["attempts"] if r["attempts"] else 0.0 for r in e3a["UNBOUNDED_LAZY_EXEC"]]
    h3b = (
        all(a > b for a, b in zip(y_dlc, y_laz))
        and statistics.median([_ratio(a, b) for a, b in zip(y_dlc, y_laz)]) >= 1.50
    )

    # H3c: 3-way verdict on E3b BOUNDED_DL_COMPACT strict d×d FULL vs EARLY
    e3b_dlc = e3["E3b_STAGE2_DD_WITHIN_BANK"]["BOUNDED_DL_COMPACT"]
    fr, er = e3b_dlc["FULL"], e3b_dlc["EARLY"]
    informative = all((r["late_attempts"] / r["attempts"] if r["attempts"] else 0.0) >= 0.15 for r in fr)
    fb = [r["new_proper_beyond_sk7"] for r in fr]
    eb = [r["new_proper_beyond_sk7"] for r in er]
    h3c_cond = (
        all(a > b for a, b in zip(fb, eb))
        and statistics.median([_ratio(a, b) for a, b in zip(fb, eb)]) >= 1.15
        and statistics.median([a - b for a, b in zip(fb, eb)]) >= 10
    )
    v_h3c = _verdict_3way(informative, h3c_cond)

    return {
        "H1a_adaptive_compact_beats_unbounded_and_static": _verdict(h1a),
        "H1b_exceeds_throughput_at_matched_attempts": _verdict(h1b),
        "H1c_contextual_retention_beats_static_roles_of_dl": _verdict(h1c),
        "H1d_literal_compact_generalizes_and_wall_beats_literal": _verdict(h1d),
        "H2a_evicted_high_dl_stepping_stones_feed_uhard": _verdict(h2a),
        "H2b_dual_tier_recovers_deep_reach_while_beating_unbounded_uhard": _verdict(h2b),
        "H2c_compact_lineage_ban_hurts_more_than_bloat_lineage_ban": _verdict(h2c),
        "H3a_organized_bank_dd_beats_unbounded_and_static": _verdict(h3a),
        "H3b_organized_bank_dd_beats_per_attempt_quality": _verdict(h3b),
        "H3c_stage2_dd_transfer_within_organized_bank": v_h3c,
    }


def _arm_brief(runs):
    if isinstance(runs, dict):
        f = runs["final"]
        return {
            "seeds": 1,
            "u_hard_gen": f["u_hard_gen"],
            "u5_a4_gen": f["u5_a4_gen"],
            "bsk7_gen": f["proper_beyond_sk7_gen"],
            "rel_ge6_gen": f["rel_proper_ge6_gen"],
            "rel_ge8_gen": f["rel_proper_ge8_gen"],
            "attempts": f["attempts"],
            "exec_allocs": f["exec_allocs"],
            "sched_ops": f["sched_ops"],
        }
    fs = [r["final"] for r in runs]
    return {
        "seeds": len(fs),
        "u_hard_gen": [f["u_hard_gen"] for f in fs],
        "u_hard_adm": [f["u_hard_adm"] for f in fs],
        "u_hard_ret": [f["u_hard_ret"] for f in fs],
        "u_hard_adm_med": statistics.median([f["u_hard_adm"] for f in fs]),
        "u5_a4_gen_med": statistics.median([f["u5_a4_gen"] for f in fs]),
        "u5_a4_adm_med": statistics.median([f["u5_a4_adm"] for f in fs]),
        "u5_a4_dl_ge12_gen_med": statistics.median([f["u5_a4_dl_ge12_gen"] for f in fs]),
        "bsk7_gen_med": statistics.median([f["proper_beyond_sk7_gen"] for f in fs]),
        "bsk7_adm_med": statistics.median([f["proper_beyond_sk7_adm"] for f in fs]),
        "rel_ge6_gen_med": statistics.median([f["rel_proper_ge6_gen"] for f in fs]),
        "rel_ge6_adm_med": statistics.median([f["rel_proper_ge6_adm"] for f in fs]),
        "rel_ge6_ret_med": statistics.median([f["rel_proper_ge6_ret"] for f in fs]),
        "rel_ge8_gen_med": statistics.median([f["rel_proper_ge8_gen"] for f in fs]),
        "rel_ge8_ret_med": statistics.median([f["rel_proper_ge8_ret"] for f in fs]),
        "active_dl_max_med": statistics.median([f["active_dl_max"] for f in fs]),
        "attempts_med": statistics.median([f["attempts"] for f in fs]),
        "peak_eff_ret_med": statistics.median([f["peak_effective_retention_nodes"] for f in fs]),
        "tombstone_med": statistics.median([f["tombstone_pointer_nodes"] for f in fs]),
        "evictions_med": statistics.median([f["evictions"] for f in fs]),
        "reconstructions_med": statistics.median([f["reconstructions"] for f in fs]),
        "active_sig_entropy_seed0": runs[0]["active_sig_summary"]["entropy_bits"],
        "active_sig_classes_seed0": runs[0]["active_sig_summary"]["active_classes"],
    }


def build_summary(e1, e2, e3, verdicts):
    e1b_sum = {"skipped": e1["e1b_wall_clock_matching"]["skipped"]}
    if not e1b_sum["skipped"]:
        e1b_sum["u_hard_adm"] = {
            nm: [r["u_hard_adm"] for r in rows]
            for nm, rows in e1["e1b_wall_clock_matching"]["arms"].items()
        }
        e1b_sum["prim_bfs_u_hard"] = e1["e1b_wall_clock_matching"]["prim_bfs"]["u_hard_adm"]

    ko_sum = {}
    for tag in ("R_BLOAT", "R_COMPACT"):
        blk = e2["e2b_disjoint_lineage_knockouts"][tag]
        ko_sum[tag] = {
            "subtree_sizes": [r["banned_count"] for r in blk["SUBTREE_BAN"]],
            "med_w1_subtree_dl": [r["median_w1_subtree_dl"] for r in blk["roots"]],
            "sub_u_hard_drops": [r["u_hard_drop"] for r in blk["SUBTREE_BAN"]],
            "ctrl_u_hard_drops": [r["u_hard_drop"] for r in blk["DISJOINT_HIST_CTRL"]],
            "ctrl_overlaps": [r["overlap_with_subtree"] for r in blk["DISJOINT_HIST_CTRL"]],
            "root_attr_late_uh": [r["root_attributed_late_u_hard"] for r in blk["SUBTREE_BAN"]],
        }

    e3a_sum = {
        nm: {
            "bsk7": [r["new_proper_beyond_sk7"] for r in rows],
            "attempts": [r["attempts"] for r in rows],
            "bsk7_per_att_med": round(statistics.median([r["bsk7_per_attempt"] for r in rows]), 6),
        }
        for nm, rows in e3["E3a_CROSS_BANK_SHARED_SEEN"]["arms"].items()
    }
    e3b_sum = {}
    for nm, blk in e3["E3b_STAGE2_DD_WITHIN_BANK"].items():
        e3b_sum[nm] = {
            "util_min": min(r["actual_utilization_frac"] for r in blk["FULL"]),
            "util_med": round(statistics.median([r["actual_utilization_frac"] for r in blk["FULL"]]), 4),
            "full_bsk7": [r["new_proper_beyond_sk7"] for r in blk["FULL"]],
            "early_bsk7": [r["new_proper_beyond_sk7"] for r in blk["EARLY"]],
        }

    return {
        "phase": "FKC-033",
        "base_commit": e1["base_commit"],
        "code_provenance": e1["code_provenance"],
        "registry_sha256": e1["registry_sha256"],
        "budget": e1["budget"],
        "evaluator_limits": e1["evaluator_limits"],
        "panel_sizes": e1["panel_sizes"],
        "theorem_T3_check": {
            "formula_violations": e1["theorem_T3_panels"]["formula_violations"],
            "u_hard_gt11_violations": e1["theorem_T3_panels"]["u_hard_gt11_violations"],
            "u5_a4_arity_ge3_lt12_violations": e1["theorem_T3_panels"]["u5_a4_arity_ge3_lt12_violations"],
            "dl_compact_monotone_violations": e1["theorem_T3_runs"]["BOUNDED_DL_COMPACT"]["total_monotone_violations"],
            "dl_compact_ret_excl_violations": e1["theorem_T3_runs"]["BOUNDED_DL_COMPACT"]["retention_exclusion_violations"],
            "lit_compact_monotone_violations": e1["theorem_T3_runs"]["LITERAL_DL_COMPACT"]["total_monotone_violations"],
            "lit_compact_ret_excl_violations": e1["theorem_T3_runs"]["LITERAL_DL_COMPACT"]["retention_exclusion_violations"],
        },
        "e1a_arm_summary": {k: _arm_brief(v) for k, v in e1["arms"].items()},
        "e1a_attempt_matched_u_hard_adm": [
            r["attempt_snapshot"]["u_hard_adm"] if r.get("attempt_snapshot") else None
            for r in e1["arms"]["BOUNDED_DL_COMPACT"]
        ],
        "e1b_wall_summary": e1b_sum,
        "e2a_stepping_stone_u_hard_high_dl_frac": {
            nm: [r["u_hard"]["evicted_high_dl_anc_frac"] for r in rows]
            for nm, rows in e2["e2a_stepping_stone_provenance"].items()
        },
        "e2a_arm_summary": {k: _arm_brief(v) for k, v in e2["arms"].items()},
        "e2b_lineage_summary": ko_sum,
        "e3a_shared_dd_summary": e3a_sum,
        "e3b_stage2_dd_summary": e3b_sum,
        "d4_classics_counts": {
            "gen": e3["D4_evaluator_only_classics"]["counts_gen"],
            "adm": e3["D4_evaluator_only_classics"]["counts_adm"],
            "ret": e3["D4_evaluator_only_classics"]["counts_ret"],
        },
        "verdicts": verdicts,
    }


def _dump_json(path, obj):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, separators=(",", ":"))


def package_outputs(out_dir, pkg_dir):
    os.makedirs(pkg_dir, exist_ok=True)
    zip_path = os.path.join(pkg_dir, "run.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in ("e1.json", "e2.json", "e3.json"):
            zi = zipfile.ZipInfo(name, date_time=DETERMINISTIC_ZIP_DT)
            zi.compress_type = zipfile.ZIP_DEFLATED
            with open(os.path.join(out_dir, name), "rb") as f:
                zf.writestr(zi, f.read())
    sum_dst = os.path.join(pkg_dir, "summary.json")
    with open(os.path.join(out_dir, "summary.json"), "rb") as src, open(sum_dst, "wb") as dst:
        dst.write(src.read())
    sums = [
        f"{_sha256_file(zip_path)}  run.zip",
        f"{_sha256_file(sum_dst)}  summary.json",
    ]
    with open(os.path.join(pkg_dir, "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(sums) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--package", default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--skip-wall", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    e1_spec, _e2s, _e3s, reg_hashes = load_registries()
    lim = limits_from_spec(e1_spec)
    prov = code_provenance()
    seeds = list(e1_spec["seeds"])

    n_win = e1_spec["budget"]["windows"]
    base_wp = max(int(round(e1_spec["budget"]["allocs_per_window"] * args.scale)), lim["max_allocs"] * 2)
    win_targets = [base_wp * i for i in range(1, n_win + 1)]
    total_budget = win_targets[-1]
    frozen_budget = max(int(round(e1_spec["budget"]["frozen_transfer_allocs"] * args.scale)), lim["max_allocs"] * 2)
    ext_target = total_budget + frozen_budget
    k_cap = e1_spec["capacity"]["K_cap_derived"]
    tenure_grace = 500
    min_subtree = 400
    matched_dd_att = 800
    wall_total = e1_spec["budget"]["wall_match_sec"]
    wall_slice = e1_spec["budget"]["wall_slice_sec"]
    if args.scale < 1.0:
        k_cap = max(40, int(round(k_cap * args.scale)))
        tenure_grace = max(10, int(round(500 * args.scale)))
        min_subtree = max(10, int(round(400 * args.scale)))
        matched_dd_att = max(20, int(round(800 * args.scale)))
        wall_total = max(0.2, round(wall_total * args.scale, 2))
        wall_slice = max(0.05, round(wall_total / 4, 3))

    t0 = time.perf_counter()
    panels = build_panels(lim)
    panel_sizes = {
        "u_core": len(panels["u_core"]),
        "u_ext": len(panels["u_ext"]),
        "u_hard": len(panels["u_hard"]),
        "u5_a3": len(panels["u5_a3"]),
        "u5_a4": len(panels["u5_a4"]),
        "u5_a4_dl_ge12": len(panels["u5_a4_dl_ge12"]),
        "raw_sk_7_distinct": len(panels["raw_sk_7"]),
    }
    t3_panels = verify_theorem_t3_panels(panels)
    assert t3_panels["formula_violations"] == 0 and t3_panels["u_hard_gt11_violations"] == 0
    print(f"[FKC-033] panels+T3 built in {time.perf_counter()-t0:.2f}s | U_hard={panel_sizes['u_hard']} | U5_dl>=12={panel_sizes['u5_a4_dl_ge12']}", flush=True)

    # --- E1a: Knowledge organization decomposition ---
    t_e1a = time.perf_counter()
    prim_bfs_rec, prim_bfs_seen = run_prim_bfs(panels, lim, win_targets, ext_target)

    lit_lrs, exec_lrs, exec_w1_snaps, lazy_lrs = [], [], [], []
    static_lrs, sched_dl_lrs, fix11_lrs, fix12_lrs, dlc_lrs, ldc_lrs = [], [], [], [], [], []

    for s in seeds:
        lr_l = SKLearner("LITERAL_PRIMSIZE", panels, lim, total_budget, seed=s, compiled_exec=False)
        lr_l.run_all_windows(win_targets)
        lit_lrs.append(lr_l)

        lr_e = SKLearner("EXEC_PRIMSIZE", panels, lim, total_budget, seed=s, compiled_exec=True, track_anc=True)
        snap = lr_e.run_all_windows(win_targets, capture_w1_snapshot=True)
        exec_lrs.append(lr_e)
        exec_w1_snaps.append(snap)

        lr_lz = SKLearner("UNBOUNDED_LAZY_EXEC", panels, lim, total_budget, seed=s, compiled_exec=True, lazy_compile_at=2)
        lr_lz.run_all_windows(win_targets)
        lazy_lrs.append(lr_lz)

        lr_st = SKLearner("BOUNDED_STATIC_SMALL", panels, lim, total_budget, seed=s, compiled_exec=True, lazy_compile_at=2, k_cap=k_cap, evict_policy="static_small")
        lr_st.run_all_windows(win_targets)
        static_lrs.append(lr_st)

        lr_sd = SKLearner("SCHED_DL_UNBOUNDED", panels, lim, total_budget, seed=s, compiled_exec=True, lazy_compile_at=2, sched_key_mode="dl")
        lr_sd.run_all_windows(win_targets)
        sched_dl_lrs.append(lr_sd)

        lr_f11 = SKLearner("FIXED_DL11_UNBOUNDED", panels, lim, total_budget, seed=s, compiled_exec=True, lazy_compile_at=2, max_admit_dl=11)
        lr_f11.run_all_windows(win_targets)
        fix11_lrs.append(lr_f11)

        lr_f12 = SKLearner("FIXED_DL12_UNBOUNDED", panels, lim, total_budget, seed=s, compiled_exec=True, lazy_compile_at=2, max_admit_dl=12)
        lr_f12.run_all_windows(win_targets)
        fix12_lrs.append(lr_f12)

        lr_dc = SKLearner(
            "BOUNDED_DL_COMPACT", panels, lim, total_budget, seed=s,
            compiled_exec=True, lazy_compile_at=2, k_cap=k_cap, evict_policy="dl_compact",
            attempt_snap_target=lr_e.attempts,
        )
        lr_dc.run_all_windows(win_targets)
        dlc_lrs.append(lr_dc)

        lr_ldc = SKLearner(
            "LITERAL_DL_COMPACT", panels, lim, total_budget, seed=s,
            compiled_exec=False, k_cap=k_cap, evict_policy="dl_compact",
        )
        lr_ldc.run_all_windows(win_targets)
        ldc_lrs.append(lr_ldc)

    e1a_sec = time.perf_counter() - t_e1a
    print(f"[FKC-033] E1a 9 arms x 5 seeds done in {e1a_sec:.2f}s", flush=True)

    # --- E1b: Interleaved 2.0s wall-clock matching ---
    t_e1b = time.perf_counter()
    if args.skip_wall:
        e1b_block = {"skipped": True, "wall_total_sec": wall_total, "wall_slice_sec": wall_slice, "arms": {}, "prim_bfs": None}
    else:
        wall_specs = [
            ("BOUNDED_DL_COMPACT", dict(compiled_exec=True, lazy_compile_at=2, k_cap=k_cap, evict_policy="dl_compact")),
            ("LITERAL_DL_COMPACT", dict(compiled_exec=False, k_cap=k_cap, evict_policy="dl_compact")),
            ("LITERAL_PRIMSIZE", dict(compiled_exec=False)),
            ("EXEC_PRIMSIZE", dict(compiled_exec=True)),
        ]
        wall_arms = {nm: [] for nm, _ in wall_specs}
        for r_idx, s in enumerate(seeds):
            res_w = run_wall_interleaved(wall_specs, panels, lim, s, total_sec=wall_total, slice_sec=wall_slice, rot_idx=r_idx)
            for nm in wall_arms:
                wall_arms[nm].append(res_w[nm])
        pb_wall = run_prim_bfs_wall(panels, lim, total_sec=wall_total)
        e1b_block = {"skipped": False, "wall_total_sec": wall_total, "wall_slice_sec": wall_slice, "arms": wall_arms, "prim_bfs": pb_wall}
    e1b_sec = time.perf_counter() - t_e1b
    print(f"[FKC-033] E1b interleaved wall-clock done in {e1b_sec:.2f}s (skipped={args.skip_wall})", flush=True)

    # Proof DAG verification for seed 0 (EXEC, LITERAL, BOUNDED_DL_COMPACT, LITERAL_DL_COMPACT)
    dag_checks = {}
    for lbl, lr0 in (
        ("EXEC_PRIMSIZE_seed0", exec_lrs[0]),
        ("LITERAL_PRIMSIZE_seed0", lit_lrs[0]),
        ("BOUNDED_DL_COMPACT_seed0", dlc_lrs[0]),
        ("LITERAL_DL_COMPACT_seed0", ldc_lrs[0]),
    ):
        dag = lr0.export_u_hard_proof_dag()
        ok_d, msg_d, vs_d, va_d = replay_proof_dag(dag, lim)
        assert ok_d, f"{lbl} DAG replay failed: {msg_d}"
        dag_checks[lbl] = {"nodes": len(dag), "verify_steps": vs_d, "verify_allocs": va_d}

    dlc_recs = [lr.to_record(include_dag=(i == 0)) for i, lr in enumerate(dlc_lrs)]
    ldc_recs = [lr.to_record(include_dag=(i == 0)) for i, lr in enumerate(ldc_lrs)]
    t3_runs = {
        "BOUNDED_DL_COMPACT": verify_theorem_t3_runs(dlc_recs, "BOUNDED_DL_COMPACT"),
        "LITERAL_DL_COMPACT": verify_theorem_t3_runs(ldc_recs, "LITERAL_DL_COMPACT"),
    }
    assert t3_runs["BOUNDED_DL_COMPACT"]["total_monotone_violations"] == 0
    assert t3_runs["BOUNDED_DL_COMPACT"]["retention_exclusion_violations"] == 0
    assert t3_runs["LITERAL_DL_COMPACT"]["total_monotone_violations"] == 0
    assert t3_runs["LITERAL_DL_COMPACT"]["retention_exclusion_violations"] == 0

    try:
        import numpy as _np
        np_ver = _np.__version__
    except Exception:
        np_ver = None

    e1_out = {
        "study": "E1_ORGANIZATION_DECOMPOSITION",
        "phase": "FKC-033",
        "base_commit": e1_spec["base_commit"],
        "code_provenance": prov,
        "registry_sha256": reg_hashes,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np_ver,
            "scale": args.scale,
            "skip_wall": args.skip_wall,
        },
        "evaluator_limits": lim,
        "budget": {
            "windows": n_win,
            "allocs_per_window": base_wp,
            "total_exec_allocs": total_budget,
            "frozen_transfer_allocs": frozen_budget,
            "prim_bfs_extended_allocs": ext_target,
            "k_cap_derived": k_cap,
            "tenure_grace": tenure_grace,
            "wall_match_sec": wall_total,
            "wall_slice_sec": wall_slice,
        },
        "seeds": seeds,
        "panel_sizes": panel_sizes,
        "raw_sk_7_catalog": panels["raw_sk_7_meta"],
        "theorem_T3_panels": t3_panels,
        "theorem_T3_runs": t3_runs,
        "arms": {
            "PRIM_BFS": prim_bfs_rec,
            "LITERAL_PRIMSIZE": [lr.to_record(include_dag=(i == 0)) for i, lr in enumerate(lit_lrs)],
            "EXEC_PRIMSIZE": [lr.to_record(include_dag=(i == 0)) for i, lr in enumerate(exec_lrs)],
            "UNBOUNDED_LAZY_EXEC": [lr.to_record() for lr in lazy_lrs],
            "BOUNDED_STATIC_SMALL": [lr.to_record() for lr in static_lrs],
            "SCHED_DL_UNBOUNDED": [lr.to_record() for lr in sched_dl_lrs],
            "FIXED_DL11_UNBOUNDED": [lr.to_record() for lr in fix11_lrs],
            "FIXED_DL12_UNBOUNDED": [lr.to_record() for lr in fix12_lrs],
            "BOUNDED_DL_COMPACT": dlc_recs,
            "LITERAL_DL_COMPACT": ldc_recs,
        },
        "proof_dag_replay": dag_checks,
        "e1b_wall_clock_matching": e1b_block,
        "clocks": {"e1a_sec": round(e1a_sec, 3), "e1b_sec": round(e1b_sec, 3)},
    }

    # --- E2a: Stepping-stone provenance & bounded retention controls ---
    t_e2a = time.perf_counter()
    ss_prov = {
        "BOUNDED_DL_COMPACT": [compute_stepping_stone_provenance(lr) for lr in dlc_lrs],
        "LITERAL_DL_COMPACT": [compute_stepping_stone_provenance(lr) for lr in ldc_lrs],
    }
    dual_lrs, bbt_lrs, fifo_lrs, rand_lrs = [], [], [], []
    for s in seeds:
        lr_dt = SKLearner("BOUNDED_DUAL_TIER", panels, lim, total_budget, seed=s, compiled_exec=True, lazy_compile_at=2, k_cap=k_cap, evict_policy="dual_tier", core_frac=0.75)
        lr_dt.run_all_windows(win_targets)
        dual_lrs.append(lr_dt)

        lr_bt = SKLearner("BOUNDED_BACKBONE_TENURED", panels, lim, total_budget, seed=s, compiled_exec=True, lazy_compile_at=2, k_cap=k_cap, evict_policy="backbone_tenured", tenure_grace=tenure_grace)
        lr_bt.run_all_windows(win_targets)
        bbt_lrs.append(lr_bt)

        lr_ff = SKLearner("BOUNDED_FIFO_RECENT", panels, lim, total_budget, seed=s, compiled_exec=True, lazy_compile_at=2, k_cap=k_cap, evict_policy="fifo_recent")
        lr_ff.run_all_windows(win_targets)
        fifo_lrs.append(lr_ff)

        lr_rn = SKLearner("BOUNDED_RANDOM_EVICT", panels, lim, total_budget, seed=s, compiled_exec=True, lazy_compile_at=2, k_cap=k_cap, evict_policy="random_evict")
        lr_rn.run_all_windows(win_targets)
        rand_lrs.append(lr_rn)
    e2a_sec = time.perf_counter() - t_e2a
    print(f"[FKC-033] E2a retention controls + provenance done in {e2a_sec:.2f}s", flush=True)

    # --- E2b: Strictly W1-observable DISJOINT lineage knockouts ---
    t_e2b = time.perf_counter()
    w2_to_w6 = win_targets[1:]
    ko_out = {tag: {"roots": [], "SUBTREE_BAN": [], "DISJOINT_HIST_CTRL": []} for tag in ("R_BLOAT", "R_COMPACT")}
    for s, lr_e, w1_snap in zip(seeds, exec_lrs, exec_w1_snaps):
        roots = select_w1_contrast_roots(w1_snap, min_subtree=min_subtree)
        base_uh = len(lr_e.adm_u_hard)
        base_u5 = len(lr_e.adm_u5_a4)
        base_bsk7 = len(lr_e.adm_bsk7)
        base_att = lr_e.attempts
        for t_idx, tag in enumerate(("R_BLOAT", "R_COMPACT")):
            info = roots[tag]
            r_eid = info["root"].eid
            sub_ids = info["subtree_ids"]
            ctrl_ids, hist, ov_cnt = sample_disjoint_hist_ctrl(w1_snap, sub_ids, s * 1013 + t_idx * 41 + 7)
            ko_out[tag]["roots"].append({"seed": s, **info["meta"], "prim_leaves_histogram": hist, "ctrl_overlap": ov_cnt})

            for reg_name, b_ids, ov in (
                ("SUBTREE_BAN", sub_ids, len(sub_ids)),
                ("DISJOINT_HIST_CTRL", ctrl_ids, ov_cnt),
            ):
                b_set = set(b_ids)
                root_attr, direct_dep = compute_late_and_direct_u_hard_deps(lr_e, r_eid, b_set)
                ko = run_knockout_from_snapshot(w1_snap, b_ids, w2_to_w6, baseline_attempts=base_att)
                rec_attr = len(root_attr & ko.adm_u_hard)
                rec_dir = len(direct_dep & ko.adm_u_hard)
                am = ko.attempt_snapshot
                ko_out[tag][reg_name].append({
                    "seed": s,
                    "root_eid": r_eid,
                    "banned_count": len(b_ids),
                    "overlap_with_subtree": ov,
                    "baseline_u_hard": base_uh,
                    "knockout_u_hard": len(ko.adm_u_hard),
                    "u_hard_drop": base_uh - len(ko.adm_u_hard),
                    "u5_a4_drop": base_u5 - len(ko.adm_u5_a4),
                    "bsk7_drop": base_bsk7 - len(ko.adm_bsk7),
                    "attempt_matched_u_hard_drop": (base_uh - am["u_hard_adm"]) if am is not None else None,
                    "root_attributed_late_u_hard": len(root_attr),
                    "recovered_root_attributed": rec_attr,
                    "unrecovered_root_attributed": len(root_attr) - rec_attr,
                    "direct_w2_w6_dependent": len(direct_dep),
                    "direct_w2_w6_recovered": rec_dir,
                    "direct_recovery_frac": round(rec_dir / len(direct_dep), 6) if direct_dep else None,
                    "skipped_banned_pairs": ko.skipped_banned_pairs,
                    "attempts": ko.attempts,
                    "exec_allocs": ko.exec_allocs,
                    "window_exec_allocs": [w["exec_allocs"] for w in ko.windows],
                    "window_targets": [w["target_budget"] for w in ko.windows],
                    "wall_sec": round(ko.wall_sec, 4),
                })
    e2b_sec = time.perf_counter() - t_e2b
    print(f"[FKC-033] E2b disjoint lineage knockouts done in {e2b_sec:.2f}s", flush=True)

    e2_out = {
        "study": "E2_FORGETTING_AND_LINEAGES",
        "phase": "FKC-033",
        "base_commit": e1_spec["base_commit"],
        "seeds": seeds,
        "e2a_stepping_stone_provenance": ss_prov,
        "arms": {
            "BOUNDED_DUAL_TIER": [lr.to_record() for lr in dual_lrs],
            "BOUNDED_BACKBONE_TENURED": [lr.to_record() for lr in bbt_lrs],
            "BOUNDED_FIFO_RECENT": [lr.to_record() for lr in fifo_lrs],
            "BOUNDED_RANDOM_EVICT": [lr.to_record() for lr in rand_lrs],
        },
        "e2b_disjoint_lineage_knockouts": {"provenance": "EVALUATOR_ONLY", **ko_out},
        "clocks": {"e2a_sec": round(e2a_sec, 3), "e2b_sec": round(e2b_sec, 3)},
    }

    # --- E3: Strict derived x derived frozen probes (ZERO K/S) + W7 active continuation ---
    t_e3 = time.perf_counter()
    e3a_map = {
        "BOUNDED_DL_COMPACT": dlc_lrs,
        "LITERAL_DL_COMPACT": ldc_lrs,
        "BOUNDED_DUAL_TIER": dual_lrs,
        "BOUNDED_STATIC_SMALL": static_lrs,
        "UNBOUNDED_LAZY_EXEC": lazy_lrs,
        "EXEC_PRIMSIZE": exec_lrs,
    }
    union_sizes = []
    union_sets = []
    for i in range(len(seeds)):
        u_set = set()
        for lrs in e3a_map.values():
            u_set.update(lrs[i].all_generated_keys)
        union_sets.append(u_set)
        union_sizes.append(len(u_set))

    e3a_arms_out = {nm: [] for nm in e3a_map}
    for a_idx, (nm, lrs) in enumerate(e3a_map.items()):
        for i, (s, lr) in enumerate(zip(seeds, lrs)):
            rec_p, _b, _u = run_strict_dd_probe(
                lr, union_sets[i], frozen_budget, rng_seed=s * 409 + a_idx * 17 + 3,
                early_max_window=None, matched_attempts=matched_dd_att, label=f"E3a_{nm}",
            )
            e3a_arms_out[nm].append(rec_p)

    e3b_out = {}
    for b_idx, (nm, lrs) in enumerate((
        ("BOUNDED_DL_COMPACT", dlc_lrs),
        ("LITERAL_DL_COMPACT", ldc_lrs),
        ("BOUNDED_DUAL_TIER", dual_lrs),
    )):
        f_rows, e_rows, ovs = [], [], []
        for s, lr in zip(seeds, lrs):
            own_hist = lr.all_generated_keys
            rf, bf, uf = run_strict_dd_probe(
                lr, own_hist, frozen_budget, rng_seed=s * 521 + b_idx * 29 + 1,
                early_max_window=None, matched_attempts=matched_dd_att, label=f"E3b_{nm}_FULL",
            )
            re_, be, ue = run_strict_dd_probe(
                lr, own_hist, frozen_budget, rng_seed=s * 521 + b_idx * 29 + 2,
                early_max_window=3, matched_attempts=matched_dd_att, label=f"E3b_{nm}_EARLY",
            )
            f_rows.append(rf)
            e_rows.append(re_)
            ovs.append({
                "seed": s,
                "overlap_bsk7": len(bf & be),
                "unique_full_bsk7": len(bf - be),
                "unique_early_bsk7": len(be - bf),
                "overlap_u_hard": len(uf & ue),
            })
        e3b_out[nm] = {"FULL": f_rows, "EARLY": e_rows, "overlaps": ovs}

    # E3c exploratory W7 (+300k allocs, 1.8M -> 2.1M) active continuation (on clones!)
    e3c_out = {}
    for nm, lrs in (
        ("BOUNDED_DL_COMPACT", dlc_lrs),
        ("BOUNDED_DUAL_TIER", dual_lrs),
        ("UNBOUNDED_LAZY_EXEC", lazy_lrs),
        ("LITERAL_PRIMSIZE", lit_lrs),
    ):
        rows = []
        for i, lr in enumerate(lrs):
            w6_keys = set(lr.all_generated_keys)
            w6_uh_g = len(lr.gen_u_hard)
            w6_uh_a = len(lr.adm_u_hard)
            w6_u5_g = len(lr.gen_u5_a4)
            w6_b7_g = len(lr.gen_bsk7)
            w6_r6_g = len(lr.gen_rel_ge6)
            w6_r8_g = len(lr.gen_rel_ge8)
            cl = lr.clone_state()
            snap7 = cl.run_window(7, ext_target)
            new_own = cl.all_generated_keys - w6_keys
            new_union = cl.all_generated_keys - union_sets[i]
            rows.append({
                "seed": lr.seed,
                "exec_allocs_w7_end": snap7["exec_allocs"],
                "w7_attempts": snap7["attempts"] - lr.attempts,
                "delta_distinct_own": len(new_own),
                "delta_distinct_union": len(new_union),
                "delta_u_hard_gen": snap7["u_hard_gen"] - w6_uh_g,
                "delta_u_hard_adm": snap7["u_hard_adm"] - w6_uh_a,
                "delta_u5_a4_gen": snap7["u5_a4_gen"] - w6_u5_g,
                "delta_bsk7_gen": snap7["proper_beyond_sk7_gen"] - w6_b7_g,
                "delta_rel_ge6_gen": snap7["rel_proper_ge6_gen"] - w6_r6_g,
                "delta_rel_ge8_gen": snap7["rel_proper_ge8_gen"] - w6_r8_g,
                "tombstone_bfs_verified": snap7["tombstone_bfs_verified"],
                "active_dl_max_w7": snap7["active_dl_max"],
            })
        e3c_out[nm] = rows

    # D4 read-only classics on seed 0 (gen / adm / ret)
    d4 = compute_d4_classics(
        {
            "LITERAL_PRIMSIZE": lit_lrs[0],
            "EXEC_PRIMSIZE": exec_lrs[0],
            "UNBOUNDED_LAZY_EXEC": lazy_lrs[0],
            "BOUNDED_STATIC_SMALL": static_lrs[0],
            "SCHED_DL_UNBOUNDED": sched_dl_lrs[0],
            "FIXED_DL11_UNBOUNDED": fix11_lrs[0],
            "FIXED_DL12_UNBOUNDED": fix12_lrs[0],
            "BOUNDED_DL_COMPACT": dlc_lrs[0],
            "LITERAL_DL_COMPACT": ldc_lrs[0],
            "BOUNDED_DUAL_TIER": dual_lrs[0],
            "BOUNDED_BACKBONE_TENURED": bbt_lrs[0],
            "BOUNDED_FIFO_RECENT": fifo_lrs[0],
            "BOUNDED_RANDOM_EVICT": rand_lrs[0],
        },
        prim_bfs_seen,
        panels["raw_sk_7"],
    )

    e3_sec = time.perf_counter() - t_e3
    total_wall = time.perf_counter() - t_all
    e3_out = {
        "study": "E3_CUMULATIVE_CAPABILITY",
        "phase": "FKC-033",
        "base_commit": e1_spec["base_commit"],
        "seeds": seeds,
        "E3a_CROSS_BANK_SHARED_SEEN": {
            "union_history_sizes": union_sizes,
            "matched_attempts_slice": matched_dd_att,
            "arms": e3a_arms_out,
        },
        "E3b_STAGE2_DD_WITHIN_BANK": e3b_out,
        "E3c_W7_ACTIVE_CONTINUATION_DIAG": e3c_out,
        "D4_evaluator_only_classics": d4,
        "clocks": {"e3_sec": round(e3_sec, 3), "total_wall_sec": round(total_wall, 3)},
    }

    verdicts = compute_verdicts(e1_out, e2_out, e3_out)
    summary = build_summary(e1_out, e2_out, e3_out, verdicts)

    _dump_json(os.path.join(args.out_dir, "e1.json"), e1_out)
    _dump_json(os.path.join(args.out_dir, "e2.json"), e2_out)
    _dump_json(os.path.join(args.out_dir, "e3.json"), e3_out)
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    if args.package:
        package_outputs(args.out_dir, args.package)

    print(f"[FKC-033] E3 probes+W7+D4 done in {e3_sec:.2f}s | total={total_wall:.2f}s", flush=True)
    print(json.dumps(verdicts, indent=2), flush=True)


if __name__ == "__main__":
    main()
