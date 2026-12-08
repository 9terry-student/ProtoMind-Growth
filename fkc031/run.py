"""Deterministic runner for FKC-031: Developmental Value of Acquired Knowledge.

Usage:
    python -m fkc031.run <out_dir> [--package <pkg_dir>] [--scale 1.0] [--skip-wall]
"""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import zipfile

from fkc031.sk_core import verify_theorem_t1_s_only
from fkc031.sk_learner import (
    SKLearner,
    build_panels,
    compute_d2_predictor_matrix,
    compute_d3_depth_profile,
    compute_d4_classics,
    replay_proof_dag,
    run_e2b_wall_matched,
    run_frozen_stage2_probe,
    run_knockout_from_snapshot,
    run_prim_bfs,
    select_w1_hubs_and_controls,
)

REG_FILES = (
    "E1_CAUSAL_DEVELOPMENTAL_VALUE.json",
    "E2_ORGANIZATION_AND_OVERHEAD.json",
    "E3_PREDICTORS_AND_RECURSIVE_DEPTH.json",
)
CODE_FILES = ("sk_core.py", "sk_learner.py", "run.py", "verify.py")


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def pkg_root():
    return os.path.dirname(os.path.abspath(__file__))


def load_registries():
    reg_dir = os.path.join(pkg_root(), "registry")
    specs = []
    hashes = {}
    for name in REG_FILES:
        p = os.path.join(reg_dir, name)
        raw = open(p, "rb").read()
        hashes[name] = _sha256_bytes(raw)
        specs.append(json.loads(raw.decode("utf-8")))
    sums_path = os.path.join(reg_dir, "REGISTRATION_SHA256SUMS")
    expected = {}
    with open(sums_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            h, n = line.split("  ", 1)
            expected[n] = h
    assert expected == hashes, f"REGISTRATION_SHA256SUMS mismatch: {expected} != {hashes}"
    return specs[0], specs[1], specs[2], hashes


def code_provenance():
    root = pkg_root()
    repo_root = os.path.dirname(root)
    code_hashes = {fn: _sha256_file(os.path.join(root, fn)) for fn in CODE_FILES}
    head = None
    dirty = None
    try:
        head = subprocess.check_output(
            ["git", "-C", repo_root, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        st = subprocess.check_output(
            ["git", "-C", repo_root, "status", "--porcelain", "--", "fkc031/sk_core.py",
             "fkc031/sk_learner.py", "fkc031/run.py", "fkc031/verify.py", "fkc031/registry"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        dirty = bool(st)
    except Exception:
        pass
    return {"git_head": head, "code_or_registry_dirty": dirty, "code_sha256": code_hashes}


def limits_from_spec(e1_spec):
    el = e1_spec["evaluator_limits"]
    return {
        "max_steps": el["max_steps"],
        "max_allocs": el["max_allocs"],
        "max_visits": el["max_visits"],
        "max_arity": el["max_arity"],
        "max_lambda_depth": el["max_lambda_depth"],
        "max_canon_tree": el["max_canon_tree"],
    }


def _verdict(cond):
    return "SUPPORTED" if cond else "NOT_SUPPORTED"


def compute_verdicts(e1, e2, e3, skip_wall=False):
    def uh_list(src, arm):
        return [r["final"]["u_hard"] for r in src["arms"][arm]]

    # H1a: FILTER_RELEVANT_ONLY reduces U_hard in 5/5 seeds by >=25% AND >=8 on BOTH LITERAL and EXEC
    lit_base = uh_list(e1, "LITERAL_PRIMSIZE")
    exec_base = uh_list(e1, "EXEC_PRIMSIZE")
    lit_rel = uh_list(e1, "LITERAL_RELEVANT_ONLY")
    exec_rel = uh_list(e1, "EXEC_RELEVANT_ONLY")

    def filter_passes(base, filt):
        drops = [b - f for b, f in zip(base, filt)]
        rel_drops = [(b - f) / b if b > 0 else 0.0 for b, f in zip(base, filt)]
        return (
            all(d > 0 for d in drops)
            and statistics.median(rel_drops) >= 0.25
            and statistics.median(drops) >= 8
        )

    h1a = filter_passes(lit_base, lit_rel) and filter_passes(exec_base, exec_rel)

    # H1b: FILTER_DL_CAP10 reduces U_hard in 5/5 seeds by >=25% AND >=8 on BOTH LITERAL and EXEC
    lit_dl = uh_list(e1, "LITERAL_DL_CAP10")
    exec_dl = uh_list(e1, "EXEC_DL_CAP10")
    h1b = filter_passes(lit_base, lit_dl) and filter_passes(exec_base, exec_dl)

    # H1c: Simultaneous TOP10_HUBS hard_ban drop > MATCHED10_CTRL drop in 5/5 seeds, med excess >= +5
    grp = e1["counterfactual_knockouts"]["group_5seed"]
    hub_drops = [r["u_hard_drop"] for r in grp["TOP10_HUBS_hard_ban"]]
    ctrl_drops = [r["u_hard_drop"] for r in grp["MATCHED10_CTRL_hard_ban"]]
    excess = [h - c for h, c in zip(hub_drops, ctrl_drops)]
    h1c = all(x > 0 for x in excess) and statistics.median(excess) >= 5

    # H1d: Pooled route-around recovery fraction >= 0.25 across 10 individual hard_ban hub knockouts (seed 0)
    ind = e1["counterfactual_knockouts"]["individual_seed0"]
    tot_attr = sum(r["attributed_late_u_hard_count"] for r in ind["TOP10_HUBS_hard_ban"])
    tot_rec = sum(r["recovered_attributed_count"] for r in ind["TOP10_HUBS_hard_ban"])
    h1d = (tot_attr > 0) and ((tot_rec / tot_attr) >= 0.25)

    # H2a: EXEC_PRIMSIZE_CHARGED > LITERAL_PRIMSIZE_CHARGED in 5/5 seeds, med gain >= +2
    lit_ch = uh_list(e2, "LITERAL_PRIMSIZE_CHARGED")
    exec_ch = uh_list(e2, "EXEC_PRIMSIZE_CHARGED")
    h2a_gains = [a - b for a, b in zip(exec_ch, lit_ch)]
    h2a = all(g > 0 for g in h2a_gains) and statistics.median(h2a_gains) >= 2

    # H2b: LAZY_EXEC_PRIMSIZE cuts retention_nodes >= 30% in 5/5 seeds AND med U_hard >= med(EXEC) - 2
    eager_ret = [r["final"]["retention_nodes"] for r in e1["arms"]["EXEC_PRIMSIZE"]]
    lazy_ret = [r["final"]["retention_nodes"] for r in e2["arms"]["LAZY_EXEC_PRIMSIZE"]]
    lazy_uh = uh_list(e2, "LAZY_EXEC_PRIMSIZE")
    ret_savings = [(e - l) / e if e > 0 else 0.0 for e, l in zip(eager_ret, lazy_ret)]
    h2b = all(s >= 0.30 for s in ret_savings) and (
        statistics.median(lazy_uh) >= statistics.median(exec_base) - 2
    )

    # H2c & H2d: Interleaved 2.0 s wall-clock matching
    if skip_wall or e2["E2b_wall_matched"].get("skipped"):
        v_h2c = "SKIPPED_WALL"
        v_h2d = "SKIPPED_WALL"
    else:
        wa = e2["E2b_wall_matched"]["arms"]
        w_bfs = [r["u_hard"] for r in wa["PRIM_BFS"]]
        w_lit = [r["u_hard"] for r in wa["LITERAL_PRIMSIZE"]]
        w_exec = [r["u_hard"] for r in wa["EXEC_PRIMSIZE"]]
        w_lazy = [r["u_hard"] for r in wa["LAZY_EXEC_PRIMSIZE"]]
        h2c = (
            sum(a > b for a, b in zip(w_exec, w_lit)) >= 4
            and statistics.median(w_exec) > statistics.median(w_lit)
            and statistics.median(w_exec) > statistics.median(w_bfs)
        )
        h2d = (
            sum(a > b for a, b in zip(w_lazy, w_lit)) >= 4
            and statistics.median(w_lazy) > statistics.median(w_lit)
            and statistics.median(w_lazy) > statistics.median(w_bfs)
        )
        v_h2c = _verdict(h2c)
        v_h2d = _verdict(h2d)

    # H3a: On EXEC_UNIFORM, early_novelty_yield predicts late_novelty_rate rho >= +0.15 and |rho| > |rho(dl)|
    uni_coh = e3["D2_complete_predictor_matrix"]["EXEC_UNIFORM"]["both_active_cohort"]
    rho_ey = uni_coh["rho_early_novelty_yield_vs_late_rate"]
    rho_dl = uni_coh["rho_dl_vs_late_rate"]
    h3a = (
        rho_ey is not None
        and rho_dl is not None
        and rho_ey >= 0.15
        and abs(rho_ey) > abs(rho_dl)
    )

    # H3b: EXEC_NOVELTY_VALUE > EXEC_NOVELTY_SHUFFLED in 5/5 seeds AND med >= med(EXEC_PRIMSIZE) + 3
    nv_uh = uh_list(e3, "EXEC_NOVELTY_VALUE")
    ns_uh = uh_list(e3, "EXEC_NOVELTY_SHUFFLED")
    h3b = (
        all(a > b for a, b in zip(nv_uh, ns_uh))
        and statistics.median(nv_uh) >= statistics.median(exec_base) + 3
    )

    # H3c: Stage-2 causal frozen transfer (FROZEN_W6_FULL vs FROZEN_W6_EARLY_ONLY)
    ft = e3["stage2_causal_frozen_transfer"]
    full_b = [r["new_proper_beyond_sk7"] for r in ft["FROZEN_W6_FULL"]]
    early_b = [r["new_proper_beyond_sk7"] for r in ft["FROZEN_W6_EARLY_ONLY"]]
    late_fracs = [r["late_parent_fraction_bsk7"] for r in ft["FROZEN_W6_FULL"]]
    ratios = [(a / b) if b > 0 else (float("inf") if a > 0 else 1.0) for a, b in zip(full_b, early_b)]
    diffs = [a - b for a, b in zip(full_b, early_b)]
    h3c = (
        all(a > b for a, b in zip(full_b, early_b))
        and statistics.median(ratios) >= 1.25
        and statistics.median(diffs) >= 10
        and statistics.median(late_fracs) >= 0.25
    )

    return {
        "H1a_irrelevant_knowledge_necessity": _verdict(h1a),
        "H1b_high_dl_stepping_stone_necessity": _verdict(h1b),
        "H1c_hub_knockout_exceeds_matched_control": _verdict(h1c),
        "H1d_alternative_path_route_around": _verdict(h1d),
        "H2a_exec_only_charged_beats_literal_charged": _verdict(h2a),
        "H2b_lazy_exec_storage_savings_and_reach": _verdict(h2b),
        "H2c_exec_only_wall_beats_literal": v_h2c,
        "H2d_lazy_exec_wall_beats_literal": v_h2d,
        "H3a_early_generative_yield_predicts_future_rate": _verdict(h3a),
        "H3b_novelty_value_feedback_beats_controls": _verdict(h3b),
        "H3c_stage2_knowledge_causal_transfer": _verdict(h3c),
    }


def _arm_brief(runs):
    if isinstance(runs, dict):
        f = runs["final"]
        return {
            "seeds": 1,
            "u_hard": f["u_hard"],
            "u5_a4": f["u5_a4"],
            "proper_beyond_sk7": f["proper_beyond_sk7"],
            "rel_proper_ge6": f["rel_proper_ge6"],
            "distinct_total": f["distinct_total"],
            "attempts": f["attempts"],
            "duplicate_rate": round(f["duplicate_rate"], 4),
            "abstain_rate": round(f["abstain_rate"], 4),
            "exec_allocs": f["exec_allocs"],
            "retention_nodes": f["retention_nodes"],
            "prim_steps": f["prim_steps"],
            "macro_steps": f["macro_steps"],
        }
    fs = [r["final"] for r in runs]
    uh = [f["u_hard"] for f in fs]
    return {
        "seeds": len(fs),
        "u_hard_values": uh,
        "u_hard_median": statistics.median(uh),
        "u5_a4_median": statistics.median([f["u5_a4"] for f in fs]),
        "proper_beyond_sk7_median": statistics.median([f["proper_beyond_sk7"] for f in fs]),
        "rel_proper_ge6_median": statistics.median([f["rel_proper_ge6"] for f in fs]),
        "distinct_median": statistics.median([f["distinct_total"] for f in fs]),
        "attempts_median": statistics.median([f["attempts"] for f in fs]),
        "duplicate_rate_median": round(statistics.median([f["duplicate_rate"] for f in fs]), 4),
        "abstain_rate_median": round(statistics.median([f["abstain_rate"] for f in fs]), 4),
        "exec_allocs_max": max(f["exec_allocs"] for f in fs),
        "retention_nodes_median": statistics.median([f["retention_nodes"] for f in fs]),
        "budget_used_max": max(f["budget_used"] for f in fs),
        "prim_steps_median": statistics.median([f["prim_steps"] for f in fs]),
        "macro_steps_median": statistics.median([f["macro_steps"] for f in fs]),
    }


def build_summary(e1, e2, e3, verdicts):
    grp = e1["counterfactual_knockouts"]["group_5seed"]
    ind = e1["counterfactual_knockouts"]["individual_seed0"]
    tot_attr = sum(r["attributed_late_u_hard_count"] for r in ind["TOP10_HUBS_hard_ban"])
    tot_rec_h = sum(r["recovered_attributed_count"] for r in ind["TOP10_HUBS_hard_ban"])
    tot_rec_s = sum(r["recovered_attributed_count"] for r in ind["TOP10_HUBS_soft_drop"])
    n_recon = sum(1 for r in ind["TOP10_HUBS_soft_drop"] if r["reconstructed"])

    wa_sum = None
    if not e2["E2b_wall_matched"].get("skipped"):
        wa_sum = {
            arm: {
                "values": [r["u_hard"] for r in rs],
                "median": statistics.median([r["u_hard"] for r in rs]),
            }
            for arm, rs in e2["E2b_wall_matched"]["arms"].items()
        }

    ft = e3["stage2_causal_frozen_transfer"]
    return {
        "phase": "FKC-031",
        "base_commit": e1["base_commit"],
        "code_provenance": e1["code_provenance"],
        "registry_sha256": e1["registry_sha256"],
        "budget": e1["budget"],
        "evaluator_limits": e1["evaluator_limits"],
        "panel_sizes": e1["panel_sizes"],
        "theorem_T1": {
            "total_trees": e1["theorem_T1"]["total_trees"],
            "total_normalized": e1["theorem_T1"]["total_normalized"],
            "total_violations": e1["theorem_T1"]["total_violations"],
            "u_ext_hits_count": e1["theorem_T1"]["u_ext_hits_count"],
            "u_hard_hits_count": e1["theorem_T1"]["u_hard_hits_count"],
            "u5_a4_hits_count": e1["theorem_T1"]["u5_a4_hits_count"],
        },
        "e1_arm_summary": {k: _arm_brief(v) for k, v in e1["arms"].items()},
        "e1_knockout_summary": {
            "group_hub_drops": [r["u_hard_drop"] for r in grp["TOP10_HUBS_hard_ban"]],
            "group_ctrl_drops": [r["u_hard_drop"] for r in grp["MATCHED10_CTRL_hard_ban"]],
            "ind_seed0_pooled_attributed": tot_attr,
            "ind_seed0_hard_ban_recovered": tot_rec_h,
            "ind_seed0_hard_ban_recovery_frac": round(tot_rec_h / tot_attr, 4) if tot_attr else 0.0,
            "ind_seed0_soft_drop_recovered": tot_rec_s,
            "ind_seed0_soft_drop_recovery_frac": round(tot_rec_s / tot_attr, 4) if tot_attr else 0.0,
            "ind_seed0_soft_drop_reconstructed_count": n_recon,
        },
        "e2_arm_summary": {k: _arm_brief(v) for k, v in e2["arms"].items()},
        "e2b_wall_matched_u_hard": wa_sum,
        "e3_arm_summary": {k: _arm_brief(v) for k, v in e3["arms"].items()},
        "e3_h3a_uniform_cohort": e3["D2_complete_predictor_matrix"]["EXEC_UNIFORM"]["both_active_cohort"],
        "e3_stage2_transfer_summary": {
            "full_new_bsk7": [r["new_proper_beyond_sk7"] for r in ft["FROZEN_W6_FULL"]],
            "early_new_bsk7": [r["new_proper_beyond_sk7"] for r in ft["FROZEN_W6_EARLY_ONLY"]],
            "full_late_parent_frac": [r["late_parent_fraction_bsk7"] for r in ft["FROZEN_W6_FULL"]],
            "full_new_u_hard": [r["new_u_hard"] for r in ft["FROZEN_W6_FULL"]],
            "early_new_u_hard": [r["new_u_hard"] for r in ft["FROZEN_W6_EARLY_ONLY"]],
        },
        "d4_classics_counts": e3["D4_evaluator_only_classics"]["counts"],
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
            zi = zipfile.ZipInfo(name, date_time=(2026, 12, 8, 16, 0, 0))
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
    e1_spec, e2_spec, e3_spec, reg_hashes = load_registries()
    lim = limits_from_spec(e1_spec)
    prov = code_provenance()
    seeds = list(e1_spec["seeds"])

    n_win = e1_spec["budget"]["windows"]
    base_wp = int(round(e1_spec["budget"]["allocs_per_window"] * args.scale))
    base_wp = max(base_wp, lim["max_allocs"] * 2)
    win_targets = [base_wp * i for i in range(1, n_win + 1)]
    total_budget = win_targets[-1]
    frozen_budget = max(int(round(e1_spec["budget"]["frozen_transfer_allocs"] * args.scale)), lim["max_allocs"] * 2)
    ext_target = total_budget + frozen_budget
    wall_sec = e1_spec["budget"]["wall_matched_sec"] * (args.scale if args.scale < 1.0 else 1.0)

    t0 = time.perf_counter()
    panels = build_panels(lim)
    panel_sizes = {
        "u_core": len(panels["u_core"]),
        "u_ext": len(panels["u_ext"]),
        "u_hard": len(panels["u_hard"]),
        "u5_a3": len(panels["u5_a3"]),
        "u5_a4": len(panels["u5_a4"]),
        "raw_sk_7_distinct": len(panels["raw_sk_7"]),
    }
    t1_res = verify_theorem_t1_s_only(panels, max_leaves=8, **lim)
    print(
        f"[FKC-031] panels+T1 built in {time.perf_counter() - t0:.2f}s | {panel_sizes} | "
        f"T1 trees={t1_res['total_trees']} viol={t1_res['total_violations']}",
        flush=True,
    )

    # --- E1: Baselines, admission interventions, counterfactual knockouts ---
    t_e1 = time.perf_counter()
    prim_bfs_rec, prim_bfs_seen = run_prim_bfs(panels, lim, win_targets, ext_target)

    lit_learners = []
    exec_learners = []
    exec_w1_snaps = []
    for i, s in enumerate(seeds):
        lr_l = SKLearner("LITERAL_PRIMSIZE", panels, lim, total_budget, seed=s, compiled_exec=False)
        lr_l.run_all_windows(win_targets)
        lit_learners.append(lr_l)

        lr_e = SKLearner("EXEC_PRIMSIZE", panels, lim, total_budget, seed=s, compiled_exec=True)
        w1_snap = lr_e.run_all_windows(win_targets, capture_w1_snapshot=True)
        exec_learners.append(lr_e)
        exec_w1_snaps.append(w1_snap)

    lit_rel_recs, exec_rel_recs = [], []
    lit_dl_recs, exec_dl_recs = [], []
    for s in seeds:
        for compiled, flt, name, bucket in (
            (False, "relevant_only", "LITERAL_RELEVANT_ONLY", lit_rel_recs),
            (True, "relevant_only", "EXEC_RELEVANT_ONLY", exec_rel_recs),
            (False, "dl_cap10", "LITERAL_DL_CAP10", lit_dl_recs),
            (True, "dl_cap10", "EXEC_DL_CAP10", exec_dl_recs),
        ):
            lr = SKLearner(name, panels, lim, total_budget, seed=s, compiled_exec=compiled, admit_filter=flt)
            lr.run_all_windows(win_targets)
            bucket.append(lr.to_record())

    print(f"[FKC-031] E1 baselines+filters done in {time.perf_counter() - t_e1:.2f}s", flush=True)

    # Counterfactual knockouts
    t_ko = time.perf_counter()
    w2_to_w6 = win_targets[1:]
    grp_hubs_res = []
    grp_ctrls_res = []
    seed0_ind = {"TOP10_HUBS_hard_ban": [], "TOP10_HUBS_soft_drop": [], "MATCHED10_CTRL_hard_ban": []}
    seed0_hub_meta = None
    seed0_ctrl_meta = None

    for idx, (s, lr_e, w1_snap) in enumerate(zip(seeds, exec_learners, exec_w1_snaps)):
        hubs, ctrls, late_uh, h_meta, c_meta = select_w1_hubs_and_controls(lr_e, k=10)
        base_uh = len(lr_e.u_hard_hits)
        base_u5 = len(lr_e.u5_a4_hits)
        base_bsk7 = len(lr_e.proper_beyond_sk7_hits)
        h_ids = [h.eid for h in hubs]
        c_ids = [c.eid for c in ctrls]

        ko_h = run_knockout_from_snapshot(w1_snap, h_ids, "hard_ban", w2_to_w6)
        ko_c = run_knockout_from_snapshot(w1_snap, c_ids, "hard_ban", w2_to_w6)
        attr_union = set().union(*(late_uh[i] for i in h_ids)) if h_ids else set()
        grp_hubs_res.append({
            "seed": s,
            "banned_ids": h_ids,
            "baseline_u_hard": base_uh,
            "knockout_u_hard": len(ko_h.u_hard_hits),
            "u_hard_drop": base_uh - len(ko_h.u_hard_hits),
            "u5_a4_drop": base_u5 - len(ko_h.u5_a4_hits),
            "bsk7_drop": base_bsk7 - len(ko_h.proper_beyond_sk7_hits),
            "attributed_union_count": len(attr_union),
            "recovered_union_count": len(attr_union & ko_h.u_hard_hits),
            "exec_allocs": ko_h.exec_allocs,
            "wall_sec": round(ko_h.wall_sec, 4),
            "hub_meta": h_meta,
        })
        grp_ctrls_res.append({
            "seed": s,
            "banned_ids": c_ids,
            "baseline_u_hard": base_uh,
            "knockout_u_hard": len(ko_c.u_hard_hits),
            "u_hard_drop": base_uh - len(ko_c.u_hard_hits),
            "u5_a4_drop": base_u5 - len(ko_c.u5_a4_hits),
            "bsk7_drop": base_bsk7 - len(ko_c.proper_beyond_sk7_hits),
            "exec_allocs": ko_c.exec_allocs,
            "wall_sec": round(ko_c.wall_sec, 4),
            "ctrl_meta": c_meta,
        })

        if idx == 0:
            seed0_hub_meta = h_meta
            seed0_ctrl_meta = c_meta
            for h, hm in zip(hubs, h_meta):
                d_set = late_uh[h.eid]
                kh = run_knockout_from_snapshot(w1_snap, [h.eid], "hard_ban", w2_to_w6)
                rec_h = len(d_set & kh.u_hard_hits)
                seed0_ind["TOP10_HUBS_hard_ban"].append({
                    "eid": h.eid,
                    "prim_leaves": h.prim_leaves,
                    "dl": h.dl,
                    "is_relevant": h.is_relevant,
                    "baseline_u_hard": base_uh,
                    "knockout_u_hard": len(kh.u_hard_hits),
                    "u_hard_drop": base_uh - len(kh.u_hard_hits),
                    "attributed_late_u_hard_count": len(d_set),
                    "recovered_attributed_count": rec_h,
                    "recovery_fraction": round(rec_h / len(d_set), 6) if d_set else None,
                    "exec_allocs": kh.exec_allocs,
                    "wall_sec": round(kh.wall_sec, 4),
                })
                ks = run_knockout_from_snapshot(w1_snap, [h.eid], "soft_drop", w2_to_w6)
                rec_s = len(d_set & ks.u_hard_hits)
                seed0_ind["TOP10_HUBS_soft_drop"].append({
                    "eid": h.eid,
                    "prim_leaves": h.prim_leaves,
                    "dl": h.dl,
                    "is_relevant": h.is_relevant,
                    "baseline_u_hard": base_uh,
                    "knockout_u_hard": len(ks.u_hard_hits),
                    "u_hard_drop": base_uh - len(ks.u_hard_hits),
                    "attributed_late_u_hard_count": len(d_set),
                    "recovered_attributed_count": rec_s,
                    "recovery_fraction": round(rec_s / len(d_set), 6) if d_set else None,
                    "reconstructed": len(ks.reconstructed_events) > 0,
                    "reconstruction_event": ks.reconstructed_events[0] if ks.reconstructed_events else None,
                    "exec_allocs": ks.exec_allocs,
                    "wall_sec": round(ks.wall_sec, 4),
                })
            for c in ctrls:
                kc = run_knockout_from_snapshot(w1_snap, [c.eid], "hard_ban", w2_to_w6)
                seed0_ind["MATCHED10_CTRL_hard_ban"].append({
                    "eid": c.eid,
                    "prim_leaves": c.prim_leaves,
                    "dl": c.dl,
                    "is_relevant": c.is_relevant,
                    "baseline_u_hard": base_uh,
                    "knockout_u_hard": len(kc.u_hard_hits),
                    "u_hard_drop": base_uh - len(kc.u_hard_hits),
                    "exec_allocs": kc.exec_allocs,
                    "wall_sec": round(kc.wall_sec, 4),
                })

    print(f"[FKC-031] E1 knockouts done in {time.perf_counter() - t_ko:.2f}s", flush=True)

    # Proof DAG verification summary for EXEC_PRIMSIZE seed 0 and LITERAL_PRIMSIZE seed 0
    exec0_dag = exec_learners[0].export_u_hard_proof_dag()
    ok_d, msg_d, vs_e, va_e = replay_proof_dag(exec0_dag, lim)
    assert ok_d, f"EXEC0 proof DAG failed: {msg_d}"
    lit0_dag = lit_learners[0].export_u_hard_proof_dag()
    ok_l, msg_l, vs_l, va_l = replay_proof_dag(lit0_dag, lim)
    assert ok_l, f"LIT0 proof DAG failed: {msg_l}"

    e1_sec = time.perf_counter() - t_e1
    try:
        import numpy as _np
        np_ver = _np.__version__
    except Exception:
        np_ver = None

    e1_out = {
        "study": "E1_CAUSAL_DEVELOPMENTAL_VALUE",
        "phase": "FKC-031",
        "base_commit": e1_spec["base_commit"],
        "code_provenance": prov,
        "registry_sha256": reg_hashes,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np_ver,
            "scale": args.scale,
        },
        "evaluator_limits": lim,
        "budget": {
            "windows": n_win,
            "allocs_per_window": base_wp,
            "total_exec_allocs": total_budget,
            "frozen_transfer_allocs": frozen_budget,
            "prim_bfs_extended_allocs": ext_target,
            "wall_matched_sec": wall_sec,
        },
        "seeds": seeds,
        "panel_sizes": panel_sizes,
        "raw_sk_7_catalog": panels["raw_sk_7_meta"],
        "theorem_T1": t1_res,
        "arms": {
            "PRIM_BFS": prim_bfs_rec,
            "LITERAL_PRIMSIZE": [lr.to_record(include_dag=(i == 0)) for i, lr in enumerate(lit_learners)],
            "EXEC_PRIMSIZE": [lr.to_record(include_dag=(i == 0)) for i, lr in enumerate(exec_learners)],
            "LITERAL_RELEVANT_ONLY": lit_rel_recs,
            "EXEC_RELEVANT_ONLY": exec_rel_recs,
            "LITERAL_DL_CAP10": lit_dl_recs,
            "EXEC_DL_CAP10": exec_dl_recs,
        },
        "proof_dag_replay": {
            "EXEC_PRIMSIZE_seed0": {
                "nodes": len(exec0_dag),
                "irrelevant_nonprim_nodes": sum(1 for n in exec0_dag if n["left"] >= 0 and not n["is_relevant"]),
                "verify_steps": vs_e,
                "verify_allocs": va_e,
            },
            "LITERAL_PRIMSIZE_seed0": {
                "nodes": len(lit0_dag),
                "irrelevant_nonprim_nodes": sum(1 for n in lit0_dag if n["left"] >= 0 and not n["is_relevant"]),
                "verify_steps": vs_l,
                "verify_allocs": va_l,
            },
        },
        "counterfactual_knockouts": {
            "provenance": "EVALUATOR_ONLY",
            "group_5seed": {
                "TOP10_HUBS_hard_ban": grp_hubs_res,
                "MATCHED10_CTRL_hard_ban": grp_ctrls_res,
            },
            "individual_seed0": {
                "seed": seeds[0],
                "hub_meta": seed0_hub_meta,
                "ctrl_meta": seed0_ctrl_meta,
                **seed0_ind,
            },
        },
        "clocks": {"e1_total_sec": round(e1_sec, 3)},
    }

    # --- E2: Storage-charged & lazy reuse-triggered compilation + E2b wall-clock ---
    t_e2 = time.perf_counter()
    lit_ch_recs, exec_ch_recs, lazy_recs, lazy_ch_recs = [], [], [], []
    for s in seeds:
        for name, comp, lazy_r, chg, bucket in (
            ("LITERAL_PRIMSIZE_CHARGED", False, None, True, lit_ch_recs),
            ("EXEC_PRIMSIZE_CHARGED", True, None, True, exec_ch_recs),
            ("LAZY_EXEC_PRIMSIZE", False, 2, False, lazy_recs),
            ("LAZY_EXEC_PRIMSIZE_CHARGED", False, 2, True, lazy_ch_recs),
        ):
            lr = SKLearner(
                name, panels, lim, total_budget, seed=s,
                compiled_exec=comp, lazy_compile_at=lazy_r, charge_retention=chg,
            )
            lr.run_all_windows(win_targets)
            bucket.append(lr.to_record())

    e2_alloc_sec = time.perf_counter() - t_e2
    print(f"[FKC-031] E2 alloc arms done in {e2_alloc_sec:.2f}s", flush=True)

    t_w = time.perf_counter()
    if args.skip_wall:
        e2b = {"wall_budget_sec": wall_sec, "skipped": True, "orders": [], "arms": {}}
    else:
        e2b = run_e2b_wall_matched(panels, lim, seeds, wall_sec=wall_sec)
    e2_wall_sec = time.perf_counter() - t_w
    print(f"[FKC-031] E2b wall-matched done in {e2_wall_sec:.2f}s (skipped={args.skip_wall})", flush=True)

    e2_out = {
        "study": "E2_ORGANIZATION_AND_OVERHEAD",
        "phase": "FKC-031",
        "reused_from_e1": ["PRIM_BFS", "LITERAL_PRIMSIZE", "EXEC_PRIMSIZE"],
        "arms": {
            "LITERAL_PRIMSIZE_CHARGED": lit_ch_recs,
            "EXEC_PRIMSIZE_CHARGED": exec_ch_recs,
            "LAZY_EXEC_PRIMSIZE": lazy_recs,
            "LAZY_EXEC_PRIMSIZE_CHARGED": lazy_ch_recs,
        },
        "E2b_wall_matched": e2b,
        "clocks": {
            "e2_alloc_sec": round(e2_alloc_sec, 3),
            "e2_wall_matched_sec": round(e2_wall_sec, 3),
        },
    }

    # --- E3: Predictors, empirical novelty-yield rule + shuffled control, Stage-2 transfer ---
    t_e3 = time.perf_counter()
    uni_lr = SKLearner("EXEC_UNIFORM", panels, lim, total_budget, seed=seeds[0], compiled_exec=True, policy="uniform")
    uni_lr.run_all_windows(win_targets)

    out_dl_lrs, nv_lrs, ns_lrs = [], [], []
    for s in seeds:
        lr_d = SKLearner("EXEC_OUT_DL", panels, lim, total_budget, seed=s, compiled_exec=True, policy="out_dl")
        lr_d.run_all_windows(win_targets)
        out_dl_lrs.append(lr_d)

        lr_nv = SKLearner("EXEC_NOVELTY_VALUE", panels, lim, total_budget, seed=s, compiled_exec=True, policy="novelty_value")
        lr_nv.run_all_windows(win_targets)
        nv_lrs.append(lr_nv)

        lr_ns = SKLearner("EXEC_NOVELTY_SHUFFLED", panels, lim, total_budget, seed=s, compiled_exec=True, policy="novelty_shuffled")
        lr_ns.run_all_windows(win_targets)
        ns_lrs.append(lr_ns)

    ft_full = []
    ft_early = []
    for s, lr_e in zip(seeds, exec_learners):
        rf = run_frozen_stage2_probe(lr_e, frozen_budget, early_max_window=None)
        rf["seed"] = s
        re_ = run_frozen_stage2_probe(lr_e, frozen_budget, early_max_window=3)
        re_["seed"] = s
        ft_full.append(rf)
        ft_early.append(re_)

    d2 = {
        "EXEC_UNIFORM": compute_d2_predictor_matrix(uni_lr),
        "EXEC_PRIMSIZE_seed0": compute_d2_predictor_matrix(exec_learners[0]),
        "LITERAL_PRIMSIZE_seed0": compute_d2_predictor_matrix(lit_learners[0]),
        "EXEC_OUT_DL_seed0": compute_d2_predictor_matrix(out_dl_lrs[0]),
    }
    d3 = {
        "LITERAL_PRIMSIZE_seed0": compute_d3_depth_profile(lit_learners[0]),
        "EXEC_PRIMSIZE_seed0": compute_d3_depth_profile(exec_learners[0]),
        "EXEC_UNIFORM": compute_d3_depth_profile(uni_lr),
        "EXEC_OUT_DL_seed0": compute_d3_depth_profile(out_dl_lrs[0]),
        "EXEC_NOVELTY_VALUE_seed0": compute_d3_depth_profile(nv_lrs[0]),
        "EXEC_NOVELTY_SHUFFLED_seed0": compute_d3_depth_profile(ns_lrs[0]),
    }
    d4 = compute_d4_classics(
        {
            "LITERAL_PRIMSIZE_seed0": lit_learners[0],
            "EXEC_PRIMSIZE_seed0": exec_learners[0],
            "EXEC_UNIFORM": uni_lr,
            "EXEC_OUT_DL_seed0": out_dl_lrs[0],
            "EXEC_NOVELTY_VALUE_seed0": nv_lrs[0],
            "EXEC_NOVELTY_SHUFFLED_seed0": ns_lrs[0],
        },
        prim_bfs_seen,
        panels["raw_sk_7"],
    )

    e3_sec = time.perf_counter() - t_e3
    total_sec = time.perf_counter() - t_all
    print(f"[FKC-031] E3 + D2-D4 done in {e3_sec:.2f}s | total={total_sec:.2f}s", flush=True)

    e3_out = {
        "study": "E3_PREDICTORS_AND_RECURSIVE_DEPTH",
        "phase": "FKC-031",
        "reused_from_e1": ["EXEC_PRIMSIZE"],
        "arms": {
            "EXEC_UNIFORM": uni_lr.to_record(),
            "EXEC_OUT_DL": [lr.to_record() for lr in out_dl_lrs],
            "EXEC_NOVELTY_VALUE": [lr.to_record() for lr in nv_lrs],
            "EXEC_NOVELTY_SHUFFLED": [lr.to_record() for lr in ns_lrs],
        },
        "stage2_causal_frozen_transfer": {
            "FROZEN_W6_FULL": ft_full,
            "FROZEN_W6_EARLY_ONLY": ft_early,
        },
        "D2_complete_predictor_matrix": d2,
        "D3_recursive_depth_profile": d3,
        "D4_evaluator_only_classics": d4,
        "clocks": {"e3_sec": round(e3_sec, 3), "total_wall_sec": round(total_sec, 3)},
    }

    verdicts = compute_verdicts(e1_out, e2_out, e3_out, skip_wall=args.skip_wall)
    summary = build_summary(e1_out, e2_out, e3_out, verdicts)

    _dump_json(os.path.join(args.out_dir, "e1.json"), e1_out)
    _dump_json(os.path.join(args.out_dir, "e2.json"), e2_out)
    _dump_json(os.path.join(args.out_dir, "e3.json"), e3_out)
    _dump_json(os.path.join(args.out_dir, "summary.json"), summary)

    if args.package:
        package_outputs(args.out_dir, args.package)

    print(json.dumps(verdicts, indent=2), flush=True)


if __name__ == "__main__":
    main()
