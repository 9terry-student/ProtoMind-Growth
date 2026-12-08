"""Deterministic runner for FKC-032: Functional Organization and Cumulative Development.

Usage:
    python -m fkc032.run <out_dir> [--package <pkg_dir>] [--scale 1.0]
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

from fkc032.sk_core import verify_theorem_t2
from fkc032.sk_learner import (
    SKLearner,
    build_panels,
    compute_d4_classics,
    compute_late_and_direct_u_hard_deps,
    replay_proof_dag,
    run_knockout_from_snapshot,
    run_pl9_matched_diag,
    run_prim_bfs,
    run_uniform_bank_probe,
    run_uniform_frontier_probe,
    sample_hist_matched_ctrl,
    select_w1_roots,
)

REG_FILES = (
    "E1_FUNCTIONAL_CLASSES_AND_LINEAGES.json",
    "E2_INFORMATIVE_CUMULATIVE_TRANSFER.json",
    "E3_BOUNDED_RETENTION_AND_ORGANIZATION.json",
)
CODE_FILES = (
    "fkc032/sk_core.py",
    "fkc032/sk_learner.py",
    "fkc032/run.py",
    "fkc032/verify.py",
    "fkc031/sk_core.py",
)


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
    repo_root = os.path.dirname(pkg_root())
    code_hashes = {rel: _sha256_file(os.path.join(repo_root, rel.replace("/", os.sep))) for rel in CODE_FILES}
    head = None
    dirty = None
    try:
        head = subprocess.check_output(
            ["git", "-C", repo_root, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        st = subprocess.check_output(
            ["git", "-C", repo_root, "status", "--porcelain", "--", *CODE_FILES, "fkc032/registry"],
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


def _verdict_3way(informative, cond):
    if not informative:
        return "UNINFORMATIVE"
    return "SUPPORTED" if cond else "NOT_SUPPORTED"


def compute_verdicts(e1, e2, e3):
    def vals(src, arm, key="u_hard"):
        return [r["final"][key] for r in src["arms"][arm]]

    exec_uh = vals(e1, "EXEC_PRIMSIZE", "u_hard")

    # H1a: >= 3 of 4 derived structural-class ablations strictly reduce U_hard in 5/5 seeds,
    # med rel drop >= 25% AND med abs drop >= 8.
    h1a_passing = 0
    for arm in ("EXEC_NO_DROP", "EXEC_NO_DUP", "EXEC_NO_REORD", "EXEC_NO_RNEST"):
        f_uh = vals(e1, arm, "u_hard")
        drops = [b - x for b, x in zip(exec_uh, f_uh)]
        rels = [(b - x) / b if b > 0 else 0.0 for b, x in zip(exec_uh, f_uh)]
        if all(d > 0 for d in drops) and statistics.median(rels) >= 0.25 and statistics.median(drops) >= 8:
            h1a_passing += 1
    h1a = h1a_passing >= 3

    # H1b: EXEC_NO_REORD strictly reduces U_hard_non_reord in 5/5 seeds, med rel >= 25%, med abs >= 4.
    base_nr = vals(e1, "EXEC_PRIMSIZE", "u_hard_non_reord")
    flt_nr = vals(e1, "EXEC_NO_REORD", "u_hard_non_reord")
    nr_drops = [b - x for b, x in zip(base_nr, flt_nr)]
    nr_rels = [(b - x) / b if b > 0 else 0.0 for b, x in zip(base_nr, flt_nr)]
    h1b = (
        all(d > 0 for d in nr_drops)
        and statistics.median(nr_rels) >= 0.25
        and statistics.median(nr_drops) >= 4
    )

    # H1c: On R3, SUBTREE_BAN leaves strictly more attributed late U_hard unrecovered than NODE_ONLY
    # in 5/5 seeds (med excess >= 4) AND strictly larger net U_hard drop in >= 4/5 seeds.
    r3 = e1["e1b_lineage_knockouts"]["R3"]
    unrec_excess = [
        s["unrecovered_root_attributed"] - n["unrecovered_root_attributed"]
        for s, n in zip(r3["SUBTREE_BAN"], r3["NODE_ONLY_BAN"])
    ]
    drop_wins_node = sum(
        s["u_hard_drop"] > n["u_hard_drop"]
        for s, n in zip(r3["SUBTREE_BAN"], r3["NODE_ONLY_BAN"])
    )
    h1c = (
        all(x > 0 for x in unrec_excess)
        and statistics.median(unrec_excess) >= 4
        and drop_wins_node >= 4
    )

    # H1d: On R3, SUBTREE_BAN net U_hard drop > HIST_MATCHED_CTRL in 5/5 seeds, med excess >= +3.
    ctrl_excess = [
        s["u_hard_drop"] - c["u_hard_drop"]
        for s, c in zip(r3["SUBTREE_BAN"], r3["HIST_MATCHED_CTRL"])
    ]
    h1d = all(x > 0 for x in ctrl_excess) and statistics.median(ctrl_excess) >= 3

    # E2 3-way verdicts (informativeness gate: actual_utilization_frac >= 0.15 in 5/5 seeds)
    def eval_e2(full_rows, early_rows):
        informative = all(r["actual_utilization_frac"] >= 0.15 for r in full_rows)
        fb = [r["new_proper_beyond_sk7"] for r in full_rows]
        eb = [r["new_proper_beyond_sk7"] for r in early_rows]
        ratios = [(a / b) if b > 0 else (float("inf") if a > 0 else 1.0) for a, b in zip(fb, eb)]
        gains = [a - b for a, b in zip(fb, eb)]
        cond = (
            all(a > b for a, b in zip(fb, eb))
            and statistics.median(ratios) >= 1.15
            and statistics.median(gains) >= 10
        )
        return _verdict_3way(informative, cond)

    v_h2a = eval_e2(e2["E2a_EXEC_S10"]["FULL"], e2["E2a_EXEC_S10"]["EARLY"])
    v_h2b = eval_e2(e2["E2b_EXEC_S11"]["FULL"], e2["E2b_EXEC_S11"]["EARLY"])
    v_h2c = eval_e2(e2["E2c_EXEC_BANK"]["FULL"], e2["E2c_EXEC_BANK"]["EARLY"])

    # H3a: BOUNDED_BACKBONE > BOUNDED_FIFO_RECENT on U_hard (5/5, med gain >= +5) & bsk7 (5/5, med >= 1.25x)
    bb_uh = vals(e3, "BOUNDED_BACKBONE", "u_hard")
    ff_uh = vals(e3, "BOUNDED_FIFO_RECENT", "u_hard")
    bb_bsk = vals(e3, "BOUNDED_BACKBONE", "proper_beyond_sk7")
    ff_bsk = vals(e3, "BOUNDED_FIFO_RECENT", "proper_beyond_sk7")
    h3a = (
        all(a > b for a, b in zip(bb_uh, ff_uh))
        and statistics.median([a - b for a, b in zip(bb_uh, ff_uh)]) >= 5
        and all(a > b for a, b in zip(bb_bsk, ff_bsk))
        and statistics.median([(a / b) if b > 0 else float("inf") for a, b in zip(bb_bsk, ff_bsk)]) >= 1.25
    )

    # H3b: BOUNDED_BACKBONE cuts peak_effective_retention >= 50% vs EXEC_PRIMSIZE (5/5),
    # med U_hard >= 0.85 * med(EXEC_PRIMSIZE), AND rel_proper_ge6 > BOUNDED_DL_COMPACT (5/5, med >= 2.0x).
    exec_peak = vals(e1, "EXEC_PRIMSIZE", "peak_effective_retention_nodes")
    bb_peak = vals(e3, "BOUNDED_BACKBONE", "peak_effective_retention_nodes")
    peak_sav = [(e - b) / e if e > 0 else 0.0 for e, b in zip(exec_peak, bb_peak)]
    bb_r6 = vals(e3, "BOUNDED_BACKBONE", "rel_proper_ge6")
    dl_r6 = vals(e3, "BOUNDED_DL_COMPACT", "rel_proper_ge6")
    r6_ratios = [(a / b) if b > 0 else (float("inf") if a > 0 else 1.0) for a, b in zip(bb_r6, dl_r6)]
    h3b = (
        all(s >= 0.50 for s in peak_sav)
        and statistics.median(bb_uh) >= 0.85 * statistics.median(exec_uh)
        and all(a > b for a, b in zip(bb_r6, dl_r6))
        and statistics.median(r6_ratios) >= 2.0
    )

    # H3c: BOUNDED_BACKBONE > BOUNDED_RANDOM_EVICT on U_hard (5/5, med >= +3) & bsk7 (5/5).
    rnd_uh = vals(e3, "BOUNDED_RANDOM_EVICT", "u_hard")
    rnd_bsk = vals(e3, "BOUNDED_RANDOM_EVICT", "proper_beyond_sk7")
    h3c = (
        all(a > b for a, b in zip(bb_uh, rnd_uh))
        and statistics.median([a - b for a, b in zip(bb_uh, rnd_uh)]) >= 3
        and all(a > b for a, b in zip(bb_bsk, rnd_bsk))
    )

    return {
        "H1a_multi_class_structural_necessity": _verdict(h1a),
        "H1b_cross_class_complementarity_non_reord": _verdict(h1b),
        "H1c_subtree_ban_exceeds_node_only_ban": _verdict(h1c),
        "H1d_coherent_lineage_exceeds_matched_random": _verdict(h1d),
        "H2a_frontier_s10_stage2_transfer": v_h2a,
        "H2b_next_frontier_s11_stage2_transfer": v_h2b,
        "H2c_full_bank_stage2_transfer": v_h2c,
        "H3a_backbone_beats_fifo_forgetting": _verdict(h3a),
        "H3b_backbone_retains_reach_with_low_memory": _verdict(h3b),
        "H3c_backbone_beats_random_replacement": _verdict(h3c),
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
            "distinct_discovered": f["distinct_discovered"],
            "attempts": f["attempts"],
            "exec_allocs": f["exec_allocs"],
            "sched_ops": f["sched_ops"],
        }
    fs = [r["final"] for r in runs]
    uh = [f["u_hard"] for f in fs]
    return {
        "seeds": len(fs),
        "u_hard_values": uh,
        "u_hard_median": statistics.median(uh),
        "u_hard_non_reord_median": statistics.median([f["u_hard_non_reord"] for f in fs]),
        "u_hard_non_dup_median": statistics.median([f["u_hard_non_dup"] for f in fs]),
        "u_hard_non_rnest_median": statistics.median([f["u_hard_non_rnest"] for f in fs]),
        "filtered_u_hard_median": statistics.median([f["filtered_u_hard"] for f in fs]),
        "u5_a4_median": statistics.median([f["u5_a4"] for f in fs]),
        "proper_beyond_sk7_median": statistics.median([f["proper_beyond_sk7"] for f in fs]),
        "rel_proper_ge6_median": statistics.median([f["rel_proper_ge6"] for f in fs]),
        "rel_proper_ge8_median": statistics.median([f["rel_proper_ge8"] for f in fs]),
        "distinct_discovered_median": statistics.median([f["distinct_discovered"] for f in fs]),
        "attempts_median": statistics.median([f["attempts"] for f in fs]),
        "duplicate_rate_median": round(statistics.median([f["duplicate_rate"] for f in fs]), 4),
        "abstain_rate_median": round(statistics.median([f["abstain_rate"] for f in fs]), 4),
        "peak_effective_retention_median": statistics.median([f["peak_effective_retention_nodes"] for f in fs]),
        "tombstone_nodes_final_median": statistics.median([f["tombstone_pointer_nodes"] for f in fs]),
        "evictions_median": statistics.median([f["evictions"] for f in fs]),
        "reconstructions_median": statistics.median([f["reconstructions"] for f in fs]),
        "budget_used_max": max(f["budget_used"] for f in fs),
        "active_sig_entropy_seed0": runs[0]["active_sig_summary"]["entropy_bits"],
        "active_sig_classes_seed0": runs[0]["active_sig_summary"]["active_classes"],
    }


def _probe_brief(block):
    full_r = block["FULL"]
    early_r = block["EARLY"]
    return {
        "utilization_min": min(r["actual_utilization_frac"] for r in full_r),
        "utilization_median": round(statistics.median([r["actual_utilization_frac"] for r in full_r]), 4),
        "accessibility_median": round(statistics.median([r["accessibility_frac"] for r in full_r]), 4),
        "full_bsk7": [r["new_proper_beyond_sk7"] for r in full_r],
        "early_bsk7": [r["new_proper_beyond_sk7"] for r in early_r],
        "full_u_hard": [r["new_u_hard"] for r in full_r],
        "early_u_hard": [r["new_u_hard"] for r in early_r],
    }


def build_summary(e1, e2, e3, verdicts):
    ko_sum = {}
    for tag in ("R3", "R4"):
        blk = e1["e1b_lineage_knockouts"][tag]
        ko_sum[tag] = {
            "subtree_sizes": [r["banned_count"] for r in blk["SUBTREE_BAN"]],
            "node_u_hard_drops": [r["u_hard_drop"] for r in blk["NODE_ONLY_BAN"]],
            "sub_u_hard_drops": [r["u_hard_drop"] for r in blk["SUBTREE_BAN"]],
            "ctrl_u_hard_drops": [r["u_hard_drop"] for r in blk["HIST_MATCHED_CTRL"]],
            "node_unrec_attr": [r["unrecovered_root_attributed"] for r in blk["NODE_ONLY_BAN"]],
            "sub_unrec_attr": [r["unrecovered_root_attributed"] for r in blk["SUBTREE_BAN"]],
            "node_direct_dep_rec": [
                f"{r['direct_w2_w6_recovered']}/{r['direct_w2_w6_dependent']}" for r in blk["NODE_ONLY_BAN"]
            ],
            "sub_direct_dep_rec": [
                f"{r['direct_w2_w6_recovered']}/{r['direct_w2_w6_dependent']}" for r in blk["SUBTREE_BAN"]
            ],
        }
    return {
        "phase": "FKC-032",
        "base_commit": e1["base_commit"],
        "code_provenance": e1["code_provenance"],
        "registry_sha256": e1["registry_sha256"],
        "budget": e1["budget"],
        "evaluator_limits": e1["evaluator_limits"],
        "panel_sizes": e1["panel_sizes"],
        "theorem_T2_check": {
            "basis_violations": e1["theorem_T2"]["basis_violations"],
            "u5_a4_non_dup_count": e1["theorem_T2"]["u5_a4_non_dup_count"],
            "u5_a4_pigeonhole_violations": e1["theorem_T2"]["u5_a4_pigeonhole_violations"],
            "u_hard_complements": e1["theorem_T2"]["u_hard_complements"],
        },
        "e1a_arm_summary": {k: _arm_brief(v) for k, v in e1["arms"].items()},
        "e1b_lineage_summary": ko_sum,
        "e2_transfer_summary": {
            "E2a_EXEC_S10": _probe_brief(e2["E2a_EXEC_S10"]),
            "E2a_LITERAL_S10": _probe_brief(e2["E2a_LITERAL_S10"]),
            "E2b_EXEC_S11": _probe_brief(e2["E2b_EXEC_S11"]),
            "E2c_EXEC_BANK": _probe_brief(e2["E2c_EXEC_BANK"]),
        },
        "e3_arm_summary": {k: _arm_brief(v) for k, v in e3["arms"].items()},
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
            zi = zipfile.ZipInfo(name, date_time=(2026, 12, 8, 17, 35, 0))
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
    args = ap.parse_args()

    t_all = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    e1_spec, _e2s, e3_spec, reg_hashes = load_registries()
    lim = limits_from_spec(e1_spec)
    prov = code_provenance()
    seeds = list(e1_spec["seeds"])

    n_win = e1_spec["budget"]["windows"]
    base_wp = max(int(round(e1_spec["budget"]["allocs_per_window"] * args.scale)), lim["max_allocs"] * 2)
    win_targets = [base_wp * i for i in range(1, n_win + 1)]
    total_budget = win_targets[-1]
    frozen_budget = max(int(round(e1_spec["budget"]["frozen_transfer_allocs"] * args.scale)), lim["max_allocs"] * 2)
    ext_target = total_budget + frozen_budget
    k_cap = e3_spec["capacity"]["K_cap_derived"]
    if args.scale < 1.0:
        k_cap = max(40, int(round(k_cap * args.scale)))

    t0 = time.perf_counter()
    panels = build_panels(lim)
    panel_sizes = {
        "u_core": len(panels["u_core"]),
        "u_ext": len(panels["u_ext"]),
        "u_hard": len(panels["u_hard"]),
        "u_hard_non_drop": len(panels["u_hard_non_drop"]),
        "u_hard_non_dup": len(panels["u_hard_non_dup"]),
        "u_hard_non_reord": len(panels["u_hard_non_reord"]),
        "u_hard_non_rnest": len(panels["u_hard_non_rnest"]),
        "u5_a3": len(panels["u5_a3"]),
        "u5_a4": len(panels["u5_a4"]),
        "raw_sk_7_distinct": len(panels["raw_sk_7"]),
    }
    t2_res = verify_theorem_t2(panels)
    assert t2_res["basis_violations"] == 0 and t2_res["u5_a4_pigeonhole_violations"] == 0
    print(f"[FKC-032] panels+T2 built in {time.perf_counter() - t0:.2f}s | U_hard={panel_sizes['u_hard']} | T2 ok", flush=True)

    # --- E1a: Baselines & 4-axis structural-class ablations ---
    t_e1a = time.perf_counter()
    prim_bfs_rec, prim_bfs_seen = run_prim_bfs(panels, lim, win_targets, ext_target)

    lit_lrs, exec_lrs, exec_w1_snaps = [], [], []
    for s in seeds:
        lr_l = SKLearner("LITERAL_PRIMSIZE", panels, lim, total_budget, seed=s, compiled_exec=False)
        lr_l.run_all_windows(win_targets)
        lit_lrs.append(lr_l)

        lr_e = SKLearner("EXEC_PRIMSIZE", panels, lim, total_budget, seed=s, compiled_exec=True)
        snap = lr_e.run_all_windows(win_targets, capture_w1_snapshot=True)
        exec_lrs.append(lr_e)
        exec_w1_snaps.append(snap)

    ablation_recs = {k: [] for k in ("EXEC_NO_DROP", "EXEC_NO_DUP", "EXEC_NO_REORD", "EXEC_NO_RNEST")}
    ablation_seed0 = {}
    for i, s in enumerate(seeds):
        for name, flt in (
            ("EXEC_NO_DROP", "no_drop"),
            ("EXEC_NO_DUP", "no_dup"),
            ("EXEC_NO_REORD", "no_reord"),
            ("EXEC_NO_RNEST", "no_rnest"),
        ):
            lr = SKLearner(name, panels, lim, total_budget, seed=s, compiled_exec=True, admit_filter=flt, track_anc=False)
            lr.run_all_windows(win_targets)
            ablation_recs[name].append(lr.to_record())
            if i == 0:
                ablation_seed0[name] = lr
    e1a_sec = time.perf_counter() - t_e1a
    print(f"[FKC-032] E1a baselines+4 ablations done in {e1a_sec:.2f}s", flush=True)

    # --- E1b: Strictly W1-observable lineage subtree knockouts ---
    t_e1b = time.perf_counter()
    w2_to_w6 = win_targets[1:]
    ko_out = {
        tag: {"roots": [], "NODE_ONLY_BAN": [], "SUBTREE_BAN": [], "HIST_MATCHED_CTRL": []}
        for tag in ("R3", "R4")
    }
    for s, lr_e, w1_snap in zip(seeds, exec_lrs, exec_w1_snaps):
        roots = select_w1_roots(w1_snap)
        base_uh = len(lr_e.u_hard_hits)
        base_u5 = len(lr_e.u5_a4_hits)
        base_bsk7 = len(lr_e.proper_beyond_sk7_hits)
        for t_idx, tag in enumerate(("R3", "R4")):
            info = roots[tag]
            r_eid = info["root"].eid
            sub_ids = info["subtree_ids"]
            ctrl_ids, hist = sample_hist_matched_ctrl(w1_snap, sub_ids, r_eid, s * 1009 + t_idx * 37 + 5)
            ko_out[tag]["roots"].append({"seed": s, **info["meta"], "prim_leaves_histogram": hist})

            for reg_name, b_ids in (
                ("NODE_ONLY_BAN", [r_eid]),
                ("SUBTREE_BAN", sub_ids),
                ("HIST_MATCHED_CTRL", ctrl_ids),
            ):
                b_set = set(b_ids)
                root_attr, direct_dep = compute_late_and_direct_u_hard_deps(lr_e, r_eid, b_set)
                ko = run_knockout_from_snapshot(w1_snap, b_ids, w2_to_w6)
                rec_attr = len(root_attr & ko.u_hard_hits)
                rec_dir = len(direct_dep & ko.u_hard_hits)
                ko_out[tag][reg_name].append({
                    "seed": s,
                    "root_eid": r_eid,
                    "banned_count": len(b_ids),
                    "baseline_u_hard": base_uh,
                    "knockout_u_hard": len(ko.u_hard_hits),
                    "u_hard_drop": base_uh - len(ko.u_hard_hits),
                    "u5_a4_drop": base_u5 - len(ko.u5_a4_hits),
                    "bsk7_drop": base_bsk7 - len(ko.proper_beyond_sk7_hits),
                    "root_attributed_late_u_hard": len(root_attr),
                    "recovered_root_attributed": rec_attr,
                    "unrecovered_root_attributed": len(root_attr) - rec_attr,
                    "direct_w2_w6_dependent": len(direct_dep),
                    "direct_w2_w6_recovered": rec_dir,
                    "direct_recovery_frac": round(rec_dir / len(direct_dep), 6) if direct_dep else None,
                    "skipped_banned_pairs": ko.skipped_banned_pairs,
                    "attempts": ko.attempts,
                    "exec_allocs": ko.exec_allocs,
                    "wall_sec": round(ko.wall_sec, 4),
                })
    e1b_sec = time.perf_counter() - t_e1b
    print(f"[FKC-032] E1b lineage knockouts done in {e1b_sec:.2f}s", flush=True)

    # Proof DAG verification for seed 0
    exec0_dag = exec_lrs[0].export_u_hard_proof_dag()
    ok_e, msg_e, vs_e, va_e = replay_proof_dag(exec0_dag, lim)
    assert ok_e, f"EXEC0 DAG replay failed: {msg_e}"
    lit0_dag = lit_lrs[0].export_u_hard_proof_dag()
    ok_l, msg_l, vs_l, va_l = replay_proof_dag(lit0_dag, lim)
    assert ok_l, f"LIT0 DAG replay failed: {msg_l}"

    try:
        import numpy as _np
        np_ver = _np.__version__
    except Exception:
        np_ver = None

    e1_out = {
        "study": "E1_FUNCTIONAL_CLASSES_AND_LINEAGES",
        "phase": "FKC-032",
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
            "k_cap_derived": k_cap,
        },
        "seeds": seeds,
        "panel_sizes": panel_sizes,
        "raw_sk_7_catalog": panels["raw_sk_7_meta"],
        "theorem_T2": t2_res,
        "arms": {
            "PRIM_BFS": prim_bfs_rec,
            "LITERAL_PRIMSIZE": [lr.to_record(include_dag=(i == 0)) for i, lr in enumerate(lit_lrs)],
            "EXEC_PRIMSIZE": [lr.to_record(include_dag=(i == 0)) for i, lr in enumerate(exec_lrs)],
            **ablation_recs,
        },
        "proof_dag_replay": {
            "EXEC_PRIMSIZE_seed0": {"nodes": len(exec0_dag), "verify_steps": vs_e, "verify_allocs": va_e},
            "LITERAL_PRIMSIZE_seed0": {"nodes": len(lit0_dag), "verify_steps": vs_l, "verify_allocs": va_l},
        },
        "e1b_lineage_knockouts": {"provenance": "EVALUATOR_ONLY", **ko_out},
        "clocks": {"e1a_sec": round(e1a_sec, 3), "e1b_sec": round(e1b_sec, 3)},
    }

    # --- E2: Informative unbiased uniform frozen transfer probes ---
    t_e2 = time.perf_counter()

    def run_pair_block(learners, mode_kind, frontier_s, seed_salt):
        full_rows, early_rows, overlaps = [], [], []
        for s, lr in zip(seeds, learners):
            rs_f = s * 313 + seed_salt
            rs_e = s * 313 + seed_salt + 1
            if mode_kind == "frontier":
                # On tiny --scale smoke runs, ensure frontier_s exists in bank
                fs_use = frontier_s
                if args.scale < 1.0:
                    max_pl = max(e.prim_leaves for e in lr.bank)
                    fs_use = min(frontier_s, max(2, max_pl))
                rf, fb, fuh = run_uniform_frontier_probe(lr, fs_use, frozen_budget, rs_f, early_max_window=None)
                re_, eb, euh = run_uniform_frontier_probe(lr, fs_use, frozen_budget, rs_e, early_max_window=3)
            else:
                rf, fb, fuh = run_uniform_bank_probe(lr, frozen_budget, rs_f, early_max_window=None)
                re_, eb, euh = run_uniform_bank_probe(lr, frozen_budget, rs_e, early_max_window=3)
            rf["seed"] = s
            re_["seed"] = s
            full_rows.append(rf)
            early_rows.append(re_)
            overlaps.append({
                "seed": s,
                "overlap_bsk7": len(fb & eb),
                "unique_full_bsk7": len(fb - eb),
                "unique_early_bsk7": len(eb - fb),
                "overlap_u_hard": len(fuh & euh),
                "unique_full_u_hard": len(fuh - euh),
                "unique_early_u_hard": len(euh - fuh),
            })
        return {"FULL": full_rows, "EARLY": early_rows, "overlaps": overlaps}

    e2a_exec = run_pair_block(exec_lrs, "frontier", 10, 17)
    e2a_lit = run_pair_block(lit_lrs, "frontier", 10, 41)
    e2b_exec = run_pair_block(exec_lrs, "frontier", 11, 73)
    e2c_exec = run_pair_block(exec_lrs, "bank", None, 101)
    e2d_pl9 = []
    for s, lr in zip(seeds, exec_lrs):
        row = run_pl9_matched_diag(lr, frozen_budget, s * 509 + 19)
        row["seed"] = s
        e2d_pl9.append(row)

    e2_sec = time.perf_counter() - t_e2
    print(f"[FKC-032] E2 unbiased transfer probes done in {e2_sec:.2f}s", flush=True)

    e2_out = {
        "study": "E2_INFORMATIVE_CUMULATIVE_TRANSFER",
        "phase": "FKC-032",
        "informativeness_gate_min_util": 0.15,
        "reused_from_e1": ["PRIM_BFS", "LITERAL_PRIMSIZE", "EXEC_PRIMSIZE"],
        "E2a_EXEC_S10": e2a_exec,
        "E2a_LITERAL_S10": e2a_lit,
        "E2b_EXEC_S11": e2b_exec,
        "E2c_EXEC_BANK": e2c_exec,
        "E2d_PL9_MATCHED_DIAG": e2d_pl9,
        "clocks": {"e2_sec": round(e2_sec, 3)},
    }

    # --- E3: Bounded working-bank retention & autonomous organization ---
    t_e3 = time.perf_counter()
    e3_specs = (
        ("UNBOUNDED_LAZY_EXEC", None, None),
        ("BOUNDED_STATIC_SMALL", k_cap, "static_small"),
        ("BOUNDED_BACKBONE", k_cap, "backbone"),
        ("BOUNDED_FIFO_RECENT", k_cap, "fifo_recent"),
        ("BOUNDED_DL_COMPACT", k_cap, "dl_compact"),
        ("BOUNDED_RANDOM_EVICT", k_cap, "random_evict"),
    )
    e3_arms = {name: [] for name, _, _ in e3_specs}
    e3_seed0 = {}
    for i, s in enumerate(seeds):
        for name, cap, pol in e3_specs:
            lr = SKLearner(
                name, panels, lim, total_budget, seed=s,
                compiled_exec=False, lazy_compile_at=2,
                k_cap=cap, evict_policy=pol, track_anc=False,
            )
            lr.run_all_windows(win_targets)
            e3_arms[name].append(lr.to_record())
            if i == 0:
                e3_seed0[name] = lr

    d4 = compute_d4_classics(
        {
            "LITERAL_PRIMSIZE_seed0": lit_lrs[0],
            "EXEC_PRIMSIZE_seed0": exec_lrs[0],
            "UNBOUNDED_LAZY_EXEC_seed0": e3_seed0["UNBOUNDED_LAZY_EXEC"],
            "BOUNDED_STATIC_SMALL_seed0": e3_seed0["BOUNDED_STATIC_SMALL"],
            "BOUNDED_BACKBONE_seed0": e3_seed0["BOUNDED_BACKBONE"],
            "BOUNDED_FIFO_RECENT_seed0": e3_seed0["BOUNDED_FIFO_RECENT"],
            "BOUNDED_DL_COMPACT_seed0": e3_seed0["BOUNDED_DL_COMPACT"],
            "BOUNDED_RANDOM_EVICT_seed0": e3_seed0["BOUNDED_RANDOM_EVICT"],
            "EXEC_NO_REORD_seed0": ablation_seed0["EXEC_NO_REORD"],
        },
        prim_bfs_seen,
        panels["raw_sk_7"],
    )

    e3_sec = time.perf_counter() - t_e3
    total_sec = time.perf_counter() - t_all
    print(f"[FKC-032] E3 bounded arms + D4 done in {e3_sec:.2f}s | total={total_sec:.2f}s", flush=True)

    e3_out = {
        "study": "E3_BOUNDED_RETENTION_AND_ORGANIZATION",
        "phase": "FKC-032",
        "k_cap_derived": k_cap,
        "reused_from_e1": ["LITERAL_PRIMSIZE", "EXEC_PRIMSIZE"],
        "arms": e3_arms,
        "D4_evaluator_only_classics": d4,
        "clocks": {"e3_sec": round(e3_sec, 3), "total_wall_sec": round(total_sec, 3)},
    }

    verdicts = compute_verdicts(e1_out, e2_out, e3_out)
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
