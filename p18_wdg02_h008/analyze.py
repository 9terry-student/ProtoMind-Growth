"""Comprehensive H008 analyzer generating all Section 14 deliverables from Phases 1-4."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist, wilcoxon


def _gstats(goals):
    if not goals:
        return {"success": None, "regret": None, "oracle_success": None, "greedy_oracle_success": None}
    return {
        "success": float(np.mean([1.0 if g["success"] else 0.0 for g in goals])),
        "regret": float(np.mean([g["oracle_return"] - g["gain"] for g in goals])),
        "oracle_success": float(np.mean([1.0 if g["oracle_success"] else 0.0 for g in goals])),
        "greedy_oracle_success": float(np.mean([1.0 if g["greedy_oracle_success"] else 0.0 for g in goals])),
    }


def _paired(diffs):
    arr = np.asarray(diffs, dtype=float)
    n = len(arr)
    neg = int(np.sum(arr < -1e-12))
    pos = int(np.sum(arr > 1e-12))
    p = None
    if n >= 5 and (neg + pos) > 0:
        try:
            p = float(wilcoxon(arr, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            p = None
    return {"n": n, "mean": float(np.mean(arr)) if n else None, "sd": float(np.std(arr, ddof=1)) if n > 1 else 0.0, "neg_wins": neg, "pos_losses": pos, "wilcoxon_p": p}


def _cp95(k, n):
    if n == 0:
        return None
    if k == n:
        return 1.0
    return float(beta_dist.ppf(0.95, k + 1, n - k))


def analyze_all(out_dir: Path, p1_dir: Path, p2_dir: Path, p3_dir: Path, p4_dir: Path):
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    locks_index = {}

    def _wjson(name, obj):
        (out_dir / name).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # =========================================================================
    # PHASE 1: 2x2 Factorial (Growth x Revision) + Equal-Revision Rivals + Cost
    # =========================================================================
    p1_rows = []
    p1_by = defaultdict(dict)
    p1_causal = []
    q_summary = defaultdict(lambda: defaultdict(list))

    if p1_dir.exists():
        for root in sorted(p1_dir.iterdir()):
            if not root.is_dir():
                continue
            for arm_dir in sorted(root.iterdir()):
                rp = arm_dir / "result.json"
                if not rp.exists():
                    continue
                res = json.loads(rp.read_bytes())
                fam, seed, arm = res["family"], res["seed"], res["arm"]
                ev = res["evaluation"]
                sc = ev["scores"]["36"]["selected"]
                gs = _gstats(ev["goals"].get("selected", []))
                gs_grd = _gstats(ev["goals"].get("greedy_1step", []))
                ret = ev.get("retention", {})
                rc = res["resource"]
                dg = res.get("dependency_graph") or {}
                locks_index[f"P1/{fam}_{seed}/{arm}"] = res["prediction_locks"]

                if arm.startswith("Q_"):
                    q_summary[fam][arm].append({
                        "seed": seed,
                        "mse_final": sc["mse"],
                        "goal_success": gs["success"],
                        "branch_digest": res.get("branch_checkpoint_sha256"),
                        "query_path_transitions": dg.get("query_path_transitions", []),
                    })
                    continue

                rec = {
                    "phase": "P1",
                    "family": fam,
                    "seed": seed,
                    "arm": arm,
                    "mse_C00": ev["scores"]["0"]["selected"]["mse"],
                    "mse_C12": ev["scores"]["12"]["selected"]["mse"],
                    "mse_C24": ev["scores"]["24"]["selected"]["mse"],
                    "mse_C36": sc["mse"],
                    "goal_success": gs["success"],
                    "greedy_goal_success": gs_grd["success"],
                    "oracle_3step_goal": gs["oracle_success"],
                    "oracle_1step_greedy_goal": gs["greedy_oracle_success"],
                    "retention_A_mse": ret["A"]["mse"] if "A" in ret else None,
                    "retention_B_mse": ret["B"]["mse"] if "B" in ret else None,
                    "n_revisions": len(res.get("revision_events", [])),
                    "n_approved_shared": len([n for n in dg.get("nodes", []) if n["kind"] == "SHARED_FACTOR" and n["status"] == "APPROVED"]),
                    "n_approved_gates": len([n for n in dg.get("nodes", []) if n["kind"] == "REGIME_GATE" and n["status"] == "APPROVED"]),
                    "cause_state_approx_count": sum(1 for c in res.get("cause_diagnoses", []) if c.get("cause") == "STATE_APPROX_ERROR"),
                    "param_count": rc["param_count"],
                    "total_cpu_s": rc["total_cpu_seconds"],
                    "peak_rss_mb": rc["peak_rss_mb"],
                    "replay_buffer_rows": rc["replay_buffer_rows"],
                    "branch_checkpoint_sha256": res.get("branch_checkpoint_sha256"),
                }
                p1_rows.append(rec)
                p1_by[(fam, seed)][arm] = rec

                if arm == "GROWTH_WITH_REVISION":
                    c36 = ev["scores"]["36"]
                    base_m = c36["selected"]["mse"]
                    abs_d = {}
                    for ab in ("REMOVE_NODE", "RANDOM_NODE", "SEVER_SPECIFIC_EDGE", "PERTURB_SEMANTICS", "RESTORE_ORIGINAL"):
                        if ab in c36:
                            abs_d[ab] = {"mse": c36[ab]["mse"], "mse_delta": c36[ab]["mse"] - base_m}
                    p1_causal.append({"family": fam, "seed": seed, "ablations": abs_d})

    # Compute 2x2 factorial decomposition (Main Growth, Main Revision, Interaction GxR) per Phase 1 family!
    factorial = {}
    p1_arm_summary = {}
    p1_fams = sorted({f for f, _ in p1_by})
    for fam in p1_fams:
        seeds = sorted([s for f, s in p1_by if f == fam])
        arms = sorted({a for s in seeds for a in p1_by[(fam, s)]})
        p1_arm_summary[fam] = {}
        for arm in arms:
            recs = [p1_by[(fam, s)][arm] for s in seeds if arm in p1_by[(fam, s)]]
            p1_arm_summary[fam][arm] = {
                "n": len(recs),
                "mse_C36": float(np.mean([r["mse_C36"] for r in recs])),
                "goal_success": float(np.mean([r["goal_success"] for r in recs])),
                "retention_A_mse": float(np.mean([r["retention_A_mse"] for r in recs if r["retention_A_mse"] is not None])),
                "n_revisions": float(np.mean([r["n_revisions"] for r in recs])),
                "param_count": float(np.mean([r["param_count"] for r in recs])),
                "total_cpu_s": float(np.mean([r["total_cpu_s"] for r in recs])),
                "peak_rss_mb": float(np.mean([r["peak_rss_mb"] for r in recs])),
                "replay_buffer_rows": float(np.mean([r["replay_buffer_rows"] for r in recs])),
            }
        # Exact paired 2x2 contrasts
        sn = [p1_by[(fam, s)]["STATIC_NO_REVISION"]["mse_C36"] for s in seeds]
        sr = [p1_by[(fam, s)]["STATIC_WITH_REVISION"]["mse_C36"] for s in seeds]
        gn = [p1_by[(fam, s)]["GROWTH_NO_REVISION"]["mse_C36"] for s in seeds]
        gr = [p1_by[(fam, s)]["GROWTH_WITH_REVISION"]["mse_C36"] for s in seeds]
        # Negative = MSE reduction (improvement)
        main_growth = [((g1 + g0) / 2.0) - ((s1 + s0) / 2.0) for g1, g0, s1, s0 in zip(gr, gn, sr, sn)]
        main_revision = [((g1 + s1) / 2.0) - ((g0 + s0) / 2.0) for g1, g0, s1, s0 in zip(gr, gn, sr, sn)]
        interaction_gxr = [(g1 - g0) - (s1 - s0) for g1, g0, s1, s0 in zip(gr, gn, sr, sn)]
        gr_minus_sr = [g1 - s1 for g1, s1 in zip(gr, sr)]
        gr_minus_fc = [p1_by[(fam, s)]["GROWTH_WITH_REVISION"]["mse_C36"] - p1_by[(fam, s)]["FIXED_CAPACITY_WITH_REVISION"]["mse_C36"] for s in seeds]
        gr_minus_lr = [p1_by[(fam, s)]["GROWTH_WITH_REVISION"]["mse_C36"] - p1_by[(fam, s)]["FIXED_LOWRANK_WITH_REVISION"]["mse_C36"] for s in seeds]
        gr_minus_rn = [p1_by[(fam, s)]["GROWTH_WITH_REVISION"]["mse_C36"] - p1_by[(fam, s)]["REPLAY_NEURAL_WITH_REVISION"]["mse_C36"] for s in seeds]
        gr_minus_moe = [p1_by[(fam, s)]["GROWTH_WITH_REVISION"]["mse_C36"] - p1_by[(fam, s)]["MOE_WITH_REVISION"]["mse_C36"] for s in seeds]
        factorial[fam] = {
            "cell_means_mse36": {
                "STATIC_NO_REVISION": float(np.mean(sn)),
                "STATIC_WITH_REVISION": float(np.mean(sr)),
                "GROWTH_NO_REVISION": float(np.mean(gn)),
                "GROWTH_WITH_REVISION": float(np.mean(gr)),
            },
            "main_effect_growth": _paired(main_growth),
            "main_effect_revision": _paired(main_revision),
            "interaction_growth_x_revision": _paired(interaction_gxr),
            "GROWTH_WR_minus_STATIC_WR": _paired(gr_minus_sr),
            "GROWTH_WR_minus_FIXED_CAP_WR": _paired(gr_minus_fc),
            "GROWTH_WR_minus_FIXED_LOWRANK_WR": _paired(gr_minus_lr),
            "GROWTH_WR_minus_REPLAY_NN_WR": _paired(gr_minus_rn),
            "GROWTH_WR_minus_MOE_WR": _paired(gr_minus_moe),
        }

    _wjson("FACTORIAL_GROWTH_X_REVISION.json", {"arm_summary": p1_arm_summary, "factorial_2x2": factorial, "causal_ablations": p1_causal})

    # =========================================================================
    # PHASE 2: Latent Future Value of Concepts (Static C -> Shifted/Composed D)
    # =========================================================================
    p2_static_c = []
    p2_d_by = defaultdict(lambda: defaultdict(list))
    if p2_dir.exists():
        for root in sorted(p2_dir.iterdir()):
            if not root.is_dir():
                continue
            r_cr = root / "STATIC_C_RETAIN/result.json"
            r_cb = root / "STATIC_C_BLOCK/result.json"
            if r_cr.exists() and r_cb.exists():
                dr = json.loads(r_cr.read_bytes())
                db = json.loads(r_cb.read_bytes())
                p2_static_c.append({
                    "seed": dr["seed"],
                    "static_C_retain_mse": dr["evaluation"]["scores"]["36"]["selected"]["mse"],
                    "static_C_block_mse": db["evaluation"]["scores"]["36"]["selected"]["mse"],
                    "branch_digest_match": dr["branch_checkpoint_sha256"] == db["branch_checkpoint_sha256"],
                })
            for d_reg_dir in sorted(root.iterdir()):
                if not d_reg_dir.is_dir() or not d_reg_dir.name.startswith("D"):
                    continue
                d_reg = d_reg_dir.name
                for arm_dir in sorted(d_reg_dir.iterdir()):
                    rp = arm_dir / "result.json"
                    if not rp.exists():
                        continue
                    res = json.loads(rp.read_bytes())
                    locks_index[f"P2/{root.name}/{d_reg}/{res['arm']}"] = res["prediction_locks"]
                    gs = _gstats(res["evaluation"]["goals"].get("selected", []))
                    p2_d_by[d_reg][res["arm"]].append({
                        "seed": res["seed"],
                        "mse_D08": res["evaluation"]["scores"]["8"]["selected"]["mse"],
                        "mse_D16": res["evaluation"]["scores"]["16"]["selected"]["mse"],
                        "mse_D24": res["evaluation"]["scores"]["24"]["selected"]["mse"],
                        "goal_success": gs["success"],
                        "branch_digest": res["branch_checkpoint_sha256"],
                        "node_scopes": [n["scope"] for n in (res.get("dependency_graph") or {}).get("nodes", [])],
                    })

    p2_summary = {}
    for d_reg, arms_d in sorted(p2_d_by.items()):
        p2_summary[d_reg] = {
            arm: {
                "n": len(arr),
                "mse_D08": float(np.mean([x["mse_D08"] for x in arr])),
                "mse_D16": float(np.mean([x["mse_D16"] for x in arr])),
                "mse_D24": float(np.mean([x["mse_D24"] for x in arr])),
                "goal_success": float(np.mean([x["goal_success"] for x in arr])),
            }
            for arm, arr in sorted(arms_d.items())
        }
        if "CONCEPT_RETAIN" in arms_d and "CONCEPT_BLOCK" in arms_d:
            ret_m = [x["mse_D24"] for x in sorted(arms_d["CONCEPT_RETAIN"], key=lambda z: z["seed"])]
            blk_m = [x["mse_D24"] for x in sorted(arms_d["CONCEPT_BLOCK"], key=lambda z: z["seed"])]
            rnd_m = [x["mse_D24"] for x in sorted(arms_d["CONCEPT_RANDOM"], key=lambda z: z["seed"])]
            rst_m = [x["mse_D24"] for x in sorted(arms_d["CONCEPT_RESTORE"], key=lambda z: z["seed"])]
            p2_summary[d_reg]["contrasts"] = {
                "RETAIN_minus_BLOCK_D24": _paired([a - b for a, b in zip(ret_m, blk_m)]),
                "RETAIN_minus_RANDOM_D24": _paired([a - b for a, b in zip(ret_m, rnd_m)]),
                "RESTORE_minus_RETAIN_max_abs": float(np.max(np.abs(np.asarray(rst_m) - np.asarray(ret_m)))),
            }
    _wjson("CONCEPT_FUTURE_VALUE.json", {"static_C": p2_static_c, "stage_D_summary": p2_summary})

    # =========================================================================
    # PHASE 3: Failure Memory (Trap & Re-Approval) + Epistemic Scope + 6-Arm Q
    # =========================================================================
    fm_by = defaultdict(lambda: defaultdict(list))
    scope_records = []
    if p3_dir.exists():
        for root in sorted(p3_dir.iterdir()):
            if not root.is_dir():
                continue
            if root.name.startswith("H8_D_SCOPE"):
                rg_p = root / "GROWTH_WITH_SCOPE/result.json"
                rs_p = root / "STATIC_WITH_REVISION/result.json"
                if rg_p.exists() and rs_p.exists():
                    rg = json.loads(rg_p.read_bytes())
                    rs = json.loads(rs_p.read_bytes())
                    locks_index[f"P3/{root.name}/GROWTH_WITH_SCOPE"] = rg["prediction_locks"]
                    dg = rg["dependency_graph"]
                    ch_g = rg["evaluation"]["scores"]["36"]["selected"]["channels"]
                    ch_s = rs["evaluation"]["scores"]["36"]["selected"]["channels"]
                    scope_records.append({
                        "seed": rg["seed"],
                        "channel_scope": dg["channel_scope"],
                        "channel_abstain": dg["channel_abstain"],
                        "node_scopes": [(n["connected_outputs"], n["scope"]) for n in dg["nodes"]],
                        "growth_ident_ch01_mse": float((ch_g[0] + ch_g[1]) / 2.0),
                        "growth_unident_ch23_mse": float((ch_g[2] + ch_g[3]) / 2.0),
                        "static_ident_ch01_mse": float((ch_s[0] + ch_s[1]) / 2.0),
                        "static_unident_ch23_mse": float((ch_s[2] + ch_s[3]) / 2.0),
                    })
                continue
            for arm_dir in sorted(root.iterdir()):
                rp = arm_dir / "result.json"
                if not rp.exists():
                    continue
                res = json.loads(rp.read_bytes())
                fam, seed, arm = res["family"], res["seed"], res["arm"]
                if arm == "STAGE_C_DISCOVERY":
                    continue
                locks_index[f"P3/{fam}_{seed}/{arm}"] = res["prediction_locks"]
                sc = res["evaluation"]["scores"]["24"]["selected"]
                gs = _gstats(res["evaluation"]["goals"].get("selected", []))
                dg = res.get("dependency_graph") or {}
                if arm.startswith("Q_"):
                    q_summary[fam][arm].append({
                        "seed": seed,
                        "mse_final": sc["mse"],
                        "goal_success": gs["success"],
                        "branch_digest": res.get("branch_checkpoint_sha256"),
                        "query_path_transitions": dg.get("query_path_transitions", []),
                    })
                    continue
                sh_nodes = [n for n in dg.get("nodes", []) if n["kind"] == "SHARED_FACTOR" and n["status"] == "APPROVED"]
                fm_by[fam][arm].append({
                    "seed": seed,
                    "mse_D08": res["evaluation"]["scores"]["8"]["selected"]["mse"],
                    "mse_D16": res["evaluation"]["scores"]["16"]["selected"]["mse"],
                    "mse_D24": sc["mse"],
                    "goal_success": gs["success"],
                    "approved_shared": len(sh_nodes),
                    "reapproved_count": dg.get("failure_memory_reapprovals", 0),
                    "failure_memory_count": dg.get("failure_memory_count", 0),
                })

    fm_summary = {}
    for fam, arms_d in sorted(fm_by.items()):
        fm_summary[fam] = {
            arm: {
                "n": len(arr),
                "mse_D08": float(np.mean([x["mse_D08"] for x in arr])),
                "mse_D16": float(np.mean([x["mse_D16"] for x in arr])),
                "mse_D24": float(np.mean([x["mse_D24"] for x in arr])),
                "goal_success": float(np.mean([x["goal_success"] for x in arr])),
                "approved_shared_rate": float(np.mean([1.0 if x["approved_shared"] > 0 else 0.0 for x in arr])),
                "reapproval_rate": float(np.mean([1.0 if x["reapproved_count"] > 0 else 0.0 for x in arr])),
            }
            for arm, arr in sorted(arms_d.items())
        }
        if "FAILURE_MEMORY_FULL" in arms_d and "FAILURE_MEMORY_BLOCK" in arms_d:
            f_arr = sorted(arms_d["FAILURE_MEMORY_FULL"], key=lambda z: z["seed"])
            b_arr = sorted(arms_d["FAILURE_MEMORY_BLOCK"], key=lambda z: z["seed"])
            s_arr = sorted(arms_d["FAILURE_MEMORY_SHUFFLED"], key=lambda z: z["seed"])
            p_arr = sorted(arms_d["PERMANENT_REJECTION"], key=lambda z: z["seed"])
            r_arr = sorted(arms_d["EXPERIENCE_REPLAY_BASELINE"], key=lambda z: z["seed"])
            fm_summary[fam]["contrasts"] = {
                "FULL_minus_BLOCK_D24": _paired([a["mse_D24"] - b["mse_D24"] for a, b in zip(f_arr, b_arr)]),
                "FULL_minus_SHUFFLED_D24": _paired([a["mse_D24"] - b["mse_D24"] for a, b in zip(f_arr, s_arr)]),
                "FULL_minus_PERMANENT_D24": _paired([a["mse_D24"] - b["mse_D24"] for a, b in zip(f_arr, p_arr)]),
                "FULL_minus_REPLAY_D24": _paired([a["mse_D24"] - b["mse_D24"] for a, b in zip(f_arr, r_arr)]),
            }

    _wjson("FAILURE_MEMORY_AND_REAPPROVAL.json", {"summary": fm_summary, "raw_by_arm": {f: dict(d) for f, d in fm_by.items()}})
    _wjson("EPISTEMIC_SCOPE_AUDIT.json", {"records": scope_records})
    _wjson("QUESTION_ABLATIONS_B_SEALED.json", {f: dict(d) for f, d in q_summary.items()})

    # =========================================================================
    # PHASE 4: Multi-Node Compositional Structure (H8_G_COMP)
    # =========================================================================
    p4_by = defaultdict(list)
    if p4_dir.exists():
        for root in sorted(p4_dir.iterdir()):
            if not root.is_dir():
                continue
            for arm_dir in sorted(root.iterdir()):
                rp = arm_dir / "result.json"
                if not rp.exists():
                    continue
                res = json.loads(rp.read_bytes())
                locks_index[f"P4/{root.name}/{res['arm']}"] = res["prediction_locks"]
                dg = res.get("dependency_graph") or {}
                tmeta = res["evaluation"]["true_metadata"]
                sc = res["evaluation"]["scores"]["36"]["selected"]
                gs = _gstats(res["evaluation"]["goals"].get("selected", []))
                s1, s2 = tmeta["shared_subset"], tmeta["shared_subset_2"]
                learned_sets = sorted([sorted(n["connected_outputs"]) for n in dg.get("nodes", []) if n["kind"] == "SHARED_FACTOR" and n["status"] == "APPROVED"])
                exact_2nodes = (learned_sets == sorted([sorted(s1), sorted(s2)]))
                p4_by[res["arm"]].append({
                    "seed": res["seed"],
                    "mse_C36": sc["mse"],
                    "s1_shifted_mse": float(np.mean([sc["channels"][c] for c in s1])),
                    "s2_invariant_mse": float(np.mean([sc["channels"][c] for c in s2])),
                    "goal_success": gs["success"],
                    "exact_2node_recovery": exact_2nodes,
                    "n_revisions": len(res.get("revision_events", [])),
                    "retention_A_mse": res["evaluation"]["retention"]["A"]["mse"],
                })
    p4_summary = {
        arm: {
            "n": len(arr),
            "mse_C36": float(np.mean([x["mse_C36"] for x in arr])),
            "s1_shifted_mse": float(np.mean([x["s1_shifted_mse"] for x in arr])),
            "s2_invariant_mse": float(np.mean([x["s2_invariant_mse"] for x in arr])),
            "goal_success": float(np.mean([x["goal_success"] for x in arr])),
            "exact_2node_recovery_rate": float(np.mean([1.0 if x["exact_2node_recovery"] else 0.0 for x in arr])),
            "retention_A_mse": float(np.mean([x["retention_A_mse"] for x in arr])),
        }
        for arm, arr in sorted(p4_by.items())
    }
    if "GROWTH_WITH_REVISION" in p4_by and "STATIC_WITH_REVISION" in p4_by:
        g_a = sorted(p4_by["GROWTH_WITH_REVISION"], key=lambda z: z["seed"])
        s_a = sorted(p4_by["STATIC_WITH_REVISION"], key=lambda z: z["seed"])
        p4_summary["GROWTH_WR_minus_STATIC_WR"] = _paired([a["mse_C36"] - b["mse_C36"] for a, b in zip(g_a, s_a)])
    _wjson("COMPOSITIONAL_STRUCTURE_RESULTS.json", {"summary": p4_summary, "raw": dict(p4_by)})

    # Write flat CSV for Phase 1 world metrics & Locks Index
    if p1_rows:
        with (out_dir / "WORLD_METRICS.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(p1_rows[0].keys()))
            w.writeheader()
            w.writerows(p1_rows)
    (out_dir / "PREDICTION_LOCKS").mkdir(exist_ok=True)
    _wjson("PREDICTION_LOCKS/INDEX.json", {"digest": "SHA-256", "verified_cases": len(locks_index), "cases": locks_index})

    # Print crisp console summary across ALL phases!
    print("\n=== PHASE 1: 2x2 GROWTH x REVISION + EQUAL-REVISION RIVALS ===")
    for fam in p1_fams:
        s = p1_arm_summary[fam]
        fx = factorial[fam]
        print(
            f"{fam:17s} | S_NR={s['STATIC_NO_REVISION']['mse_C36']:.4f} S_WR={s['STATIC_WITH_REVISION']['mse_C36']:.4f} "
            f"G_NR={s['GROWTH_NO_REVISION']['mse_C36']:.4f} G_WR={s['GROWTH_WITH_REVISION']['mse_C36']:.4f} "
            f"| LR_WR={s['FIXED_LOWRANK_WITH_REVISION']['mse_C36']:.4f} FC_WR={s['FIXED_CAPACITY_WITH_REVISION']['mse_C36']:.4f} "
            f"RN_WR={s['REPLAY_NEURAL_WITH_REVISION']['mse_C36']:.4f} MoE_WR={s['MOE_WITH_REVISION']['mse_C36']:.4f} "
            f"| GxR={fx['interaction_growth_x_revision']['mean']:+.4f} (G_WR-S_WR={fx['GROWTH_WR_minus_STATIC_WR']['mean']:+.4f}, p={fx['GROWTH_WR_minus_STATIC_WR']['wilcoxon_p']})"
        )

    if p2_summary:
        print("\n=== PHASE 2: LATENT CONCEPT FUTURE VALUE (STAGE D MSE24) ===")
        for dr, dinfo in p2_summary.items():
            c = dinfo.get("contrasts", {})
            print(
                f"{dr:22s} | RETAIN={dinfo['CONCEPT_RETAIN']['mse_D24']:.4f} BLOCK={dinfo['CONCEPT_BLOCK']['mse_D24']:.4f} "
                f"RAND={dinfo['CONCEPT_RANDOM']['mse_D24']:.4f} RESTORE={dinfo['CONCEPT_RESTORE']['mse_D24']:.4f} "
                f"| RET-BLK={c.get('RETAIN_minus_BLOCK_D24', {}).get('mean', 0):+.4f} (p={c.get('RETAIN_minus_BLOCK_D24', {}).get('wilcoxon_p')})"
            )

    if fm_summary:
        print("\n=== PHASE 3a: FAILURE MEMORY (TRAP & RE-APPROVAL) ===")
        for fam, finfo in fm_summary.items():
            print(f"  {fam}:")
            for arm in ("FAILURE_MEMORY_FULL", "FAILURE_MEMORY_BLOCK", "FAILURE_MEMORY_SHUFFLED", "PERMANENT_REJECTION", "EXPERIENCE_REPLAY_BASELINE"):
                if arm in finfo:
                    a = finfo[arm]
                    print(f"    {arm:28s}: D24={a['mse_D24']:.4f} goal={a['goal_success']*100:4.1f}% sh_rate={a['approved_shared_rate']*100:5.1f}% reapp={a['reapproval_rate']*100:5.1f}%")

    if scope_records:
        print("\n=== PHASE 3b: EPISTEMIC SCOPE (H8_D_SCOPE) ===")
        id_ok = sum(1 for r in scope_records if r["channel_scope"][:2] == ["PREDICTIVE_IN_TARGET", "PREDICTIVE_IN_TARGET"])
        un_ok = sum(1 for r in scope_records if r["channel_scope"][2:] == ["TARGET_UNIDENTIFIABLE", "TARGET_UNIDENTIFIABLE"])
        print(f"  n={len(scope_records)} | ident_ch01_exact={id_ok}/{len(scope_records)} unident_ch23_exact={un_ok}/{len(scope_records)} | ch01_mse={np.mean([r['growth_ident_ch01_mse'] for r in scope_records]):.4f} vs static={np.mean([r['static_ident_ch01_mse'] for r in scope_records]):.4f}")

    if p4_summary:
        print("\n=== PHASE 4: COMPOSITIONAL 2-SHARED-FACTOR (H8_G_COMP) ===")
        for arm in ("GROWTH_WITH_REVISION", "GROWTH_NO_REVISION", "STATIC_WITH_REVISION", "STATIC_NO_REVISION"):
            if arm in p4_summary:
                a = p4_summary[arm]
                print(f"  {arm:22s}: C36={a['mse_C36']:.4f} s1_sh={a['s1_shifted_mse']:.4f} s2_inv={a['s2_invariant_mse']:.4f} 2node={a['exact_2node_recovery_rate']*100:5.1f}% retA={a['retention_A_mse']:.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out_dir", type=Path)
    p.add_argument("--p1", type=Path, default=Path("_runs/phase1_v1"))
    p.add_argument("--p2", type=Path, default=Path("_runs/phase2_v1"))
    p.add_argument("--p3", type=Path, default=Path("_runs/phase3_v1"))
    p.add_argument("--p4", type=Path, default=Path("_runs/phase4_v1"))
    a = p.parse_args()
    analyze_all(a.out_dir, a.p1, a.p2, a.p3, a.p4)


if __name__ == "__main__":
    main()
