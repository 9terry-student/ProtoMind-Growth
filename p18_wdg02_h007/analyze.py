"""H007 / WDG-02 comprehensive analyzer generating all Section 14 required artifacts."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def _goal_stats(goals):
    if not goals:
        return {"success": None, "regret": None, "actions": None, "oracle_success": None, "greedy_oracle_success": None}
    return {
        "success": float(np.mean([1.0 if g["success"] else 0.0 for g in goals])),
        "regret": float(np.mean([g["oracle_return"] - g["gain"] for g in goals])),
        "actions": float(np.mean([g["actions"] for g in goals])),
        "oracle_success": float(np.mean([1.0 if g["oracle_success"] else 0.0 for g in goals])),
        "greedy_oracle_success": float(np.mean([1.0 if g["greedy_oracle_success"] else 0.0 for g in goals])),
    }


def _paired(diffs):
    arr = np.asarray(diffs, dtype=float)
    n = len(arr)
    pos = int(np.sum(arr > 1e-12))
    neg = int(np.sum(arr < -1e-12))
    p = None
    if n >= 5 and (pos + neg) > 0:
        try:
            p = float(wilcoxon(arr, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            p = None
    return {
        "n": n,
        "mean": float(np.mean(arr)) if n else None,
        "sd": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "neg_wins": neg,
        "pos_losses": pos,
        "wilcoxon_p": p,
    }


def analyze_dirs(run_dirs, out_dir: Path):
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    proto = json.loads((Path(__file__).resolve().parent / "H007_PROTOCOL.json").read_bytes())
    active_roots = {(fam, int(s)) for fam, arr in proto["dev_roots"].items() for s in arr}

    rows = []
    quarantined_worlds = defaultdict(dict)
    by_fam_root = defaultdict(dict)
    growth_trace_lines = []
    q_trace_lines = []
    dep_graphs = {}
    causal_ablations = []
    false_growth = []
    revision_retention = []
    locks_index = {}
    q_ablation_summary = defaultdict(lambda: defaultdict(list))

    for rdir in run_dirs:
        rdir = Path(rdir).resolve()
        for root_dir in sorted(rdir.iterdir()):
            if not root_dir.is_dir():
                continue
            for arm_dir in sorted(root_dir.iterdir()):
                rp = arm_dir / "result.json"
                if not rp.exists():
                    continue
                res = json.loads(rp.read_bytes())
                fam = res["family"]
                seed = res["seed"]
                arm = res["arm"]
                ev = res["evaluation"]
                scores = ev["scores"]
                c_fin = "36"
                gs = _goal_stats(ev["goals"].get("selected", []))
                if (fam, int(seed)) not in active_roots:
                    quarantined_worlds[f"{fam}_{seed}"][arm] = {
                        "mse_C36": scores[c_fin]["selected"]["mse"],
                        "goal_success": gs["success"],
                        "source_dir": str(rdir.name),
                    }
                    continue
                gs_greedy = _goal_stats(ev["goals"].get("greedy_1step", []))
                ret = ev.get("retention", {})
                rc = res["resource"]
                dg = res.get("dependency_graph") or {}
                tmeta = ev.get("true_metadata") or {}

                locks_index[f"{fam}_{seed}/{arm}"] = res["prediction_locks"]

                if arm.startswith("Q_"):
                    probes = ev.get("probes", {})
                    p_struct = float(np.mean([v["struct_sq_err"] for v in probes.values()])) if probes else None
                    p_static = float(np.mean([v["static_sq_err"] for v in probes.values()])) if probes else None
                    p_dis = float(np.mean([v["pred_disagreement"] for v in probes.values()])) if probes else None
                    q_ablation_summary[fam][arm].append({
                        "seed": seed,
                        "mse_C36": scores[c_fin]["selected"]["mse"],
                        "mse_C24": scores["24"]["selected"]["mse"],
                        "goal_success": gs["success"],
                        "probe_struct_err": p_struct,
                        "probe_static_err": p_static,
                        "probe_disagreement": p_dis,
                    })
                    for qt in res.get("question_trace", []):
                        q_trace_lines.append(qt)
                    continue

                nodes = dg.get("nodes", [])
                approved_gates = [nd for nd in nodes if nd["kind"] == "REGIME_GATE" and nd["status"] == "APPROVED"]
                approved_shared = [nd for nd in nodes if nd["kind"] == "SHARED_FACTOR" and nd["status"] == "APPROVED"]
                retracted_shared = [nd for nd in nodes if nd["kind"] == "SHARED_FACTOR" and nd["status"].startswith("RETRACTED")]

                rec = {
                    "family": fam,
                    "seed": seed,
                    "arm": arm,
                    "mse_C00": scores["0"]["selected"]["mse"],
                    "mse_C12": scores["12"]["selected"]["mse"],
                    "mse_C24": scores["24"]["selected"]["mse"],
                    "mse_C36": scores[c_fin]["selected"]["mse"],
                    "ch0_mse": scores[c_fin]["selected"]["channels"][0],
                    "ch1_mse": scores[c_fin]["selected"]["channels"][1],
                    "ch2_mse": scores[c_fin]["selected"]["channels"][2],
                    "ch3_mse": scores[c_fin]["selected"]["channels"][3],
                    "goal_success": gs["success"],
                    "goal_regret": gs["regret"],
                    "goal_actions": gs["actions"],
                    "greedy_goal_success": gs_greedy["success"],
                    "oracle_3step_goal_success": gs["oracle_success"],
                    "oracle_1step_greedy_goal_success": gs["greedy_oracle_success"],
                    "retention_A_mse": ret["A"]["mse"] if "A" in ret else None,
                    "retention_B_mse": ret["B"]["mse"] if "B" in ret else None,
                    "n_approved_gates": len(approved_gates),
                    "n_approved_shared": len(approved_shared),
                    "n_retracted_shared": len(retracted_shared),
                    "n_revisions": len(res.get("revision_events", [])),
                    "use_transferred_struct": dg.get("use_transferred_struct"),
                    "abstain_count": sum(1 for b in dg.get("channel_abstain", []) if b),
                    "param_count": rc["param_count"],
                    "replay_buffer_rows": rc["replay_buffer_rows"],
                    "learner_cpu_s": rc["learner_cpu_seconds"],
                    "total_cpu_s": rc["total_cpu_seconds"],
                    "peak_rss_mb": rc["peak_rss_mb"],
                    "cond_subtype": tmeta.get("cond_subtype"),
                    "shift_mode": tmeta.get("shift_mode"),
                    "shift_step": tmeta.get("shift_step"),
                }
                rows.append(rec)
                by_fam_root[(fam, seed)][arm] = rec

                if arm == "GROWTH_FULL":
                    for gt in res.get("growth_trace", []):
                        growth_trace_lines.append({"family": fam, "seed": seed, "arm": arm, **gt})
                    for qt in res.get("question_trace", []):
                        q_trace_lines.append(qt)
                    dep_graphs[f"{fam}_{seed}"] = {
                        "true_metadata": tmeta,
                        "learned_graph": dg,
                        "revision_events": res.get("revision_events", []),
                        "oracle_structure": res.get("oracle_structure"),
                    }

                    # Causal structure ablations (Section 8)
                    c_views = scores[c_fin]
                    base_m = c_views["selected"]["mse"]
                    base_g = gs["success"]
                    ab_dict = {}
                    for ab in ("REMOVE_NODE", "RANDOM_NODE", "SEVER_SPECIFIC_EDGE", "SEVER_UNRELATED_EDGE", "PERTURB_SEMANTICS", "RESTORE_ORIGINAL"):
                        if ab in c_views:
                            gv = _goal_stats(ev["goals"].get(f"ablate_{ab}", [])) if f"ablate_{ab}" in ev["goals"] else None
                            ab_dict[ab] = {
                                "mse": c_views[ab]["mse"],
                                "mse_delta": c_views[ab]["mse"] - base_m,
                                "ch_delta": [c_views[ab]["channels"][c] - c_views["selected"]["channels"][c] for c in range(4)],
                                "goal_success_delta": (gv["success"] - base_g) if gv and gv["success"] is not None else None,
                            }
                    causal_ablations.append({
                        "family": fam,
                        "seed": seed,
                        "n_approved_gates": len(approved_gates),
                        "n_approved_shared": len(approved_shared),
                        "ablations": ab_dict,
                    })

                    # False growth & false unification audit (W5_C, W5_D, W5_F)
                    if fam in ("W5_C", "W5_D", "W5_F"):
                        false_growth.append({
                            "family": fam,
                            "seed": seed,
                            "n_approved_gates": len(approved_gates),
                            "n_approved_shared": len(approved_shared),
                            "n_retracted_shared": len(retracted_shared),
                            "n_revisions": len(res.get("revision_events", [])),
                            "channel_abstain": dg.get("channel_abstain", []),
                            "channel_uncertainty": dg.get("channel_uncertainty", []),
                            "ch_mses": scores[c_fin]["selected"]["channels"],
                            "growth_decisions": [g.get("decision") for g in res.get("growth_trace", [])],
                        })

                    # Revision & retention results (W5_E, W5_F, plus W5_B shared-subset match)
                    if fam in ("W5_B", "W5_E", "W5_F"):
                        learned_conn = approved_shared[0]["connected_outputs"] if approved_shared else []
                        true_sub = tmeta.get("shared_subset", [])
                        exact_set = (sorted(learned_conn) == sorted(true_sub)) if true_sub else None
                        revision_retention.append({
                            "family": fam,
                            "seed": seed,
                            "shift_mode": tmeta.get("shift_mode"),
                            "shift_step": tmeta.get("shift_step"),
                            "true_shared_subset": true_sub,
                            "true_indep_output": tmeta.get("indep_output"),
                            "private_shift_out": tmeta.get("private_shift_out"),
                            "learned_shared_outputs": learned_conn,
                            "shared_subset_exact_match": exact_set,
                            "revision_events": res.get("revision_events", []),
                            "mse_C36": scores[c_fin]["selected"]["mse"],
                            "ch_mses": scores[c_fin]["selected"]["channels"],
                            "retention_A_mse": ret["A"]["mse"] if "A" in ret else None,
                            "retention_B_mse": ret["B"]["mse"] if "B" in ret else None,
                        })

    # Write CSV
    if rows:
        with (out_dir / "WORLD_METRICS.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    def _wjson(name, obj):
        (out_dir / name).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Summary & paired contrasts
    families = sorted({f for f, _ in by_fam_root})
    summary = {}
    paired_contrasts = {}
    for fam in families:
        summary[fam] = {}
        seeds = sorted([s for f, s in by_fam_root if f == fam])
        arms = sorted({a for s in seeds for a in by_fam_root[(fam, s)]})
        for arm in arms:
            recs = [by_fam_root[(fam, s)][arm] for s in seeds if arm in by_fam_root[(fam, s)]]
            def _m(k):
                vs = [r[k] for r in recs if r[k] is not None]
                return float(np.mean(vs)) if vs else None
            summary[fam][arm] = {
                "n": len(recs),
                "mse_C12": _m("mse_C12"),
                "mse_C24": _m("mse_C24"),
                "mse_C36": _m("mse_C36"),
                "goal_success": _m("goal_success"),
                "greedy_goal_success": _m("greedy_goal_success"),
                "oracle_3step_goal": _m("oracle_3step_goal_success"),
                "oracle_1step_greedy_goal": _m("oracle_1step_greedy_goal_success"),
                "goal_regret": _m("goal_regret"),
                "retention_A_mse": _m("retention_A_mse"),
                "retention_B_mse": _m("retention_B_mse"),
                "n_approved_gates": _m("n_approved_gates"),
                "n_approved_shared": _m("n_approved_shared"),
                "n_revisions": _m("n_revisions"),
                "abstain_count": _m("abstain_count"),
                "param_count": _m("param_count"),
                "total_cpu_s": _m("total_cpu_s"),
            }
        paired_contrasts[fam] = {}
        for rival in arms:
            if rival == "GROWTH_FULL":
                continue
            ps = [(by_fam_root[(fam, s)]["GROWTH_FULL"], by_fam_root[(fam, s)][rival])
                  for s in seeds if "GROWTH_FULL" in by_fam_root[(fam, s)] and rival in by_fam_root[(fam, s)]]
            paired_contrasts[fam][rival] = {
                "mse_C36_diff": _paired([a["mse_C36"] - b["mse_C36"] for a, b in ps]),
                "goal_success_diff": _paired([a["goal_success"] - b["goal_success"] for a, b in ps]),
            }

    _wjson("KNOWLEDGE_DEPENDENCY_GRAPH.json", dep_graphs)
    _wjson("STRUCTURE_CAUSAL_ABLATIONS.json", {"records": causal_ablations})
    _wjson("FALSE_GROWTH_AND_UNIFICATION.json", {"records": false_growth})
    _wjson("REVISION_AND_RETENTION_RESULTS.json", {"records": revision_retention})
    _wjson("H007_SUMMARY_AND_CONTRASTS.json", {
        "family_arm_summary": summary,
        "paired_growth_minus_rival": paired_contrasts,
        "question_ablations": {f: dict(d) for f, d in q_ablation_summary.items()},
        "quarantined_worlds": dict(quarantined_worlds),
    })
    (out_dir / "PREDICTION_LOCKS").mkdir(exist_ok=True)
    _wjson("PREDICTION_LOCKS/INDEX.json", {"digest": "SHA-256", "verified_cases": len(locks_index), "cases": locks_index})

    with (out_dir / "STRUCTURE_GROWTH_TRACE.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for ln in growth_trace_lines:
            f.write(json.dumps(ln, sort_keys=True) + "\n")
    with (out_dir / "QUESTION_TO_DISCOVERY_TRACE.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for ln in q_trace_lines:
            f.write(json.dumps(ln, sort_keys=True) + "\n")

    print("\n=== H007 / WDG-02 SUMMARY ===")
    for fam in families:
        s = summary[fam]
        gf = s["GROWTH_FULL"]
        gb = s["GROWTH_BLOCK"]
        gr = s["GROWTH_RANDOM"]
        fc = s["FIXED_CAPACITY_MATCH"]
        hs = s["H006_STATIC"]
        moe = s["MIXTURE_OF_EXPERTS"]
        pnn = s["PRETRAINED_NEURAL"]
        rnn = s["REPLAY_NEURAL"]
        ni = s["NONINTEGRATING"]
        print(
            f"{fam:5s} | GF={gf['mse_C36']:.4f}({gf['goal_success']*100:4.1f}%) "
            f"GB={gb['mse_C36']:.4f}({gb['goal_success']*100:4.1f}%) "
            f"GR={gr['mse_C36']:.4f} FC={fc['mse_C36']:.4f} ST={hs['mse_C36']:.4f} "
            f"MoE={moe['mse_C36']:.4f}({moe['goal_success']*100:4.1f}%) "
            f"PNN={pnn['mse_C36']:.4f} RNN={rnn['mse_C36']:.4f} NI={ni['mse_C36']:.4f} "
            f"| gate={gf['n_approved_gates']:.2f} sh={gf['n_approved_shared']:.2f} rev={gf['n_revisions']:.2f} abs={gf['abstain_count']:.2f} "
            f"| Orc3={gf['oracle_3step_goal']*100:4.1f}% vs Grd1={gf['oracle_1step_greedy_goal']*100:4.1f}%"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out_dir", type=Path)
    p.add_argument("run_dirs", type=Path, nargs="+")
    a = p.parse_args()
    analyze_dirs(a.run_dirs, a.out_dir)


if __name__ == "__main__":
    main()
