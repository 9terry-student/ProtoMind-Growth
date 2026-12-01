"""Deterministic unified analyzer for FOUNDATION-014 Track N (NOUS-HFC-N).

Reads ONLY raw JSON outputs & CPU_LEDGER.jsonl produced by approved Stage 1 & Stage 2 runs,
computes paired 7-arm statistics (Arm0..Arm6 on identical 10 roots), audits Exp A-F independently,
checks Exp E compensation realism, and saves F014_TRACK_N_FINAL_ANALYSIS.json.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import t as t_dist

RES = Path(__file__).resolve().parents[2] / "results"


def gmean_ci(ratios: list[float]) -> dict:
    arr = np.maximum(np.asarray(ratios, dtype=float), 1e-12)
    lr = np.log(arr)
    mu = float(np.mean(lr))
    sd = float(np.std(lr, ddof=1)) if len(lr) > 1 else 0.0
    se = sd / math.sqrt(max(len(lr), 1))
    crit = float(t_dist.ppf(0.975, max(len(lr) - 1, 1))) if len(lr) > 1 else 1.96
    return dict(
        gmean=round(float(math.exp(mu)), 4),
        ci95=[round(float(math.exp(mu - crit * se)), 4), round(float(math.exp(mu + crit * se)), 4)],
        median=round(float(np.median(arr)), 4),
        wins_lt_1=int(np.sum(arr < 1.0)),
        n=int(len(arr)),
    )


def main() -> None:
    ad = json.loads((RES / "exp_a_d_stage1.json").read_text(encoding="utf-8"))
    rem3 = json.loads((RES / "exp_d_stage2_rem3.json").read_text(encoding="utf-8"))
    exp_e = json.loads((RES / "exp_e_stage1.json").read_text(encoding="utf-8"))
    exp_b = json.loads((RES / "exp_b_stage2.json").read_text(encoding="utf-8"))
    exp_c = json.loads((RES / "exp_c_stage2.json").read_text(encoding="utf-8"))
    exp_f = json.loads((RES / "exp_f_stage2.json").read_text(encoding="utf-8"))
    gprobe = json.loads((RES / "f014_track_n_gprobe.json").read_text(encoding="utf-8"))

    # 1. Audit CPU_LEDGER.jsonl completely (including failed/smoke runs!)
    ledger_rows = [json.loads(ln) for ln in (RES / "CPU_LEDGER.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    total_cpu_s = sum(float(r["cpu_seconds"]) for r in ledger_rows)
    stage1_events = {"G_PROBE", "STAGE1_EXP_AD", "STAGE1_EXP_E"}
    # Note: smoke tests logged stage2 events too; separate exact valid vs overhead!
    by_event = {}
    for r in ledger_rows:
        ev = r["event"]
        by_event.setdefault(ev, []).append(float(r["cpu_seconds"]))
    ledger_audit = dict(
        n_entries=len(ledger_rows),
        total_cpu_seconds=round(total_cpu_s, 3),
        total_cpu_hours=round(total_cpu_s / 3600.0, 5),
        within_5p0h_cap=bool(total_cpu_s / 3600.0 <= 5.0),
        entries=[dict(ts=r["ts"], event=r["event"], cpu_s=r["cpu_seconds"], cpu_h=r["cpu_hours"], meta=r.get("meta", {})) for r in ledger_rows],
    )

    # 2. Combined Paired 7-Arm Table (Compositional & Negative Control on EXACT same 10 roots!)
    all_arms = ("arm0_fresh", "arm1_pass_jepa", "arm2_act_jepa", "arm3_moe", "arm4_qjepa_2f", "arm5_naive_fl", "arm6_hfc_n")

    def combine_7arm(s1_rows: list[dict], s2_rows: list[dict]) -> dict:
        by_r1 = {r["root"]: r for r in s1_rows}
        by_r2 = {r["root"]: r for r in s2_rows}
        common = sorted(set(by_r1) & set(by_r2))
        merged = []
        for root in common:
            r1, r2 = by_r1[root], by_r2[root]
            m = dict(root=root, nmse={}, exec_flops={}, theo_flops={}, cpu_s={}, params={}, active_params={}, memory_kb={})
            for k in ("nmse", "exec_flops", "theo_flops", "cpu_s", "params", "active_params", "memory_kb"):
                m[k].update(r1[k])
                m[k].update(r2[k])
            merged.append(m)

        table = {}
        for a in all_arms:
            vals = [m["nmse"][a] for m in merged]
            table[a] = dict(
                mean_nmse=round(float(np.mean(vals)), 4),
                median_nmse=round(float(np.median(vals)), 4),
                std_nmse=round(float(np.std(vals, ddof=1)), 4),
                mean_exec_gflops=round(float(np.mean([m["exec_flops"][a] for m in merged])) / 1e9, 3),
                mean_theo_gflops=round(float(np.mean([m["theo_flops"][a] for m in merged])) / 1e9, 3),
                mean_cpu_s=round(float(np.mean([m["cpu_s"][a] for m in merged])), 2),
                mean_params=round(float(np.mean([m["params"][a] for m in merged])), 1),
                mean_active_params=round(float(np.mean([m["active_params"][a] for m in merged])), 1),
                mean_memory_kb=round(float(np.mean([m["memory_kb"][a] for m in merged])), 2),
            )
        paired_arm6_vs = {
            other: gmean_ci([m["nmse"]["arm6_hfc_n"] / max(m["nmse"][other], 1e-12) for m in merged])
            for other in all_arms if other != "arm6_hfc_n"
        }
        return dict(n_roots=len(common), roots=common, arm_table=table, paired_arm6_vs=paired_arm6_vs)

    comp_7 = combine_7arm(ad["per_root_compositional"], rem3["per_root_compositional"])
    neg_7 = combine_7arm(ad["per_root_negative_control"], rem3["per_root_negative_control"])

    # Inspect Arm6 promoted kinds & search/val FLOPs in Exp A/D
    comp_search_gflops = float(np.mean([r["arm6_details"]["search_val_flops"] for r in ad["per_root_compositional"]])) / 1e9
    kind_counts_comp = {}
    for r in ad["per_root_compositional"]:
        for k in r["arm6_details"]["promoted_kinds"]:
            kind_counts_comp[k] = kind_counts_comp.get(k, 0) + 1
    kind_counts_neg = {}
    for r in ad["per_root_negative_control"]:
        for k in r["arm6_details"]["promoted_kinds"]:
            kind_counts_neg[k] = kind_counts_neg.get(k, 0) + 1

    # 3. Inspect Exp E raw numbers carefully (check whether nmse_before_evict was truly compensated vs blown up!)
    e_rows = exp_e["per_root"]
    exp_e_audit = dict(
        n_roots=len(e_rows),
        poison_usage_std_mean=round(float(np.mean([r["poison_usage_std"] for r in e_rows])), 3),
        repr_usage_std_mean=round(float(np.mean([r["repr_usage_std"] for r in e_rows])), 3),
        nmse_before_evict_median=round(float(np.median([r["nmse_before_evict"] for r in e_rows])), 3),
        nmse_before_evict_min=round(float(np.min([r["nmse_before_evict"] for r in e_rows])), 3),
        nmse_before_evict_max=round(float(np.max([r["nmse_before_evict"] for r in e_rows])), 3),
        nmse_after_evict_median=round(float(np.median([r["nmse_after_evict_recal"] for r in e_rows])), 4),
        nmse_after_evict_mean=round(float(np.mean([r["nmse_after_evict_recal"] for r in e_rows])), 4),
        cf_scores_mean={
            cid: round(float(np.mean([r["cf_scores"][cid] for r in e_rows])), 2)
            for cid in ("cell_repr_0", "cell_state_0", "cell_bilin_0", "cell_latch_0")
        },
        false_evictions_non_poison=int(sum(len([c for c in r["evicted_ids"] if c != "cell_bilin_0"]) for r in e_rows)),
        poison_eviction_rate=exp_e["poison_eviction_rate"],
        encoder_drift_before_mean=round(float(np.mean([r["encoder_grad_drift_err_before_reanchor"] for r in e_rows])), 4),
        encoder_drift_after_mean=round(float(np.mean([r["encoder_grad_drift_err_after_reanchor"] for r in e_rows])), 4),
        encoder_drift_reanchor_ratio=exp_e["encoder_drift_reanchor_ratio"],
    )

    # 4. Inspect Exp B & Exp C raw values
    b_rows = exp_b["per_root"]
    exp_b_audit = dict(
        n_roots=len(b_rows),
        mean_true_parents_admitted=exp_b["mean_true_parents_admitted"],
        poison_peer_rejection_rate=exp_b["poison_peer_rejection_rate"],
        mean_ff_nmse={
            k: round(float(np.mean([r["ff_nmse"][k] for r in b_rows])), 4)
            for k in ("external_concat", "unified_fem_comp", "fresh_16d", "isolated_viewA")
        },
        mean_parent_pretrain_gflops=round(exp_b["mean_parent_pretrain_flops"] / 1e9, 3),
        mean_child_fem_adapt_gflops=round(exp_b["mean_child_fem_adapt_flops"] / 1e9, 4),
        mean_comm_bytes=exp_b["mean_comm_bytes"],
        ff_unified_fem_vs_fresh=exp_b["ff_unified_fem_vs_fresh"],
        ff_unified_fem_vs_isolated=exp_b["ff_unified_fem_vs_isolated"],
        ff_external_concat_vs_fresh=exp_b["ff_external_concat_vs_fresh"],
        ff_unified_fem_vs_external_concat=exp_b["ff_unified_fem_vs_external_concat"],
    )

    c_rows = exp_c["per_root"]
    exp_c_audit = dict(
        n_roots=len(c_rows),
        mean_nmse={
            k: round(float(np.mean([r[k]["nmse"] for r in c_rows])), 4)
            for k in ("no_know_jepa", "know_bidir", "rand_know_bidir", "poison_guarded", "poison_unguarded")
        },
        median_nmse={
            k: round(float(np.median([r[k]["nmse"] for r in c_rows])), 4)
            for k in ("no_know_jepa", "know_bidir", "rand_know_bidir", "poison_guarded", "poison_unguarded")
        },
        mean_passive_r2={k: round(v, 5) for k, v in exp_c["mean_passive_r2"].items()},
        mean_distractor_r2={
            k: round(float(np.mean([r[k]["distractor_r2"] for r in c_rows])), 5)
            for k in ("no_know_jepa", "know_bidir", "rand_know_bidir", "poison_guarded", "poison_unguarded")
        },
        good_know_gate_pass_rate=exp_c["good_know_gate_pass_rate"],
        poison_pre_jepa_caught_rate=exp_c["poison_pre_jepa_caught_rate"],
        mean_bidir_grad_norm=round(exp_c["mean_bidir_grad_norm"], 4),
        know_bidir_vs_no_know=exp_c["know_bidir_vs_no_know"],
        know_bidir_vs_rand_know=exp_c["know_bidir_vs_rand_know"],
        rand_know_vs_no_know=exp_c["rand_know_vs_no_know"],
        poison_guarded_vs_no_know=exp_c["poison_guarded_vs_no_know"],
        poison_guarded_vs_unguarded=exp_c["poison_guarded_vs_unguarded"],
    )

    # 5. Inspect Exp F raw values (including creation/search FLOPs & returning-regime comparison!)
    f_open = exp_f["per_root_open"]
    f_fixed = exp_f["per_root_fixed"]
    exp_f_audit = dict(
        open_ended_8life=dict(
            n_roots=len(f_open),
            mean_gmean_nmse={k: round(float(np.mean([r["gmean_nmse"][k] for r in f_open])), 4) for k in ("arm2", "arm3_moe", "arm6_hfc")},
            hfc_vs_arm3_moe=exp_f["open_ended_8life_summary"]["hfc_vs_arm3_moe"],
            hfc_vs_arm2_jepa=exp_f["open_ended_8life_summary"]["hfc_vs_arm2_jepa"],
            mean_level4_spawns=exp_f["open_ended_8life_summary"]["mean_level4_spawns"],
            mean_reactivations=exp_f["open_ended_8life_summary"]["mean_reactivations"],
            mean_final_live=exp_f["open_ended_8life_summary"]["mean_final_live_cells"],
            mean_final_historical=round(float(np.mean([r["hfc_final_historical"] for r in f_open])), 2),
            mean_total_gflops={k: round(v / 1e9, 3) for k, v in exp_f["open_ended_8life_summary"]["mean_total_flops"].items()},
            mean_creation_search_gflops=round(float(np.mean([r["hfc_creation_search_flops"] for r in f_open])) / 1e9, 3),
            per_life_mean_hfc=[round(x, 3) for x in exp_f["open_ended_8life_summary"]["per_life_mean_hfc"]],
            per_life_mean_moe=[round(x, 3) for x in exp_f["open_ended_8life_summary"]["per_life_mean_moe"]],
        ),
        fixed_world_6life=dict(
            n_roots=len(f_fixed),
            mean_gmean_nmse={k: round(float(np.mean([r["gmean_nmse"][k] for r in f_fixed])), 4) for k in ("arm2", "arm3_moe", "arm6_hfc")},
            hfc_vs_arm3_moe=exp_f["fixed_world_6life_summary"]["hfc_vs_arm3_moe"],
            hfc_vs_arm2_jepa=exp_f["fixed_world_6life_summary"]["hfc_vs_arm2_jepa"],
            mean_level4_spawns=exp_f["fixed_world_6life_summary"]["mean_level4_spawns"],
            mean_reactivations=exp_f["fixed_world_6life_summary"]["mean_reactivations"],
            mean_final_live=exp_f["fixed_world_6life_summary"]["mean_final_live_cells"],
            mean_final_historical=round(float(np.mean([r["hfc_final_historical"] for r in f_fixed])), 2),
            mean_total_gflops={k: round(v / 1e9, 3) for k, v in exp_f["fixed_world_6life_summary"]["mean_total_flops"].items()},
            mean_creation_search_gflops=round(float(np.mean([r["hfc_creation_search_flops"] for r in f_fixed])) / 1e9, 3),
            per_life_mean_hfc=[round(x, 3) for x in exp_f["fixed_world_6life_summary"]["per_life_mean_hfc"]],
            per_life_mean_moe=[round(x, 3) for x in exp_f["fixed_world_6life_summary"]["per_life_mean_moe"]],
        ),
    )

    out = dict(
        ledger_audit=ledger_audit,
        gprobe=gprobe,
        exp_a_d_compositional_7arm=comp_7,
        exp_a_d_negctrl_7arm=neg_7,
        arm6_repr_and_cells=dict(
            comp_search_val_gflops=round(comp_search_gflops, 4),
            comp_promoted_kinds_across_10roots=kind_counts_comp,
            neg_promoted_kinds_across_10roots=kind_counts_neg,
            comp_hfc_repr_r2=ad["compositional_summary"]["hfc_repr_r2_mean"],
            comp_arm2_repr_r2=ad["compositional_summary"]["arm2_repr_r2_mean"],
            comp_arm1_repr_r2=rem3["arm1_passive_repr_r2_comp"],
            neg_hfc_repr_r2=ad["negative_control_summary"]["hfc_repr_r2_mean"],
            neg_arm2_repr_r2=ad["negative_control_summary"]["arm2_repr_r2_mean"],
            comp_bidir_grad_norm_mean=round(ad["compositional_summary"]["hfc_bidir_grad_norm_mean"], 4),
            neg_bidir_grad_norm_mean=round(ad["negative_control_summary"]["hfc_bidir_grad_norm_mean"], 4),
        ),
        exp_b_audit=exp_b_audit,
        exp_c_audit=exp_c_audit,
        exp_e_audit=exp_e_audit,
        exp_f_audit=exp_f_audit,
    )
    (RES / "F014_TRACK_N_FINAL_ANALYSIS.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
