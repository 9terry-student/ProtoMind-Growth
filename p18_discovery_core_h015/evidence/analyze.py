"""Read-only cryptographic verification, paired world statistics, and artifact builder for P18 H015."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import wilcoxon


def read(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def canon(v) -> bytes:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha(v: bytes) -> str:
    return hashlib.sha256(v).hexdigest()


def out_json(p: Path, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def pair_stats(d, rng, label="", ids=None):
    d = np.asarray(d, dtype=float)
    draws = rng.choice(d, (6000, len(d)), replace=True).mean(1)
    sig = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    return {
        "name": label,
        "n": int(len(d)),
        "delta": float(d.mean()),
        "median": float(np.median(d)),
        "std": sig,
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "wilcoxon": float(wilcoxon(d).pvalue) if np.any(np.abs(d) > 1e-12) else 1.0,
        "negative": int((d < -1e-12).sum()),
        "positive": int((d > 1e-12).sum()),
        "ties": int((np.abs(d) <= 1e-12).sum()),
        "d_z": float(d.mean() / sig) if sig > 0 else None,
        "per_root": dict(zip(ids, d.tolist())) if ids is not None else None,
    }


def holm(results: list) -> list:
    cur = 0.0
    for i, x in enumerate(sorted(results, key=lambda r: r["wilcoxon"])):
        cur = max(cur, min(1.0, (len(results) - i) * x["wilcoxon"]))
        x["holm"] = cur
    return results


def validate_phase(raw: Path, phase: str):
    p = raw / phase
    comp = read(p / "COMPLETE.json")
    worlds = {}
    locks = Counter()
    for name in comp["worlds"]:
        rec = read(p / name)
        assert rec["fingerprint"] == comp["fingerprint"]
        fs = p / rec["attempt"]
        for rel, h in rec["files"].items():
            assert sha((fs / rel).read_bytes()) == h, f"Hash mismatch {phase}/{name}/{rel}"
        latest = None
        for ln in (fs / "EXCHANGE.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(ln)
            ev, d = row["event"], row["data"]
            locks[ev] += 1
            if ev in ("lock", "request"):
                assert latest is None
                req = d["request"]
                assert sha(canon(req)) == d["sha256"]
                latest = (d["seq"], req["op"])
                if ev == "lock":
                    locks[req["op"]] += 1
            elif ev == "response":
                assert latest is not None and d["seq"] == latest[0] and d["response"]["ok"]
                latest = None
        assert latest is None
        worlds[rec["seed"]] = rec
    return worlds, dict(locks), comp["fingerprint"], comp["wall_s"]


def main(raw: Path, pkg: Path):
    phases = ["diagnostic", "phase1", "phase2", "phase3", "aux_scope"]
    loaded, lock_sum, wall_sum = {}, {}, {}
    fps = set()
    for ph in phases:
        w, lk, fp, ws = validate_phase(raw, ph)
        loaded[ph], lock_sum[ph], wall_sum[ph] = w, lk, ws
        fps.add(fp)
    assert len(fps) == 1, f"Fingerprint mismatch across phases: {fps}"
    frozen_fp = next(iter(fps))

    p1, p2, p3, aux = loaded["phase1"], loaded["phase2"], loaded["phase3"], loaded["aux_scope"]
    ids_t = sorted(p1.keys())
    assert ids_t == sorted(p2.keys())
    fams_t = sorted({p1[i]["family"] for i in ids_t})
    ids_t25 = [i for i in ids_t if p1[i]["family"] in ("T2_DELAYED_EFFECT", "T3_HYSTERESIS_PATH", "T4_PARTIAL_OBS_DYN", "T5_SWITCHING_OSCILLATOR")]
    ids_t1 = [i for i in ids_t if p1[i]["family"] == "T1_MARKOV_NULL"]
    ids_t6 = [i for i in ids_t if p1[i]["family"] == "T6_UNIDENTIFIABLE_LATENT"]
    rng = np.random.default_rng(151515)

    # --- Phase 1: Latent State Formation + 10 Causal Interventions ---
    p1_arms = list(p1[ids_t[0]]["phase1"].keys())
    p1_means_all = {
        a: {
            "mse_all30": float(np.mean([p1[i]["phase1"][a]["mse"] for i in ids_t])),
            "mse_t2_t5_20": float(np.mean([p1[i]["phase1"][a]["mse"] for i in ids_t25])),
            "late_mse_t2_t5_20": float(np.mean([p1[i]["phase1"][a]["late_mse"] for i in ids_t25])),
            "mse_t1_markov5": float(np.mean([p1[i]["phase1"][a]["mse"] for i in ids_t1])),
            "mse_t6_nonident5": float(np.mean([p1[i]["phase1"][a]["mse"] for i in ids_t6])),
            "cpu_mean": float(np.mean([p1[i]["phase1"][a].get("cpu_s", 0.0) for i in ids_t])),
            "params_mean": float(np.mean([p1[i]["phase1"][a].get("params", 0.0) for i in ids_t])),
        }
        for a in p1_arms
    }
    p1_by_fam = {
        fam: {a: float(np.mean([p1[i]["phase1"][a]["mse"] for i in ids_t if p1[i]["family"] == fam])) for a in p1_arms}
        for fam in fams_t
    }
    mem_gate_by_fam = {
        fam: {
            "active_count": int(sum(p1[i]["phase1"]["DISCOVERY_CORE"]["memory_gate"] > 0.5 for i in ids_t if p1[i]["family"] == fam)),
            "total": int(sum(p1[i]["family"] == fam for i in ids_t)),
        }
        for fam in fams_t
    }
    p1_contrasts_t25 = holm([
        pair_stats([p1[i]["phase1"]["DISCOVERY_CORE"]["mse"] - p1[i]["phase1"][rival]["mse"] for i in ids_t25], rng, f"P1_T25_CORE_vs_{rival}", ids_t25)
        for rival in p1_arms if rival not in ("DISCOVERY_CORE", "ORACLE_STATE_DIAGNOSTIC")
    ])
    p1_t1_core_vs_gru = pair_stats([p1[i]["phase1"]["DISCOVERY_CORE"]["mse"] - p1[i]["phase1"]["SMALL_GRU"]["mse"] for i in ids_t1], rng, "P1_T1_CORE_vs_GRU", ids_t1)
    p1_t1_gru_vs_markov = pair_stats([p1[i]["phase1"]["SMALL_GRU"]["mse"] - p1[i]["phase1"]["MARKOV_CURRENT_ONLY"]["mse"] for i in ids_t1], rng, "P1_T1_GRU_vs_MARKOV", ids_t1)

    # Capped 0.50s CPU check
    p1_cap_summary = {
        k: {
            "mse_t2_t5_20": float(np.mean([p1[i]["phase1_capped"][k]["mse"] for i in ids_t25])),
            "hit_cap_count_all30": int(sum(p1[i]["phase1_capped"][k]["hit_cap"] for i in ids_t)),
            "cpu_mean": float(np.mean([p1[i]["phase1_capped"][k]["cpu_s"] for i in ids_t])),
        }
        for k in ("DISCOVERY_CORE_CAPPED", "SMALL_GRU_CAPPED")
    }

    # 10 Causal Interventions on T2-T5 (where memory is actually needed!)
    c_keys = list(p1[ids_t[0]]["phase1_causal"].keys())
    causal_t25 = holm([
        pair_stats([p1[i]["phase1_causal"][k]["mse"] - p1[i]["phase1_causal"]["ACTUAL_STATE"]["mse"] for i in ids_t25], rng, f"CAUSAL_T25_{k}_minus_ACTUAL", ids_t25)
        for k in c_keys if k != "ACTUAL_STATE"
    ])
    causal_means_t25 = {k: float(np.mean([p1[i]["phase1_causal"][k]["mse"] for i in ids_t25])) for k in c_keys}
    ortho_inv_ok = sum(int(p1[i]["phase1_causal"]["FUNCTIONAL_EQUIV_ORTHOGONAL_INVARIANCE"]["invariance_verified"]) for i in ids_t)
    nonequiv_ok_t25 = sum(int(p1[i]["phase1_causal"]["FUNCTIONAL_NONEQUIV_CONTENT_SWAP"]["verified_nonequiv"]) for i in ids_t25)
    restore_ok = sum(int(p1[i]["phase1_causal"]["EXACT_ORIGINAL_RESTORE"]["sha_exact_match"]) for i in ids_t)

    # --- Phase 2: Continuous Temporal Action-Sequence Exploration ---
    p2_pols = list(p2[ids_t[0]]["phase2"].keys())
    p2_summary = {
        pol: {
            "own_mse_all30": float(np.mean([p2[i]["phase2"][pol]["own_mse"] for i in ids_t])),
            "own_mse_t2_t5_20": float(np.mean([p2[i]["phase2"][pol]["own_mse"] for i in ids_t25])),
            "common_gru_mse_t2_t5_20": float(np.mean([p2[i]["phase2"][pol]["common_gru_mse"] for i in ids_t25])),
            "episodes_all30": float(np.mean([p2[i]["phase2"][pol]["episodes_explored"] for i in ids_t])),
            "episodes_t1_5": float(np.mean([p2[i]["phase2"][pol]["episodes_explored"] for i in ids_t1])),
            "utility_all30": float(np.mean([p2[i]["phase2"][pol]["total_utility_cost"] for i in ids_t])),
            "utility_t2_t5_20": float(np.mean([p2[i]["phase2"][pol]["total_utility_cost"] for i in ids_t25])),
            "plan_regret_t2_t5_20": float(np.mean([p2[i]["phase2"][pol]["plan_regret_mean"] for i in ids_t25])),
            "t1_false_mem_count_of_5": int(sum(p2[i]["phase2"][pol]["memory_gate_final"] > 0.5 for i in ids_t1)),
            "cpu_mean": float(np.mean([p2[i]["phase2"][pol]["cpu_s"] for i in ids_t])),
        }
        for pol in p2_pols
    }
    p2_contrasts_t25 = holm([
        pair_stats([p2[i]["phase2"]["FAILURE_RIVAL_TEMPORAL_SEQ"]["own_mse"] - p2[i]["phase2"]["RANDOM_SEQ"]["own_mse"] for i in ids_t25], rng, "P2_T25_FAIL_RIVAL_vs_RANDOM_OWN", ids_t25),
        pair_stats([p2[i]["phase2"]["FAILURE_RIVAL_TEMPORAL_SEQ"]["own_mse"] - p2[i]["phase2"]["UNIFORM_COVERAGE_SEQ"]["own_mse"] for i in ids_t25], rng, "P2_T25_FAIL_RIVAL_vs_UNIFORM_OWN", ids_t25),
        pair_stats([p2[i]["phase2"]["FAILURE_RIVAL_TEMPORAL_SEQ"]["common_gru_mse"] - p2[i]["phase2"]["RANDOM_SEQ"]["common_gru_mse"] for i in ids_t25], rng, "P2_T25_FAIL_RIVAL_vs_RANDOM_CMN_GRU", ids_t25),
        pair_stats([p2[i]["phase2"]["FAILURE_RIVAL_TEMPORAL_SEQ"]["common_gru_mse"] - p2[i]["phase2"]["UNIFORM_COVERAGE_SEQ"]["common_gru_mse"] for i in ids_t25], rng, "P2_T25_FAIL_RIVAL_vs_UNIFORM_CMN_GRU", ids_t25),
        pair_stats([p2[i]["phase2"]["FAILURE_RIVAL_TEMPORAL_SEQ"]["own_mse"] - p2[i]["phase2"]["GENERAL_SEQ_ACTIVE"]["own_mse"] for i in ids_t25], rng, "P2_T25_FAIL_RIVAL_vs_GENERAL_GRU_ACT", ids_t25),
        pair_stats([p2[i]["phase2"]["UNCERTAINTY_THRESHOLD_STOP_SEQ"]["total_utility_cost"] - p2[i]["phase2"]["UNCERTAINTY_SEQ"]["total_utility_cost"] for i in ids_t], rng, "P2_ALL30_UNC_STOP_vs_UNC_UTILITY", ids_t),
    ])

    # --- Phase 3: Cross-World T7 Latent State Reuse (16 paired worlds across 4 subconditions) ---
    ids_p3 = sorted(p3.keys())
    subs = sorted({p3[i]["subcondition"] for i in ids_p3})
    p3_arms = list(p3[ids_p3[0]]["phase3"].keys())
    p3_by_sub = {
        sub: {
            "arms": {a: float(np.mean([p3[i]["phase3"][a]["mse"] for i in ids_p3 if p3[i]["subcondition"] == sub])) for a in p3_arms},
            "curve": {
                nb: {
                    k: float(np.mean([p3[i]["learning_curve"][nb][k] for i in ids_p3 if p3[i]["subcondition"] == sub]))
                    for k in ("PRIOR_STATE_REUSE", "SCRATCH_TRAINING", "GENERAL_GRU_TRANSFER")
                }
                for nb in ("2", "4", "8")
            },
        }
        for sub in subs
    }
    ids_share = [i for i in ids_p3 if p3[i]["subcondition"] in ("SHARED_FULL", "SHARED_PARTIAL")]
    p3_contrasts = holm([
        pair_stats([p3[i]["phase3"]["PRIOR_STATE_REUSE"]["mse"] - p3[i]["phase3"]["SCRATCH_TRAINING"]["mse"] for i in ids_share], rng, "P3_SHARE8_REUSE_vs_SCRATCH_8EP", ids_share),
        pair_stats([p3[i]["learning_curve"]["2"]["PRIOR_STATE_REUSE"] - p3[i]["learning_curve"]["2"]["SCRATCH_TRAINING"] for i in ids_share], rng, "P3_SHARE8_REUSE_vs_SCRATCH_2EP", ids_share),
        pair_stats([p3[i]["phase3"]["PRIOR_STATE_REUSE"]["mse"] - p3[i]["phase3"]["GENERAL_GRU_TRANSFER"]["mse"] for i in ids_share], rng, "P3_SHARE8_REUSE_vs_GRU_TRANSFER", ids_share),
        pair_stats([p3[i]["phase3"]["PRIOR_STATE_REUSE"]["mse"] - p3[i]["phase3"]["PRIOR_CONTENT_SWAP"]["mse"] for i in ids_share], rng, "P3_SHARE8_REUSE_vs_CONTENT_SWAP", ids_share),
        pair_stats([p3[i]["phase3"]["PRIOR_STATE_REUSE"]["mse"] - p3[i]["phase3"]["PRIOR_STATE_BLOCK"]["mse"] for i in ids_share], rng, "P3_SHARE8_REUSE_vs_STATE_BLOCK", ids_share),
        pair_stats([p3[i]["phase3"]["PRIOR_STATE_REUSE"]["mse"] - p3[i]["phase3"]["SCRATCH_TRAINING"]["mse"] for i in ids_p3 if p3[i]["subcondition"] == "UNRELATED_NO_SHARE"], rng, "P3_UNRELATED4_REUSE_vs_SCRATCH"),
    ])

    # --- Auxiliary Study: Scope & Active Boundary Probing (n=6) ---
    ids_aux = sorted(aux.keys())
    aux_arms = list(aux[ids_aux[0]]["aux_results"].keys())
    aux_summary = {
        a: {
            "mse": float(np.mean([aux[i]["aux_results"][a]["mse"] for i in ids_aux])),
            "boundary_zone_mse": float(np.mean([aux[i]["aux_results"][a]["boundary_zone_mse"] for i in ids_aux])),
            "in_a_mse": float(np.mean([aux[i]["aux_results"][a]["in_a_mse"] for i in ids_aux])),
            "outer_c_mse": float(np.mean([aux[i]["aux_results"][a]["outer_c_mse"] for i in ids_aux])),
        }
        for a in aux_arms
    }
    aux_contrasts = holm([
        pair_stats([aux[i]["aux_results"]["ACTIVE_BOUNDARY_PROBE_6"]["mse"] - aux[i]["aux_results"]["FIXED_EMPIRICAL_SCOPE"]["mse"] for i in ids_aux], rng, "AUX_ACTIVE6_vs_FIXED", ids_aux),
        pair_stats([aux[i]["aux_results"]["ACTIVE_BOUNDARY_PROBE_6"]["mse"] - aux[i]["aux_results"]["UNIFORM_BOUNDARY_EXPLORE_6"]["mse"] for i in ids_aux], rng, "AUX_ACTIVE6_vs_UNIF6", ids_aux),
        pair_stats([aux[i]["aux_results"]["ACTIVE_BOUNDARY_PROBE_6"]["mse"] - aux[i]["aux_results"]["H014_ONLINE_ON_ACTIVE6"]["mse"] for i in ids_aux], rng, "AUX_ACTIVE6_vs_H014_SAME_EV", ids_aux),
        pair_stats([aux[i]["aux_results"]["ACTIVE_BOUNDARY_PROBE_6"]["mse"] - aux[i]["aux_results"]["UNIFORM_BOUNDARY_EXPLORE_12"]["mse"] for i in ids_aux], rng, "AUX_ACTIVE6_vs_UNIF12_COUNT_CTRL", ids_aux),
    ])

    # --- Phase 4 Entry Gate Check ---
    p1_by = {r["name"]: r for r in p1_contrasts_t25}
    p2_by = {r["name"]: r for r in p2_contrasts_t25}
    c_mk = p1_by["P1_T25_CORE_vs_MARKOV_CURRENT_ONLY"]
    c_gr = p1_by["P1_T25_CORE_vs_SMALL_GRU"]
    cond1 = (c_mk["delta"] <= -0.025 and c_mk["ci95"][1] < 0) and (c_gr["delta"] <= 0.010) and (p1_t1_core_vs_gru["delta"] < 0)
    c_p2r = p2_by["P2_T25_FAIL_RIVAL_vs_RANDOM_OWN"]
    c_p2u = p2_by["P2_T25_FAIL_RIVAL_vs_UNIFORM_OWN"]
    cond2 = (c_p2r["delta"] <= -0.012 and c_p2r["ci95"][1] < 0) and (c_p2u["delta"] <= -0.012 and c_p2u["ci95"][1] < 0)
    p4_gate = {
        "gate_passed": bool(cond1 and cond2),
        "phase4_executed": False,
        "cond1_phase1_markov_gru_t1": {
            "passed": bool(cond1),
            "core_vs_markov_t25": c_mk,
            "core_vs_gru_t25": c_gr,
            "core_vs_gru_t1": p1_t1_core_vs_gru,
        },
        "cond2_phase2_temporal_explore": {
            "passed": bool(cond2),
            "vs_random": c_p2r,
            "vs_uniform": c_p2u,
        },
    }

    # Write flat WORLD_METRICS.csv
    flat = []
    for i in ids_t:
        fam = p1[i]["family"]
        for a, v in p1[i]["phase1"].items():
            flat.append({"seed": i, "family": fam, "phase": "phase1", "arm": a, "mse": v["mse"], "cpu_s": v.get("cpu_s", 0.0)})
        for pol, v in p2[i]["phase2"].items():
            flat.append({"seed": i, "family": fam, "phase": "phase2", "arm": pol, "mse": v["own_mse"], "cpu_s": v["cpu_s"]})
    for i in ids_p3:
        sub = p3[i]["subcondition"]
        for a, v in p3[i]["phase3"].items():
            flat.append({"seed": i, "family": f"T7_{sub}", "phase": "phase3", "arm": a, "mse": v["mse"], "cpu_s": v.get("cpu_s", 0.0)})
    for i in ids_aux:
        for a, v in aux[i]["aux_results"].items():
            flat.append({"seed": i, "family": "AUX_SCOPE_SHIFT", "phase": "aux_scope", "arm": a, "mse": v["mse"], "cpu_s": 0.0})

    out_json(pkg / "LATENT_STATE_CAUSAL_RESULTS.json", {
        "n_temporal_worlds": len(ids_t), "n_t2_to_t5": len(ids_t25),
        "phase1_summary": p1_means_all, "phase1_by_family": p1_by_fam,
        "memory_gate_by_family": mem_gate_by_fam, "phase1_contrasts_t2_t5": p1_contrasts_t25,
        "t1_core_vs_gru": p1_t1_core_vs_gru, "t1_gru_vs_markov": p1_t1_gru_vs_markov,
        "matched_cpu_050s_capped": p1_cap_summary,
        "causal_interventions_t2_t5_means": causal_means_t25,
        "causal_interventions_t2_t5_contrasts": causal_t25,
        "orthogonal_invariance_verified_all30": ortho_inv_ok,
        "nonequiv_content_swap_verified_t25": nonequiv_ok_t25,
        "exact_restore_sha_verified_all30": restore_ok,
    })
    out_json(pkg / "TEMPORAL_INTERVENTION_RESULTS.json", {
        "n_temporal_worlds": len(ids_t), "summary": p2_summary, "contrasts": p2_contrasts_t25,
    })
    out_json(pkg / "CROSS_WORLD_STATE_REUSE_RESULTS.json", {
        "n_paired_worlds": len(ids_p3), "by_subcondition": p3_by_sub, "contrasts": p3_contrasts,
    })
    out_json(pkg / "AUX_BOUNDARY_SCOPE_RESULTS.json", {
        "n_aux_worlds": len(ids_aux), "summary": aux_summary, "contrasts": aux_contrasts,
    })
    out_json(pkg / "evidence/PHASE4_GATE_RECEIPT.json", p4_gate)
    out_json(pkg / "evidence/VALIDATION.json", {
        "frozen_fingerprint": frozen_fp, "phases_verified": phases,
        "diagnostic_worlds": len(loaded["diagnostic"]), "temporal_worlds": len(ids_t),
        "cross_world_t7_worlds": len(ids_p3), "aux_scope_worlds": len(ids_aux),
        "phase_locks": lock_sum, "phase_wall_s": wall_sum,
        "total_sha256_locks": sum(v.get("lock", 0) for v in lock_sum.values()),
        "phase4_gate_passed": p4_gate["gate_passed"],
    })
    with (pkg / "WORLD_METRICS.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
        w.writeheader()
        w.writerows(flat)

    print(json.dumps({
        "frozen_fingerprint": frozen_fp,
        "total_sha256_locks": sum(v.get("lock", 0) for v in lock_sum.values()),
        "phase4_gate_passed": p4_gate["gate_passed"],
        "p1_t25": {k: round(v["mse_t2_t5_20"], 4) for k, v in p1_means_all.items()},
        "p1_t1": {k: round(v["mse_t1_markov5"], 4) for k, v in p1_means_all.items()},
        "mem_gate": mem_gate_by_fam,
        "p2_t25": {k: (round(v["own_mse_t2_t5_20"], 4), round(v["common_gru_mse_t2_t5_20"], 4), round(v["episodes_all30"], 2), round(v["plan_regret_t2_t5_20"], 3)) for k, v in p2_summary.items()},
        "p3_subs": {s: {a: round(v, 4) for a, v in d["arms"].items()} for s, d in p3_by_sub.items()},
        "aux": {a: (round(v["mse"], 4), round(v["boundary_zone_mse"], 4)) for a, v in aux_summary.items()},
    }, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
