"""Read-only cryptographic verification, statistical analysis, and artifact generation for P18 H014."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import wilcoxon, spearmanr, pearsonr, beta as beta_dist


def read(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def canon(v) -> bytes:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha(v: bytes) -> str:
    return hashlib.sha256(v).hexdigest()


def out_json(p: Path, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def out_jsonl(p: Path, rows: list):
    with p.open("wb") as f:
        for r in rows:
            f.write(canon(r) + b"\n")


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


def one_sided_ucb95(k: int, n: int) -> float:
    """Exact Clopper-Pearson one-sided 95% upper confidence bound on binomial proportion k/n."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(0.95, k + 1, n - k))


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
        warm = read(fs / "WARM.json")
        assert sha(canon(warm["model"])) == warm["sha256"]
        latest = None
        for ln in (fs / "EXCHANGE.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(ln)
            ev, d = row["event"], row["data"]
            locks[ev] += 1
            if ev in ("lock", "request"):
                assert latest is None
                req = d["request"]
                assert sha(canon(req)) == d["sha256"]
                assert (ev == "lock") == (req["op"] in ("score", "query", "act"))
                latest = (d["seq"], req["op"])
                if ev == "lock":
                    locks[req["op"]] += 1
            elif ev == "response":
                assert latest is not None and d["seq"] == latest[0] and d["response"]["ok"]
                latest = None
        assert latest is None
        extra = read(fs / "EXTRA.json")
        worlds[rec["seed"]] = (rec, extra, warm["sha256"])
    return worlds, dict(locks), comp["fingerprint"], comp["wall_s"]


def main(raw: Path, pkg: Path):
    phases = ["diagnostic", "phase1", "phase2", "phase3", "phase4"]
    has_p5 = (raw / "phase5" / "COMPLETE.json").is_file()
    if has_p5:
        phases.append("phase5")

    loaded = {}
    fps = set()
    lock_summary = {}
    wall_summary = {}
    for ph in phases:
        w, lk, fp, ws = validate_phase(raw, ph)
        loaded[ph] = w
        fps.add(fp)
        lock_summary[ph] = lk
        wall_summary[ph] = ws
    assert len(fps) == 1, f"Multiple fingerprints found: {fps}"
    frozen_fp = next(iter(fps))

    p1, p2, p3, p4 = loaded["phase1"], loaded["phase2"], loaded["phase3"], loaded["phase4"]
    ids = sorted(p1.keys())
    assert ids == sorted(p2.keys()) == sorted(p3.keys()) == sorted(p4.keys())
    assert not (set(ids) & set(loaded["diagnostic"].keys()))
    for i in ids:
        assert len({loaded[ph][i][2] for ph in ("phase1", "phase2", "phase3", "phase4")}) == 1
    fams = sorted({p1[i][0]["family"] for i in ids})
    rng = np.random.default_rng(141414)

    # --- 1. Phase 1 Analysis & Artifacts ---
    p1_arms = list(p1[ids[0]][0]["phase1"].keys())
    p1_means = {
        a: {
            "mse_mean": float(np.mean([p1[i][0]["phase1"][a]["mse"] for i in ids])),
            "mse_median": float(np.median([p1[i][0]["phase1"][a]["mse"] for i in ids])),
            "cpu_mean": float(np.mean([p1[i][0]["phase1"][a]["cpu_s"] for i in ids])),
            "online_params_mean": float(np.mean([p1[i][0]["phase1"][a]["online_params"] for i in ids])),
            "candidates_mean": float(np.mean([p1[i][0]["phase1"][a]["candidates"] for i in ids])),
        }
        for a in p1_arms
    }
    p1_by_fam = {
        fam: {
            a: float(np.mean([p1[i][0]["phase1"][a]["mse"] for i in ids if p1[i][0]["family"] == fam]))
            for a in p1_arms
        }
        for fam in fams
    }

    p1_pairs = []
    for rival in p1_arms:
        if rival == "DYNAMIC_HYPOTHESIS_FULL":
            continue
        p1_pairs.append(
            pair_stats(
                [p1[i][0]["phase1"]["DYNAMIC_HYPOTHESIS_FULL"]["mse"] - p1[i][0]["phase1"][rival]["mse"] for i in ids],
                rng,
                f"P1_DYNAMIC_FULL_vs_{rival}",
                ids,
            )
        )
    holm(p1_pairs)

    # Native hypothesis trace & provenance & causal ablations
    native_trace = []
    provenance = []
    ablation_keys = list(p1[ids[0]][0]["phase1_ablations"].keys())
    abl_pairs = []
    for ak in ablation_keys:
        abl_pairs.append(
            pair_stats(
                [p1[i][0]["phase1_ablations"][ak]["mse"] - p1[i][0]["phase1"]["DYNAMIC_HYPOTHESIS_FULL"]["mse"] for i in ids],
                rng,
                f"ABL_{ak}_minus_FULL",
                ids,
            )
        )
    holm(abl_pairs)
    qpath_diff_count = sum(int(p1[i][0]["phase1_ablations"]["QUERY_PATH_ONLY_BLOCK"]["queries_differ_from_full"]) for i in ids)
    restore_exact_count = sum(int(p1[i][0]["phase1_ablations"]["EXACT_ORIGINAL_RESTORE"]["sha_exact_match"]) for i in ids)

    for i in ids:
        rec, ex, _ = p1[i]
        acq = ex["phase1_acq"]
        provenance.append({
            "seed": i,
            "family": rec["family"],
            "initial_synth_diag": acq["synth_diag_initial"],
            "initial_specs": acq["specs_initial"],
            "resynth_count": len(acq["resynth_events"]),
            "resynth_specs": [ev["specs"] for ev in acq["resynth_events"]],
            "final_support": rec["phase1"]["DYNAMIC_HYPOTHESIS_FULL"]["support"],
            "final_mse": rec["phase1"]["DYNAMIC_HYPOTHESIS_FULL"]["mse"],
            "before_d_mse": rec["baseline_before_d"]["mse"],
        })
        for tr in acq["trace"]:
            native_trace.append({
                "seed": i,
                "family": rec["family"],
                "step": tr["step"],
                "decision": tr["decision"],
                "query_id": tr.get("id"),
                "before_sha": tr.get("before_sha"),
                "after_sha": tr.get("after_sha"),
                "support_after": tr.get("support_after"),
            })

    # --- 2. Phase 2 Analysis: 2x2 Factorial + 6 Policies + Crossover + Expected-vs-Realized ---
    fac_arms = ["STATIC_DISAGREEMENT", "STATIC_EVOI", "DYNAMIC_DISAGREEMENT", "DYNAMIC_EVOI"]
    fac_means = {
        a: {
            "mse_mean": float(np.mean([p2[i][0]["phase2_factorial"][a]["mse"] for i in ids])),
            "mse_median": float(np.median([p2[i][0]["phase2_factorial"][a]["mse"] for i in ids])),
            "cpu_mean": float(np.mean([p2[i][0]["phase2_factorial"][a]["cpu_s"] for i in ids])),
            "virt_cpu_mean": float(np.mean([p2[i][0]["phase2_factorial"][a]["virtual_learning_cpu_s"] for i in ids])),
        }
        for a in fac_arms
    }
    fac_contrasts = [
        pair_stats(
            [((p2[i][0]["phase2_factorial"]["DYNAMIC_EVOI"]["mse"] + p2[i][0]["phase2_factorial"]["DYNAMIC_DISAGREEMENT"]["mse"])
              - (p2[i][0]["phase2_factorial"]["STATIC_EVOI"]["mse"] + p2[i][0]["phase2_factorial"]["STATIC_DISAGREEMENT"]["mse"])) / 2.0 for i in ids],
            rng, "FAC_MAIN_DYNAMIC_vs_STATIC", ids,
        ),
        pair_stats(
            [((p2[i][0]["phase2_factorial"]["DYNAMIC_EVOI"]["mse"] + p2[i][0]["phase2_factorial"]["STATIC_EVOI"]["mse"])
              - (p2[i][0]["phase2_factorial"]["DYNAMIC_DISAGREEMENT"]["mse"] + p2[i][0]["phase2_factorial"]["STATIC_DISAGREEMENT"]["mse"])) / 2.0 for i in ids],
            rng, "FAC_MAIN_EVOI_vs_DISAGREEMENT", ids,
        ),
        pair_stats(
            [(p2[i][0]["phase2_factorial"]["DYNAMIC_EVOI"]["mse"] - p2[i][0]["phase2_factorial"]["DYNAMIC_DISAGREEMENT"]["mse"])
             - (p2[i][0]["phase2_factorial"]["STATIC_EVOI"]["mse"] - p2[i][0]["phase2_factorial"]["STATIC_DISAGREEMENT"]["mse"]) for i in ids],
            rng, "FAC_INTERACTION_DYNxEVOI", ids,
        ),
        pair_stats(
            [p2[i][0]["phase2_factorial"]["DYNAMIC_EVOI"]["mse"] - p2[i][0]["phase2_factorial"]["DYNAMIC_DISAGREEMENT"]["mse"] for i in ids],
            rng, "FAC_DYNAMIC_EVOI_vs_DYNAMIC_DISAGREEMENT", ids,
        ),
        pair_stats(
            [p2[i][0]["phase2_factorial"]["STATIC_EVOI"]["mse"] - p2[i][0]["phase2_factorial"]["STATIC_DISAGREEMENT"]["mse"] for i in ids],
            rng, "FAC_STATIC_EVOI_vs_STATIC_DISAGREEMENT", ids,
        ),
    ]
    holm(fac_contrasts)

    pol_names = list(p2[ids[0]][0]["phase2_policies"].keys())
    pol_means = {
        a: {
            "mse_mean": float(np.mean([p2[i][0]["phase2_policies"][a]["mse"] for i in ids])),
            "mse_median": float(np.median([p2[i][0]["phase2_policies"][a]["mse"] for i in ids])),
            "cpu_mean": float(np.mean([p2[i][0]["phase2_policies"][a]["cpu_s"] for i in ids])),
            "virt_cpu_mean": float(np.mean([p2[i][0]["phase2_policies"][a]["virtual_learning_cpu_s"] for i in ids])),
        }
        for a in pol_names
    }
    pol_contrasts = []
    for pol in pol_names:
        if pol == "EXPECTED_FUTURE_LOSS_REDUCTION":
            continue
        pol_contrasts.append(
            pair_stats(
                [p2[i][0]["phase2_policies"]["EXPECTED_FUTURE_LOSS_REDUCTION"]["mse"] - p2[i][0]["phase2_policies"][pol]["mse"] for i in ids],
                rng, f"POL_EVOI_vs_{pol}", ids,
            )
        )
    holm(pol_contrasts)

    # Crossover 4x4 matrix (uncapped and 0.12s capped)
    x_srcs = ["SRC_DYNAMIC_EVOI", "SRC_STATIC_EVOI", "SRC_ENSEMBLE_DISAGREE", "SRC_RANDOM"]
    x_rcvs = ["DYNAMIC_HYPOTHESIS_FULL", "FIXED_TEMPLATE_MATCHED", "GENERIC_MODEL_ENSEMBLE", "ADAPTIVE_NEURAL"]
    x_matrix = {s: {r: float(np.mean([p2[i][0]["phase2_crossover"][s][r]["mse"] for i in ids])) for r in x_rcvs} for s in x_srcs}
    x_matrix_cap = {s: {r: float(np.mean([p2[i][0]["phase2_crossover_capped"][s][r]["mse"] for i in ids])) for r in x_rcvs} for s in x_srcs}
    x_cap_hits = {s: {r: int(sum(p2[i][0]["phase2_crossover_capped"][s][r]["hit_cap"] for i in ids)) for r in x_rcvs} for s in x_srcs}
    x_cpu = {s: {r: float(np.mean([p2[i][0]["phase2_crossover"][s][r]["cpu_s"] for i in ids])) for r in x_rcvs} for s in x_srcs}

    x_contrasts = []
    for r in x_rcvs:
        x_contrasts.append(pair_stats([p2[i][0]["phase2_crossover"]["SRC_DYNAMIC_EVOI"][r]["mse"] - p2[i][0]["phase2_crossover"]["SRC_ENSEMBLE_DISAGREE"][r]["mse"] for i in ids], rng, f"X_DYN_EVOI_vs_DISAGREE_on_{r}", ids))
        x_contrasts.append(pair_stats([p2[i][0]["phase2_crossover"]["SRC_DYNAMIC_EVOI"][r]["mse"] - p2[i][0]["phase2_crossover"]["SRC_RANDOM"][r]["mse"] for i in ids], rng, f"X_DYN_EVOI_vs_RANDOM_on_{r}", ids))
    x_contrasts.append(
        pair_stats(
            [np.mean([p2[i][0]["phase2_crossover"][s]["DYNAMIC_HYPOTHESIS_FULL"]["mse"] - p2[i][0]["phase2_crossover"][s]["FIXED_TEMPLATE_MATCHED"]["mse"] for s in x_srcs]) for i in ids],
            rng, "X_SAME_EVIDENCE_DYN_vs_FIXED_MATCHED", ids,
        )
    )
    x_contrasts.append(
        pair_stats(
            [np.mean([p2[i][0]["phase2_crossover"][s]["DYNAMIC_HYPOTHESIS_FULL"]["mse"] - p2[i][0]["phase2_crossover"][s]["GENERIC_MODEL_ENSEMBLE"]["mse"] for s in x_srcs]) for i in ids],
            rng, "X_SAME_EVIDENCE_DYN_vs_GENERIC_ENSEMBLE", ids,
        )
    )
    holm(x_contrasts)

    # Expected vs Realized Query Value (step 0 across all 48 worlds)
    evr_rows = []
    spearman_evoi, spearman_eig, spearman_dis, spearman_h13 = [], [], [], []
    for i in ids:
        ev = p2[i][0]["phase2_expected_vs_realized"]
        real = np.asarray(ev["realized_mse_reduction_step0"], dtype=float)
        def safe_sp(sc):
            arr = np.asarray(sc, dtype=float)
            if np.std(arr) < 1e-12 or np.std(real) < 1e-12:
                return 0.0
            v = float(spearmanr(arr, real).statistic)
            return 0.0 if np.isnan(v) else v
        sp_e, sp_i, sp_d, sp_h = safe_sp(ev["evoi_scores_step0"]), safe_sp(ev["eig_scores_step0"]), safe_sp(ev["disagree_scores_step0"]), safe_sp(ev["h013_scores_step0"])
        spearman_evoi.append(sp_e); spearman_eig.append(sp_i); spearman_dis.append(sp_d); spearman_h13.append(sp_h)
        evr_rows.append({
            "seed": i, "family": p2[i][0]["family"],
            "spearman_evoi": sp_e, "spearman_eig": sp_i, "spearman_disagree": sp_d, "spearman_h013": sp_h,
            "oracle_best_gain": ev["oracle_best_gain"], "evoi_realized_gain": ev["evoi_realized_gain"],
            "disagree_realized_gain": ev["disagree_realized_gain"], "h013_realized_gain": ev["h013_realized_gain"],
        })
    evr_summary = {
        "mean_spearman_evoi": float(np.mean(spearman_evoi)),
        "mean_spearman_eig": float(np.mean(spearman_eig)),
        "mean_spearman_disagree": float(np.mean(spearman_dis)),
        "mean_spearman_h013": float(np.mean(spearman_h13)),
        "mean_oracle_best_gain": float(np.mean([r["oracle_best_gain"] for r in evr_rows])),
        "mean_evoi_realized_gain": float(np.mean([r["evoi_realized_gain"] for r in evr_rows])),
        "mean_disagree_realized_gain": float(np.mean([r["disagree_realized_gain"] for r in evr_rows])),
        "mean_h013_realized_gain": float(np.mean([r["h013_realized_gain"] for r in evr_rows])),
        "evoi_vs_disagree_realized_gain": pair_stats([r["evoi_realized_gain"] - r["disagree_realized_gain"] for r in evr_rows], rng, "EVOI_minus_DISAGREE_REALIZED_GAIN", ids),
        "worlds": evr_rows,
    }

    # --- 3. Phase 3 Analysis: Autonomous Stopping & Query Cost ---
    p3_arms = list(p3[ids[0]][0]["phase3"].keys())
    harm_thr = 0.015
    p3_summary = {}
    for a in p3_arms:
        mses = [p3[i][0]["phase3"][a]["mse"] for i in ids]
        qs = [p3[i][0]["phase3"][a]["n_queries"] for i in ids]
        reps = [p3[i][0]["phase3"][a]["repeat_queries"] for i in ids]
        utils = [p3[i][0]["phase3"][a]["total_utility_cost"] for i in ids]
        harm_k = sum(int(p3[i][0]["phase3"][a]["mse"] > p3[i][0]["phase3"]["NO_QUERY"]["mse"] + harm_thr) for i in ids)
        harm_nonident_ids = [i for i in ids if p3[i][0]["family"] in ("W14_A_SUFFICIENT", "W14_C_NOISE_TRAP", "W14_G_STRUCT_NONIDENT")]
        harm_ni_k = sum(int(p3[i][0]["phase3"][a]["mse"] > p3[i][0]["phase3"]["NO_QUERY"]["mse"] + harm_thr) for i in harm_nonident_ids)
        ident_ids = [i for i in ids if p3[i][0]["family"] in ("W14_B_NEW_REL", "W14_D_LOCAL_COUNTEREX", "W14_F_INTERV_IDENT")]
        ident_gain = float(np.mean([p3[i][0]["phase3"]["NO_QUERY"]["mse"] - p3[i][0]["phase3"][a]["mse"] for i in ident_ids]))
        p3_summary[a] = {
            "mse_mean": float(np.mean(mses)),
            "mse_median": float(np.median(mses)),
            "mean_queries": float(np.mean(qs)),
            "mean_repeat_queries": float(np.mean(reps)),
            "stopped_early_count": int(sum(p3[i][0]["phase3"][a]["stopped_early"] for i in ids)),
            "total_utility_mean": float(np.mean(utils)),
            "harmful_count_all48": harm_k,
            "harmful_rate_all48": harm_k / len(ids),
            "harmful_ucb95_all48": one_sided_ucb95(harm_k, len(ids)),
            "harmful_count_null_noise_nonident18": harm_ni_k,
            "harmful_ucb95_null_noise_nonident18": one_sided_ucb95(harm_ni_k, len(harm_nonident_ids)),
            "identifiable18_mse_gain_over_no_query": ident_gain,
            "abstain_rate_mean": float(np.mean([p3[i][0]["phase3"][a]["abstain_rate"] for i in ids])),
        }
    p3_by_fam = {
        fam: {
            a: {
                "mse": float(np.mean([p3[i][0]["phase3"][a]["mse"] for i in ids if p3[i][0]["family"] == fam])),
                "queries": float(np.mean([p3[i][0]["phase3"][a]["n_queries"] for i in ids if p3[i][0]["family"] == fam])),
                "utility": float(np.mean([p3[i][0]["phase3"][a]["total_utility_cost"] for i in ids if p3[i][0]["family"] == fam])),
            }
            for a in p3_arms
        }
        for fam in fams
    }
    p3_contrasts = holm([
        pair_stats([p3[i][0]["phase3"]["EVOI_STOP"]["total_utility_cost"] - p3[i][0]["phase3"]["FIXED_8"]["total_utility_cost"] for i in ids], rng, "P3_EVOI_STOP_vs_FIXED8_UTILITY", ids),
        pair_stats([p3[i][0]["phase3"]["EVOI_STOP"]["mse"] - p3[i][0]["phase3"]["FIXED_8"]["mse"] for i in ids], rng, "P3_EVOI_STOP_vs_FIXED8_MSE", ids),
        pair_stats([p3[i][0]["phase3"]["EVOI_STOP"]["mse"] - p3[i][0]["phase3"]["COST_MATCHED_RANDOM"]["mse"] for i in ids], rng, "P3_EVOI_STOP_vs_COST_MATCHED_RANDOM_MSE", ids),
        pair_stats([p3[i][0]["phase3"]["EVOI_STOP"]["total_utility_cost"] - p3[i][0]["phase3"]["NO_QUERY"]["total_utility_cost"] for i in ids], rng, "P3_EVOI_STOP_vs_NO_QUERY_UTILITY", ids),
        pair_stats([p3[i][0]["phase3"]["EVOI_STOP"]["total_utility_cost"] - p3[i][0]["phase3"]["UNCERTAINTY_THRESHOLD_STOP"]["total_utility_cost"] for i in ids], rng, "P3_EVOI_STOP_vs_UNC_STOP_UTILITY", ids),
    ])
    p3_curve_mean = np.mean([p3[i][0]["phase3_query_curve"] for i in ids], axis=0).tolist()

    # --- 4. Phase 4 Analysis: Learned Applicability Scope ---
    p4_arms = list(p4[ids[0]][0]["phase4"].keys())
    p4_means = {
        a: {
            "mse_mean": float(np.mean([p4[i][0]["phase4"][a]["mse"] for i in ids])),
            "mse_median": float(np.median([p4[i][0]["phase4"][a]["mse"] for i in ids])),
            "cpu_mean": float(np.mean([p4[i][0]["phase4"][a]["cpu_s"] for i in ids])),
        }
        for a in p4_arms
    }
    p4_by_fam = {
        fam: {
            a: float(np.mean([p4[i][0]["phase4"][a]["mse"] for i in ids if p4[i][0]["family"] == fam]))
            for a in p4_arms
        }
        for fam in fams
    }
    coexist_ids = [i for i in ids if p4[i][0]["family"] == "W14_E_COEXIST"]
    coexist_regions = {
        a: {
            reg: float(np.mean([p4[i][0]["phase4"][a]["coexist_regions_mse"][reg] for i in coexist_ids]))
            for reg in ("stage_a_observed_box", "stage_a_generalized_extension", "stage_c_region")
        }
        for a in p4_arms
    }
    p4_contrasts = holm([
        pair_stats([p4[i][0]["phase4"]["SCOPE_AWARE_REUSE"]["mse"] - p4[i][0]["phase4"][rival]["mse"] for i in ids], rng, f"P4_SCOPE_AWARE_vs_{rival}", ids)
        for rival in p4_arms if rival != "SCOPE_AWARE_REUSE"
    ])
    # Also targeted on memory-relevant families (W14_E_COEXIST + W14_H_FALSE_REUSE, n=12)
    mem_rel_ids = [i for i in ids if p4[i][0]["family"] in ("W14_E_COEXIST", "W14_H_FALSE_REUSE")]
    p4_mem_rel = {
        "SCOPE_vs_GLOBAL": pair_stats([p4[i][0]["phase4"]["SCOPE_AWARE_REUSE"]["mse"] - p4[i][0]["phase4"]["GLOBAL_REUSE"]["mse"] for i in mem_rel_ids], rng, "P4_COEXIST_FALSE_SCOPE_vs_GLOBAL", mem_rel_ids),
        "SCOPE_vs_MEMORY_BLOCK": pair_stats([p4[i][0]["phase4"]["SCOPE_AWARE_REUSE"]["mse"] - p4[i][0]["phase4"]["MEMORY_BLOCK"]["mse"] for i in mem_rel_ids], rng, "P4_COEXIST_FALSE_SCOPE_vs_BLOCK", mem_rel_ids),
        "SCOPE_vs_SCOPE_PERTURB": pair_stats([p4[i][0]["phase4"]["SCOPE_AWARE_REUSE"]["mse"] - p4[i][0]["phase4"]["SCOPE_ONLY_PERTURB"]["mse"] for i in mem_rel_ids], rng, "P4_COEXIST_FALSE_SCOPE_vs_SCOPE_PERTURB", mem_rel_ids),
        "SCOPE_vs_CONTENT_PERTURB": pair_stats([p4[i][0]["phase4"]["SCOPE_AWARE_REUSE"]["mse"] - p4[i][0]["phase4"]["CONTENT_PERTURB"]["mse"] for i in mem_rel_ids], rng, "P4_COEXIST_FALSE_SCOPE_vs_CONTENT_PERTURB", mem_rel_ids),
    }

    # --- 5. Phase 5 Entry Gate Check ---
    p1_by_name = {r["name"]: r for r in p1_pairs}
    c_blk = p1_by_name["P1_DYNAMIC_FULL_vs_DYNAMIC_FORMATION_BLOCK"]
    c_rnd = p1_by_name["P1_DYNAMIC_FULL_vs_RANDOM_STRUCTURE_MATCHED"]
    cond_a = (c_blk["delta"] <= -0.015 and c_blk["ci95"][1] < 0 and c_rnd["delta"] <= -0.015 and c_rnd["ci95"][1] < 0)

    fac_by_name = {r["name"]: r for r in fac_contrasts}
    x_by_name = {r["name"]: r for r in x_contrasts}
    c_evoi_dyn = fac_by_name["FAC_DYNAMIC_EVOI_vs_DYNAMIC_DISAGREEMENT"]
    c_evoi_ens = x_by_name["X_DYN_EVOI_vs_DISAGREE_on_GENERIC_MODEL_ENSEMBLE"]
    evoi_pass = (c_evoi_dyn["delta"] <= -0.010 and c_evoi_dyn["ci95"][1] < 0) or (c_evoi_ens["delta"] <= -0.010 and c_evoi_ens["ci95"][1] < 0)
    f8_ident = p3_summary["FIXED_8"]["identifiable18_mse_gain_over_no_query"]
    es_ident = p3_summary["EVOI_STOP"]["identifiable18_mse_gain_over_no_query"]
    stop_pass = (
        p3_summary["EVOI_STOP"]["harmful_rate_all48"] < p3_summary["FIXED_8"]["harmful_rate_all48"]
        and (es_ident >= 0.70 * f8_ident if f8_ident > 0 else True)
    )
    cond_b = evoi_pass and stop_pass
    p5_gate = {
        "gate_passed": bool(cond_a or cond_b),
        "cond_a_phase1_dynamic_vs_block_and_random": {
            "passed": bool(cond_a),
            "vs_block": c_blk,
            "vs_random_struct": c_rnd,
        },
        "cond_b_evoi_and_stop": {
            "passed": bool(cond_b),
            "evoi_pass": bool(evoi_pass),
            "stop_pass": bool(stop_pass),
            "evoi_dyn_vs_disagree": c_evoi_dyn,
            "evoi_on_generic_ensemble": c_evoi_ens,
            "harmful_evoi_stop": p3_summary["EVOI_STOP"]["harmful_rate_all48"],
            "harmful_fixed8": p3_summary["FIXED_8"]["harmful_rate_all48"],
            "ident_gain_ratio": float(es_ident / f8_ident) if f8_ident > 0 else None,
        },
        "phase5_executed": bool(has_p5),
        "primitive_action_synthesis_authorized": False,
    }

    # --- 6. Phase 5 (if executed) & Discovery Causal Trace ---
    p5_summary = None
    causal_trace = []
    if has_p5:
        p5 = loaded["phase5"]
        p5_arms = list(p5[ids[0]][0]["phase5"].keys())
        p5_summary = {
            "arms": {
                a: {
                    "mse_mean": float(np.mean([p5[i][0]["phase5"][a]["mse"] for i in ids])),
                    "success_mean": float(np.mean([p5[i][0]["phase5"][a]["success"] for i in ids])),
                    "regret_mean": float(np.mean([p5[i][0]["phase5"][a]["regret"] for i in ids])),
                    "clair_regret_mean": float(np.mean([p5[i][0]["phase5"][a]["clairvoyant_regret"] for i in ids])),
                    "mean_queries": float(np.mean([p5[i][0]["phase5"][a]["n_queries"] for i in ids])),
                    "total_utility_mean": float(np.mean([p5[i][0]["phase5"][a]["total_utility_cost"] for i in ids])),
                    "replan_change_rate": float(sum(p5[i][0]["phase5"][a]["replan_action_changes"] for i in ids) / max(1, sum(p5[i][0]["phase5"][a]["replans"] for i in ids))),
                }
                for a in p5_arms
            },
            "contrasts": holm([
                pair_stats([p5[i][0]["phase5"]["E2E_DYNAMIC_EVOI_STOP"]["mse"] - p5[i][0]["phase5"]["STATIC_DISAGREE_FIXED8"]["mse"] for i in ids], rng, "P5_E2E_vs_STATIC_MSE", ids),
                pair_stats([p5[i][0]["phase5"]["E2E_DYNAMIC_EVOI_STOP"]["total_utility_cost"] - p5[i][0]["phase5"]["STATIC_DISAGREE_FIXED8"]["total_utility_cost"] for i in ids], rng, "P5_E2E_vs_STATIC_UTILITY", ids),
                pair_stats([p5[i][0]["phase5"]["E2E_DYNAMIC_EVOI_STOP"]["regret"] - p5[i][0]["phase5"]["STATIC_DISAGREE_FIXED8"]["regret"] for i in ids], rng, "P5_E2E_vs_STATIC_REGRET", ids),
                pair_stats([p5[i][0]["phase5"]["E2E_DYNAMIC_EVOI_STOP"]["mse"] - p5[i][0]["phase5"]["RANDOM_FIXED8"]["mse"] for i in ids], rng, "P5_E2E_vs_RANDOM_MSE", ids),
            ]),
        }
        for i in ids:
            rec, ex, _ = p5[i]
            t = ex["phase5_trace"]
            causal_trace.append({
                "seed": i, "family": rec["family"], "warm_sha": t["warm_sha"], "probe_sha": t["probe_sha"],
                "initial_sha": t["e2e_acq"]["initial_sha"], "final_sha": t["e2e_acq"]["final_sha"],
                "n_queries": t["e2e_acq"]["n_queries"], "stopped_early": t["e2e_acq"]["stopped_early"],
                "stop_reason": t["e2e_acq"]["stop_reason"],
                "before_d_mse": rec["baseline_before_d"]["mse"],
                "final_mse": rec["phase5"]["E2E_DYNAMIC_EVOI_STOP"]["mse"],
                "online_success": rec["phase5"]["E2E_DYNAMIC_EVOI_STOP"]["success"],
                "online_regret": rec["phase5"]["E2E_DYNAMIC_EVOI_STOP"]["regret"],
            })
    else:
        for i in ids:
            rec, ex, _ = p1[i]
            acq = ex["phase1_acq"]
            causal_trace.append({
                "seed": i, "family": rec["family"], "phase_source": "phase1_dynamic_evoi",
                "initial_sha": acq["initial_sha"], "final_sha": acq["final_sha"],
                "n_queries": acq["n_queries"], "before_d_mse": rec["baseline_before_d"]["mse"],
                "final_mse": rec["phase1"]["DYNAMIC_HYPOTHESIS_FULL"]["mse"],
            })

    # Write flat WORLD_METRICS.csv
    flat = []
    for i in ids:
        fam = p1[i][0]["family"]
        for a, v in p1[i][0]["phase1"].items():
            flat.append({"seed": i, "family": fam, "phase": "phase1", "arm": a, "mse": v["mse"], "cpu_s": v["cpu_s"], "n_queries": 8, "utility": ""})
        for a, v in p2[i][0]["phase2_factorial"].items():
            flat.append({"seed": i, "family": fam, "phase": "phase2_fac", "arm": a, "mse": v["mse"], "cpu_s": v["cpu_s"], "n_queries": v["n_queries"], "utility": ""})
        for a, v in p3[i][0]["phase3"].items():
            flat.append({"seed": i, "family": fam, "phase": "phase3", "arm": a, "mse": v["mse"], "cpu_s": v["cpu_s"], "n_queries": v["n_queries"], "utility": v["total_utility_cost"]})
        for a, v in p4[i][0]["phase4"].items():
            flat.append({"seed": i, "family": fam, "phase": "phase4", "arm": a, "mse": v["mse"], "cpu_s": v["cpu_s"], "n_queries": 6, "utility": ""})
        if has_p5:
            for a, v in loaded["phase5"][i][0]["phase5"].items():
                flat.append({"seed": i, "family": fam, "phase": "phase5", "arm": a, "mse": v["mse"], "cpu_s": v["acq_cpu_s"], "n_queries": v["n_queries"], "utility": v["total_utility_cost"]})

    # Write all required Section 17 artifacts
    out_jsonl(pkg / "NATIVE_HYPOTHESIS_TRACE.jsonl", native_trace)
    out_json(pkg / "HYPOTHESIS_PROVENANCE.json", {"frozen_fingerprint": frozen_fp, "n_worlds": len(ids), "worlds": provenance})
    out_json(pkg / "HYPOTHESIS_CAUSAL_ABLATIONS.json", {
        "n_worlds": len(ids), "phase1_means": p1_means, "phase1_by_family": p1_by_fam,
        "phase1_vs_rivals": p1_pairs, "causal_ablations": abl_pairs,
        "query_path_only_changed_queries_worlds": qpath_diff_count,
        "exact_original_restore_sha_match_worlds": restore_exact_count,
    })
    out_json(pkg / "EXPECTED_VS_REALIZED_QUERY_VALUE.json", evr_summary)
    out_json(pkg / "EVIDENCE_CROSSOVER_RESULTS.json", {
        "factorial_2x2_means": fac_means, "factorial_2x2_contrasts": fac_contrasts,
        "inquiry_policies_means": pol_means, "inquiry_policies_contrasts": pol_contrasts,
        "crossover_4x4_mse": x_matrix, "crossover_4x4_capped_mse": x_matrix_cap,
        "crossover_4x4_cap_hits": x_cap_hits, "crossover_4x4_cpu": x_cpu,
        "crossover_contrasts": x_contrasts,
    })
    out_json(pkg / "STOPPING_AND_QUERY_COST_RESULTS.json", {
        "query_cost_equiv_mse": 0.0015, "harmful_mse_threshold": harm_thr,
        "summary": p3_summary, "by_family": p3_by_fam, "contrasts": p3_contrasts,
        "query_curve_mean_0_to_8": p3_curve_mean,
    })
    out_json(pkg / "LEARNED_SCOPE_RESULTS.json", {
        "summary": p4_means, "by_family": p4_by_fam, "coexist_region_breakdown": coexist_regions,
        "contrasts_all48": p4_contrasts, "memory_relevant_12_contrasts": p4_mem_rel,
    })
    out_jsonl(pkg / "DISCOVERY_CAUSAL_TRACE.jsonl", causal_trace)
    out_json(pkg / "evidence/PHASE5_GATE_RECEIPT.json", p5_gate)
    out_json(pkg / "evidence/VALIDATION.json", {
        "frozen_fingerprint": frozen_fp, "phases_verified": phases,
        "diagnostic_worlds": len(loaded["diagnostic"]), "evaluation_worlds": len(ids),
        "phase_locks": lock_summary, "phase_wall_s": wall_summary,
        "total_sha256_locks": sum(v.get("lock", 0) for v in lock_summary.values()),
        "phase5_gate_passed": p5_gate["gate_passed"], "phase5_executed": has_p5,
        "phase5_summary": p5_summary,
    })
    with (pkg / "WORLD_METRICS.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
        w.writeheader()
        w.writerows(flat)

    print(json.dumps({
        "frozen_fingerprint": frozen_fp,
        "evaluation_worlds": len(ids),
        "total_sha256_locks": sum(v.get("lock", 0) for v in lock_summary.values()),
        "phase5_gate_passed": p5_gate["gate_passed"],
        "phase5_executed": has_p5,
        "p1_means": {k: round(v["mse_mean"], 4) for k, v in p1_means.items()},
        "p2_fac_means": {k: round(v["mse_mean"], 4) for k, v in fac_means.items()},
        "p3_stop": {k: (round(v["mse_mean"], 4), round(v["mean_queries"], 2), round(v["total_utility_mean"], 4), v["harmful_count_all48"]) for k, v in p3_summary.items()},
        "p4_means": {k: round(v["mse_mean"], 4) for k, v in p4_means.items()},
        "evr_spearman": {k: round(evr_summary[k], 4) for k in ("mean_spearman_evoi", "mean_spearman_eig", "mean_spearman_disagree", "mean_spearman_h013")},
        "p5_summary": p5_summary["arms"] if p5_summary else None,
    }, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
