"""Run FKC-030 (E1 compilation & reuse, E2 evaluation & scheduling, E3 cumulative & diagnostics)."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import statistics
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .sk_learner import (
    build_panels,
    compute_ancestry_independence,
    compute_future_utility_diagnostic,
    compute_stepping_stone_profile,
    run_d3_saturated_aliasing,
    run_d4_asymmetry_and_scaling,
    run_d6_classics_eval_only,
    run_learner_arm,
    run_prim_bfs,
    run_prim_sample,
    run_reset_arm,
    run_wall_matched_benchmark,
)

HERE = Path(__file__).parent
REG_DIR = HERE / "registry"


def load_registries():
    sums_path = REG_DIR / "REGISTRATION_SHA256SUMS"
    reg_hashes = {}
    for line in sums_path.read_text(encoding="utf-8").strip().splitlines():
        dig, fname = line.split("  ", 1)
        actual = sha256((REG_DIR / fname).read_bytes()).hexdigest()
        if actual != dig:
            raise RuntimeError(f"Registry SHA-256 mismatch for {fname}: {actual} != {dig}")
        reg_hashes[fname] = dig
    e1_spec = json.loads((REG_DIR / "E1_COMPILATION_AND_REUSE.json").read_text(encoding="utf-8"))
    e2_spec = json.loads((REG_DIR / "E2_EVALUATION_AND_SCHEDULING.json").read_text(encoding="utf-8"))
    e3_spec = json.loads((REG_DIR / "E3_CUMULATIVE_AND_DIAGNOSTICS.json").read_text(encoding="utf-8"))
    return e1_spec, e2_spec, e3_spec, reg_hashes


def limits_from_spec(e1_spec):
    lim = e1_spec["evaluator_limits"]
    return {
        "max_steps": lim["max_steps"],
        "max_allocs": lim["max_allocs"],
        "max_visits": lim["max_visits"],
        "max_arity": lim["max_arity"],
        "max_lambda_depth": lim["max_lambda_depth"],
        "max_canon_tree": lim["max_canon_tree"],
    }


def compute_verdicts(e1, e2, e3):
    a1 = e1["arms"]
    a2 = e2["arms"]
    a3 = e3["reset_arms"]

    bfs_h = a1["PRIM_BFS"]["final"]["u_hard"]
    smp_max = max(r["final"]["u_hard"] for r in a1["PRIM_SAMPLE"])
    lit_ps = [r["final"]["u_hard"] for r in a1["LITERAL_PRIMSIZE"]]
    cmp_ps = [r["final"]["u_hard"] for r in a1["COMPILED_PRIMSIZE"]]
    lit_ds = [r["final"]["u_hard"] for r in a1["LITERAL_DAGSIZE"]]
    cmp_ds = [r["final"]["u_hard"] for r in a1["COMPILED_DAGSIZE"]]

    med_lit_ps = statistics.median(lit_ps)
    med_cmp_ps = statistics.median(cmp_ps)
    med_lit_ds = statistics.median(lit_ds)
    med_cmp_ds = statistics.median(cmp_ds)

    ref_prim = max(bfs_h, smp_max)
    h1 = (med_lit_ps >= 2.0 * ref_prim) and (med_lit_ps - ref_prim >= 10)

    ps_diffs = [c - l for c, l in zip(cmp_ps, lit_ps)]
    ps_wins = sum(1 for d in ps_diffs if d > 0)
    h2a = (ps_wins == len(cmp_ps)) and (statistics.median(ps_diffs) >= 3)

    wm = e1["E1b_wall_matched"]["arms"]
    wm_bfs = [r["u_hard"] for r in wm["PRIM_BFS"]]
    wm_lit = [r["u_hard"] for r in wm["LITERAL_PRIMSIZE"]]
    wm_cmp = [r["u_hard"] for r in wm["COMPILED_PRIMSIZE"]]
    wm_wins = sum(1 for c, l in zip(wm_cmp, wm_lit) if c > l)
    h2b = (
        wm_wins >= 4
        and statistics.median(wm_cmp) > statistics.median(wm_lit)
        and statistics.median(wm_cmp) > statistics.median(wm_bfs)
    )

    ds_diffs = [c - l for c, l in zip(cmp_ds, lit_ds)]
    ds_wins = sum(1 for d in ds_diffs if d > 0)
    h2c = (ds_wins == len(cmp_ds)) and (statistics.median(ds_diffs) >= 3)

    od_g = [r["final"]["u_hard"] for r in a2["OUT_DL_GREEDY"]]
    od_i = [r["final"]["u_hard"] for r in a2["OUT_DL_INTERLEAVED"]]
    med_od_g = statistics.median(od_g)
    med_od_i = statistics.median(od_i)
    h3a_wins = sum(1 for i_v, g_v in zip(od_i, od_g) if i_v > g_v)
    h3a = (h3a_wins == len(od_g)) and (med_od_i >= 1.5 * med_od_g) and (med_od_i - med_od_g >= 5)

    cmp_uni = a2["COMPILED_UNIFORM"]["final"]["u_hard"]
    med_rand = statistics.median(r["final"]["u_hard"] for r in a2["COMPILED_RANDOM"])
    e2_controls_max = max(med_od_g, med_od_i, cmp_uni, med_rand)
    h3b_ps = (med_cmp_ps >= 1.5 * e2_controls_max) and (med_cmp_ps - e2_controls_max >= 8)
    h3b_ds = (med_cmp_ds >= 1.5 * e2_controls_max) and (med_cmp_ds - e2_controls_max >= 8)

    ss = e2["stepping_stone_profiles"]["COMPILED_PRIMSIZE_seed0"]
    dup_od = statistics.median(r["final"]["duplicate_rate"] for r in a2["OUT_DL_GREEDY"])
    dup_ps = statistics.median(r["final"]["duplicate_rate"] for r in a1["COMPILED_PRIMSIZE"])
    h3c = (ss["fraction_with_dl_barrier"] >= 0.50) and ((dup_od - dup_ps) >= 0.10)

    rst_ps = [r["final"]["u_hard"] for r in a3["COMPILED_PRIMSIZE_RESET"]]
    rst_ds = [r["final"]["u_hard"] for r in a3["COMPILED_DAGSIZE_RESET"]]
    ps_rst_wins = sum(1 for c, r in zip(cmp_ps, rst_ps) if c > r)
    ps_cw_ge3 = sum(1 for r in a1["COMPILED_PRIMSIZE"] if r["final"]["max_hard_cw_chain_depth"] >= 3)
    h4a = (ps_rst_wins == len(cmp_ps)) and (ps_cw_ge3 >= 4)

    ds_rst_wins = sum(1 for c, r in zip(cmp_ds, rst_ds) if c > r)
    ds_cw_ge3 = sum(1 for r in a1["COMPILED_DAGSIZE"] if r["final"]["max_hard_cw_chain_depth"] >= 3)
    h4b = (ds_rst_wins == len(cmp_ds)) and (ds_cw_ge3 >= 4)

    bfs_ext_hard = a1["PRIM_BFS"]["extended"]["u_hard"]
    bfs_ext_u5 = a1["PRIM_BFS"]["extended"]["u5_a4"]
    ps_union_hard = [r["frozen_transfer"]["union_u_hard"] for r in a1["COMPILED_PRIMSIZE"]]
    ps_union_u5 = [r["frozen_transfer"]["union_u5_a4"] for r in a1["COMPILED_PRIMSIZE"]]
    ps_new_any = sum(
        1
        for r in a1["COMPILED_PRIMSIZE"]
        if (r["frozen_transfer"]["frozen_new_u_hard"] + r["frozen_transfer"]["frozen_new_u5_a4"]) >= 1
    )
    h5 = (
        statistics.median(ps_union_hard) >= 1.5 * bfs_ext_hard
        and statistics.median(ps_union_u5) >= 1.25 * bfs_ext_u5
        and ps_new_any == len(cmp_ps)
    )

    asym_ps = e3["D4_asymmetry_and_scaling"]["COMPILED_PRIMSIZE_seed0"]
    h6 = (
        asym_ps["u_hard_found"] > 0
        and asym_ps["bfs_recovery_fraction"] < 0.25
        and asym_ps["verify_alloc_fraction"] < 0.05
    )

    return {
        "H1_congruence_over_primitives": "SUPPORTED" if h1 else "NOT_SUPPORTED",
        "H2a_compilation_primsize_alloc": "SUPPORTED" if h2a else "NOT_SUPPORTED",
        "H2b_compilation_primsize_wall": "SUPPORTED" if h2b else "NOT_SUPPORTED",
        "H2c_compilation_dagsize_alloc": "SUPPORTED" if h2c else "NOT_SUPPORTED",
        "H3a_greedy_starvation_effect": "SUPPORTED" if h3a else "NOT_SUPPORTED",
        "H3b_primsize_over_output_dl_and_controls": "SUPPORTED" if h3b_ps else "NOT_SUPPORTED",
        "H3b_dagsize_over_output_dl_and_controls": "SUPPORTED" if h3b_ds else "NOT_SUPPORTED",
        "H3c_stepping_stone_and_duplicate_sink": "SUPPORTED" if h3c else "NOT_SUPPORTED",
        "H4a_cross_window_compounding_primsize": "SUPPORTED" if h4a else "NOT_SUPPORTED",
        "H4b_cross_window_compounding_dagsize": "SUPPORTED" if h4b else "NOT_SUPPORTED",
        "H5_frozen_downstream_transfer": "SUPPORTED" if h5 else "NOT_SUPPORTED",
        "H6_discovery_verification_asymmetry": "SUPPORTED" if h6 else "NOT_SUPPORTED",
    }


def build_summary(e1, e2, e3, verdicts):
    def arm_row_multi(runs):
        uh = [r["final"]["u_hard"] for r in runs]
        u5 = [r["final"]["u5_a4"] for r in runs]
        att = [r["final"]["attempts"] for r in runs]
        dup = [r["final"]["duplicate_rate"] for r in runs]
        ab = [r["final"]["abstain_rate"] for r in runs]
        cw = [r["final"].get("max_hard_cw_chain_depth", 0) for r in runs]
        cwe = [r["final"].get("max_hard_cw_dag_edges", 0) for r in runs]
        return {
            "seeds": len(runs),
            "u_hard_values": uh,
            "u_hard_median": statistics.median(uh),
            "u5_a4_median": statistics.median(u5),
            "attempts_median": statistics.median(att),
            "duplicate_rate_median": round(statistics.median(dup), 4),
            "abstain_rate_median": round(statistics.median(ab), 4),
            "max_hard_cw_chain_values": cw,
            "max_hard_cw_dag_edges_values": cwe,
        }

    def arm_row_single(r):
        f = r["final"]
        return {
            "seeds": 1,
            "u_hard": f["u_hard"],
            "u5_a4": f["u5_a4"],
            "attempts": f["attempts"],
            "duplicate_rate": f["duplicate_rate"],
            "abstain_rate": f["abstain_rate"],
            "max_hard_cw_chain_depth": f.get("max_hard_cw_chain_depth", 0),
            "max_hard_cw_dag_edges": f.get("max_hard_cw_dag_edges", 0),
        }

    a1, a2, a3 = e1["arms"], e2["arms"], e3["reset_arms"]
    wm = e1["E1b_wall_matched"]["arms"]
    return {
        "phase": "FKC-030",
        "base_commit": e1["base_commit"],
        "registry_sha256": e1["registry_sha256"],
        "budget": e1["budget"],
        "evaluator_limits": e1["evaluator_limits"],
        "panel_sizes": e1["panel_sizes"],
        "raw_sk_7_summary": {
            "trees_total": e1["raw_sk_7_catalog"]["trees_total"],
            "distinct_total": e1["raw_sk_7_catalog"]["distinct_total"],
            "abstains": e1["raw_sk_7_catalog"]["abstains"],
            "abstain_reasons": e1["raw_sk_7_catalog"]["abstain_reasons"],
        },
        "e1_arm_summary": {
            "PRIM_BFS": arm_row_single(a1["PRIM_BFS"]),
            "PRIM_SAMPLE": arm_row_multi(a1["PRIM_SAMPLE"]),
            "LITERAL_PRIMSIZE": arm_row_multi(a1["LITERAL_PRIMSIZE"]),
            "COMPILED_EXEC_ONLY_PRIMSIZE": arm_row_multi(a1["COMPILED_EXEC_ONLY_PRIMSIZE"]),
            "COMPILED_PRIMSIZE": arm_row_multi(a1["COMPILED_PRIMSIZE"]),
            "COMPILED_PRIMSIZE_CHARGED": arm_row_multi(a1["COMPILED_PRIMSIZE_CHARGED"]),
            "LITERAL_DAGSIZE": arm_row_multi(a1["LITERAL_DAGSIZE"]),
            "COMPILED_DAGSIZE": arm_row_multi(a1["COMPILED_DAGSIZE"]),
        },
        "e1b_wall_matched_u_hard": {
            k: {
                "values": [r["u_hard"] for r in v],
                "median": statistics.median(r["u_hard"] for r in v),
            }
            for k, v in wm.items()
        },
        "e2_arm_summary": {
            "OUT_DL_GREEDY": arm_row_multi(a2["OUT_DL_GREEDY"]),
            "OUT_DL_INTERLEAVED": arm_row_multi(a2["OUT_DL_INTERLEAVED"]),
            "COMPILED_UNIFORM": arm_row_single(a2["COMPILED_UNIFORM"]),
            "LITERAL_UNIFORM": arm_row_single(a2["LITERAL_UNIFORM"]),
            "COMPILED_RANDOM": arm_row_multi(a2["COMPILED_RANDOM"]),
            "random_key_range": e2["random_key_range"],
        },
        "e2_stepping_stone_primsize0": e2["stepping_stone_profiles"]["COMPILED_PRIMSIZE_seed0"],
        "e3_reset_summary": {
            "COMPILED_PRIMSIZE_RESET": [r["final"]["u_hard"] for r in a3["COMPILED_PRIMSIZE_RESET"]],
            "COMPILED_DAGSIZE_RESET": [r["final"]["u_hard"] for r in a3["COMPILED_DAGSIZE_RESET"]],
        },
        "e3_frozen_transfer_summary": {
            "PRIM_BFS_2800k": {
                "u_hard": a1["PRIM_BFS"]["extended"]["u_hard"],
                "u5_a4": a1["PRIM_BFS"]["extended"]["u5_a4"],
            },
            "COMPILED_PRIMSIZE_union_u_hard": [r["frozen_transfer"]["union_u_hard"] for r in a1["COMPILED_PRIMSIZE"]],
            "COMPILED_PRIMSIZE_union_u5_a4": [r["frozen_transfer"]["union_u5_a4"] for r in a1["COMPILED_PRIMSIZE"]],
            "COMPILED_PRIMSIZE_new_u_hard": [r["frozen_transfer"]["frozen_new_u_hard"] for r in a1["COMPILED_PRIMSIZE"]],
            "COMPILED_PRIMSIZE_new_u5_a4": [r["frozen_transfer"]["frozen_new_u5_a4"] for r in a1["COMPILED_PRIMSIZE"]],
            "LITERAL_PRIMSIZE_union_u_hard": [r["frozen_transfer"]["union_u_hard"] for r in a1["LITERAL_PRIMSIZE"]],
            "LITERAL_PRIMSIZE_union_u5_a4": [r["frozen_transfer"]["union_u5_a4"] for r in a1["LITERAL_PRIMSIZE"]],
        },
        "e3_asymmetry_primsize0": {
            k: v
            for k, v in e3["D4_asymmetry_and_scaling"]["COMPILED_PRIMSIZE_seed0"].items()
            if k not in ("direct_eval", "self_application_eval")
        },
        "e3_aliasing_false_collisions": {
            "raw_sk_le6": {
                str(b["probe_tuples"]): b["false_collisions"]
                for b in e3["D3_saturated_ground_probe_aliasing"]["raw_sk_le6_proper"]["banks"]
            },
            "raw_sk_le6_plus_u_hard": {
                str(b["probe_tuples"]): b["false_collisions"]
                for b in e3["D3_saturated_ground_probe_aliasing"]["raw_sk_le6_plus_u_hard"]["banks"]
            },
        },
        "d6_classics_counts_eval_only": e3["D6_evaluator_only_classics"]["counts"],
        "verdicts": verdicts,
    }


def dump_json(path: Path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")


def run_all(out_dir: Path, package_dir: Path | None = None, scale: float = 1.0, skip_wall: bool = False):
    t_total = time.perf_counter()
    e1_spec, _e2_spec, e3_spec, reg_hashes = load_registries()
    lim = limits_from_spec(e1_spec)
    seeds = list(e1_spec["seeds"])
    w_allocs = int(e1_spec["budget"]["allocs_per_window"] * scale)
    windows = int(e1_spec["budget"]["windows"])
    total_allocs = w_allocs * windows
    frozen_extra = int(e1_spec["budget"]["frozen_transfer_allocs"] * scale)
    wall_sec = 0.2 if (scale < 1.0) else float(e1_spec["budget"]["wall_matched_sec"])
    rep_timing = int(e3_spec["repetition_timing"])

    out_dir.mkdir(parents=True, exist_ok=True)
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scale": scale,
    }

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
    print(f"[FKC-030] panels built in {time.perf_counter()-t0:.2f}s | {panel_sizes}", flush=True)

    # E1 arms
    t0 = time.perf_counter()
    prim_bfs_rec, prim_bfs_seen = run_prim_bfs(w_allocs, windows, lim, panels, extra_allocs=frozen_extra)
    prim_smp_recs = [run_prim_sample(s, w_allocs, windows, lim, panels) for s in seeds]
    lit_ps_recs = [
        run_learner_arm("LITERAL_PRIMSIZE", False, False, "primsize", w_allocs, windows, lim, panels,
                        seed=s, frozen_extra_allocs=frozen_extra)[0]
        for s in seeds
    ]
    exec_ps_recs = [
        run_learner_arm("COMPILED_EXEC_ONLY_PRIMSIZE", True, False, "primsize", w_allocs, windows, lim, panels,
                        seed=s, frozen_extra_allocs=frozen_extra)[0]
        for s in seeds
    ]
    cmp_ps_recs = []
    cmp_ps_lr0 = None
    for idx, s in enumerate(seeds):
        rec, lr = run_learner_arm(
            "COMPILED_PRIMSIZE", True, True, "primsize", w_allocs, windows, lim, panels,
            seed=s, frozen_extra_allocs=frozen_extra, export_hard_dag=(idx == 0), keep_learner=(idx == 0),
        )
        cmp_ps_recs.append(rec)
        if idx == 0:
            cmp_ps_lr0 = lr
    chg_ps_recs = [
        run_learner_arm("COMPILED_PRIMSIZE_CHARGED", True, True, "primsize", w_allocs, windows, lim, panels,
                        seed=s, charge_retention=True)[0]
        for s in seeds
    ]
    lit_ds_recs = [
        run_learner_arm("LITERAL_DAGSIZE", False, False, "dagsize", w_allocs, windows, lim, panels,
                        seed=s, frozen_extra_allocs=frozen_extra)[0]
        for s in seeds
    ]
    cmp_ds_recs = []
    cmp_ds_lr0 = None
    for idx, s in enumerate(seeds):
        rec, lr = run_learner_arm(
            "COMPILED_DAGSIZE", True, True, "dagsize", w_allocs, windows, lim, panels,
            seed=s, frozen_extra_allocs=frozen_extra, export_hard_dag=(idx == 0), keep_learner=(idx == 0),
        )
        cmp_ds_recs.append(rec)
        if idx == 0:
            cmp_ds_lr0 = lr
    e1_alloc_sec = round(time.perf_counter() - t0, 3)
    print(f"[FKC-030] E1 alloc arms done in {e1_alloc_sec:.2f}s", flush=True)

    t0 = time.perf_counter()
    if skip_wall:
        e1b_wall = {"wall_budget_sec": 0.0, "orders": [], "arms": {k: [{"u_hard": 0} for _ in seeds] for k in ("PRIM_BFS", "LITERAL_PRIMSIZE", "COMPILED_PRIMSIZE", "LITERAL_DAGSIZE", "COMPILED_DAGSIZE")}}
    else:
        e1b_wall = run_wall_matched_benchmark(seeds, wall_sec, lim, panels)
    e1_wall_sec = round(time.perf_counter() - t0, 3)
    print(f"[FKC-030] E1b wall-matched done in {e1_wall_sec:.2f}s", flush=True)

    # E2 arms
    t0 = time.perf_counter()
    od_g_recs = []
    od_g_lr0 = None
    for idx, s in enumerate(seeds):
        rec, lr = run_learner_arm(
            "OUT_DL_GREEDY", True, True, "out_dl", w_allocs, windows, lim, panels,
            seed=s, frozen_extra_allocs=frozen_extra, keep_learner=(idx == 0),
        )
        od_g_recs.append(rec)
        if idx == 0:
            od_g_lr0 = lr
    obs_max_dl = max(e.dl for e in od_g_lr0.bank)
    od_i_recs = []
    od_i_lr0 = None
    for idx, s in enumerate(seeds):
        rec, lr = run_learner_arm(
            "OUT_DL_INTERLEAVED", True, True, "out_dl_interleaved", w_allocs, windows, lim, panels,
            seed=s, frozen_extra_allocs=frozen_extra, keep_learner=(idx == 0),
        )
        od_i_recs.append(rec)
        if idx == 0:
            od_i_lr0 = lr
    cmp_uni_rec, cmp_uni_lr = run_learner_arm(
        "COMPILED_UNIFORM", True, True, "uniform", w_allocs, windows, lim, panels,
        frozen_extra_allocs=frozen_extra, keep_learner=True,
    )
    lit_uni_rec, _ = run_learner_arm(
        "LITERAL_UNIFORM", False, False, "uniform", w_allocs, windows, lim, panels,
        frozen_extra_allocs=frozen_extra,
    )
    rand_recs = [
        run_learner_arm(
            "COMPILED_RANDOM", True, True, "random", w_allocs, windows, lim, panels,
            seed=s, rand_key_min=2, rand_key_max=obs_max_dl,
        )[0]
        for s in seeds
    ]
    ss_profiles = {
        "COMPILED_PRIMSIZE_seed0": compute_stepping_stone_profile(cmp_ps_lr0, panels),
        "COMPILED_DAGSIZE_seed0": compute_stepping_stone_profile(cmp_ds_lr0, panels),
        "OUT_DL_GREEDY_seed0": compute_stepping_stone_profile(od_g_lr0, panels),
        "OUT_DL_INTERLEAVED_seed0": compute_stepping_stone_profile(od_i_lr0, panels),
        "COMPILED_UNIFORM": compute_stepping_stone_profile(cmp_uni_lr, panels),
    }
    e2_sec = round(time.perf_counter() - t0, 3)
    print(f"[FKC-030] E2 arms done in {e2_sec:.2f}s (obs_max_dl={obs_max_dl})", flush=True)

    # E3 reset controls + diagnostics D2-D6
    t0 = time.perf_counter()
    rst_ps_recs = [run_reset_arm("COMPILED_PRIMSIZE_RESET", "primsize", s, w_allocs, windows, lim, panels) for s in seeds]
    rst_ds_recs = [run_reset_arm("COMPILED_DAGSIZE_RESET", "dagsize", s, w_allocs, windows, lim, panels) for s in seeds]
    d2_fut = {
        "COMPILED_PRIMSIZE_seed0": compute_future_utility_diagnostic(cmp_ps_lr0, panels),
        "COMPILED_DAGSIZE_seed0": compute_future_utility_diagnostic(cmp_ds_lr0, panels),
        "OUT_DL_GREEDY_seed0": compute_future_utility_diagnostic(od_g_lr0, panels),
        "OUT_DL_INTERLEAVED_seed0": compute_future_utility_diagnostic(od_i_lr0, panels),
        "COMPILED_UNIFORM": compute_future_utility_diagnostic(cmp_uni_lr, panels),
    }
    d3_alias = run_d3_saturated_aliasing(cmp_ps_lr0, panels, lim)
    d4_asym = {
        "COMPILED_PRIMSIZE_seed0": run_d4_asymmetry_and_scaling(cmp_ps_lr0, prim_bfs_seen, panels, lim, total_allocs, rep_timing=rep_timing),
        "COMPILED_DAGSIZE_seed0": run_d4_asymmetry_and_scaling(cmp_ds_lr0, prim_bfs_seen, panels, lim, total_allocs, rep_timing=rep_timing),
    }
    d5_indep = {
        "COMPILED_PRIMSIZE_seed0": compute_ancestry_independence(cmp_ps_lr0, panels),
        "COMPILED_DAGSIZE_seed0": compute_ancestry_independence(cmp_ds_lr0, panels),
        "OUT_DL_GREEDY_seed0": compute_ancestry_independence(od_g_lr0, panels),
        "OUT_DL_INTERLEAVED_seed0": compute_ancestry_independence(od_i_lr0, panels),
    }
    d6_classics = run_d6_classics_eval_only(
        {
            "COMPILED_PRIMSIZE_seed0": cmp_ps_lr0,
            "COMPILED_DAGSIZE_seed0": cmp_ds_lr0,
            "OUT_DL_GREEDY_seed0": od_g_lr0,
            "OUT_DL_INTERLEAVED_seed0": od_i_lr0,
            "COMPILED_UNIFORM": cmp_uni_lr,
        },
        prim_bfs_seen,
        panels,
    )
    e3_sec = round(time.perf_counter() - t0, 3)
    print(f"[FKC-030] E3 + D2-D6 done in {e3_sec:.2f}s | total={time.perf_counter()-t_total:.2f}s", flush=True)

    budget_rec = {
        "windows": windows,
        "allocs_per_window": w_allocs,
        "total_exec_allocs": total_allocs,
        "frozen_transfer_allocs": frozen_extra,
        "wall_matched_sec": wall_sec,
    }
    e1_data = {
        "study": "E1_COMPILATION_AND_REUSE",
        "phase": "FKC-030",
        "base_commit": e1_spec["base_commit"],
        "registry_sha256": reg_hashes,
        "environment": env,
        "evaluator_limits": lim,
        "budget": budget_rec,
        "seeds": seeds,
        "panel_sizes": panel_sizes,
        "raw_sk_7_catalog": panels["raw_sk_7_meta"],
        "arms": {
            "PRIM_BFS": prim_bfs_rec,
            "PRIM_SAMPLE": prim_smp_recs,
            "LITERAL_PRIMSIZE": lit_ps_recs,
            "COMPILED_EXEC_ONLY_PRIMSIZE": exec_ps_recs,
            "COMPILED_PRIMSIZE": cmp_ps_recs,
            "COMPILED_PRIMSIZE_CHARGED": chg_ps_recs,
            "LITERAL_DAGSIZE": lit_ds_recs,
            "COMPILED_DAGSIZE": cmp_ds_recs,
        },
        "E1b_wall_matched": e1b_wall,
        "clocks": {"e1_alloc_sec": e1_alloc_sec, "e1_wall_matched_sec": e1_wall_sec},
    }
    e2_data = {
        "study": "E2_EVALUATION_AND_SCHEDULING",
        "phase": "FKC-030",
        "reused_from_e1": ["COMPILED_PRIMSIZE", "COMPILED_DAGSIZE"],
        "random_key_range": [2, obs_max_dl],
        "arms": {
            "OUT_DL_GREEDY": od_g_recs,
            "OUT_DL_INTERLEAVED": od_i_recs,
            "COMPILED_UNIFORM": cmp_uni_rec,
            "LITERAL_UNIFORM": lit_uni_rec,
            "COMPILED_RANDOM": rand_recs,
        },
        "stepping_stone_profiles": ss_profiles,
        "clocks": {"e2_sec": e2_sec},
    }
    e3_data = {
        "study": "E3_CUMULATIVE_AND_DIAGNOSTICS",
        "phase": "FKC-030",
        "reset_arms": {
            "COMPILED_PRIMSIZE_RESET": rst_ps_recs,
            "COMPILED_DAGSIZE_RESET": rst_ds_recs,
        },
        "D2_immediate_cost_vs_future_utility": d2_fut,
        "D3_saturated_ground_probe_aliasing": d3_alias,
        "D4_asymmetry_and_scaling": d4_asym,
        "D5_ancestry_independence_profile": d5_indep,
        "D6_evaluator_only_classics": d6_classics,
        "clocks": {"e3_sec": e3_sec, "total_wall_sec": round(time.perf_counter() - t_total, 3)},
    }

    verdicts = compute_verdicts(e1_data, e2_data, e3_data)
    summary = build_summary(e1_data, e2_data, e3_data, verdicts)

    dump_json(out_dir / "e1.json", e1_data)
    dump_json(out_dir / "e2.json", e2_data)
    dump_json(out_dir / "e3.json", e3_data)
    dump_json(out_dir / "summary.json", summary)

    if package_dir is not None:
        package_dir.mkdir(parents=True, exist_ok=True)
        zpath = package_dir / "run.zip"
        with ZipFile(zpath, "w", compression=ZIP_DEFLATED) as zf:
            for name in ("e1.json", "e2.json", "e3.json"):
                zf.write(out_dir / name, arcname=name)
        (package_dir / "summary.json").write_bytes((out_dir / "summary.json").read_bytes())
        lines = []
        for fn in ("run.zip", "summary.json"):
            h = sha256((package_dir / fn).read_bytes()).hexdigest()
            lines.append(f"{h}  {fn}")
        (package_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="Fresh scratch output directory")
    p.add_argument("--package", type=Path, default=None, help="Archive dir for run.zip/summary.json/SHA256SUMS")
    p.add_argument("--scale", type=float, default=1.0, help="Budget scale (<1.0 only for smoke tests)")
    p.add_argument("--skip-wall", action="store_true", help="Skip wall-matched benchmark (only for non-timing replay/smoke)")
    args = p.parse_args()
    res = run_all(args.out, package_dir=args.package, scale=args.scale, skip_wall=args.skip_wall)
    print(json.dumps(res["verdicts"], indent=2))
