"""CLI runner for FKC-029 prospective studies E1, E2, and D1."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import get_clock_info
from zipfile import ZIP_DEFLATED, ZipFile

from fkc004.lineage import dump

from .algebra_diag import run_e1
from .sk_learner import (
    build_panels,
    run_d1_diagnostics,
    run_learner_arm,
    run_prim_bfs,
    run_prim_sample,
    run_reset_arm,
)

HERE = Path(__file__).parent
E1_SPEC = json.loads((HERE / "registry/E1_FOUNDATION_DIAGNOSIS.json").read_bytes())
E2_SPEC = json.loads((HERE / "registry/E2_SK_DEVELOPMENT.json").read_bytes())
D1_SPEC = json.loads((HERE / "registry/D1_RECONSTRUCTION_AND_CAUSALITY.json").read_bytes())


def _limits():
    lim = E2_SPEC["evaluator_limits"]
    return {
        "max_steps": lim["max_steps"],
        "max_allocs": lim["max_allocs"],
        "max_arity": lim["max_arity"],
        "max_canon_depth": lim["max_canon_depth"],
    }


def compute_verdicts(e1_data, e2_data, d1_data):
    mdl_runs = e2_data["arms"]["COMPILED_MDL"]
    lit_mdl_runs = e2_data["arms"]["LITERAL_MDL"]
    rand_runs = e2_data["arms"]["COMPILED_RANDOM"]
    reset_runs = e2_data["arms"]["COMPILED_MDL_RESET"]
    sample_runs = e2_data["arms"]["PRIM_SAMPLE"]
    bfs = e2_data["arms"]["PRIM_BFS"]["final"]
    lit_uni = e2_data["arms"]["LITERAL_UNIFORM"]["final"]
    cmp_uni = e2_data["arms"]["COMPILED_UNIFORM"]["final"]
    cmp_ps = e2_data["arms"]["COMPILED_PRIMSIZE"]["final"]

    med_mdl = median(r["final"]["u_hard"] for r in mdl_runs)
    med_lit_mdl = median(r["final"]["u_hard"] for r in lit_mdl_runs)
    med_rand = median(r["final"]["u_hard"] for r in rand_runs)
    max_sample = max(r["final"]["u_hard"] for r in sample_runs)
    prim_best = max(bfs["u_hard"], max_sample)

    h2 = (med_mdl >= 2.0 * prim_best if prim_best > 0 else med_mdl > 0) and (med_mdl - prim_best >= 10)
    ctrl_best = max(lit_uni["u_hard"], cmp_uni["u_hard"], cmp_ps["u_hard"], med_rand)
    h3 = (med_mdl >= 1.5 * ctrl_best if ctrl_best > 0 else med_mdl > 0) and (med_mdl - ctrl_best >= 10)

    paired_alloc_wins = sum(
        1 for c, l in zip(mdl_runs, lit_mdl_runs, strict=True)
        if c["final"]["u_hard"] > l["final"]["u_hard"]
    )
    paired_rate_wins = sum(
        1 for c, l in zip(mdl_runs, lit_mdl_runs, strict=True)
        if (c["final"]["u_hard"] / max(c["final"]["wall_sec"], 1e-6))
        > (l["final"]["u_hard"] / max(l["final"]["wall_sec"], 1e-6))
    )
    h4 = (med_mdl > med_lit_mdl) and (paired_alloc_wins == len(mdl_runs)) and (paired_rate_wins == len(mdl_runs))

    reset_wins = sum(
        1 for c, r in zip(mdl_runs, reset_runs, strict=True)
        if c["final"]["u_hard"] > r["final"]["u_hard"]
    )
    max_cw = max(r["final"]["max_hard_cross_window_edges"] for r in mdl_runs)
    max_cw_dag = max(r["final"]["max_hard_cross_window_dag_edges"] for r in mdl_runs)
    h5a = (reset_wins == len(mdl_runs)) and (max_cw >= 3)

    asym = d1_data["D1b_asymmetry"]
    h5b = (
        asym["u_hard_found_by_mdl_seed0"] > 0
        and asym["bfs_recovery_fraction"] < 0.25
        and asym["verify_alloc_fraction_of_1500k"] < 0.10
    )

    return {
        **e1_data["verdicts"],
        "H2_primitive_gap": "SUPPORTED" if h2 else "NOT_SUPPORTED",
        "H3_consolidation_over_uniform_and_random": "SUPPORTED" if h3 else "NOT_SUPPORTED",
        "H4_compilation_causal_effect": "SUPPORTED" if h4 else "NOT_SUPPORTED",
        "H5a_cross_window_compounding": "SUPPORTED" if h5a else "NOT_SUPPORTED",
        "H5b_asymmetry": "SUPPORTED" if h5b else "NOT_SUPPORTED",
        "metrics": {
            "median_compiled_mdl_u_hard": med_mdl,
            "median_literal_mdl_u_hard": med_lit_mdl,
            "prim_bfs_u_hard": bfs["u_hard"],
            "max_prim_sample_u_hard": max_sample,
            "literal_uniform_u_hard": lit_uni["u_hard"],
            "compiled_uniform_u_hard": cmp_uni["u_hard"],
            "compiled_primsize_u_hard": cmp_ps["u_hard"],
            "median_compiled_random_u_hard": med_rand,
            "median_reset_u_hard": median(r["final"]["u_hard"] for r in reset_runs),
            "h4_paired_alloc_wins": paired_alloc_wins,
            "h4_paired_wall_rate_wins": paired_rate_wins,
            "h5a_paired_reset_wins": reset_wins,
            "h5a_max_hard_cross_window_chain_edges": max_cw,
            "h5a_max_hard_cross_window_dag_edges": max_cw_dag,
            "h5a_alternative_dag_edge_reading": "SUPPORTED" if (reset_wins == len(mdl_runs) and max_cw_dag >= 3) else "NOT_SUPPORTED",
        },
    }


def run_all(out_dir: Path, package_dir: Path | None = None):
    out_dir.mkdir(parents=True, exist_ok=False)
    clocks = {name: vars(get_clock_info(name)) for name in ("process_time", "perf_counter")}

    print("[FKC-029] Running E1 foundation diagnosis...", flush=True)
    e1_data = run_e1()
    dump(out_dir / "e1.json", {**e1_data, "clocks": clocks})
    print(f"[FKC-029] E1 done: {e1_data['verdicts']}", flush=True)

    limits = _limits()
    windows = E2_SPEC["budget"]["windows"]
    w_allocs = E2_SPEC["budget"]["allocs_per_window"]
    extra_allocs = w_allocs  # D1a held-out +250k extension window
    seeds = E2_SPEC["seeds"]

    panels = build_panels(limits)
    print(f"[FKC-029] Panels ready (u_hard={len(panels['u_hard'])}). Running PRIM_BFS...", flush=True)
    bfs_rec, bfs_seen = run_prim_bfs(w_allocs, windows, limits, panels, extra_allocs=extra_allocs)
    print(f"[FKC-029] PRIM_BFS done (u_hard={bfs_rec['final']['u_hard']}, wall={bfs_rec['final']['wall_sec']}s)", flush=True)
    sample_recs = [run_prim_sample(s, w_allocs, windows, limits, panels) for s in seeds]
    print(f"[FKC-029] PRIM_SAMPLE 5 seeds done (u_hard={[r['final']['u_hard'] for r in sample_recs]})", flush=True)
    lit_uni_rec, _ = run_learner_arm(
        "LITERAL_UNIFORM", False, "uniform", w_allocs, windows, limits, panels, extra_allocs=extra_allocs
    )
    print(f"[FKC-029] LITERAL_UNIFORM done (u_hard={lit_uni_rec['final']['u_hard']}, wall={lit_uni_rec['final']['wall_sec']}s)", flush=True)
    cmp_uni_rec, _ = run_learner_arm(
        "COMPILED_UNIFORM", True, "uniform", w_allocs, windows, limits, panels, extra_allocs=extra_allocs
    )
    print(f"[FKC-029] COMPILED_UNIFORM done (u_hard={cmp_uni_rec['final']['u_hard']}, wall={cmp_uni_rec['final']['wall_sec']}s)", flush=True)
    cmp_ps_rec, _ = run_learner_arm(
        "COMPILED_PRIMSIZE", True, "primsize", w_allocs, windows, limits, panels, extra_allocs=extra_allocs
    )
    print(f"[FKC-029] COMPILED_PRIMSIZE done (u_hard={cmp_ps_rec['final']['u_hard']}, wall={cmp_ps_rec['final']['wall_sec']}s)", flush=True)

    lit_mdl_recs = []
    cmp_mdl_recs = []
    mdl_seed0_learner = None
    for idx, s in enumerate(seeds):
        ext = extra_allocs if idx == 0 else 0
        # Alternate execution order across seeds to balance transient OS clock noise
        if idx % 2 == 0:
            c_rec, c_lr = run_learner_arm(
                "COMPILED_MDL", True, "mdl", w_allocs, windows, limits, panels,
                seed=s, extra_allocs=ext, export_hard_dag=(idx == 0),
            )
            l_rec, _ = run_learner_arm(
                "LITERAL_MDL", False, "mdl", w_allocs, windows, limits, panels,
                seed=s, extra_allocs=ext,
            )
        else:
            l_rec, _ = run_learner_arm(
                "LITERAL_MDL", False, "mdl", w_allocs, windows, limits, panels,
                seed=s, extra_allocs=ext,
            )
            c_rec, c_lr = run_learner_arm(
                "COMPILED_MDL", True, "mdl", w_allocs, windows, limits, panels,
                seed=s, extra_allocs=ext, export_hard_dag=(idx == 0),
            )
        cmp_mdl_recs.append(c_rec)
        lit_mdl_recs.append(l_rec)
        print(
            f"[FKC-029] Seed {s}: COMPILED_MDL u_hard={c_rec['final']['u_hard']} ({c_rec['final']['wall_sec']}s) | "
            f"LITERAL_MDL u_hard={l_rec['final']['u_hard']} ({l_rec['final']['wall_sec']}s)",
            flush=True,
        )
        if idx == 0:
            # Re-run clean Window-6 learner without extra_allocs for D1b exact 1.5M state
            _, mdl_seed0_learner = run_learner_arm(
                "COMPILED_MDL_SNAP", True, "mdl", w_allocs, windows, limits, panels, seed=s
            )

    rand_recs = [
        run_learner_arm("COMPILED_RANDOM", True, "random", w_allocs, windows, limits, panels, seed=s)[0]
        for s in seeds
    ]
    print(f"[FKC-029] COMPILED_RANDOM 5 seeds done (u_hard={[r['final']['u_hard'] for r in rand_recs]})", flush=True)
    reset_recs = [run_reset_arm(s, w_allocs, windows, limits, panels) for s in seeds]
    print(f"[FKC-029] COMPILED_MDL_RESET 5 seeds done (u_hard={[r['final']['u_hard'] for r in reset_recs]})", flush=True)

    e2_data = {
        "panel_sizes": {
            "u_core": len(panels["u_core"]),
            "u_ext": len(panels["u_ext"]),
            "u_hard": len(panels["u_hard"]),
            "u5_a3": len(panels["u5_a3"]),
            "u5_a4": len(panels["u5_a4"]),
            "raw_sk_7_distinct": len(panels["raw_sk_7"]),
            "raw_sk_7_in_u_core": sum(1 for k in panels["u_core"] if k in panels["raw_sk_7"]),
            "raw_sk_7_in_u_ext": sum(1 for k in panels["u_ext"] if k in panels["raw_sk_7"]),
        },
        "raw_sk_7_catalog": panels["raw_sk_7_meta"],
        "budget": E2_SPEC["budget"],
        "evaluator_limits": limits,
        "seeds": seeds,
        "arms": {
            "PRIM_BFS": bfs_rec,
            "PRIM_SAMPLE": sample_recs,
            "LITERAL_UNIFORM": lit_uni_rec,
            "COMPILED_UNIFORM": cmp_uni_rec,
            "COMPILED_PRIMSIZE": cmp_ps_rec,
            "LITERAL_MDL": lit_mdl_recs,
            "COMPILED_MDL": cmp_mdl_recs,
            "COMPILED_RANDOM": rand_recs,
            "COMPILED_MDL_RESET": reset_recs,
        },
        "clocks": clocks,
    }
    dump(out_dir / "e2.json", e2_data)

    d1_data = run_d1_diagnostics(
        mdl_seed0_learner, bfs_seen, panels, limits, rep_timing=D1_SPEC["repetition_timing"]
    )
    d1_data["D1a_extension_1750k"] = {
        "PRIM_BFS": bfs_rec["extended"],
        "LITERAL_UNIFORM": lit_uni_rec["extended"],
        "COMPILED_UNIFORM": cmp_uni_rec["extended"],
        "COMPILED_PRIMSIZE": cmp_ps_rec["extended"],
        "LITERAL_MDL_seed0": lit_mdl_recs[0]["extended"],
        "COMPILED_MDL_seed0": cmp_mdl_recs[0]["extended"],
    }
    dump(out_dir / "d1.json", {**d1_data, "clocks": clocks})

    verdicts = compute_verdicts(e1_data, e2_data, d1_data)
    summary = {
        "phase": "FKC-029",
        "base_commit": E1_SPEC["base_commit"],
        "panel_sizes": e2_data["panel_sizes"],
        "e1_ranks": [
            {
                "rank": r["rank"],
                "canonical_graphs": r["canonical_graphs"],
                "distinct_truth_tables": r["distinct_truth_tables"],
                "bijection_exact": r["bijection_exact"],
                "theorem_mismatches": r["theorem_mismatches"],
                "max_tree_size": r["max_tree_size"],
                "formula_max_2n1_cn2": r["formula_max_2n1_cn2"],
                "corpus_sharing_ratio": r["corpus_sharing_ratio"],
            }
            for r in e1_data["murskii_ranks"]
        ],
        "e1_nand": e1_data["nand_calibration"],
        "e1_carrier_reads": e1_data["carrier_recovery"]["table_reads"],
        "d1_asymmetry_core": {
            k: v for k, v in d1_data["D1b_asymmetry"].items()
            if not k.endswith("_ms")
        },
        "d1_aliasing": d1_data["D1c_ground_probe_aliasing"],
        "verdicts": verdicts,
    }
    dump(out_dir / "summary.json", summary)

    if package_dir is not None:
        package_dir.mkdir(parents=True, exist_ok=True)
        zpath = package_dir / "run.zip"
        with ZipFile(zpath, "w", compression=ZIP_DEFLATED) as zf:
            for name in ("e1.json", "e2.json", "d1.json"):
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
    p.add_argument("--package", type=Path, default=None, help="Optional archive directory for run.zip/summary.json/SHA256SUMS")
    args = p.parse_args()
    res = run_all(args.out, package_dir=args.package)
    print(json.dumps(res["verdicts"], indent=2))
