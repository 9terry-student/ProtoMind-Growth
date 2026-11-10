"""Locked A/B/C/D comparison experiment runner for ProtoMind Track B v0.6.

Compares:
- Condition A: Node-only planning
- Condition B: Existing v0.5 fixed graph
- Condition C: v0.6 static relation validation & masking
- Condition D: v0.6 online relation revalidation & adaptive graph

Across:
- Stationary regimes: E5, E5-Null, E5-Shift, E5-Changed
- Multi-phase online regime switches:
  - Switch-Changed: E5 -> E5-Changed -> E5
  - Switch-Null: E5 -> E5-Null -> E5
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from track_b_origin.persistence import load_checkpoint, write_json
from track_b_origin.world_model import WorldModel
from .loop import CONDITIONS, CONDITION_NAMES, ContinuousPlanningLoop, file_sha256

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

SEEDS = ((157, 8101), (283, 9301), (409, 10901))
FORMAL_RUN_NAMES = ("E5-m157-e8101", "E5-m283-e9301", "E5-m409-e10901")

STATIONARY_REGIMES = ("E5", "E5-Null", "E5-Shift", "E5-Changed")
DYNAMIC_SCHEDULES = {
    "E5->E5-Changed->E5": [("E5", 12), ("E5-Changed", 24), ("E5", 24)],
    "E5->E5-Null->E5": [("E5", 12), ("E5-Null", 24), ("E5", 24)],
}


def resolve_checkpoint_path(seed_idx: int, checkpoint_root: Path) -> Path:
    run_name = FORMAL_RUN_NAMES[seed_idx]
    candidates = [
        checkpoint_root / f"E5_seed{seed_idx}" / "runs" / run_name / "graph_checkpoint.pt",
        checkpoint_root / run_name / "graph_checkpoint.pt",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Could not find official v0.5 checkpoint for seed {seed_idx} in {checkpoint_root}")


def load_v05_frozen_checkpoint(seed_idx: int, checkpoint_root: Path, device: str = "cpu"):
    ckpt_path = resolve_checkpoint_path(seed_idx, checkpoint_root)
    ckpt_sha = file_sha256(ckpt_path)
    ckpt = load_checkpoint(ckpt_path, device)
    model = WorldModel(device)
    model.restore(ckpt["model"])
    cells = tuple(ckpt["bank"].live.values())
    edges = ckpt["graph"].approved(cells)
    return model, cells, edges, ckpt_path, ckpt_sha


def paired_effect_stats(vals_a: list[float], vals_b: list[float]) -> dict:
    arr_a = np.asarray(vals_a, dtype=np.float64)
    arr_b = np.asarray(vals_b, dtype=np.float64)
    diff = arr_a - arr_b
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    cohen_d = float(mean_diff / sd_diff) if sd_diff > 1e-12 else 0.0
    return {
        "mean_diff": mean_diff,
        "sd_diff": sd_diff,
        "per_seed_diff": [float(x) for x in diff],
        "cohen_d": cohen_d,
    }


def aggregate_scenario_results(per_seed_runs: dict) -> dict:
    """Aggregate metrics across seeds for a scenario, computing mean, SD, and paired comparisons."""
    metric_keys = (
        "goal_success_rate",
        "reachable_goal_success_rate",
        "final_goal_error_mean",
        "one_step_mse",
        "horizon_one_step_mse",
        "adaptation_experience_steps_mean",
        "adaptation_episodes_mean",
        "invalid_relation_usage_rate",
        "invalid_relation_plan_usage_rate",
        "invalid_relation_step_uses",
        "suspension_count",
        "reactivation_count",
        "revision_count",
        "planned_action_change_rate_vs_node",
        "planned_action_change_rate_vs_fixed",
        "first_action_change_rate_vs_fixed",
    )

    by_condition = {}
    for cond in CONDITIONS:
        runs = [per_seed_runs[s][cond] for s in sorted(per_seed_runs.keys())]
        agg = {"condition": cond, "condition_name": CONDITION_NAMES[cond], "seed_count": len(runs), "metrics": {}}
        for mk in metric_keys:
            vals = [r["metrics"][mk] for r in runs if r["metrics"].get(mk) is not None]
            if vals:
                agg["metrics"][mk] = {
                    "mean": float(np.mean(vals)),
                    "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                    "per_seed": [float(v) for v in vals],
                }
        wall_vals = [r["metrics"]["compute_cost"]["wall_seconds"] for r in runs]
        rss_vals = [r["metrics"]["compute_cost"]["cpu_peak_rss_bytes"] for r in runs]
        agg["metrics"]["wall_seconds"] = {
            "mean": float(np.mean(wall_vals)),
            "sd": float(np.std(wall_vals, ddof=1)) if len(wall_vals) > 1 else 0.0,
            "per_seed": [float(v) for v in wall_vals],
        }
        agg["metrics"]["cpu_peak_rss_bytes"] = {
            "mean": float(np.mean(rss_vals)),
            "max": int(np.max(rss_vals)),
            "per_seed": [int(v) for v in rss_vals],
        }
        by_condition[cond] = agg

    # Paired comparisons focusing on D vs C (core question), D vs B, and D vs A
    comparisons = {}
    for pair_label, (c1, c2) in (("D_vs_C", ("D", "C")), ("D_vs_B", ("D", "B")), ("D_vs_A", ("D", "A")), ("C_vs_B", ("C", "B"))):
        comp = {}
        for mk in (
            "goal_success_rate",
            "final_goal_error_mean",
            "one_step_mse",
            "adaptation_experience_steps_mean",
            "invalid_relation_usage_rate",
        ):
            v1 = [per_seed_runs[s][c1]["metrics"][mk] for s in sorted(per_seed_runs.keys())]
            v2 = [per_seed_runs[s][c2]["metrics"][mk] for s in sorted(per_seed_runs.keys())]
            comp[mk] = paired_effect_stats(v1, v2)
        comparisons[pair_label] = comp

    return {"by_condition": by_condition, "paired_comparisons": comparisons}


def run_experiment_suite(
    out_dir: Path,
    checkpoint_root: Path = Path("/tmp/drive_evidence/formal"),
    device: str = "cpu",
    seeds: tuple[int, ...] = (0, 1, 2),
    pilot: bool = False,
    stop: bool = False,
    resume: bool = False,
) -> dict:
    out_dir = Path(out_dir)
    runs_dir = out_dir / "runs"
    ckpt_dir = out_dir / "checkpoints"
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    began = perf_counter()

    stationary_ep_count = 18 if pilot else 36
    warmup_ep_count = 12 if pilot else 16
    validate_interval = 3 if pilot else 4

    scenarios_spec = {kind: [(kind, stationary_ep_count)] for kind in STATIONARY_REGIMES}
    if pilot:
        scenarios_spec["E5->E5-Changed->E5"] = [("E5", 9), ("E5-Changed", 21), ("E5", 21)]
        scenarios_spec["E5->E5-Null->E5"] = [("E5", 9), ("E5-Null", 21), ("E5", 21)]
    else:
        scenarios_spec.update(DYNAMIC_SCHEDULES)

    all_scenario_runs = {sc: {} for sc in scenarios_spec}
    transition_logs = []
    per_seed_rows = []

    for sc_idx, (sc_name, schedule) in enumerate(scenarios_spec.items()):
        safe_sc = sc_name.replace("->", "_")
        for s_idx in seeds:
            model_seed, env_seed = SEEDS[s_idx]
            # Strictly separate pilot evaluation seeds from confirmation evaluation seeds
            eval_seed = (99000 if pilot else 45000) + env_seed + sc_idx * 1000
            all_scenario_runs[sc_name][s_idx] = {}

            for cond in CONDITIONS:
                run_id = f"{safe_sc}_seed{s_idx}_{cond}"
                result_file = runs_dir / f"{run_id}.json"
                ckpt_file = ckpt_dir / f"{run_id}.pt"

                if resume and result_file.exists():
                    res = json.loads(result_file.read_text(encoding="utf-8"))
                else:
                    torch.manual_seed(model_seed)
                    model, cells, edges, src_ckpt_path, src_ckpt_sha = load_v05_frozen_checkpoint(
                        s_idx, checkpoint_root, device
                    )
                    loop = ContinuousPlanningLoop(
                        condition=cond,
                        model=model,
                        cells=cells,
                        approved_edges=edges,
                        source_checkpoint_path=src_ckpt_path,
                        source_checkpoint_sha256=src_ckpt_sha,
                        seed=eval_seed,
                        validate_every_episodes=validate_interval,
                        static_warmup_episodes=warmup_ep_count,
                    )
                    total_eps = sum(n for _, n in schedule)
                    stop_at = (total_eps // 2) if stop else None
                    res = loop.run_schedule(
                        schedule,
                        checkpoint_path=ckpt_file,
                        stop_after_episodes=stop_at,
                        resume=resume,
                    )
                    if stop:
                        continue
                    res["scenario"] = sc_name
                    res["seed_index"] = int(s_idx)
                    res["model_seed"] = int(model_seed)
                    res["eval_seed"] = int(eval_seed)
                    res["pilot"] = bool(pilot)
                    write_json(result_file, res)

                all_scenario_runs[sc_name][s_idx][cond] = res
                m = res["metrics"]
                per_seed_rows.append(
                    {
                        "scenario": sc_name,
                        "seed_index": int(s_idx),
                        "model_seed": int(model_seed),
                        "eval_seed": int(eval_seed),
                        "condition": cond,
                        "condition_name": CONDITION_NAMES[cond],
                        "goal_success_rate": m["goal_success_rate"],
                        "goal_success_count": m["goal_success_count"],
                        "total_planning_episodes": m["total_planning_episodes"],
                        "reachable_goal_success_rate": m["reachable_goal_success_rate"],
                        "final_goal_error_mean": m["final_goal_error_mean"],
                        "one_step_mse": m["one_step_mse"],
                        "horizon_one_step_mse": m["horizon_one_step_mse"],
                        "adaptation_experience_steps_mean": m["adaptation_experience_steps_mean"],
                        "adaptation_episodes_mean": m["adaptation_episodes_mean"],
                        "invalid_relation_usage_rate": m["invalid_relation_usage_rate"],
                        "invalid_relation_plan_usage_rate": m["invalid_relation_plan_usage_rate"],
                        "invalid_relation_step_uses": m["invalid_relation_step_uses"],
                        "suspension_count": m["suspension_count"],
                        "reactivation_count": m["reactivation_count"],
                        "revision_count": m["revision_count"],
                        "planned_action_change_rate_vs_node": m["planned_action_change_rate_vs_node"],
                        "planned_action_change_rate_vs_fixed": m["planned_action_change_rate_vs_fixed"],
                        "first_action_change_rate_vs_fixed": m["first_action_change_rate_vs_fixed"],
                        "wall_seconds": m["compute_cost"]["wall_seconds"],
                        "cpu_peak_rss_bytes": m["compute_cost"]["cpu_peak_rss_bytes"],
                        "model_unchanged": res["integrity"]["model_unchanged"],
                        "original_edge_weights_intact": res["integrity"]["original_edge_weights_intact"],
                    }
                )
                if res.get("monitor_summary"):
                    transition_logs.append(
                        {
                            "scenario": sc_name,
                            "seed_index": int(s_idx),
                            "condition": cond,
                            "state_counts": res["monitor_summary"]["state_counts"],
                            "total_suspensions": res["monitor_summary"]["total_suspensions"],
                            "total_reactivations": res["monitor_summary"]["total_reactivations"],
                            "total_revisions": res["monitor_summary"]["total_revisions"],
                            "transition_log": res["monitor_summary"]["transition_log"],
                            "edge_1_history": res["monitor_summary"]["relations"].get("1", {}).get("state_history", []),
                        }
                    )

    if stop:
        return {"status": "STOPPED_AT_MIDPOINT", "out_dir": str(out_dir)}

    # Write per-seed CSV and JSON
    csv_path = out_dir / "per_seed_comparison.csv"
    if per_seed_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_seed_rows)
    write_json(out_dir / "per_seed_comparison.json", per_seed_rows)
    write_json(out_dir / "relation_transition_logs.json", transition_logs)

    scenario_summaries = {
        sc_name: aggregate_scenario_results(all_scenario_runs[sc_name])
        for sc_name in scenarios_spec
    }

    summary = {
        "protocol_version": "Track_B_v0.6_Online_Relation_Validation_and_Adaptive_Planning",
        "pilot": bool(pilot),
        "seeds": [list(SEEDS[s]) for s in seeds],
        "scenarios": scenario_summaries,
        "total_wall_seconds": float(perf_counter() - began),
        "integrity_hashes": {
            "per_seed_comparison_csv_sha256": file_sha256(csv_path) if csv_path.exists() else None,
            "per_seed_comparison_json_sha256": file_sha256(out_dir / "per_seed_comparison.json"),
            "relation_transition_logs_sha256": file_sha256(out_dir / "relation_transition_logs.json"),
        },
    }
    write_json(out_dir / "v06_comparison_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="ProtoMind Track B v0.6 A/B/C/D Experiment Runner")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--checkpoint-root", default=Path("/tmp/drive_evidence/formal"), type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    res = run_experiment_suite(
        out_dir=args.out,
        checkpoint_root=args.checkpoint_root,
        device=args.device,
        seeds=tuple(args.seed),
        pilot=args.pilot,
        stop=args.stop,
        resume=args.resume,
    )
    print("v0.6 experiment status:", res.get("status", "COMPLETED"), "out:", args.out, flush=True)


if __name__ == "__main__":
    main()
