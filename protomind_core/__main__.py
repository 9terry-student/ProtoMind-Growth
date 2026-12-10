"""Minimal standalone CLI for running ProtoMindCore v1.9.0 without any fkc* code."""

import argparse
from . import CoreConfig, ProtoMindCore, __version__, dumps_strict_json


def main():
    ap = argparse.ArgumentParser(description=f"ProtoMindCore v{__version__} standalone runner")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--periods", type=int, default=4)
    ap.add_argument("--allocs-per-period", type=int, default=50000)
    ap.add_argument("--policy", choices=("uniform", "survival", "hindsight"), default="survival")
    ap.add_argument("--no-retain", action="store_true")
    ap.add_argument("--online-law-feedback", action="store_true")
    ap.add_argument(
        "--law-source",
        choices=("endogenous_unified", "endogenous_incremental", "endogenous", "batch"),
        default="endogenous_incremental",
    )
    ap.add_argument("--checkpoint-out", type=str, default=None)
    args = ap.parse_args()

    sched = [8, 6, 4, 4, 2, 2, 2, 0][: args.periods]
    if len(sched) < args.periods:
        sched.extend([2] * (args.periods - len(sched) - 1) + [0])
    cfg = CoreConfig(
        seed=args.seed,
        periods=args.periods,
        allocs_per_period=args.allocs_per_period,
        policy_mode=args.policy,
        policy_retain=(not args.no_retain) and args.policy != "uniform",
        online_law_feedback=bool(args.online_law_feedback),
        law_feedback_source=args.law_source if args.online_law_feedback else "none",
        tool_add_schedule=sched,
    )
    core = ProtoMindCore(cfg)
    core.run_all_periods()
    if args.checkpoint_out:
        with open(args.checkpoint_out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(dumps_strict_json(core.checkpoint()))
    summary = {
        "core_version": __version__,
        "seed": args.seed,
        "policy_mode": cfg.policy_mode,
        "policy_retain": cfg.policy_retain,
        "online_law_feedback": cfg.online_law_feedback,
        "periods": core.completed_periods,
        "exec_allocs": core.exec_allocs,
        "theory_allocs": core.theory_allocs,
        "discovered_unique": len(core.discovered),
        "bank_size": len(core.id_key),
        "promoted_tools": len(core.promoted_tool_eids),
        "online_law_evals_saved": core.online_law_evals_saved,
        "dangling_or_cyclic_errors": core.dangling_or_cyclic_errors,
        "wall_sec": round(core.wall_sec, 4),
    }
    print(dumps_strict_json(summary, indent=2))


if __name__ == "__main__":
    main()
