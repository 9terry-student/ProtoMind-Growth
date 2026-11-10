"""CLI inspection tool for ProtoMind Track B v0.6 relation lifecycle and experiment results."""
import argparse
import json
from pathlib import Path


def inspect_summary(summary_path: Path, relation_id: str | None = None) -> None:
    data = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    print(f"Protocol: {data.get('protocol_version')} | Pilot: {data.get('pilot')}")
    for sc_name, sc_data in data.get("scenarios", {}).items():
        print(f"\n=== Scenario: {sc_name} ===")
        for cond, cdata in sc_data.get("by_condition", {}).items():
            m = cdata["metrics"]
            succ = m["goal_success_rate"]["mean"] * 100.0
            err = m["final_goal_error_mean"]["mean"]
            mse = m["one_step_mse"]["mean"]
            inv = m["invalid_relation_usage_rate"]["mean"] * 100.0
            susp = m["suspension_count"]["mean"]
            reac = m["reactivation_count"]["mean"]
            print(
                f"  [{cond}] {cdata['condition_name']:22s} | "
                f"Succ={succ:5.1f}% | Err={err:.4f} | 1-step MSE={mse:.6f} | "
                f"InvUse={inv:5.2f}% | Susp={susp:.1f} | Reac={reac:.1f}"
            )
        d_vs_c = sc_data.get("paired_comparisons", {}).get("D_vs_C", {})
        if d_vs_c:
            print(
                f"  -> D vs C diff: MSE={d_vs_c['one_step_mse']['mean_diff']:+.6f} "
                f"(d={d_vs_c['one_step_mse']['cohen_d']:+.2f}), "
                f"Err={d_vs_c['final_goal_error_mean']['mean_diff']:+.4f}, "
                f"Succ={d_vs_c['goal_success_rate']['mean_diff']*100:+.2f}%"
            )


def main():
    parser = argparse.ArgumentParser(description="Inspect Track B v0.6 experiment summaries")
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--relation", default=None)
    args = parser.parse_args()
    inspect_summary(args.summary, args.relation)


if __name__ == "__main__":
    main()
