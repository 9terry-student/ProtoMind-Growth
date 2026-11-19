"""Read the hash-pinned historical archive and diagnose each saved world."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from pm_autonomous.c15_fixture import stream
from pm_autonomous.c15_spec import SPEC
from pm_autonomous.c15_v2 import r2
from pm_autonomous.c15_worker import predict_two


def diagnose(bundle):
    receipt = json.loads(Path("evidence/c15_v2_candidate/DRIVE_READBACK.json").read_bytes())
    if sha256(bundle.read_bytes()).hexdigest() != receipt["download_sha256"]:
        raise ValueError("historical archive digest mismatch")
    result = {}
    with ZipFile(bundle) as z:
        def load(name):
            return json.loads(z.read("fresh/" + name))

        trusted = load("COMPLETE.json")["files"]
        for name, checksum in trusted.items():
            if sha256(z.read("fresh/" + name)).hexdigest() != checksum:
                raise ValueError(f"historical member digest mismatch: {name}")
        metrics, raws = load("metrics.json")["worlds"], load("raw.json")["worlds"]
        full_summary = load("metrics.json")["summary"]["track2"]
        for world, raw in zip(metrics, raws, strict=True):
            key = world["id"]
            assert key == raw["id"]
            trace = load(f"{key}/two-11.json")["trace"]
            states = load(f"{key}/two-11-inference.json")
            full = world["two"]["11"]
            no_memory = world["two"]["01"]
            m_loss_harm = {node: full["post"][node] - no_memory["post"][node] for node in ("A", "B")}
            q = raw["two"]["query"]
            y = {name: [r[2][i] for r in q] for i, name in enumerate(("A", "B"))}
            post_a_only = {"parent": states["pre"]["parent"],
                           "weights": [states["post"]["weights"][0], *states["pre"]["weights"][1:]]}
            post_b_only = {"parent": states["post"]["parent"],
                           "weights": [states["pre"]["weights"][0], states["post"]["weights"][1],
                                       states["pre"]["weights"][2]]}
            stages = {name: r2(y["B"], predict_two(state, [r[1] for r in q], [])["B"])
                      for name, state in (("A_only", post_a_only), ("B_only", post_b_only),
                                          ("joint", states["post"]))}
            assert abs(stages["joint"] - full["post"]["B"]) < 1e-12
            generator = stream(key, "two/coefficients")
            _, a1, _, b1, gu, bd, cx, cu = [
                generator.uniform(*SPEC["track2"][k]) for k in (
                    "A_old", "A_new", "B_old", "B_new", "A_action", "B_direct", "C_state", "C_action")]
            oracle = {"parent": 0, "weights": [[0, a1, gu], [0, bd, b1], [0, cx, cu]]}
            oracle_pred = predict_two(oracle, [r[1] for r in q], [])
            oracle_scores = {node: r2(y[node], oracle_pred[node]) for node in ("A", "B")}
            result[key] = {
                "event": trace["detector_events"], "parent": trace["parent"], "selected": trace["selected"],
                "accepted": [d["node"] for d in trace["decisions"] if d["accepted"]],
                "decisions": trace["decisions"], "fit_ids": trace["fit_ids"], "replay_ids": trace["replay"],
                "full_pre": full["pre"], "full_post": full["post"], "full_change": full["change"],
                "isolated_composed_B_r2": stages, "M_at_S1": m_loss_harm, "family_oracle_ceiling": oracle_scores,
                "categories": {
                    "missed_event": not trace["detector_events"],
                    "wrong_target": not {0, 1}.issubset(trace["selected"]),
                    "A_or_B_proposal_rejected": any(d["node"] in (0, 1) and not d["accepted"] for d in trace["decisions"]),
                    "A_gain_without_A_only_B_gain": full["change"]["A"] > 0 and stages["A_only"] <= full["pre"]["B"],
                    "direct_B_improved_composed_B_degraded": full["change"]["B_direct"] > 0 and full["change"]["B"] < 0,
                    "replay_harmed_node": [n for n, change in m_loss_harm.items() if change < 0],
                    "true_family_cannot_represent": any(v < 1 - 1e-12 for v in oracle_scores.values()),
                    "gate_approved_below_final_threshold": [
                        n for j, n in enumerate(("A", "B")) if full["post"][n] < .80
                        and any(d["accepted"] and d["node"] == j for d in trace["decisions"])],
                }
            }
    return {"scope": "historical synthetic archive only; evaluator-only coefficient ceiling",
            "archive_sha256": receipt["download_sha256"], "verified_internal_files": len(trusted),
            "historical_summary": {k: full_summary[k] for k in ("metrics", "verdict", "misses")}, "worlds": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.bundle), indent=2, allow_nan=False))
