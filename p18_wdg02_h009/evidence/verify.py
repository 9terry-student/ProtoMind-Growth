"""Verify H009 local phase receipts, raw prediction locks and protected diff inputs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from p18_wdg02_h009.operations import digest


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_world(path, phase, cfg, fingerprint, totals):
    receipt = read(path)
    world = receipt["result"]
    assert receipt["fingerprint"] == fingerprint
    attempt = path.parent / "attempts" / receipt["attempt"]
    assert {p.name: sha(p) for p in attempt.iterdir()} == receipt["artifacts"]
    assert read(attempt / path.name) == world
    assert world["seed"] in cfg["families"][world["family"]]
    if phase == "phase2":
        actual = {(c["K"], c["n_post_steps"], c["arm"]) for c in world["cells"]}
        expected = {(k, n, a) for k in cfg["K_grid"] for n in cfg["n_post_grid"] for a in cfg["arms"]}
        assert actual == expected and len(world["cells"]) == len(expected)
    else:
        assert set(world["arms"]) == set(cfg["arms"])
    if phase == "phase1":
        assert set(world["post_discovery_interventions"]) == set(cfg["post_discovery_interventions"])
    if phase == "phase4":
        assert world["arms"]["RESTORE_C1_PRE_C"]["exact_restore_match_d"]

    pending = None
    fm_seen = {}
    model_costs = 0.0
    per_arm = []
    evaluator_pid_count = set()
    zero_shot_locks = 0
    event_types = Counter()
    for line in (attempt / "EXCHANGE.jsonl").read_text().splitlines():
        event = json.loads(line)
        kind, row = event["event"], event["data"]
        event_types[kind] += 1
        if kind in {"request", "prediction_lock"}:
            assert pending is None
            req = row["payload"]
            assert digest(req) == row["sha256"]
            is_lock = "_score" in req["op"] or req["op"] == "fm_query_d"
            assert (kind == "prediction_lock") == is_lock
            pending = req, row["sha256"]
            totals["locked_requests" if is_lock else "other_requests"] += 1
        elif kind == "response":
            req, req_sha = pending
            assert req_sha == row["request_sha256"]
            assert row["payload"]["ok"]
            if req["op"] == "fm_query_d":
                key = req["sid"], req["menu_id"]
                obs = row["payload"]
                assert fm_seen.setdefault(key, obs) == obs
            if req["op"] == "comp_score_goals":
                trajectories = row["payload"]["trajectories"]
                assert len(trajectories) == len(req["action_seqs"])
                for t, actions in zip(trajectories, req["action_seqs"]):
                    assert [s["action"] for s in t] == actions
                    assert all(s1["next_x"] == s2["x"] for s1, s2 in zip(t, t[1:]))
                totals["actual_goal_trajectories"] += len(trajectories)
            pending = None
        elif kind == "checkpoint":
            ckpt = read(attempt / (row["label"] + ".checkpoint.json"))
            assert digest(ckpt) == row["sha256"]
            totals["checkpoint_files"] += 1
        elif kind == "pre_d_prediction_lock":
            zero_shot_locks += 1
        elif kind == "fit_predict_plan_cost":
            model_costs += row["process_cpu_seconds"]
            per_arm.append(row["process_cpu_seconds"])
        elif kind == "finish_world":
            totals["worker_cpu_seconds"] += row["process_cpu_seconds"]
    assert pending is None
    assert event_types["start_world"] == event_types["finish_world"] == 1
    if phase == "phase4":
        assert zero_shot_locks == len(cfg["arms"])
    totals["pre_d_prediction_locks"] += zero_shot_locks
    totals["model_cpu_seconds"] += model_costs
    totals["fit_predict_cost_records"] += len(per_arm)
    totals["worlds"] += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    protocol = read(args.out / "H009_PROTOCOL.json")
    total = {}
    seed_audit = read(args.raw / "SEED_AUDIT.json")
    assert seed_audit["passed"] and seed_audit["total_h009_seeds"] == 140
    for phase, cfg in protocol["phases"].items():
        counts = Counter()
        folder = args.raw / f"{phase}_v1"
        complete = read(folder / "COMPLETE.json")
        assert seed_audit["fingerprint"] == complete["fingerprint"]
        expected = {f"{f}_{s}.json" for f, roots in cfg["families"].items() for s in roots}
        assert set(complete["result_files"]) == expected
        for name in sorted(expected):
            check_world(folder / name, phase, cfg, complete["fingerprint"], counts)
        total[phase] = dict(counts)
    (args.out / "evidence" / "RAW_VALIDATION.json").write_text(
        json.dumps(total, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(total, indent=2))


if __name__ == "__main__":
    main()
