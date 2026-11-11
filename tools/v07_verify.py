"""Validate completed research artifacts without changing the agent or old assets."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from track_b_origin.persistence import write_json
from track_b_v07.experiment import CONDITIONS, ROOT, SCENARIOS


def read_runs(folder):
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (folder/"runs").glob("*.json")}


def exact_pairs(reference, replay):
    full, repeated = read_runs(reference), read_runs(replay)
    checks = []
    for name, r in repeated.items():
        old = full[name]
        checks.append(dict(run=name, trajectory=old["integrity"]["trajectory_sha256"] == r["integrity"]["trajectory_sha256"],
            episode_logs=old["episode_logs"] == r["episode_logs"],
            probe=old["probe"] == r["probe"],
            monitor=old["monitor_summary"] == r["monitor_summary"],
            metrics={k:v for k,v in old["metrics"].items() if k != "compute_cost"} ==
                    {k:v for k,v in r["metrics"].items() if k != "compute_cost"}))
    if not all(all(v for k,v in c.items() if k != "run") for c in checks):
        raise AssertionError("Replay/resume mismatch")
    return checks


def verify():
    folder = ROOT / "results/v07_confirmation"
    runs = read_runs(folder)
    expected = {f"{sc}_seed{s}_{c}" for sc in SCENARIOS for s in range(3) for c in CONDITIONS}
    assert set(runs) == expected, (len(runs), len(expected))
    for name, r in runs.items():
        metrics = r["metrics"]
        eps = sum(n for _,n in SCENARIOS[r["scenario"]])
        assert metrics["total_environment_steps"] == (eps+16)*12
        assert metrics["probe_actions"] <= 4*eps
        assert metrics["exploration_steps"] == 9*eps
        assert r["integrity"]["model_unchanged"] and r["integrity"]["original_edge_weights_intact"]
        for event in r["probe"]["logs"]:
            ep = r["episode_logs"][event["episode"]]
            assert event["step"] >= ep["horizon"]
    subprocess.run(["git", "diff", "--exit-code", "dd717f7", "--", "track_b_origin", "track_b_v02",
        "track_b_v03", "track_b_v04", "track_b_v05", "track_b_v05_relation_diagnostic",
        "track_b_v06", "results/v06_confirm"], cwd=ROOT,check=True)
    manifest = json.loads((ROOT/"evidence/manifest.json").read_text(encoding="utf-8"))
    for row in manifest["files"]:
        assert hashlib.sha256((ROOT/row["path"]).read_bytes()).hexdigest() == row["sha256"]
    dev = exact_pairs(ROOT/"results/v07_development", ROOT/"results/v07_development_replay")
    resumed = exact_pairs(folder,ROOT/"results/v07_cli_resume")
    assert len(dev) == 6 and len(resumed) == 18
    common = json.loads((folder/"common_evaluation.json").read_text(encoding="utf-8"))
    assert len(common["details"]) == 162 and len(common["no_probe_checks"]) == 18
    result = dict(confirmation_runs=len(runs),original_code_and_v06_results_unchanged=True,
        official_evidence_hashes_intact=True,matched_environment_budget=True,
        development_replays=dev,cli_resume_checks=resumed,
        no_probe_control_checks=common["no_probe_checks"],
        runtime_sha256=json.loads((folder/"execution_lock.json").read_text())["code_sha256"])
    write_json(ROOT/"results/v07_verification.json",result)
    print("Verified 162 runs, 6 development replays, 18 CLI resumes and 18 no-probe controls")


if __name__ == "__main__":
    verify()
