"""Summarize raw development evidence and verify frozen custody."""
from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import statistics
import subprocess


BASE = "5070bb700292d3b0a09052766e7f5532991fea87"


def read(path):
    if path.suffix == ".gz":
        return json.loads(gzip.decompress(path.read_bytes()))
    return json.loads(path.read_bytes())


def suite(root):
    intent = read(root / "intent.json")
    ledger = read(root / "ledger.json")
    assert len(ledger) == len(intent["tasks"]), f"incomplete {root}"
    out = []
    for file, expected in ledger.items():
        path = root / file
        assert sha256(path.read_bytes()).hexdigest() == expected, path
        out.append(read(path))
    return out


def causal_summary(rows):
    output = {}
    for regime in sorted({row["regime"] for row in rows}):
        selection = [r for r in rows if regime == r["regime"]]
        claims = [r["candidates"].get(r["evaluator_truth"]["claim"], {}) for r in selection]
        tests = [c["qualification"] for c in claims if "qualification" in c]
        output[regime] = {
            "n": len(selection), "frozen_verified": sum(r["frozen_verified"] for r in selection),
            "intervention_eligible": sum(c.get("status") == "INTERVENTION_ELIGIBLE" for c in claims),
            "verified_action_interaction": sum(x["status"] == "CAUSAL_VERIFIED" for x in tests),
            "bounded_near_zero": sum(x["pair_confirmed_null"] for x in tests),
            "predictive_only_without_identifiable_route": sum(c.get("status") == "PREDICTIVE_ONLY" for c in claims),
            "first_stage_mean": statistics.mean(x["first_stage"] for x in tests) if tests else None,
            "observation_mse": statistics.mean(c["observational_mse"] for c in claims if c) if any(claims) else None,
            "constant_mse": statistics.mean(c["constant_mse"] for c in claims if c) if any(claims) else None,
            "mean_signed_effect": statistics.mean(x["signed_effect"] for x in tests) if tests else None,
            "verification_any_wrong_claim": sum(
                c.get("qualification", {}).get("status") == "CAUSAL_VERIFIED"
                for r in selection for cid, c in r["candidates"].items() if cid != r["evaluator_truth"]["claim"]),
        }
    return output


def stats(data, keys):
    output = {}
    for key in keys:
        present = [v[key] for v in data if key in v]
        if present:
            if all(isinstance(x, bool) for x in present):
                output[key] = [sum(present), len(present)]
            else:
                output[key] = statistics.mean(present)
    return output


def depth_summary(rows):
    output = {}
    for context in rows[0]["results"]:
        seen = [r["results"][context]["arms"] for r in rows]
        by_mode = {}
        for me in seen[0]:
            arm = [row[me] for row in seen]
            by_mode[me] = stats(arm, (
                "law_a_mse", "law_b_mse", "other_mse", "goal_success", "law_a_found", "concept_promoted", "law_b_found",
                "law_b_uses_concept", "restore_equal", "previous_b_held", "stale_rollback_refused",
                "cpu_seconds", "wall_seconds", "rss_before", "rss_after", "process_peak_working_set",
                "checkpoint_bytes", "candidate_evaluations", "flat_fits"))
            by_mode[me]["n"] = len(arm)
            for nested in ("mask_at_inference", "stale_at_inference"):
                targets = [v[nested] for v in arm if nested in v]
                if targets:
                    by_mode[me][nested] = {"n": len(targets), **stats(targets, ("law_b_mse", "goal_success"))}
        output[context] = by_mode
    return output


def legacy_summary(rows):
    output = {}
    for label in sorted({r["scenario"] for r in rows}):
        for sh in sorted({r.get("shift_kind", "") for r in rows if r["scenario"] == label}):
            selection = [r["arms"] for r in rows if r["scenario"] == label and r.get("shift_kind", "") == sh]
            output[label + (f":{sh}" if sh else "")] = {
                tag: {**stats([r[tag] for r in selection], (
                    "active_2d", "causal_labels_2d", "found_xor", "p1_law_a", "p1_law_b", "p1_both",
                    "shift_detected", "recovered", "structural_recovery", "retained_unaffected", "false_revision",
                    "shadow_goal_success", "joint", "candidate_evaluations")), "n": len(selection)}
                for tag in selection[0]
            }
    return output


def custody():
    freeze = Path("p18_m01_safety/artifacts/CONFIRMATION_FREEZE_M01.json")
    frozen = read(freeze)
    checked = {}
    for name, wanted in frozen["code_sha256"].items():
        p = Path(name)
        blob = subprocess.check_output(["git", "show", f"{BASE}:{name}"])
        checkout = p.read_bytes()
        git_hash = sha256(blob).hexdigest()
        local_hash = sha256(checkout).hexdigest()
        assert git_hash == wanted or local_hash == wanted
        assert blob.replace(b"\r\n", b"\n") == checkout.replace(b"\r\n", b"\n")
        checked[name] = {"git_sha256": git_hash, "checkout_sha256": local_hash, "freeze_sha256": wanted}
    names = ("p18_m01_safety/artifacts/CONFIRMATION_FREEZE_M01.json",
             "p18_m01_safety/artifacts/CONFIRMATION_RESULT_M01.json",
             "p18_m0_unified/artifacts/CONFIRMATION_RESULT_M0.json")
    artifacts = {name: sha256(Path(name).read_bytes()).hexdigest() for name in names}
    assert read(Path(names[1]))["freeze_sha256"] == artifacts[names[0]]
    assert artifacts[names[1]] == "2b4aaac68c6ed13498d188a62e8122b41fb368d0e9264597cdb34b9e6ade9b6e"
    diff = subprocess.check_output(["git", "diff", "--name-status", BASE], text=True).splitlines()
    return {"base": BASE, "frozen_code": checked, "result_hashes": artifacts, "branch_diff": diff}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    opts = parser.parse_args()
    root = opts.run_root
    initial = suite(root / "depth-v2")
    replay = suite(root / "revision-replay-v3")
    revision = suite(root / "revision-v3")
    same_rows = all(a["seed"] == b["seed"] and
                    all(a["results"][context][split] == b["results"][context][split]
                        for context in ("COLD_START", "AFTER_SHIFT")
                        for split in ("training", "validation", "test_panel", "monitor"))
                    for a, b in zip(initial, replay, strict=True))
    result = {"causal": causal_summary(suite(root / "causal-v2")),
              "depth": depth_summary(initial), "legacy": legacy_summary(suite(root / "legacy-v1")),
              "revision_v3": depth_summary(revision), "revision_replay_v3": depth_summary(replay),
              "same_rows_revision_replay": same_rows, "custody": custody()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
