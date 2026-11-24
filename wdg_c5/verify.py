
"""Check preserved journals, archive checkpoints and score the frozen criteria."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

from wdg01a.common import check, digest, encode
from wdg_c3.analyze import failed_journals, normalize_journal
from wdg_c5.run import HERE, read

EVIDENCE = HERE / "evidence"
STATE = Path.home() / ".local/state"
FULL = "GROWTH_FULL"
CONTROLS = ("GROWTH_BLOCK", "SAME_STATE_REMOVE_NODE")


def save(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(blob)


def save_json(path, item):
    save(path, (json.dumps(item, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def normalized(row):
    if isinstance(row, list):
        return [normalized(x) for x in row]
    if not isinstance(row, dict):
        return row
    out = {}
    for k, v in row.items():
        if k == "journal":
            out[k] = normalize_journal(v)
        elif k == "checkpoint":
            out[k] = {"state_sha256": v["state_sha256"]}
        elif k not in {"mount", "resources", "wall_seconds"}:
            out[k] = normalized(v)
    return out


def archive_state(row, path, label):
    p = path / "state/final.pkl"
    data = p.read_bytes()
    expected = row["checkpoint"]
    check(sha256(data).hexdigest() == expected["sha256"] and len(data) == expected["bytes"],
          f"checkpoint byte mismatch: {label}")
    check(digest(row.get("final", row.get("state"))) == expected["state_sha256"],
          f"checkpoint semantic hash mismatch: {label}")
    name = "states/" + label + ".pkl.gz"
    save(EVIDENCE / name, gzip.compress(data, mtime=0))
    return {**expected, "path": name}


def score_root(row, design):
    if row["status"] != "COMPLETED":
        return row
    full = row["final"]["models"][FULL]
    observed = {k: v["observations"] for k, v in row["source"].items()}
    observed["C"] = [x["row"] for x in row["target"]]
    for arm, state in row["final"]["models"].items():
        history = (dict(observed, A=[], B=[]) if arm == "FRESH_CORE" else observed)
        check(digest(history) == state["history_sha256"], f"incorrect observed history: {arm}")
    mse = {stage: {k: v["mse"] for k, v in values.items()} for stage, values in row["stages"].items()}
    at = mse[str(design["primary_stage"])]
    final_goals = {k: {x: v[x] for x in ("success", "regret", "actions")} for k, v in row["goals"].items()}
    delta = {world: row["retention"][world]["archive"]["mse"] - row["before"][world]["archive"]["mse"]
             for world in "AB"}
    gate = design["gate"]
    comparisons = {}
    for arm in CONTROLS if final_goals else ():
        gain = at[arm] - at[FULL]
        comparisons[arm] = {
            "qualified": at[arm] >= design["noise_variance"],
            "absolute_gain": gain, "relative_gain": gain / at[arm] if at[arm] else None,
            "gain_pass": gain >= max(gate["absolute"], at[arm] * gate["relative"]),
            "success_noninferior": final_goals[FULL]["success"] >= final_goals[arm]["success"],
            "excess_regret": final_goals[FULL]["regret"] - final_goals[arm]["regret"],
        }
    qualifies = bool(comparisons) and all(c["qualified"] for c in comparisons.values())
    passed = (qualifies and delta["A"] <= gate["noninferiority_a_mse"]
              and all(c["gain_pass"] and c["success_noninferior"]
                      and c["excess_regret"] <= gate["regret_max_excess"] for c in comparisons.values()))
    first_crossing = {arm: next((int(i) for i in design["stages"]
                                if mse.get(str(i), {}).get(arm, float("inf")) <= design["efficiency_target"]), None)
                      for arm in at}
    return {"status": row["status"], "family": row["family"], "stages_mse": mse, "goals": final_goals,
            "archive_delta_mse": delta, "comparisons": comparisons, "qualifies": qualifies, "passes": passed,
            "first_measured_c_exposure_at_target": first_crossing,
            "parameter_counts": {k: v["params"] for k, v in row["final"]["models"].items()},
            "growth_trace": full["growth_trace"], "graph": full["dependency_graph"],
            "revision_events": full["revision_events"],
            "matched_actual_observation_histories": True,
            "training_observed_rows": sum(len(x["observations"]) for x in row["source"].values()) + len(row["target"]),
            "cost": row["resources"], "wall": row["wall_seconds"],
            "sealed_pairs": len(row["journal"]) // 3}


def continuation(row, design):
    if row["status"] != "COMPLETED":
        return row
    out = {}
    for k, v in row["branches"].items():
        full = v["state"]["models"][FULL]
        initial = v["initial"]["models"][FULL]
        out[k] = {"before": {j: m[FULL]["mse"] for j, m in v["before"].items()},
                  "after": {j: m[FULL]["mse"] for j, m in v["after"].items()},
                  "initial_graph": initial["dependency_graph"], "final_graph": full["dependency_graph"],
                  "growth_trace": full["growth_trace"],
                  "new_revision_events": full["revision_events"][len(initial["revision_events"]):],
                  "cost": v["resources"], "sealed_pairs": len(v["journal"]) // 3}
    ctrl, changed = out["unchanged"], out["counterexample"]
    excess = changed["after"]["legacy"] - ctrl["after"]["legacy"]
    gain = (ctrl["after"]["changed"] - changed["after"]["changed"]) / ctrl["after"]["changed"]
    cut = design["continuation"]
    return {"same_next_updates": row["equal_next_updates"], "frozen_forecasts_match": row["restore_sealed_forecasts"],
            "branches": out, "legacy_excess_mse_vs_unchanged": excess, "changed_relative_gain": gain,
            "joint_gate": gain >= cut["changed_relative_gain"] and excess <= cut["memory_mse_max_excess"]}


def main():
    design = read(HERE / "design.json")
    custody, summary = {}, {}
    for phase, variants, roots in (
        ("diagnostic", ("v1",), [str(read(HERE / "diagnostic.json")["root"])]),
        ("main", ("primary-v1", "replay-v1"), [str(r["root"]) for r in design["roots"]]),
        ("continuation", ("primary-v1", "replay-v1"), [str(design["continuation"]["new_seed"])]),
    ):
        by_run = {}
        for variant in variants:
            base = STATE / f"wdg-c5-{phase}-{variant}"
            rows = {k: read(base / k / "result.json") for k in roots}
            for root, row in rows.items():
                path = base / root
                label = f"{phase}/{variant}/{root}"
                if row["status"] != "COMPLETED":
                    row["failed_journal_prefixes"] = failed_journals(path)
                elif phase == "continuation":
                    for branch, value in row["branches"].items():
                        custody[f"{label}/{branch}"] = archive_state(value, path / branch, f"{label}/{branch}")
                else:
                    custody[label] = archive_state(row, path, label)
            by_run[variant] = rows
            save(EVIDENCE / f"{phase}_{variant}.json.gz", gzip.compress(encode(rows) + b"\n", mtime=0))
        p = by_run[variants[0]]
        match = {}
        if len(variants) == 2:
            r = by_run[variants[1]]
            match = {k: (normalized(p[k]) == normalized(r[k])
                         if p[k]["status"] == r[k]["status"] == "COMPLETED" else "TECHNICAL_HOLD") for k in roots}
        else:
            for row in p.values():
                if row["status"] == "COMPLETED":
                    normalized(row)
        scored = {k: (continuation(v, design) if phase == "continuation" else score_root(v, design))
                  for k, v in p.items()}
        summary[phase] = {"roots": scored, "primary_replay_match": match,
                          "hmac_authenticated_by_running_evaluator": True,
                          "archive_reauthentication": "HMAC key intentionally kept out of archive",
                          "archive_chain_checked": True}
    shared = [v for v in summary["main"]["roots"].values() if v.get("family") == "W5_B"]
    eligible = sum(bool(v.get("qualifies")) for v in shared)
    passes = sum(bool(v.get("passes")) for v in shared)
    replay_ok = all(v is True for v in summary["main"]["primary_replay_match"].values())
    summary["primary_gate"] = {"qualified": eligible, "passes": passes, "denominator": len(shared),
        "status": ("UNVERIFIED" if not replay_ok or eligible < design["gate"]["min_qualified_shared_roots"]
                   else "SUPPORTED_DEV" if passes >= design["gate"]["min_same_state_and_growth_block_passes"]
                   else "FALSIFIED_DEV")}
    save_json(EVIDENCE / "summary.json", summary)
    save_json(EVIDENCE / "state_custody.json", custody)
    print(json.dumps({"root_counts": {k: len(v["roots"]) for k, v in summary.items() if "roots" in v},
                      "primary_gate": summary["primary_gate"], "archived_states": len(custody)}, indent=2))


if __name__ == "__main__":
    main()
