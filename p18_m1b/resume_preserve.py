"""Read-only resume inventory and failure preservation after the usage-limit interruption.

Never modifies existing run folders. Writes only new folders/files:
  development-out/source-interface-v4/          (snapshot of the source that produced interface-v4)
  development-out/RESUME_INVENTORY_<tag>.json    (hash ledger + COMPLETE / PARTIAL / RUNNING classification)
  development-out/FAILURE_PRESERVATION_20261122/ (raw records of failure cases 4 and 5 before any fix)
"""
from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

OUT = Path("development-out")


def h(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return json.loads(raw)


def classify(folder, running_pids):
    intent_p, ledger_p = folder / "intent.json", folder / "ledger.json"
    files = sorted(p.name for p in folder.glob("*.json.gz"))
    partial_tmp = sorted(p.name for p in folder.glob("*.partial"))
    if not intent_p.exists():
        return {"status": "SOURCE_SNAPSHOT_OR_ADHOC", "files": files}
    intent = read(intent_p)
    planned = len(intent["tasks"])
    info = {"planned_tasks": planned, "result_files": len(files), "partial_tmp_files": partial_tmp,
            "suite": intent["suite"], "intent_source_sha256": intent["source_sha256"]}
    if ledger_p.exists():
        ledger = read(ledger_p)
        mismatched = [f for f, v in ledger.items() if h(folder / f) != v]
        info.update(ledger_entries=len(ledger), ledger_hash_mismatch=mismatched)
        if len(ledger) == planned and not mismatched:
            info["status"] = "COMPLETE"
        elif (folder / "failure.log").exists():
            info["status"] = "FAILED_PARTIAL"
        else:
            info["status"] = "LIMITED_COMPLETE" if not mismatched else "CORRUPT"
    else:
        info["status"] = "RUNNING_PARTIAL" if running_pids else "INTERRUPTED_PARTIAL"
        info["running_pids"] = running_pids
    if (folder / "COHORT_DECISION.json").exists():
        info["cohort_decision"] = read(folder / "COHORT_DECISION.json")
    return info


def running(cmd_fragment):
    try:
        out = subprocess.check_output(["powershell", "-NoProfile", "-Command",
                                       "Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%'\" | "
                                       "ForEach-Object { \"$($_.ProcessId)|$($_.CommandLine)\" }"], text=True)
    except Exception:  # noqa: BLE001
        return []
    return [int(line.split("|", 1)[0]) for line in out.splitlines() if cmd_fragment in line]


def preserve_failures(dest):
    dest.mkdir(parents=True, exist_ok=False)
    manifest = {}
    # Failure 4: legacy dynamics worlds — prediction retained but causal planning abstained.
    legacy = {}
    for p in sorted((OUT / "legacy-v2").glob("*.json.gz")):
        row = read(p)
        if row["setting"] not in ("NO_SHIFT", "SHIFT_AND_TO_XOR", "GEN_DYNAMICS_SHIFT"):
            continue
        arms = {}
        for arm in ("M01_FROZEN", "M1B_FULL"):
            r = row["arms"][arm]
            arms[arm] = {k: r[k] for k in ("p1_1d", "p1_2d", "both", "recovery", "unaffected", "false_revision",
                                           "goal_success", "goal_abstention", "joint")}
            arms[arm]["goals"] = r["goals"]
            arms[arm]["phase_law_predictions"] = [{v: {k: s["laws"][v][k] for k in ("found", "mse", "revision")}
                                                   for v in ("A", "B")} for s in r["phases"]]
        legacy[p.name] = {"seed": row["seed"], "setting": row["setting"], "source_file_sha256": h(p), "arms": arms}
    f4 = dest / "FAILURE4_LEGACY_PLANNING_ABSTENTION.json"
    f4.write_text(json.dumps({"description": "Existing dynamics worlds: M1B 1D/2D prediction equal to M0.1, "
                                             "but every goal abstained (NO_MATCHED_RESET_PROTOCOL).",
                              "source_run": "legacy-v2", "cases": legacy}, indent=1), encoding="utf-8")
    manifest[f4.name] = h(f4)
    # Failure 5: unannounced identifier remap — wrong actions executed with prior qualification.
    remap = {}
    for p in sorted((OUT / "interface-v4").glob("*.json.gz")):
        row = read(p)
        frame = row["arms"]["M1B_FULL"][0]
        cases = {}
        for k in ("DISTRIBUTION_NOISE", "UNMAPPED_LAYOUT", "CHANGED_PUBLIC_LAYOUT", "UNANNOUNCED_REMAP"):
            if k in frame:
                g = frame[k]
                cases[k] = {m: g[m] for m in ("success", "conditional_success", "abstention", "wrong_effect_per_goal",
                                              "wrong_effect_per_execution", "executions")}
                cases[k]["trials"] = g["trials"]
        remap[p.name] = {"seed": row["seed"], "regime": row["regime"], "source_file_sha256": h(p),
                         "qualified_records": {key: {f: r.get(f) for f in ("rule_id", "revision_id", "status",
                                                                            "epistemic_status", "action", "target",
                                                                            "depends_on", "qualification_scope")}
                                               for key, r in frame["records"].items()
                                               if r.get("epistemic_status") == "CAUSAL_VERIFIED"},
                         "cases": cases}
    f5 = dest / "FAILURE5_UNANNOUNCED_REMAP_WRONG_EXECUTION.json"
    f5.write_text(json.dumps({"description": "Same public observation-space id, silently relayouted world: prior "
                                             "qualification reused; seed 18430000 executed 21 goals, all wrong "
                                             "effect. Harness gave no outcome feedback to the Core in this panel.",
                              "source_run": "interface-v4", "cases": remap}, indent=1), encoding="utf-8")
    manifest[f5.name] = h(f5)
    src = dest / "source_at_failure"
    shutil.copytree(OUT / "source-interface-v4", src)
    manifest.update({f"source_at_failure/{p.name}": h(p) for p in sorted(src.glob("*.py"))})
    (dest / "SHA256_MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--preserve-failures", action="store_true")
    args = ap.parse_args()
    snap = OUT / "source-interface-v4"
    if not snap.exists():
        expected = read(OUT / "interface-v4" / "intent.json")["source_sha256"]
        snap.mkdir()
        for name, digest in expected.items():
            p = Path("p18_m1b") / name
            assert h(p) == digest, f"current {name} differs from interface-v4 source"
            shutil.copy2(p, snap / name)
    if args.preserve_failures:
        preserve_failures(OUT / "FAILURE_PRESERVATION_20261122")
    pids = running("p18_m1b.development depth")
    inventory = {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                 "runs": {}, "files": {}}
    for folder in sorted(p for p in OUT.iterdir() if p.is_dir()):
        inventory["runs"][folder.name] = classify(folder, pids if folder.name == "depth-v2" else [])
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and not p.name.startswith("RESUME_INVENTORY"):
            inventory["files"][p.as_posix()] = {"sha256": h(p), "bytes": p.stat().st_size}
    for p in sorted(list(Path("p18_m1b").rglob("*.py")) + list(Path("docs").glob("P18_M1B*.md"))):
        inventory["files"][p.as_posix()] = {"sha256": h(p), "bytes": p.stat().st_size}
    out = OUT / f"RESUME_INVENTORY_{args.tag}.json"
    out.write_text(json.dumps(inventory, indent=1), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "intent_source_sha256"}
                      for k, v in inventory["runs"].items()}, indent=1))
    print(out, h(out), len(inventory["files"]), "files")


if __name__ == "__main__":
    main()
