"""Read-only AI-Edison evidence capture. Output is written by the caller."""
import base64
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile

BASE = Path("C:/pm-ag-workspace")
ROOT = BASE / "research"
LANE = ROOT / "continuous_cpu"
OPERATIONS = BASE / "ProtoMind-Growth-worktree"
GIT_REPO = "9terry-student/ProtoMind-Growth"
BRANCHES = (
    "research/antigravity-autonomous", "docs/world-discovery-edison-20261123-165426-9204",
    "research/p18-open-concept-h002-active-questions-20261123",
    "research/ag-blind-compositional-v1010", "evidence/continuous-cpu",
)


def utc():
    return datetime.now(timezone.utc).isoformat()


def run(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, encoding="utf-8").strip()


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def artifact(path):
    return {"path": str(path), "sha256": file_sha(path)} if path.is_file() else {
        "path": str(path), "status": "UNVERIFIED_FILE_ABSENT"}


def subset(value, *keys):
    return {k: value[k] for k in keys if k in value}


def official_digest(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                          allow_nan=False).encode("utf-8"))


def database_copy(path, task):
    sidecars = [path, Path(str(path) + "-wal")]
    def stamps():
        return [None if not p.is_file() else (p.stat().st_size, p.stat().st_mtime_ns) for p in sidecars]
    for _ in range(3):
        before = stamps()
        with tempfile.TemporaryDirectory(prefix="wdg-ro-audit-") as folder:
            snapshot = Path(folder) / path.name
            for p, stamp in zip(sidecars, before):
                if stamp is not None:
                    (Path(folder) / p.name).write_bytes(p.read_bytes())
            if stamps() != before:
                continue
            with closing(sqlite3.connect(snapshot)) as db:
                db.execute("PRAGMA query_only=ON")
                integrity = db.execute("PRAGMA integrity_check").fetchall()
                if integrity != [("ok",)]:
                    raise RuntimeError(f"SQLite integrity failure: {path}")
                return task(db)
    raise RuntimeError(f"Read snapshot changed: {path}")


def ledger(folder):
    db_path = folder / "registry/events.sqlite"
    export = folder / "registry/events_snapshot.jsonl"
    rows = database_copy(db_path, lambda db: db.execute(
        'SELECT seq, kind, payload, previous, hash FROM events ORDER BY seq').fetchall())
    previous = "0" * 64
    events = []
    for seq, kind, raw, recorded_parent, row_hash in rows:
        if seq != len(events) + 1 or recorded_parent != previous or official_digest(
                [seq, kind, raw, recorded_parent]) != row_hash:
            raise RuntimeError(f"Hash-chain mismatch: {db_path}")
        events.append({"seq": seq, "kind": kind, "payload": json.loads(raw),
                       "previous": recorded_parent, "hash": row_hash})
        previous = row_hash
    data = export.read_bytes()
    archived = [json.loads(line) for line in data.splitlines()]
    return events, {"sqlite_integrity": "ok", "chain_tip": previous, "sqlite_events": len(events),
                    "jsonl_events": len(archived), "jsonl_sha256": sha(data),
                    "jsonl_parity": "EXACT" if events == archived else
                    "VERIFIED_PREFIX" if events[:len(archived)] == archived else "MISMATCH",
                    "event_counts": dict(Counter(e["kind"] for e in events))}


def worker_role(cycle, role):
    role_files = sorted((cycle / "roles").glob(f"{role}*/attempt-*/DISPATCH.json"))
    entries = []
    for dispatch in role_files:
        completion = dispatch.with_name("COMPLETION.json")
        process_exit = dispatch.with_name("PROCESS_EXIT.json")
        entries.append({"role": dispatch.parent.parent.name, "attempt": dispatch.parent.name,
                        "dispatch": artifact(dispatch), "completion": artifact(completion),
                        "exit": artifact(process_exit),
                        "status": "COMPLETION_RECORDED" if completion.is_file() else "UNVERIFIED"})
    return entries


def collect_remote(cycle_id):
    folder = BASE / "workspaces/continuous_cpu" / cycle_id
    slots = []
    for intent in sorted(folder.glob("attempt-*/*/remote-*/_remote_kaggle/SUBMIT_INTENT.json")):
        submitted = read(intent)["manifest"]
        ack = intent.with_name("SUBMIT_RESULT.json")
        collected = intent.with_name("COLLECTED.json")
        payload = read(collected) if collected.is_file() else {}
        acknowledgement = read(ack) if ack.is_file() else {}
        ref = submitted["kernel_ref"]
        try:
            provider = run("kaggle", "kernels", "status", f"{ref}/{acknowledgement['version']}")
        except (subprocess.CalledProcessError, KeyError, FileNotFoundError):
            provider = "UNVERIFIED"
        slots.append({"attempt": intent.parents[3].name, "role": intent.parents[1].name,
                      "provider": provider, "intent": artifact(intent), "manifest": submitted,
                      "no_resubmit": read(intent).get("no_resubmit"), "ack": acknowledgement,
                      "collected": artifact(collected), "failure": payload.get("failure"),
                      "diagnostic": payload.get("diagnostic"),
                      "child_execution": subset(payload.get("execution", {}), "returncode", "elapsed_seconds",
                                                "remote_cpu_seconds", "timed_out_reason"),
                      "worker_result_sha256": payload.get("result_sha256")})
    return slots


def source_audit(events, legacy, current_cycle):
    categories = ("EXTERNAL_METHOD_STUDY", "DIRECT_CORE_INTERVENTION", "CORE_SELF_DISCOVERY", "UNVERIFIED")
    rows = []
    made = {e["payload"]["cycle_id"] for e in events if e["kind"] == "PROPOSAL_CREATED"}
    completed = {e["payload"]["cycle_id"]: e["payload"] for e in events if e["kind"] == "CYCLE_COMPLETED"}
    failure = {e["payload"]["cycle_id"]: e["payload"] for e in events if e["kind"] == "TECHNICAL_FAILURE"}
    quarantine = {p.stem for p in (LANE / "operations/dispatch_quarantine").glob("*.json")}
    for cycle_id in sorted(made | set(completed) | set(failure) | quarantine | {current_cycle}):
        cycle = LANE / "cycles" / cycle_id
        record_file = cycle / "EXPERIMENT_RECORD.json"
        record = read(record_file) if record_file.is_file() else {}
        portfolio_path = cycle / "PORTFOLIO.json"
        portfolio = read(portfolio_path) if portfolio_path.is_file() else {}
        role = worker_role(cycle, "director")
        verify_file = cycle / "VERIFICATION_RECEIPT.json"
        verify = read(verify_file) if verify_file.is_file() else {}
        workers = [read(p) for p in sorted(cycle.glob("WORKER-*.json"))]
        trace = record.get("core_intervention", {}).get("trace_sha256")
        core_sha = record.get("core_component", {}).get("sha256")
        core_verified = bool(trace and core_sha and verify.get("deterministic_replay_matched") and
                             len([w for w in workers if w.get("core_sha256") == core_sha
                                  and w.get("artifact_sha256", {}).get("core_causal_trace.json") == trace
                                  and w.get("result_sha256") == verify.get("run1_sha256")
                                  and official_digest(w.get("result")) == w.get("result_sha256")]) >= 2)
        if core_sha or portfolio.get("allocation_track") == "core_functional":
            category, origin = "DIRECT_CORE_INTERVENTION", "HUMAN_SPECIFIED_PRIOR"
        elif (record.get("hypothesis_origin") == "CODEX_DIRECTOR" or
              any(r["status"] == "COMPLETION_RECORDED" for r in role)):
            category, origin = "EXTERNAL_METHOD_STUDY", "EXTERNAL_RESEARCH_AGENT"
        else:
            category = origin = "UNVERIFIED"
        if cycle_id in completed:
            state = "COMPLETED"
        elif cycle_id in failure:
            state = "TECHNICAL_FAILURE"
        elif cycle_id in quarantine:
            state = "UNKNOWN_OUTCOME"
        elif cycle_id == current_cycle:
            state = "WAIT_RESOURCE"
        else:
            state = "UNVERIFIED"
        rows.append({"lane": "CONTINUOUS_CPU", "cycle_id": cycle_id, "category": category,
                     "origin": origin, "status": state, "assessment": record.get("assessment"),
                     "executor_response": bool((cycle / "roles/executor/RESULT.json").is_file()),
                     "execution_evidence": bool(workers or cycle_id in completed),
                     "experiment_dispatch_or_start": bool(workers or cycle_id in completed or
                                                          failure.get(cycle_id, {}).get("category") ==
                                                          "EXECUTOR_REPAIR_EXHAUSTED"),
                     "verified_core_execution_trace": core_verified, "trace_sha256": trace,
                     "role_dispatch": bool(role), "record_sha256": file_sha(record_file) if record else None,
                     "technical_category": failure.get(cycle_id, {}).get("category")})
    legacy_completed = {e["payload"]["cycle_id"]: e["payload"] for e in legacy if e["kind"] == "CYCLE_COMPLETED"}
    legacy_fail = {e["payload"]["cycle_id"]: e["payload"]["status"] for e in legacy
                   if e["kind"] == "FAILURE_REVISION" and e["payload"].get("cycle_id")}
    history = set(legacy_completed) | set(legacy_fail) | {p.name for p in (ROOT / "experiments").glob("ag-*")}
    for key in sorted(history):
        cycle = ROOT / "experiments" / key
        record = legacy_completed.get(key, {})
        proposal = cycle / "PROPOSAL.json"
        outcome = "SCIENTIFIC_HOLD" if (cycle / "SCIENTIFIC_HOLD.json").is_file() else legacy_fail.get(key)
        if key in legacy_completed:
            outcome = "COMPLETED"
        origin_text = str(record.get("hypothesis_origin", ""))
        external = ("EXTERNAL_RESEARCH_AGENT" in origin_text or
                    record.get("execution_provenance") in {"LIVE_ANTIGRAVITY_AI_SUBAGENT", "LIVE_CODEX_SLOT_AGENT"})
        rows.append({"lane": "LEGACY_OFFICIAL", "cycle_id": key,
                     "category": "EXTERNAL_METHOD_STUDY" if external else "UNVERIFIED",
                     "origin": "EXTERNAL_RESEARCH_AGENT" if external else "UNVERIFIED",
                     "status": outcome or "UNVERIFIED",
                     "assessment": record.get("scientific_verdict") or record.get("critic_assessment"),
                     "executor_response": (cycle / "EXECUTOR_RESULT.json").is_file(),
                     "execution_evidence": ((cycle / "PARTITION_EXECUTOR.json").is_file() or
                                            any((cycle / "raw_artifacts").glob("*"))),
                     "experiment_dispatch_or_start": ((cycle / "PARTITION_EXECUTOR_INTENT.json").is_file()
                                                      or any((cycle / "raw_artifacts").glob("*"))),
                     "verified_core_execution_trace": False,
                     "proposal_sha256": file_sha(proposal) if proposal.is_file() else None})
    counts = {}
    for lane in ("CONTINUOUS_CPU", "LEGACY_OFFICIAL"):
        counts[lane] = {}
        for category in categories:
            selected = [row for row in rows if row["lane"] == lane and row["category"] == category]
            counts[lane][category] = {"status": dict(Counter(row["status"] for row in selected)),
                                      "executor_response": sum(row["executor_response"] for row in selected),
                                      "execution_evidence": sum(row["execution_evidence"] for row in selected),
                                      "experiment_dispatch_or_start": sum(row["experiment_dispatch_or_start"]
                                                                          for row in selected),
                                      "verified_core_execution_trace": sum(row["verified_core_execution_trace"]
                                                                           for row in selected)}
    return {"counts": counts, "cycles": rows, "method": "distinct cycle IDs by ledger lane and trace provenance",
            "core_discovery_metric": "zero qualifying traces in the enumerated records",
            "continuous_scientific_assessments": dict(Counter(x.get("assessment") for x in completed.values()))}


def release_evidence(ref, current_cycle):
    publication = LANE / "publication"
    latest = read(publication / "DRIVE_LATEST.json")
    git_latest = read(publication / "GIT_LATEST.json")
    archive = latest["archive"]
    drive = read(publication / (Path(archive).stem + "-drive.json"))
    drive_read = file_sha(Path(drive["file"]))
    tree = json.loads(run("gh", "api", f"repos/{GIT_REPO}/git/trees/{ref}"))
    blob_id = next(row["sha"] for row in tree["tree"] if row["path"] == archive)
    blob = json.loads(run("gh", "api", f"repos/{GIT_REPO}/git/blobs/{blob_id}"))
    git_read = sha(base64.b64decode(blob["content"]))
    pending = next((p for p in (LANE / "operations/dispatch_quarantine").glob("*.json")), None)
    quarantine = None
    if pending is not None:
        item = read(pending)["archive"]
        entry = next((row for row in tree["tree"] if row["path"] == item["file"]), None)
        quarantine_path = Path(drive["file"]).with_name(item["file"])
        git_archive_sha = None
        if entry:
            obj = json.loads(run("gh", "api", f"repos/{GIT_REPO}/git/blobs/{entry['sha']}"))
            git_archive_sha = sha(base64.b64decode(obj["content"]))
        quarantine = {"artifact": artifact(quarantine_path), "sha256": item["sha256"],
                      "drive_mount_matches": (quarantine_path.is_file() and
                                              file_sha(quarantine_path) == item["sha256"]),
                      "git_blob_matches": git_archive_sha == item["sha256"]}
    return {"archive": archive, "sha256": latest["sha256"], "drive_mount": drive["file"],
            "drive_mount_matches": drive_read == latest["sha256"], "git_blob_matches": git_read == latest["sha256"],
            "git_blob": blob_id, "git_ref": ref,
            "published_cycles": len(latest["cycles"]), "pending_cycle_in_archive": current_cycle in latest["cycles"],
            "publication_pointers_agree": latest == git_latest,
            "quarantined_dispatch_archive": quarantine,
            "drive_api_server_readback": "UNVERIFIED_FOR_THIS_AUDIT"}


def main():
    start = utc()
    head = run("git", "-C", str(OPERATIONS), "rev-parse", "HEAD")
    ops_status = run("git", "--no-optional-locks", "-C", str(OPERATIONS), "status", "--porcelain=v1")
    refs = dict((line.split()[1].removeprefix("refs/heads/"), line.split()[0]) for line in run(
        "git", "ls-remote", f"https://github.com/{GIT_REPO}.git",
        *(f"refs/heads/{branch}" for branch in BRANCHES)).splitlines())
    doc_head = refs[BRANCHES[1]]
    diff = run("git", "diff-tree", "--no-commit-id", "--name-status", "-r", f"{doc_head}^", doc_head)
    docs = ["docs/RESEARCH_CONSTITUTION.md", "docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md",
            "docs/CODEX_AUTOMATION_RUNBOOK_KO.md", "pm_autonomous/docs/PM_CONTINUOUS_RUNBOOK_KO.md",
            "pm_autonomous/docs/PM_CONTINUOUS_RESEARCH_CYCLES_5_PLUS_KO.md"]
    doc_paths = [line.split("\t")[1] for line in diff.splitlines()]
    governance = {}
    for name in sorted(doc_paths + docs):
        git_bytes = subprocess.check_output(["git", "show", f"{doc_head}:{name}"])
        governance[name] = {"sha256": sha(git_bytes), "git_blob": run("git", "rev-parse", f"{doc_head}:{name}"),
                            "lines": len(git_bytes.splitlines())}
    current, current_ledger = ledger(LANE)
    legacy, legacy_ledger = ledger(ROOT)
    state = read(LANE / "state/STATE.json")
    current_cycle = Path(state["current_cycle"]).name
    held = LANE / "cycles" / current_cycle
    driver = read(ROOT / "state/CODEX_DRIVER_STATUS.json")
    for module in driver["runtime_identity"]["modules"]:
        module["current_sha256"] = file_sha(Path(module["path"]))
        module["matches"] = module["sha256"] == module["current_sha256"]
    broker_path = BASE / "broker/ledger/leases.sqlite"
    lease_states, remote_intents = database_copy(broker_path, lambda db: (
        db.execute("SELECT resource,state,COUNT(*) FROM leases GROUP BY resource,state").fetchall(),
        db.execute("SELECT intent_key,kernel_ref,status FROM remote_intents ORDER BY created").fetchall()))
    schedule_json = run("powershell", "-NoProfile", "-Command", """
        @(Get-ScheduledTask | Where-Object { $_.TaskName -like 'ProtoMind*' } | ForEach-Object {
            $info = $_ | Get-ScheduledTaskInfo
            [pscustomobject]@{name=$_.TaskName;state=[string]$_.State;
              repeat=@($_.Triggers | ForEach-Object { $_.Repetition.Interval } | Where-Object { $_ });
              last=$(if ($info.LastRunTime) {$info.LastRunTime.ToString('o')});
              next=$(if ($info.NextRunTime) {$info.NextRunTime.ToString('o')});
              last_result=$info.LastTaskResult; multiple_instances=[string]$_.Settings.MultipleInstances}
        }) | ConvertTo-Json -Compress""")
    active_processes = run("powershell", "-NoProfile", "-Command", """
        $processes = @(Get-CimInstance Win32_Process | Where-Object {
            $_.Name -match 'python|codex|wscript' -and
            $_.CommandLine -match 'pm_autonomous|pm-ag-workspace|run_codex_hidden.vbs'
        } | Select-Object ProcessId,ParentProcessId,Name)
        ConvertTo-Json -InputObject $processes -Compress""")
    protected = [
        ROOT / "experiments/ag-1acbffce20092ea8/SCIENTIFIC_HOLD.json",
        ROOT / "experiments/ag-b08b25c1adb745ff/SCIENTIFIC_HOLD.json",
        ROOT / "slots/4642f3806b6a4a1582fe0aa6f85f64ef/INTENT.json",
        ROOT / "authority/SEED_REGISTRY.json", OPERATIONS / "docs/v101_confirmation_seeds.json",
        OPERATIONS / "docs/v101_confirmation_freeze.json", OPERATIONS / "pm_autonomous/c15_spec.json",
    ]
    snapshot = {
        "started_utc": start, "finished_utc": None, "refs": refs,
        "operating_checkout": {"path": str(OPERATIONS), "head": head, "dirty_entries": ops_status.splitlines(),
                               "branch": run("git", "-C", str(OPERATIONS), "branch", "--show-current"),
                               "upstream_behind_ahead": run("git", "-C", str(OPERATIONS),
                                                           "rev-list", "--left-right", "--count", "@{u}...HEAD").split()},
        "governance": {"branch": BRANCHES[1], "head": doc_head, "version": "WDG-GOV-2026-11-23-v1",
                       "parent": run("git", "rev-parse", f"{doc_head}^"), "diff": diff.splitlines(),
                       "all_additions_allowed": len(doc_paths) == 13 and all(
                           line.startswith(("A\tAGENTS.md", "A\tdocs/governance/"))
                           and line.endswith(".md") for line in diff.splitlines()),
                       "read_files": governance, "production_application": "DEFERRED_ACTIVE_CURSOR_AND_SCHEDULER"},
        "current_cycle": current_cycle,
        "driver": subset(driver, "updated_at", "status", "running", "reason", "pid", "auto_resume",
                         "runtime_identity", "last_hypothesis_id", "last_assessment"),
        "roles": {name: worker_role(held, name) for name in ("director", "executor", "critic")},
        "active_processes_during_capture": json.loads(active_processes),
        "cursor": {"state": artifact(LANE / "state/STATE.json"),
                   "proposal": artifact(held / "PROPOSAL.json"), "stage": "REMOTE_REPLAY_VERIFICATION",
                   "primary_receipt": artifact(held / "WORKER-2-primary.json"),
                   "replay_receipt": artifact(held / "WORKER-2-replay.json"),
                   "cycle_verification": artifact(held / "VERIFICATION_RECEIPT.json")},
        "quota": {"active_wait_file": artifact(LANE / "state/QUOTA_WAIT.json"),
                    "legacy_quota_files": [artifact(p) for p in (ROOT / "state/quota").glob("*.json")],
                    "subscription_usage": "UNVERIFIED"},
        "scheduler": json.loads(schedule_json),
        "research_memory": {
            "continuous_revision": read(LANE / "memory/LATEST.json")["revision"],
            "continuous": artifact(LANE / "memory/LATEST.json"),
            "official_revision": read(ROOT / "memory/LATEST.json")["revisions"],
            "official": artifact(ROOT / "memory/LATEST.json"),
        },
        "ledger": {"continuous": current_ledger, "legacy": legacy_ledger},
        "leases": {"states": lease_states, "remote_intents": remote_intents},
        "remote": collect_remote(current_cycle),
        "unknown_outcomes": [{**subset(read(p), "cycle_id", "scientific_status", "operation", "archive"),
                              "receipt": artifact(p)} for p in (LANE / "operations/dispatch_quarantine").glob("*.json")],
        "official_status": subset(read(ROOT / "state/STATUS.json"), "status", "cycle_path", "stage", "updated_at"),
        "protected": [artifact(p) for p in protected],
        "publication": release_evidence(refs[BRANCHES[4]], current_cycle),
        "origin_audit": source_audit(current, legacy, current_cycle),
    }
    snapshot["finished_utc"] = utc()
    snapshot["state_generation_unchanged_during_capture"] = (
        snapshot["cursor"]["state"]["sha256"] == file_sha(LANE / "state/STATE.json"))
    print(json.dumps(snapshot, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
