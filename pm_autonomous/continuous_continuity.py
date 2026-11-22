"""Operational quarantine for unresolved CPU dispatches, separate from scientific records."""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256 as hash_bytes
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
from zipfile import ZipFile

from .adapters import get_platform_adapter
from .codex_orchestrator import EXECUTOR_SCHEMA, _decode_response, read_turn
from .continuous_archive import DRIVE_ROOT, EVIDENCE_REF
from .core import Ledger, RuntimePaths, atomic_write_json, canonical, digest, load_json, once_write_json, sha_file, utc_now_iso
from .succession import require_continuous_authority

CYCLERE = re.compile(r"cc-[0-9a-f]{12}")
ROLE = re.compile(r"executor(?:-repair-[1-9][0-9]*)?")
ATTEMPT = re.compile(r"attempt-[0-9]+")
HEX = re.compile(r"[0-9a-f]{64}")
ARCHIVE = re.compile(r"cpu-dispatch-review-cc-[0-9a-f]{12}-[0-9a-f]{12}\.zip")


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise RuntimeError(f"CONTINUITY_HOLD:{reason}")


def quarantine_path(lane: Path, cycle_id: str) -> Path:
    _require(CYCLERE.fullmatch(cycle_id) is not None, "invalid cycle identifier")
    return lane / "operations" / "dispatch_quarantine" / f"{cycle_id}.json"


def inspect_dispatches(lane: Path, cycle_id: str) -> dict:
    quarantine_path(lane, cycle_id)
    parent = lane / "cycles"
    cycle = parent / cycle_id
    _require(cycle.is_dir() and cycle.resolve().parent == parent.resolve() and not cycle.is_symlink()
             and not cycle.is_junction(), "pending cycle directory is not canonical")
    hashes = {}
    for path in sorted(cycle.rglob("*")):
        _require(not path.is_symlink() and not path.is_junction(), "unexpected linked evidence")
        if path.is_file():
            hashes[path.relative_to(cycle).as_posix()] = sha_file(path)
    roles = cycle / "roles"
    _require(roles.is_dir() and (cycle / "ORIGIN.json").is_file()
             and load_json(cycle / "ORIGIN.json").get("cycle_id") == cycle_id, "origin or roles missing")
    attempts = []
    saved_executor = any((cycle / name).is_file() for name in
                         ("EXECUTOR_RESULT.json", "VERIFICATION_RECEIPT.json", "EXPERIMENT_RECORD.json",
                          "COMPLETED.json", "TECHNICAL_FAILURE.json")) or any(cycle.glob("EXECUTOR_CODE*.json"))
    for role in sorted(p for p in roles.iterdir() if p.is_dir() and ROLE.fullmatch(p.name)):
        saved_executor |= (role / "RESULT.json").is_file()
        for attempt in sorted(p for p in role.iterdir() if p.is_dir() and ATTEMPT.fullmatch(p.name)):
            events = attempt / "events.jsonl"
            dispatch = attempt / "DISPATCH.json"
            exit_file = attempt / "PROCESS_EXIT.json"
            if not (events.is_file() or dispatch.is_file() or exit_file.is_file()):
                continue
            types: dict[str, int] = {}
            for line in events.read_bytes().splitlines() if events.is_file() else ():
                try:
                    data = json.loads(line)
                    label = data["type"]
                    if not isinstance(label, str) or not re.fullmatch(r"[a-z_.]{1,80}", label):
                        label = "INVALID"
                except (KeyError, TypeError, ValueError):
                    label = "INVALID"
                types[label] = types.get(label, 0) + 1
            try:
                _, answer, usage, classification = read_turn(events)
            except RuntimeError:
                answer, usage, classification = "", None, "STREAM_NEEDS_REVIEW"
            sent = load_json(dispatch) if dispatch.is_file() else {}
            exit_code = load_json(exit_file).get("returncode") if exit_file.is_file() else None
            prompt, schema = attempt / "prompt.txt", attempt / "transport_schema.json"
            matched = (sent.get("role") == "executor" and prompt.is_file()
                       and sent.get("prompt_sha256") == sha_file(prompt)
                       and schema.is_file() and load_json(schema) == EXECUTOR_SCHEMA)
            recoverable = False
            if classification == "COMPLETED" and type(exit_code) is int and exit_code == 0 and matched:
                try:
                    _decode_response(answer, EXECUTOR_SCHEMA)
                    recoverable = True
                except (RuntimeError, ValueError):
                    classification = "COMPLETED_RESPONSE_NEEDS_REVIEW"
            attempts.append({
                "role": role.name, "attempt": attempt.name, "event_types": types,
                "dispatched_at": sent.get("dispatched_at"), "dispatch_bound": matched,
                "native_exit_receipt": exit_file.is_file(), "native_exit_code": exit_code,
                "completion_receipt": (attempt / "COMPLETION.json").is_file(),
                "answer_in_stream": bool(answer), "usage_in_stream": usage is not None,
                "classification": classification, "response_recoverable": recoverable,
            })
    return {
        "schema": "pm_cpu_uncertain_dispatch_review_v1", "cycle_id": cycle_id,
        "files_sha256": hashes, "executor_attempts": attempts, "saved_executor_material": bool(saved_executor),
        "director_result_exists": (roles / "director/RESULT.json").is_file(),
        "recoverable_executor_responses": sum(row["response_recoverable"] for row in attempts),
    }


def assert_can_quarantine(review: dict) -> None:
    _require(not review["saved_executor_material"] and review["recoverable_executor_responses"] == 0,
             "preserve and reconcile existing Executor material first")
    _require(bool(review["executor_attempts"]), "no observed Executor dispatch")
    for attempt in review["executor_attempts"]:
        _require(attempt["dispatch_bound"], "Executor dispatch cannot be bound to its prompt and schema")
        _require(not attempt["answer_in_stream"] and not attempt["usage_in_stream"] and
                 not attempt["completion_receipt"] and not attempt["event_types"].get("turn.completed") and
                 not attempt["event_types"].get("item.completed") and not attempt["event_types"].get("INVALID") and
                 attempt["classification"] not in {"COMPLETED", "COMPLETED_RESPONSE_NEEDS_REVIEW", "STREAM_NEEDS_REVIEW"},
                 "a response or terminal completion requires reconciliation")
    _require(any(a["classification"] == "UNKNOWN_OUTCOME" for a in review["executor_attempts"]),
             "no ambiguous dispatch to preserve")


def verify_archive(paths: RuntimePaths, name: str, commit: str, sha256: str, review: dict) -> dict:
    _require(ARCHIVE.fullmatch(name) is not None and review["cycle_id"] in name, "invalid review archive name")
    _require(re.fullmatch(r"[0-9a-f]{40}", commit) is not None and HEX.fullmatch(sha256) is not None,
             "invalid archive binding")
    cmd = ["git", "-C", str(paths.repo_root)]
    origin = subprocess.check_output([*cmd, "remote", "get-url", "origin"], timeout=10, text=True).strip()
    _require(origin.removesuffix(".git") == "https://github.com/9terry-student/ProtoMind-Growth", "unexpected evidence origin")
    heads = subprocess.check_output([*cmd, "ls-remote", "--refs", "origin", EVIDENCE_REF], timeout=35, text=True)
    _require(heads.split() == [commit, EVIDENCE_REF], "GitHub evidence head moved")
    archive = subprocess.check_output([*cmd, "show", f"{commit}:{name}"], timeout=25)
    _require(hash_bytes(archive).hexdigest() == sha256, "GitHub evidence digest mismatch")
    drive = DRIVE_ROOT / "archives" / name
    _require(drive.is_file() and sha_file(drive) == sha256, "Drive evidence digest mismatch")
    with ZipFile(BytesIO(archive)) as file:
        _require(file.namelist().count("CYCLE_REVIEW.json") == 1
                 and json.loads(file.read("CYCLE_REVIEW.json")) == review, "review archive content mismatch")
    return {"git_ref": EVIDENCE_REF, "git_commit": commit, "file": name,
            "sha256": sha256, "drive_mount_sha256": sha256}


def apply_quarantine(lane: Path, cycle_id: str, review: dict, archive: dict, now: str) -> dict:
    """Caller must hold the orchestrator and lane locks. Durable receipt precedes cursor release."""
    path = quarantine_path(lane, cycle_id)
    state_path = lane / "state/STATE.json"
    state = load_json(state_path)
    receipt = load_json(path) if path.is_file() else None
    cycle = lane / "cycles" / cycle_id
    _require(review["cycle_id"] == cycle_id
             and review == inspect_dispatches(lane, cycle_id), "review has drifted")
    assert_can_quarantine(review)
    _require(not (lane.parent / "state/STOP_REQUEST.json").exists(), "operator requested STOP")
    _require(archive.get("sha256") == archive.get("drive_mount_sha256")
             and HEX.fullmatch(archive.get("sha256", "")) is not None, "unverified archive proof")
    if receipt:
        _require(receipt["review_sha256"] == digest(review) and receipt["archive"] == archive, "quarantine identity conflict")
        if state.get("last_quarantined_dispatch", {}).get("receipt_sha256") == sha_file(path):
            _require(state.get("current_cycle") != str(cycle), "quarantined cycle cannot become active")
            return receipt
    _require(state.get("current_cycle") == str(cycle), "requested cycle is not the active cursor")
    status = load_json(lane / "state/STATUS.json")
    _require(status["status"] == "UNKNOWN_OUTCOME" and status["current_cycle"] == str(cycle), "active outcome changed")
    memory_path = lane / "memory/LATEST.json"
    memory = load_json(memory_path)
    count = len(memory["completed_cycles"])
    _require(state["completed_cycles"] == state["memory_revision"] == memory["revision"] == count,
             "scientific memory cursor mismatch")
    _require(all(row["cycle_id"] != cycle_id for row in memory["completed_cycles"]), "cycle is already in memory")
    with closing(sqlite3.connect((lane / "registry/events.sqlite").as_uri() + "?mode=ro", uri=True)) as ledger:
        ledger_tip = Ledger.verify_connection(ledger)
        entries = [json.loads(row[0]) for row in ledger.execute(
            "SELECT payload FROM events WHERE kind IN ('CYCLE_COMPLETED','TECHNICAL_FAILURE')")]
    _require(all(entry["cycle_id"] != cycle_id for entry in entries), "cycle already has a terminal ledger event")
    if receipt:
        _require(receipt["state_before_sha256"] == sha_file(state_path), "cursor drift after quarantine intent")
    else:
        receipt = {"schema": "pm_cpu_dispatch_quarantine_v1", "cycle_id": cycle_id, "quarantined_at": now,
                   "scientific_status": "UNKNOWN_OUTCOME", "operation": "RELEASE_CURSOR_WITHOUT_ADJUDICATION",
                   "memory_revision": count, "memory_sha256": sha_file(memory_path),
                   "state_before_sha256": sha_file(state_path), "review_sha256": digest(review),
                   "ledger_tip_before": ledger_tip,
                   "prior_hypothesis_id": state.get("last_hypothesis_id"), "archive": archive}
        once_write_json(path, receipt)
    pointer = {"cycle_id": cycle_id, "memory_revision": count, "receipt_sha256": sha_file(path)}
    atomic_write_json(state_path, {**state, "current_cycle": None, "last_quarantined_dispatch": pointer})
    return receipt


def assert_no_native_worker(cycle_id: str) -> None:
    """The lane lock covers normal writers. Also refuse a surviving native role process."""
    if os.name != "nt":
        raise RuntimeError("CONTINUITY_HOLD:native worker check is required on this Windows deployment")
    _require(CYCLERE.fullmatch(cycle_id) is not None, "invalid cycle identifier")
    cmd = (
        "$ErrorActionPreference='Stop'; $workers=@(Get-CimInstance Win32_Process | Where-Object {"
        "$_.Name -in @('python.exe','codex.exe') -and "
        f"$_.ProcessId -ne {os.getpid()} -and $_.CommandLine -match '{cycle_id}'"
        "}); if($workers.Count -ne 0){exit 3}"
    )
    proc = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", cmd],
                          capture_output=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
    _require(proc.returncode == 0, "native worker active or process inspection unavailable")


def main() -> int:
    from .supervisor import default_runtime_paths

    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["inspect", "release"])
    p.add_argument("cycle_id")
    p.add_argument("--archive")
    p.add_argument("--commit")
    p.add_argument("--sha256")
    p.add_argument("--review-sha256")
    args = p.parse_args()
    paths = default_runtime_paths()
    lane = paths.research_root / "continuous_cpu"
    review = inspect_dispatches(lane, args.cycle_id)
    if args.mode == "inspect":
        print(canonical(review))
        return 0
    require_continuous_authority(paths)
    _require(args.review_sha256 == digest(review), "confirmation digest does not match read-only review")
    _require(all((args.archive, args.commit, args.sha256)), "both backup receipts are required")
    adapter = get_platform_adapter()
    with adapter.host_lock(paths.research_root / "state/codex-orchestrator.lock"), adapter.host_lock(
            lane / "state/continuous-cpu.lock"):
        assert_no_native_worker(args.cycle_id)
        archive = verify_archive(paths, args.archive, args.commit, args.sha256, review)
        print(canonical(apply_quarantine(lane, args.cycle_id, review, archive, utc_now_iso())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
