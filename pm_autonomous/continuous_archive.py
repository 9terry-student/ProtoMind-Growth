"""Publish immutable continuous-CPU evidence to the existing approved destinations."""

from __future__ import annotations

from pathlib import Path
import os
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .core import atomic_write_json, canonical, load_json, once_write_json, sha_file

DRIVE_ROOT = Path(r"G:\내 드라이브\ProtoMind-Research\AntigravityContinuous\continuous_cpu")
REPO_URL = "https://github.com/9terry-student/ProtoMind-Growth"
EVIDENCE_REF = "refs/heads/evidence/continuous-cpu"
CYCLE_FILES = (
    "ORIGIN.json", "PORTFOLIO.json", "PROPOSAL.json", "INPUT.json", "CORE_SOURCE.py",
    "EXECUTOR_CODE*.json", "EXECUTOR_ERROR*.json", "WORKER-*.json", "EXECUTOR_RESULT.json",
    "VERIFICATION_RECEIPT.json", "INTERPRETATION.json", "EXPERIMENT_RECORD.json",
    "COMPLETED.json", "TECHNICAL_FAILURE.json",
    "CORE_CANDIDATE.py", "CORE_ASSAY.py", "CORE_CONTEXT.json", "CORE_PREREGISTRATION.json", "CORE_CONTRACT_HOLD.json",
)


def _git_publish(repo: Path, bundle: Path, publication: Path, stop: Path) -> None:
    def git(*args: str, data: bytes | None = None) -> bytes:
        if stop.exists():
            raise RuntimeError("STOPPED:operator request during evidence publication")
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo), *args], input=data, capture_output=True, timeout=25,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"Git evidence operation timed out ({args[0]})") from exc
        if proc.returncode:
            raise RuntimeError(f"Git evidence operation failed ({args[0]})")
        return proc.stdout

    for direction in ([], ["--push"]):
        if git("remote", "get-url", *direction, "origin").decode().strip().removesuffix(".git") != REPO_URL:
            raise RuntimeError("Git evidence destination does not match the approved repository")
    remote = git("ls-remote", "--refs", "origin", EVIDENCE_REF).decode().split()
    if remote and (len(remote) != 2 or remote[1] != EVIDENCE_REF):
        raise RuntimeError("Git evidence ref is ambiguous")
    parent = remote[0] if remote else None
    expected_blob = git("hash-object", "-w", str(bundle)).decode().strip()
    if parent:
        git("fetch", "--no-tags", "origin", EVIDENCE_REF)
        previous_tree = git("ls-tree", parent).decode().splitlines()
    else:
        previous_tree = []
    listing = {line.partition("\t")[2]: line for line in previous_tree}
    entry = f"100644 blob {expected_blob}\t{bundle.name}"
    if bundle.name in listing:
        if listing[bundle.name] != entry:
            raise RuntimeError("Git evidence filename already points to different bytes")
        commit = parent
    else:
        listing[bundle.name] = entry
        tree = git("mktree", data=("\n".join(sorted(listing.values())) + "\n").encode()).decode().strip()
        parent_args = ("-p", parent) if parent else ()
        commit = git("commit-tree", tree, *parent_args, "-m", f"Preserve {bundle.name}").decode().strip()
        git("push", "origin", f"{commit}:{EVIDENCE_REF}")
    if git("ls-remote", "--refs", "origin", EVIDENCE_REF).decode().split() != [commit, EVIDENCE_REF]:
        raise RuntimeError("Git evidence readback differs from the expected commit")
    once_write_json(publication, {"commit": commit, "ref": EVIDENCE_REF, "sha256": sha_file(bundle)})


def publish_backlog(paths, ledger, memory: dict, *, drive: bool, git: bool) -> None:
    if not (drive or git):
        return
    lane = paths.research_root / "continuous_cpu"
    stop = paths.research_root / "state" / "STOP_REQUEST.json"
    completed = ledger.records("CYCLE_COMPLETED")
    failures = ledger.records("TECHNICAL_FAILURE")
    if not (completed or failures):
        return
    remembered = {entry["cycle_id"] for entry in memory["completed_cycles"]}
    # Run only after the commit is visible in both the append-only ledger and memory.
    if remembered != {entry["cycle_id"] for entry in completed}:
        return
    terminal = [*completed, *failures]
    spool = lane / "publication"
    spool.mkdir(parents=True, exist_ok=True)
    for channel in ("drive", "git"):
        if not (drive if channel == "drive" else git) or stop.exists():
            continue
        cursor_path = spool / f"{channel.upper()}_LATEST.json"
        cursor = load_json(cursor_path) if cursor_path.is_file() else {}
        published = set(cursor.get("cycles", []))
        pending = [row for row in terminal if row["cycle_id"] not in published]
        if not pending:
            continue
        manifest = {
            "schema": "pm_continuous_cpu_archive_v1", "memory_revision": memory["revision"],
            "ledger_tip": ledger.verify(), "cycles": pending,
        }
        with TemporaryDirectory(dir=spool) as temp:
            name = f"continuous-cpu-r{memory['revision']:06d}-{manifest['ledger_tip'][:16]}.zip"
            bundle = Path(temp) / name
            with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as archive:
                def write(name: str, data: bytes) -> None:
                    archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)

                write("MANIFEST.json", (canonical(manifest) + "\n").encode())
                write("MEMORY_LATEST.json", (canonical(memory) + "\n").encode())
                export = Path(temp) / "events_snapshot.jsonl"
                ledger.export_jsonl(export)
                write(export.name, export.read_bytes())
                for row in pending:
                    cycle = row["cycle_id"]
                    if not re.fullmatch(r"cc-[0-9a-f]{12}", cycle):
                        raise RuntimeError("Invalid cycle id in continuous-CPU evidence")
                    folder = lane / "cycles" / cycle
                    if "record_sha256" in row and sha_file(folder / "EXPERIMENT_RECORD.json") != row["record_sha256"]:
                        raise RuntimeError("INTEGRITY_FAILURE:evidence record hash differs from ledger")
                    for pattern in CYCLE_FILES:
                        for source in sorted(folder.glob(pattern)):
                            if source.is_file():
                                write(f"cycles/{cycle}/{source.name}", source.read_bytes())
                    for role in ("core-contract-director", "core-contract-review"):
                        for pattern in ("RESULT.json", "attempt-*/DISPATCH.json", "attempt-*/COMPLETION.json",
                                        "attempt-*/PROCESS_EXIT.json"):
                            for source in sorted((folder / "roles" / role).glob(pattern)):
                                name = source.relative_to(folder).as_posix()
                                write(f"cycles/{cycle}/{name}", source.read_bytes())
                    worker_receipts = sorted(folder.glob("WORKER-*.json"))
                    if not worker_receipts and not (folder / "PORTFOLIO.json").exists():
                        for artifact_root in sorted(folder.glob("artifacts_attempt_*")):
                            for artifact in sorted(artifact_root.rglob("*")):
                                if artifact.is_file():
                                    write(f"cycles/{cycle}/{artifact.relative_to(folder).as_posix()}", artifact.read_bytes())
                    for worker_receipt in worker_receipts:
                        for relative, expected in load_json(worker_receipt)["artifact_sha256"].items():
                            attempt, name = worker_receipt.stem.split("-")[1:]
                            run = 1 if name == "primary" else 2
                            roots = folder.glob(f"artifacts_attempt_{attempt}_run{run}/*")
                            matches = [root / relative for root in roots
                                       if (root / relative).is_file() and sha_file(root / relative) == expected]
                            if not matches:
                                raise RuntimeError("INTEGRITY_FAILURE:evidence artifact hash differs from worker receipt")
                            write(f"cycles/{cycle}/artifacts/{attempt}-{name}/{relative}", matches[0].read_bytes())

            receipt_path = spool / f"{bundle.stem}-{channel}.json"
            if stop.exists():
                return
            if channel == "git":
                if not receipt_path.is_file():
                    _git_publish(paths.repo_root, bundle, receipt_path, stop)
            else:
                if not DRIVE_ROOT.is_dir():
                    raise OSError("Approved continuous-CPU Drive folder is unavailable")
                destination = DRIVE_ROOT / "archives" / bundle.name
                destination.parent.mkdir(exist_ok=True)
                if not destination.is_file():
                    partial = destination.with_suffix(".partial")
                    shutil.copyfile(bundle, partial)
                    partial.replace(destination)
                if sha_file(destination) != sha_file(bundle):
                    raise RuntimeError("Drive archive readback hash differs")
                once_write_json(receipt_path, {"file": str(destination), "sha256": sha_file(bundle)})
            atomic_write_json(cursor_path, {
                "cycles": sorted(published | {row["cycle_id"] for row in pending}),
                "archive": bundle.name, "sha256": sha_file(bundle),
            })
