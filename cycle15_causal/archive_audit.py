"""Read only: separate ledger completion, artifact integrity, and recoverability."""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import zipfile

from cycle15_residual_a.ledger_audit import DRIVE, GIT_SNAPSHOT, LIVE, read_events
from .decompose import load, write

EARLY_REPORT = "54f8906:pm_autonomous/docs/PM_ANTIGRAVITY_RESEARCH_REPORT_KO.md"
EARLY_JSONL = "eedb862:evidence/antigravity/EVENTS_SNAPSHOT.jsonl"


def git(*args):
    return subprocess.check_output(["git", *args])


def digest(data):
    return sha256(data).hexdigest()


def hashfile(path):
    with path.open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream, "sha256").hexdigest()


def verify_git(cycle, expected):
    base = (GIT_SNAPSHOT/"cycles"/cycle).as_posix()
    names = [p.decode() for p in git("ls-tree", "-r", "--name-only", "-z", "HEAD", "--", base).split(b"\0") if p]
    if not names:
        return None
    manifest = json.loads(git("show", f"HEAD:{base}/MANIFEST.json"))
    normalized = {PurePosixPath(p.replace("\\", "/")).as_posix(): sha for p, sha in manifest.items()}
    if len(normalized) != len(manifest) or any(PurePosixPath(p).is_absolute() or ".." in PurePosixPath(p).parts for p in normalized):
        raise ValueError(f"ambiguous Git manifest paths: {cycle}")
    data = {p.removeprefix(base+"/"): git("show", f"HEAD:{p}") for p in names}
    blobs = {name: digest(raw) for name, raw in data.items()}
    differences = [p for p, sha in normalized.items() if blobs.get(p) != sha]
    eol_matches = []
    for name in differences:
        if name in data:
            lf = data[name].replace(b"\r\n", b"\n")
            if normalized[name] in (digest(lf), digest(lf.replace(b"\n", b"\r\n"))):
                eol_matches.append(name)
    roles = {role: blobs.get(f"{role.upper()}_RESULT.json") == expected[role] for role in ("executor", "reviewer")}
    return {"path": base, "subtree_oid": git("rev-parse", f"HEAD:{base}").decode().strip(),
            "file_count": len(names), "manifest_entries": len(manifest),
            "raw_manifest_mismatches": differences, "eol_equivalent": eol_matches,
            "manifest_mismatches": sorted(set(differences)-set(eol_matches)), "normalized_windows_paths": sum("\\" in p for p in manifest),
            "unindexed_files": sorted(set(blobs)-set(normalized)-{"MANIFEST.json"}),
            "role_result_ledger_hash_match": roles}


def verify_tar(cycle, expected, metadata):
    folder = DRIVE/"cycles"
    archive = folder/f"cycle_{cycle}.tar.gz"
    if not archive.is_file():
        return None
    manifest_path = folder/f"cycle_{cycle}_MANIFEST_SHA256.json"
    manifest = load(manifest_path)
    sha = hashfile(archive)
    with tarfile.open(archive, "r:gz") as tar:
        members = [m for m in tar if m.isfile()]
        files = {m.name: m for m in members}
        if len(files) != len(members) or any(PurePosixPath(p).is_absolute() or ".." in PurePosixPath(p).parts for p in files):
            raise ValueError(f"ambiguous archive names: {cycle}")
        expected_files = manifest["files"]
        mismatches = []
        records = {}
        for name, member in files.items():
            file = tar.extractfile(member)
            from hashlib import file_digest
            with file:
                data_sha = file_digest(file, "sha256").hexdigest()
            records[name] = data_sha
            if expected_files.get(name) != {"bytes": member.size, "sha256": data_sha}:
                mismatches.append(name)
    roles = {role: any(records.get(f"{root}/{cycle}/{role.upper()}_RESULT.json") == expected[role]
                       for root in ("artifacts", "experiments")) for role in ("executor", "reviewer")}
    archive_meta = metadata.get(archive.name)
    return {"archive": archive.name, "drive_id": archive_meta[0] if archive_meta else None,
            "provider_size_matches": bool(archive_meta and int(archive_meta[1]) == archive.stat().st_size),
            "archive_sha256": sha, "manifest_sha256": hashfile(manifest_path),
            "bundle_manifest_match": (manifest["cycle_id"] == cycle and manifest["bundle_name"] == archive.name
                and manifest["bundle_sha256"] == sha and manifest["bundle_bytes"] == archive.stat().st_size),
            "members": len(files), "manifest_members": len(expected_files),
            "member_mismatches": sorted(mismatches+list(set(expected_files)-set(files))),
            "role_result_ledger_hash_match": roles}


def legacy_archive_scan(data, missing):
    """Check alternate pack locations for exact archive paths or ledger-bound member bytes."""
    roots = (Path("C:/pm-ag-workspace/recovery_backups"), DRIVE/"recovery_backups")
    archives = list({*DRIVE.glob("ProtoMind-*.zip"), *(p for root in roots for p in root.rglob("*.zip"))})
    wanted = {result_sha for row in data if row["cycle_id"] in missing for result_sha in row["role_result_sha256"].values()}
    probes = []
    for path in sorted(archives):
        with zipfile.ZipFile(path) as z:
            named = [name for name in z.namelist() if any(c in name for c in missing)]
            matching = {name: sha for name in z.namelist()
                        if name.rsplit("/", 1)[-1] in ("EXECUTOR_RESULT.json", "REVIEWER_RESULT.json")
                        and (sha := digest(z.read(name))) in wanted}
            probes.append({"path": str(path), "size": path.stat().st_size, "named_members": named, "role_hash_matches": matching})
    return probes


def audit(listings):
    metadata = {name: [id_, size] for name, id_, size in listings["folders"][0]["items"]}
    report = git("show", EARLY_REPORT)
    old_ledger = git("show", EARLY_JSONL)
    historical_rows = {r["hash"] for r in map(json.loads, old_ledger.splitlines())}
    direct_record_dirs = (LIVE/"experiments", LIVE/"artifacts", Path("C:/pm-ag-workspace/workspaces/cycles"))
    rows = []
    for seq, kind, payload, previous, event_sha in read_events(LIVE/"registry/events.sqlite"):
        if kind not in ("CYCLE_COMPLETE", "CYCLE_COMPLETED"):
            continue
        event = json.loads(payload)
        cycle, expected = event["cycle_id"], event["raw_result_manifest"]
        git_artifact = verify_git(cycle, expected)
        drive_artifact = verify_tar(cycle, expected, metadata)
        git_ok = bool(git_artifact and not git_artifact["manifest_mismatches"] and all(git_artifact["role_result_ledger_hash_match"].values()))
        drive_ok = bool(drive_artifact and drive_artifact["bundle_manifest_match"]
                        and not drive_artifact["member_mismatches"] and all(drive_artifact["role_result_ledger_hash_match"].values()))
        archive_status = ("LEDGER_BOUND_RAW_RESULTS_VERIFIED" if git_ok or drive_ok else
                          "ARTIFACT_PRESENT_FULL_INTEGRITY_NOT_PROVEN" if git_artifact or drive_artifact else
                          "HISTORICAL_SUMMARY_AND_LEDGER_ONLY_RAW_RESULT_NOT_LOCATED")
        rows.append({"cycle_id": cycle, "complete_event_seq": seq, "complete_event_kind": kind, "event_sha256": event_sha,
                     "ledger_status": "COMPLETE", "hypothesis": event["hypothesis_id"], "port": event["port_id"],
                     "reviewer_verdict": event["reviewer_verdict"], "scientific_verdict": event["scientific_verdict"],
                     "role_result_sha256": expected, "archive_status": archive_status,
                     "git_snapshot": git_artifact, "drive_archive": drive_artifact,
                     "other": {"legacy_report_lists_cycle": cycle.encode() in report,
                               "early_git_ledger_has_same_event": event_sha in historical_rows,
                               "live_directory_matches": [str(root/cycle) for root in direct_record_dirs if (root/cycle).is_dir()]}})
    missing = {row["cycle_id"] for row in rows if not row["drive_archive"] and not row["git_snapshot"]}
    return {"scope": "OFFICIAL_READ_ONLY_ARCHIVE_AUDIT", "cycles": rows,
            "counts": {"ledger_completed": len(rows), "git_present": sum(row["git_snapshot"] is not None for row in rows),
                       "drive_present": sum(row["drive_archive"] is not None for row in rows),
                       "ledger_bound_raw_results_verified": sum(row["archive_status"] == "LEDGER_BOUND_RAW_RESULTS_VERIFIED" for row in rows)},
            "legacy_report": {"git_object": EARLY_REPORT, "sha256": digest(report)},
            "legacy_events": {"git_object": EARLY_JSONL, "sha256": digest(old_ledger)},
            "missing_cycle_git_path_history": {c: git("log", "--all", "--oneline", "--", f"{GIT_SNAPSHOT}/cycles/{c}").decode().splitlines() for c in sorted(missing)},
            "alternate_zip_index_search": legacy_archive_scan(rows, missing)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("listings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output, audit(load(args.listings)))
