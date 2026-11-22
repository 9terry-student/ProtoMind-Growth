"""Single-writer status collection, publication, and recovery."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile
import time

from collector import Git, SOURCE_ERRORS, at, canonical, collect, digest, json_object, require, sha, stamp
from render import INDEX, LATEST, HISTORY, LEDGER, analyses, latest

ROOT = Path(__file__).resolve().parent
SETTINGS = "PROJECT_RESEARCH_SOURCE_REGISTRY.json"
MANIFEST = "PROJECT_STATUS_SHA256.json"
OUTPUT = (HISTORY, LEDGER, INDEX, "CROSS_TRACK_RESEARCH_SYNTHESIS.md", "CROSS_TRACK_OPEN_PROBLEMS.md",
          "INTEGRATION_EXPERIMENT_PROPOSALS.md", LATEST, MANIFEST)


def json_bytes(value):
    return (canonical(value) + "\n").encode()


def rows_bytes(rows):
    return b"".join(json_bytes(row) for row in rows)


def rows(path):
    return [json_object(line) for line in path.read_bytes().splitlines()]


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        for retry in range(5):
            try:
                tmp.replace(path)
                break
            except PermissionError:
                if retry == 4:
                    raise
                time.sleep(0.1 * (retry + 1))
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def writer(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        if os.name == "nt":
            import msvcrt

            if path.stat().st_size == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def verify_generation(files):
    require(set(files) == set(OUTPUT), "unexpected publication files")
    index = json_object(files[INDEX])
    manifest = json_object(files[MANIFEST])
    require(index["snapshot_id"] == manifest["snapshot_id"]
            and manifest["files"] == {name: sha(raw) for name, raw in files.items() if name != MANIFEST},
            "publication manifest mismatch")
    return index


def current(cache):
    pointer = cache / "CURRENT.json"
    if not pointer.is_file():
        return None, None, [], []
    key = json_object(pointer.read_bytes())["snapshot_id"]
    require(re.fullmatch("[0-9a-f]{64}", key), "invalid snapshot pointer")
    folder = cache / "snapshots" / key
    files = {name: (folder / name).read_bytes() for name in OUTPUT}
    index = verify_generation(files)
    require(index["snapshot_id"] == key, "snapshot pointer mismatch")
    return files, index, rows(folder / LEDGER), rows(folder / HISTORY)


def evidence_identity(value):
    # Links may advance as a branch publishes a newer complete ledger.
    return {k: v for k, v in value.items() if k != "sources"}


def prepare(settings, streams, new, now, prior, old_evidence, history):
    recorded = {row["id"]: row for row in old_evidence}
    require(len(recorded) == len(old_evidence), "duplicate stored evidence IDs")
    selected = {}
    current_ids = []
    for row in new:
        key = row["id"]
        if key in recorded:
            if evidence_identity(row) != evidence_identity(recorded[key]):
                stream = streams[row["stream_id"]]
                stream.update(integrity="CONFLICT", freshness="CONFLICT",
                              reason="동일 증거 식별자의 수치 또는 판정이 달라 기존 증거를 유지")
                row = recorded[key]
        else:
            recorded[key] = row
        selected[key] = row
        current_ids.append(key)
    # Existing verified observations are usable as history during an outage.
    fallbacks = {sid for sid, value in streams.items()
                 if value["integrity"] == "UNVERIFIED" or value.get("drive_consistency") == "DRIVE_ONLY"}
    if prior:
        for key in prior["current_evidence_ids"]:
            if key not in selected and recorded[key]["stream_id"] in fallbacks:
                current_ids.append(key)
                selected[key] = recorded[key]
    semantic = {
        "projection": {file: sha((ROOT / file).read_bytes()) for file in ("collector.py", "render.py", SETTINGS)},
        "streams": {name: {k: v for k, v in doc.items() if k != "collected_utc"} for name, doc in streams.items()},
        "evidence": current_ids,
    }
    content_id = digest(semantic)
    if prior and prior["content_id"] == content_id:
        return None
    snapshot_id = digest([content_id, prior["snapshot_id"] if prior else None, at(now)])
    index = {
        "schema": "pm_project_status_index_v1", "snapshot_id": snapshot_id, "content_id": content_id,
        "collected_utc": at(now), "streams": streams, "current_evidence_ids": current_ids,
    }
    history = [*history, {
        "snapshot_id": snapshot_id, "content_id": content_id, "collected_utc": at(now),
        "previous_snapshot_id": prior["snapshot_id"] if prior else None,
        "streams": {sid: {k: value.get(k) for k in
                    ("status", "freshness", "source_updated_utc", "revision", "cycle", "verified_commit")}
                    for sid, value in streams.items()},
    }]
    files = {INDEX: json_bytes(index), LEDGER: rows_bytes(recorded.values()), HISTORY: rows_bytes(history),
             LATEST: latest(settings, index).encode()}
    for name, text in analyses(index, selected.values()).items():
        files[name] = text.encode()
    files[MANIFEST] = json_bytes({"snapshot_id": snapshot_id,
                                 "files": {name: sha(raw) for name, raw in files.items()}})
    verify_generation(files)
    return files, index


def save_generation(cache, files, index):
    folder = cache / "snapshots" / index["snapshot_id"]
    for name, raw in files.items():
        atomic(folder / name, raw)
    atomic(cache / "CURRENT.json", json_bytes({"snapshot_id": index["snapshot_id"]}))


def source_heads(heads, settings):
    from collector import candidates
    return {branch: heads[branch] for source in settings["streams"].values()
            for branch in candidates(source, heads)}


def publish_git(git, heads, settings, files):
    branch = settings["publication_branch"]
    require(branch == "infrastructure/project-research-status", "unexpected publication branch")
    parent = git.bind(branch, heads[branch])
    remote_tree = git.run("ls-tree", parent).decode().splitlines()
    tree_records = {line.partition("\t")[2]: line for line in remote_tree}
    for name, data in files.items():
        blob = git.run("hash-object", "-w", "--stdin", data=data).decode().strip()
        tree_records[name] = f"100644 blob {blob}\t{name}"
    wanted = git.run("mktree", data=("\n".join(tree_records.values()) + "\n").encode()).decode().strip()
    revisions = git.heads()
    require(revisions.get(branch) == parent and source_heads(heads, settings) == source_heads(revisions, settings),
            "publication or source head moved during collection")
    commit = parent
    if wanted != git.run("rev-parse", f"{parent}^{{tree}}").decode().strip():
        commit = git.run("commit-tree", wanted, "-p", parent, "-m",
                         f"Publish research status {verify_generation(files)['snapshot_id'][:12]}").decode().strip()
        git.run("push", "origin", f"{commit}:refs/heads/{branch}", timeout=75)
    require(git.heads().get(branch) == commit, "Git publication branch readback mismatch")
    for name, data in files.items():
        require(sha(git.blob(commit, name)) == sha(data), "Git publication bytes readback mismatch")
    return {"verified_commit": commit, "commit_utc": at(stamp(git.time(commit))), "all_sha256_verified": True}


def publish_drive(parent, files):
    require(parent.is_dir(), "approved Drive parent is unavailable")
    dest = parent / "ProjectResearchStatus"
    require(not dest.is_symlink(), "unexpected Drive destination link")
    dest.mkdir(exist_ok=True)
    # Verify intermediate files before promoting the single human-readable latest summary and manifest.
    # Drive Desktop may cache these reads. The connector readback is checked at deployment.
    for name in OUTPUT:
        path = dest / name
        require(not path.is_symlink(), "unexpected Drive publication file link")
        raw = files[name]
        if not path.is_file() or sha(path.read_bytes()) != sha(raw):
            atomic(path, raw)
        require(sha(path.read_bytes()) == sha(raw), "Drive Desktop publication bytes mismatch")
    require(verify_generation({name: (dest / name).read_bytes() for name in OUTPUT})["snapshot_id"]
            == verify_generation(files)["snapshot_id"], "Drive Desktop publication generation mismatch")
    stamp = datetime.fromtimestamp((dest / LATEST).stat().st_mtime, timezone.utc)
    return {"summary_sha256": sha(files[LATEST]), "summary_mount_mtime_utc": at(stamp),
            "verification": "DRIVE_DESKTOP_MOUNT_READBACK"}


def run(cache, runtime, drive, *, publish):
    settings = json_object((ROOT / SETTINGS).read_bytes())
    now = datetime.now(timezone.utc)
    with writer(cache / "writer.lock"):
        files, prior, evidence, history = current(cache)
        git = Git(ROOT, settings["repository"])
        errors = {}
        try:
            heads = git.heads()
        except SOURCE_ERRORS as error:
            heads = {}
            errors["git_source"] = str(error)
        streams, items = collect(git, heads, settings, runtime, drive, now, prior["streams"] if prior else {})
        result = prepare(settings, streams, items, now, prior, evidence, history)
        if result is not None:
            files, index = result
            save_generation(cache, files, index)
        else:
            index = prior
        receipts = {}
        if publish and heads:
            try:
                receipts["git"] = publish_git(git, heads, settings, files)
            except SOURCE_ERRORS as error:
                errors["git_publish"] = str(error)
            if "git" in receipts:
                try:
                    receipts["drive"] = publish_drive(drive, files)
                except SOURCE_ERRORS as error:
                    errors["drive_publish"] = str(error)
        poll = {"checked_utc": at(now), "snapshot_id": index["snapshot_id"], "new_snapshot": result is not None,
                "status": {sid: (rec["status"], rec["freshness"]) for sid, rec in streams.items()},
                "receipts": receipts, "errors": errors}
        atomic(cache / "LAST_POLL.json", json_bytes(poll))
        print(canonical(poll))
        return 1 if errors else 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=ROOT / ".local")
    p.add_argument("--runtime", type=Path, default=Path("C:/pm-ag-workspace/research"))
    p.add_argument("--drive", type=Path, default=Path("G:/내 드라이브/ProtoMind-Research"))
    p.add_argument("--publish", action="store_true")
    a = p.parse_args()
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    return run(a.cache.resolve(), a.runtime.resolve(), a.drive, publish=a.publish)


if __name__ == "__main__":
    raise SystemExit(main())
