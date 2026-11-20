"""Preserve a sealed E0 development bundle without mirroring official research data."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from .adapters import get_platform_adapter
from .core import canonical, digest, load_json, once_write_json, sha_file
from .drive_sync import _ls_folder, _run_bounded_command, _run_gdrive, upsert_file_in_folder
from .e0_development_fixture import HERE, check_stop, require

DRIVE_FOLDER = "1P1qVsqIQWc174PPx14nI2deN3mKVKscK"
ORIGIN = "https://github.com/9terry-student/ProtoMind-Growth"
CONNECTOR_TICKET = "PROTOMIND_E0_DRIVE_READBACK"


def expected_entries(point, binding):
    from .e0_phase3_development import CONTRACT_PATH, PROTOCOL_PATH

    measurement = load_json(point / "MEASUREMENT.json")
    review = load_json(point / "INDEPENDENT_REVIEW.json")
    names = ["INTENT.json", "events.jsonl", "MEASUREMENT.json", "INDEPENDENT_REVIEW.json"]
    for stage, checksum in measurement["stage_receipts"].items():
        result = point / f"{stage}.json"
        stage_intent = load_json(point / f"{stage}.intent.json")
        require(sha_file(result) == checksum and load_json(result)["binding"] == stage_intent
                and sha_file(point / f"{stage}.input.json") == stage_intent["input_sha256"],
                "backup stage evidence drift")
        names.extend(f"{stage}{suffix}" for suffix in (".json", ".intent.json"))
    data = {f"evidence/{name}": point / name for name in names}
    for attempt in sorted((point / "reviewer").glob("attempt-*")):
        for name in ("DISPATCH.json", "PROCESS_EXIT.json", "SPAWN_INTENT.json", "QUOTA_WAIT.json",
                     "events.jsonl", "prompt.txt", "transport_schema.json"):
            path = attempt / name
            if path.is_file():
                data[f"evidence/reviewer/{attempt.name}/{name}"] = path
    sources = {f"pm_autonomous/{name}": HERE / name for name in binding["sources"] if not name.startswith("../")}
    sources["track_b_origin/environment.py"] = HERE.parent / "track_b_origin/environment.py"
    sources.update({f"pm_autonomous/{path.relative_to(HERE).as_posix()}": path for path in (CONTRACT_PATH, PROTOCOL_PATH)})
    require(review["measurement_sha256"] == sha_file(point / "MEASUREMENT.json")
            and measurement["intent_sha256"] == digest(binding)
            and sha_file(point / "events.jsonl") == measurement["ledger_sha256"]
            and load_json(point / "INTENT.json") == binding, "backup review binding")
    require(all(sha_file(HERE / name) == checksum for name, checksum in binding["sources"].items())
            and sha_file(CONTRACT_PATH) == binding["contract_sha256"]
            and sha_file(PROTOCOL_PATH) == binding["protocol_sha256"], "backup source or contract drift")
    return {**data, **{f"source/{name}": path for name, path in sources.items()}}


def bundle(point, binding, stop):
    entries = expected_entries(point, binding)
    manifest = {name: {"sha256": sha_file(path), "bytes": path.stat().st_size} for name, path in entries.items()}
    archive = point / f"ProtoMind-E0-Phase3-{binding['task_id']}.zip"
    metadata = (canonical(manifest) + "\n").encode()
    if not archive.exists():
        temporary = archive.with_suffix(".zip.part")
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as output:
            for name, data in [(name, path.read_bytes()) for name, path in sorted(entries.items())] + [
                ("SHA256_MANIFEST.json", metadata)
            ]:
                check_stop(stop)
                info = ZipInfo(name)
                info.compress_type = ZIP_DEFLATED
                output.writestr(info, data)
        check_stop(stop)
        os.replace(temporary, archive)
    with ZipFile(archive) as source:
        require(sorted(source.namelist()) == sorted([*entries, "SHA256_MANIFEST.json"])
                and source.read("SHA256_MANIFEST.json") == metadata, "bundle manifest drift")
        for name, item in manifest.items():
            require(source.getinfo(name).file_size == item["bytes"]
                    and sha256(source.read(name)).hexdigest() == item["sha256"], "bundle member drift")
    return archive, {"task_id": binding["task_id"], "file": archive.name, "sha256": sha_file(archive),
                     "bytes": archive.stat().st_size, "members": len(entries)}


def git_backup(point, repo, artifact, target, stop):
    from .e0_phase3_development import stop_boundary

    adapter = get_platform_adapter()
    command = ["git", "-C", str(repo)]
    environment = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}

    def run(*args, data=None):
        if args[0] == "ls-remote":
            result = _run_bounded_command([*command, *args], start_guard=lambda: stop_boundary(adapter, stop),
                                          check_cancelled=lambda: check_stop(stop), timeout=35, env=environment)
        else:
            check_stop(stop)
            result = subprocess.run([*command, *args], input=data, capture_output=True, timeout=35, env=environment)
        if result.returncode:
            raise RuntimeError("WAIT_BACKUP:Git operation failed: " + " ".join(args[:2]))
        return result.stdout

    remote_fetch = run("remote", "get-url", "origin").decode().strip().removesuffix(".git")
    remote_push = run("remote", "get-url", "--push", "origin").decode().strip().removesuffix(".git")
    require(remote_fetch == remote_push == ORIGIN, "Git evidence remote binding")
    ref = "refs/heads/evidence/e0-phase3/" + target["task_id"]
    intent_path = point / "GIT_INTENT.json"
    receipt = point / "GIT_BACKUP.json"
    remote = run("ls-remote", "--refs", "origin", ref).decode().split()
    require(not remote or (len(remote) == 2 and remote[1] == ref), "Git evidence ref ambiguity")
    if not intent_path.exists():
        if remote or receipt.exists():
            raise RuntimeError("UNKNOWN_OUTCOME:unbound Git evidence ref or receipt")
        blob = run("hash-object", "-w", "--stdin", data=artifact.read_bytes()).strip().decode()
        tree = run("mktree", data=f"100644 blob {blob}\t{artifact.name}\n".encode()).strip().decode()
        commit = run("commit-tree", tree, "-m", f"Preserve {target['task_id']} sealed E0 development evidence").strip().decode()
        with stop_boundary(adapter, stop):
            once_write_json(intent_path, {**target, "commit": commit, "ref": ref})
    intent = load_json(intent_path)
    commit = intent["commit"]
    require(intent == {**target, "commit": commit, "ref": ref} and re.fullmatch("[a-f0-9]{40}", commit)
            and sha256(run("show", f"{commit}:{artifact.name}")).hexdigest() == target["sha256"], "Git backup intent drift")
    if remote and remote[0] != commit:
        raise RuntimeError("UNKNOWN_OUTCOME:Git evidence ref points to a different commit")
    if not remote and receipt.exists():
        raise RuntimeError("UNKNOWN_OUTCOME:previously verified Git evidence ref is absent")
    if not remote:
        _run_bounded_command([*command, "push", "origin", f"{commit}:{ref}"],
                             start_guard=lambda: stop_boundary(adapter, stop), check_cancelled=lambda: check_stop(stop),
                             timeout=35, mutation=True, env=environment)
        remote = run("ls-remote", "--refs", "origin", ref).decode().split()
    if remote != [commit, ref]:
        raise RuntimeError("UNKNOWN_OUTCOME:Git evidence push has no matching remote readback")
    body = {**intent, "remote_commit": remote[0], "verified": True}
    with stop_boundary(adapter, stop):
        once_write_json(receipt, body)
    return body


def drive_target(artifact, target):
    name = artifact.stem + "-" + target["sha256"][:12] + artifact.suffix
    return {**target, "drive_folder_id": DRIVE_FOLDER, "drive_name": name}


def recorded_drive(point, target):
    receipt = point / "DRIVE_BACKUP.json"
    if not receipt.is_file():
        return None
    body = load_json(receipt)
    require(body == {**target, "drive_file_id": body["drive_file_id"],
                     "authenticated_download_sha256": target["sha256"], "verified": True}
            and isinstance(body["drive_file_id"], str) and re.fullmatch("[A-Za-z0-9_-]+", body["drive_file_id"])
            and (point / "DRIVE_AUTHENTICATED_READBACK.zip").is_file()
            and sha_file(point / "DRIVE_AUTHENTICATED_READBACK.zip") == target["sha256"], "Drive readback receipt drift")
    return body


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        return None


def connector_transfer(ticket, target, destination):
    # A sealed, short-lived HTTPS download URL returned by the connected Drive
    # fetch action is supplied in the environment for one readback. Never log it.
    expected = {"id", "name", "folder", "download_url"}
    require(ticket.keys() == expected and ticket["folder"] == target["drive_folder_id"]
            and ticket["name"] == target["drive_name"] and re.fullmatch("[A-Za-z0-9_-]+", ticket["id"]),
            "Drive connector metadata binding")
    url = urlsplit(ticket["download_url"])
    require(url.scheme == "https" and url.hostname == url.netloc
            and re.fullmatch("[a-z0-9]+[.]oaiusercontent[.]com", url.hostname or "")
            and re.fullmatch("/files/[a-f0-9-]+/raw", url.path) and url.query,
            "Drive connector download endpoint")
    deadline = time.monotonic() + 35
    try:
        with build_opener(NoRedirect()).open(ticket["download_url"], timeout=4) as response, destination.open("wb") as out:
            remaining = target["bytes"] + 1
            while remaining > 0:
                if time.monotonic() >= deadline:
                    raise RuntimeError("WAIT_BACKUP:Drive download deadline exceeded")
                data = response.read1(min(65536, remaining))
                if not data:
                    break
                remaining -= len(data)
                out.write(data)
    except OSError:
        raise RuntimeError("WAIT_BACKUP:authenticated Drive connector readback unavailable") from None
    require(time.monotonic() < deadline, "Drive connector response finished after its deadline")


def download_connector(ticket, target, destination, stop=None):
    from .e0_phase3_development import stop_boundary

    command = [sys.executable, "-B", "-m", "pm_autonomous.e0_phase3_backup", str(destination)]
    environment = {**os.environ, CONNECTOR_TICKET: json.dumps(ticket), "PROTOMIND_E0_DRIVE_TARGET": json.dumps(target),
                   "PYTHONPATH": str(HERE.parent)}
    guarded = {} if stop is None else {
        "start_guard": lambda: stop_boundary(get_platform_adapter(), stop),
        "check_cancelled": lambda: check_stop(stop),
    }
    result = _run_bounded_command(command, timeout=35, env=environment, **guarded)
    if result.returncode != 0:
        raise RuntimeError("WAIT_BACKUP:authenticated Drive connector transfer did not complete")
    if stop is not None:
        check_stop(stop)
    return ticket["id"]


def drive_backup(point, artifact, target, stop):
    from .e0_phase3_development import stop_boundary

    def read_native(args):
        return _run_gdrive(args, start_guard=lambda: stop_boundary(get_platform_adapter(), stop),
                           check_cancelled=lambda: check_stop(stop), timeout=30)

    target = drive_target(artifact, target)
    once_write_json(point / "DRIVE_TARGET.json", target)
    prior = recorded_drive(point, target)
    ticket = os.environ.get(CONNECTOR_TICKET)
    native = shutil.which("gdrive")
    if not native and not ticket:
        return {"status": "WAIT_AUTHENTICATED_DRIVE_READBACK", **target}
    with tempfile.TemporaryDirectory(dir=point) as directory:
        downloaded = Path(directory) / target["drive_name"]
        if native:
            matches = [item for item in _ls_folder(DRIVE_FOLDER, read_runner=read_native) if item.get("name") == target["drive_name"]]
            require(len(matches) <= 1, "duplicate Drive evidence")
            check_stop(stop)
            if matches:
                file_id = matches[0]["id"]
            elif prior:
                raise RuntimeError("UNKNOWN_OUTCOME:previous Drive evidence is absent")
            else:
                verified = upsert_file_in_folder(
                    DRIVE_FOLDER, artifact, remote_name=target["drive_name"], folder_listing=[],
                    journal_dir=point / "drive-journal",
                    mutation_guard=lambda: stop_boundary(get_platform_adapter(), stop),
                    read_runner=read_native, mutation_cancelled=lambda: check_stop(stop),
                )
                require(verified["verified"], "Drive upload readback drift")
                file_id = verified["file_id"]
            read_native(["readonly", "download", file_id, "-o", str(downloaded)])
        else:
            check_stop(stop)
            file_id = download_connector(json.loads(ticket), target, downloaded, stop)
        require(not prior or prior["drive_file_id"] == file_id, "Drive object identity changed")
        require(downloaded.stat().st_size == target["bytes"] and sha_file(downloaded) == target["sha256"],
                "Drive archive content drift")
        with stop_boundary(get_platform_adapter(), stop):
            os.replace(downloaded, point / "DRIVE_AUTHENTICATED_READBACK.zip")
            body = {**target, "drive_file_id": file_id, "authenticated_download_sha256": target["sha256"],
                    "verified": True}
            once_write_json(point / "DRIVE_BACKUP.json", body)
        return body


def check_published(point, binding, stop, *, isolated_validation):
    # A completed disposition is historical. No write or new remote success is asserted on idle polls.
    recorded = load_json(point / "DISPOSITION.json")["backup"]
    require((point / f"ProtoMind-E0-Phase3-{binding['task_id']}.zip").is_file(), "sealed bundle absent")
    archive, target = bundle(point, binding, stop)
    if isolated_validation:
        disabled = {"status": "DISABLED_ISOLATED_VALIDATION"}
        expected = {"status": "LOCAL_ISOLATED_ONLY", **target, "git": disabled, "drive": disabled}
    else:
        git = load_json(point / "GIT_BACKUP.json")
        drive = recorded_drive(point, drive_target(archive, target))
        require(git == {**target, "commit": git["commit"], "remote_commit": git["commit"],
                        "ref": "refs/heads/evidence/e0-phase3/" + target["task_id"], "verified": True}
                and re.fullmatch("[a-f0-9]{40}", git["commit"]) and drive, "missing finalized backup receipt")
        expected = {"status": "VERIFIED", **target, "git": git, "drive": drive}
    require(recorded == expected, "historical E0 backup receipt drift")
    return expected


def preserve(point, repo, binding, stop, *, isolated_validation, sync_git, sync_drive):
    artifact, target = bundle(point, binding, stop)
    require(not isolated_validation or not (sync_git or sync_drive), "isolated evidence cannot publish remotely")
    results = {}
    for name, enabled, upload in (
        ("git", sync_git, lambda: git_backup(point, repo, artifact, target, stop)),
        ("drive", sync_drive, lambda: drive_backup(point, artifact, target, stop)),
    ):
        check_stop(stop)
        if not enabled:
            results[name] = {"status": "DISABLED_ISOLATED_VALIDATION" if isolated_validation else "PUBLICATION_NOT_REQUESTED"}
            continue
        try:
            results[name] = upload()
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            label = str(exc).split(":", 1)[0]
            if label in {"INTEGRITY_FAILURE", "STOPPED"}:
                raise
            status = "UNKNOWN_OUTCOME" if label == "UNKNOWN_OUTCOME" else "WAIT_BACKUP"
            results[name] = {"status": status, "reason": str(exc)}
    verified = all(receipt.get("verified") is True for receipt in results.values())
    status = "LOCAL_ISOLATED_ONLY" if isolated_validation else "VERIFIED" if verified else "WAIT_BACKUP"
    return {"status": status, **target, **results}


if __name__ == "__main__":
    connector_transfer(json.loads(os.environ[CONNECTOR_TICKET]), json.loads(os.environ["PROTOMIND_E0_DRIVE_TARGET"]),
                       Path(sys.argv[1]))
