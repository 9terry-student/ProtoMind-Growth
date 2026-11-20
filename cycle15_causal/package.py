"""Build or verify the synthetic/read-only delivery without touching official storage."""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

INDEX = "SHA256SUMS.json"
TRACKED = ("cycle15_causal", "cycle15_followup_b", "cycle15_residual_a", "pm_autonomous",
           "evidence/c15_causal", "evidence/c15_followup_b", "evidence/c15_residual_a",
           "evidence/c15_v2_lock_review/package_recovery.py",
           "evidence/c15_v2_lock_review/verify_official_boundary.py",
           "evidence/c15_v2_lock_review/SYNTHETIC_SUMMARY.json",
           "evidence/c15_v2_lock_review/DRIVE_READBACK.json",
           "evidence/c15_v2_lock_review/LOCK_STATUS.json")


def identity(raw):
    return {"sha256": sha256(raw).hexdigest(), "size": len(raw)}


def record_json(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)+"\n").encode("utf8")


def git(*args):
    return subprocess.check_output(["git", *args])


def build(output, prior):
    tracked = git("ls-files", "-z", "--", *TRACKED).decode().split("\0")
    files = {name: Path(name).read_bytes() for name in tracked if name and not name.endswith("/.gitattributes")}
    historical = prior.read_bytes()
    frozen = json.loads(files["evidence/c15_causal/FROZEN_INPUTS.json"])
    if identity(historical)["sha256"] != frozen["prior_authenticated_archive_sha256"]:
        raise ValueError("historical evidence lacks the expected authenticated readback hash")
    files["historical/prior-authenticated-readback.zip"] = historical
    files["SOURCE_COMMIT"] = git("rev-parse", "HEAD")
    files[INDEX] = record_json({name: identity(raw) for name, raw in files.items()})
    with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=9) as z:
        for name, raw in sorted(files.items()):
            z.writestr(name, raw)
    return verify(output)


def verify(artifact, restore=None):
    with ZipFile(artifact) as z:
        index_bytes = z.read(INDEX)
        index = json.loads(index_bytes)
        if sorted(z.namelist()) != sorted([INDEX, *index]):
            raise ValueError("ZIP member roster or duplication failure")
        for name, expected in index.items():
            member = PurePosixPath(name)
            if member.is_absolute() or ".." in member.parts or "\\" in name or ":" in name:
                raise ValueError("ambiguous member path")
            if identity(z.read(name)) != expected:
                raise ValueError(f"ZIP integrity failure: {name}")
        if restore:
            restore.mkdir()
            for name in [INDEX, *index]:
                path = restore/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(z.read(name))
        return {"zip": identity(artifact.read_bytes()), "index": identity(index_bytes), "indexed_members": len(index),
                "source_commit": z.read("SOURCE_COMMIT").decode().strip()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--build-from-historical", type=Path)
    group.add_argument("--restore", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.zip, args.build_from_historical) if args.build_from_historical
                     else verify(args.zip, args.restore), indent=2))
