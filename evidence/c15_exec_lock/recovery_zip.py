"""Build or validate the indexed recovery ZIP without importing packet source."""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

INDEX = "RECOVERY_INDEX.json"
NAME = re.compile(r"[a-zA-Z0-9_./-]+")
RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def digest(data):
    return sha256(data).hexdigest()


def valid_name(name):
    path = PurePosixPath(name)
    return bool(NAME.fullmatch(name) and not path.is_absolute() and path.as_posix() == name
                and all(part not in (".", "..") and not part.endswith(".")
                        and part.split(".")[0].upper() not in RESERVED for part in path.parts))


def zip_member(archive, name, data):
    info = ZipInfo(name, (2026, 11, 20, 0, 0, 0))
    info.compress_type = ZIP_DEFLATED
    archive.writestr(info, data)


def build(output, legacy_fixtures=None):
    files = {}
    for root in (Path("cycle15_exec_lock"), Path("evidence/c15_exec_lock")):
        for path in root.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.name != "PUBLICATION.json":
                files[path.as_posix()] = path.read_bytes()
    if legacy_fixtures is not None:
        previous = json.loads(Path("evidence/c15_causal/RECHECK_RELEASE_RECEIPT.json").read_bytes())
        for name, expected in previous["regression"]["legacy_fixture_sha256"].items():
            data = (legacy_fixtures / name).read_bytes()
            if digest(data) != expected:
                raise ValueError(f"legacy fixture mismatch at {name}")
            files["legacy_fixtures/" + name] = data
    if not all(map(valid_name, files)):
        raise ValueError("unsafe member path")
    index = {"scope": "FORMATIVE_DEVELOPMENT_AND_RECOVERY_EVIDENCE",
             "members": {name: {"sha256": digest(data), "size": len(data)} for name, data in sorted(files.items())}}
    raw = json.dumps(index, sort_keys=True, indent=2).encode("ascii") + b"\n"
    with ZipFile(output, "x") as archive:
        for name, data in sorted(files.items()):
            zip_member(archive, name, data)
        zip_member(archive, INDEX, raw)


def restore(archive_file, expected, output=None):
    archive_digest = digest(archive_file.read_bytes())
    if not expected or archive_digest != expected:
        raise ValueError("outside ZIP SHA-256 mismatch")
    with ZipFile(archive_file, "r") as archive:
        names = [info.filename for info in archive.infolist()]
        if (len({name.casefold() for name in names}) != len(names)
                or any(not valid_name(name) for name in names)
                or any(info.is_dir() or (info.external_attr >> 28) == 0xA for info in archive.infolist())):
            raise ValueError("duplicate, unsafe or redirected archive member")
        index_bytes = archive.read(INDEX)
        index = json.loads(index_bytes)["members"]
        if set(names) != set(index) | {INDEX}:
            raise ValueError("archive member roster mismatch")
        verified = {}
        for name, expected_member in index.items():
            info = archive.getinfo(name)
            if info.file_size != expected_member["size"] or info.file_size > 10_000_000:
                raise ValueError(f"unexpected size for {name}")
            contents = archive.read(info)
            if digest(contents) != expected_member["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {name}")
            verified[name] = contents
    if output is not None:
        output.mkdir()
        for name, data in sorted(verified.items()):
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    return {"sha256": archive_digest, "size": archive_file.stat().st_size,
            "index_sha256": digest(index_bytes), "members_verified": len(verified),
            "manifest_sha256": digest(verified["cycle15_exec_lock/MANIFEST.json"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument("zip", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--restore", type=Path)
    parser.add_argument("--legacy-fixtures", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        build(args.zip, args.legacy_fixtures)
        args.sha256 = digest(args.zip.read_bytes())
    print(json.dumps(restore(args.zip, args.sha256, args.restore), indent=2))
