"""Read-only verification for FKC-001, FKC-002 and R1 preservation packages."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile


def digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def entries(manifest):
    for line in manifest.splitlines():
        if line.strip():
            sha, size, name = line.split(maxsplit=2)
            yield sha, int(size), name


def check_files(root, manifest):
    checked = 0
    errors = []
    for sha, size, name in entries(manifest):
        checked += 1
        path = root / name
        if not path.is_file():
            errors.append([name, "missing"])
            continue
        with path.open("rb") as stream:
            if path.stat().st_size != size or digest(stream) != sha:
                errors.append([name, "mismatch"])
    return {"checked": checked, "errors": errors}


def check_zip(path):
    with ZipFile(path) as archive:
        return {"files": len([n for n in archive.infolist() if not n.is_dir()]),
                "first_bad_crc": archive.testzip()}


def check_git(manifest):
    checked = 0
    errors = []
    normalized = []
    for sha, size, name in entries(manifest):
        checked += 1
        data = subprocess.check_output(["git", "cat-file", "blob", f"069cc93:{name}"])
        if len(data) == size and hashlib.sha256(data).hexdigest() == sha:
            continue
        # The old Windows checkout emitted some text files with CRLF.
        data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        if len(data) == size and hashlib.sha256(data).hexdigest() == sha:
            normalized.append(name)
        else:
            errors.append([name, "mismatch"])
    return {"checked": checked, "crlf_matches": normalized, "errors": errors}


def check_r1_lock(raw):
    lines = []
    original = raw.parent
    for line in (raw / "R1_PRE_RUN_SHA256SUMS").read_text(encoding="utf-8").splitlines():
        sha, name = line.split(maxsplit=1)
        lines.append(f"{sha}  { (original / name).stat().st_size }  {name}")
    return check_files(original, "\n".join(lines))


def verify(drive, raw):
    one, two = [drive / f"PROTOMIND_FKC_00{i}" for i in (1, 2)]
    r1 = two / "r1"
    out = {}
    for name, root in [("FKC001", one), ("FKC002", two), ("R1", r1)]:
        manifest = root / "MANIFEST_SHA256.txt"
        out[name] = check_files(root, manifest.read_text(encoding="utf-8-sig"))
        out[name]["zips"] = {str(path.relative_to(root)): check_zip(path)
                             for path in sorted(root.rglob("*.zip"))
                             if name != "FKC002" or path.parent != r1}
    manifest = Path("fkc002/SHA256SUMS").read_text(encoding="utf-8")
    raw_manifest = "\n".join(line.replace("runs_fkc002/", "", 1) for line in manifest.splitlines()
                             if "  runs_fkc002/" in line)
    out["FKC002_RAW"] = check_files(raw, raw_manifest)
    code_manifest = "\n".join(line for line in manifest.splitlines() if "  fkc002/" in line)
    out["FKC002_GIT"] = check_git(code_manifest)
    out["R1_LOCK"] = check_r1_lock(raw)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive", type=Path, help="synced parent containing both FKC folders")
    parser.add_argument("raw", type=Path, help="original runs_fkc002 directory")
    args = parser.parse_args()
    report = verify(args.drive, args.raw)
    print(json.dumps(report, indent=2))
    raise SystemExit(any(report[key]["errors"] or any(
        info["first_bad_crc"] for info in report[key].get("zips", {}).values()) for key in report))
