"""Produce an archive of raw jobs and exact execution input bytes."""
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

from run_v27 import HERE, LEGACY_SRC
from infra_v26 import atomic_write_json, sha256_file

STUDY = HERE.parent
REPO = STUDY.parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def variants(data):
    lf = data.replace(b"\r\n", b"\n")
    return data, lf, lf.replace(b"\n", b"\r\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_archive(path, members):
    if path.exists():
        raise FileExistsError(path)
    with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED, compresslevel=7) as zip_out:
        for name, content in members.items():
            zip_out.writestr(name, content)
    with zipfile.ZipFile(path) as check:
        if check.testzip() is not None or set(check.namelist()) != set(members):
            raise RuntimeError(f"ZIP readback failed for {path.name}")


def recover_source(name, expected, candidates):
    path = candidates[name]
    relative = path.relative_to(REPO).as_posix()
    sources = [path.read_bytes()]
    older = subprocess.run(["git", "show", f"f0eb8fb:{relative}"], cwd=REPO, capture_output=True)
    if older.returncode == 0:
        sources.append(older.stdout)
    for payload in sources:
        for variant in variants(payload):
            if digest(variant) == expected:
                return variant
    raise RuntimeError(f"Cannot reconstruct source {name} {expected}")


def main():
    runs = STUDY / "runs"
    raw_files = {}
    for folder in sorted(runs.iterdir()):
        completion = read(folder / "completion.json")
        jobs = list(folder.glob("*__*.json"))
        if completion["failed"] or len(jobs) != completion["jobs"]:
            raise ValueError(f"Incomplete sweep {folder.name}")
        raw_files.update((p.relative_to(STUDY).as_posix(), p.read_bytes()) for p in sorted(folder.glob("*.json")))
    source_pins = set()
    for name, content in raw_files.items():
        row = json.loads(content)
        if name.endswith("provenance.json"):
            source_pins.update(row["sha256"].items())
        source_pins.update(row.get("source_sha256", {}).items())
    mechanical = read(STUDY / "reports" / "mechanical_v27.json")
    source_pins.update(mechanical["source_sha256"].items())
    candidates = {p.name: p for p in [*HERE.glob("*.py"), *LEGACY_SRC.glob("*.py"), *STUDY.glob("*CONTRACT.json")]}
    source_files = {
        f"sha256/{expected}/{name}": recover_source(name, expected, candidates) for name, expected in sorted(source_pins)
    }
    write_archive(STUDY / "CPU_DEV_RAW.zip", raw_files)
    write_archive(STUDY / "SOURCE_INPUTS.zip", source_files)
    local_files = {
        p.relative_to(STUDY).as_posix(): {
            "bytes": p.stat().st_size, "sha256": sha256_file(p),
            **({"sha256_lf": digest(p.read_bytes().replace(b"\r\n", b"\n"))} if p.suffix in (".md", ".py", ".json") else {}),
        }
        for p in sorted(STUDY.rglob("*"))
        if p.is_file() and not ({ "runs", "__pycache__"} & set(p.relative_to(STUDY).parts))
        and p.name != "SHA256_MANIFEST.json"
    }
    atomic_write_json(STUDY / "SHA256_MANIFEST.json", {
        "files": local_files, "raw_members": {n: digest(v) for n, v in raw_files.items()},
        "source_inputs_verified": len(source_files),
        "run_job_counts": {d.name: read(d / "completion.json")["jobs"] for d in runs.iterdir()},
    })


if __name__ == "__main__":
    main()
