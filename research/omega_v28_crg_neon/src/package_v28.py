"""Package raw results, fork checkpoints and exact source bytes, then verify their hashes."""
import hashlib
import json
import subprocess
import zipfile

from run_v28 import STUDY
from infra_v26 import atomic_write_json, sha256_file

ROOT = STUDY.parents[1]


def digest(content):
    return hashlib.sha256(content).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archived_bytes(relative, expected):
    current = ROOT / relative
    versions = [current.read_bytes()]
    inherited = subprocess.run(["git", "show", f"f9787c2:{relative}"],
                               cwd=ROOT, capture_output=True)
    if inherited.returncode == 0:
        versions.append(inherited.stdout)
    for original in versions:
        lf = original.replace(b"\r\n", b"\n")
        for option in (original, lf, lf.replace(b"\n", b"\r\n")):
            if digest(option) == expected:
                return option
    raise ValueError(f"Cannot recover exact input {relative} {expected}")


def make_zip(dest, entries, *, compression=zipfile.ZIP_DEFLATED):
    with zipfile.ZipFile(dest, "x", compression, compresslevel=6) as output:
        for name, content in sorted(entries.items()):
            output.writestr(name, content)
    with zipfile.ZipFile(dest) as check:
        if check.testzip() is not None or set(check.namelist()) != set(entries):
            raise ValueError(dest)
        for name, expected in entries.items():
            if digest(check.read(name)) != digest(expected):
                raise ValueError(name)


def main():
    run_dir = STUDY / "runs"
    runs = sorted(p for p in run_dir.iterdir() if p.is_dir())
    manifests, raw, checkpoints, source = {}, {}, {}, {}
    for folder in runs:
        done = read_json(folder / "completion.json")
        jobs = list(folder.glob("*__*.json"))
        if done["failed"] or done["jobs"] != len(jobs):
            raise ValueError(f"Incomplete run: {folder.name}")
        manifests[folder.name] = done
        for j in jobs:
            record = read_json(j)
            if record.get("error"):
                raise ValueError(f"Failed job: {j}")
            for event in (record.get("ready"), record.get("candidate")):
                if event is not None:
                    receipt = event["checkpoint"]
                    path = folder / "checkpoints" / receipt["file"]
                    if sha256_file(path) != receipt["sha256"]:
                        raise ValueError(f"Checkpoint receipt mismatch: {path}")
        raw.update((p.relative_to(STUDY).as_posix(), p.read_bytes()) for p in folder.glob("*.json"))
        checkpoints.update((p.relative_to(STUDY).as_posix(), p.read_bytes()) for p in folder.rglob("*.pt.gz"))
        for rel, expected in read_json(folder / "provenance.json")["input_sha256"].items():
            name = f"sha256/{expected}/{rel}"
            if name not in source:
                source[name] = archived_bytes(rel, expected)
    for name, entries in (("CRG_CPU_DEV.zip", raw), ("CRG_CHECKPOINTS.zip", checkpoints), ("CRG_SOURCE_INPUTS.zip", source)):
        make_zip(STUDY / name, entries)
    def file_row(p):
        row = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
        if p.suffix in (".md", ".py", ".json"):
            row["sha256_lf"] = digest(p.read_bytes().replace(b"\r\n", b"\n"))
        return row
    atomic_write_json(STUDY / "SHA256_MANIFEST.json", {
        "files": {p.relative_to(STUDY).as_posix(): file_row(p) for p in sorted(STUDY.rglob("*"))
                  if p.is_file() and not ({"runs", "__pycache__"} & set(p.relative_to(STUDY).parts))
                  and p.name != "SHA256_MANIFEST.json"},
        "raw_entries": {name: digest(data) for name, data in raw.items()},
        "checkpoint_entries": {name: digest(data) for name, data in checkpoints.items()},
        "source_entries": len(source), "runs": manifests,
    })


if __name__ == "__main__":
    main()
