"""Package immutable evidence and check every immediately read back file."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def root_hashes(directory, mode):
    completed = json.loads((directory / "COMPLETE.json").read_text(encoding="utf8"))
    entries = {}
    for root, expected in completed["witness"].items():
        suffix = ".json.gz" if mode == "main" else ".json"
        path = directory / f"root-{root}{suffix}"
        entries[path] = expected["raw_sha256"] if mode == "main" else expected
        assert sha(path) == entries[path]
    return entries


def zip_group(output, directory, files):
    with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for path in sorted(files):
            z.write(path, path.relative_to(directory).as_posix())
    with ZipFile(output) as z:
        assert z.testzip() is None
        for path in files:
            assert hashlib.sha256(z.read(path.relative_to(directory).as_posix())).hexdigest() == sha(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("delivery", type=Path)
    a = p.parse_args()
    evidence = HERE / "evidence"
    evidence.mkdir()
    r = a.delivery / "runs"
    main = ["dkiCal001", "dkiExp001", "dkiRep001", "dkiWitness001"]
    follow = ["dkiReuse001", "dkiMechanism001"]
    hashes = {}
    listed_roots = {}
    for name in (*main, *follow):
        directory = r / name
        prov = json.loads((directory / "PROVENANCE.json").read_text(encoding="utf8"))
        paths = root_hashes(directory, "main" if name in main else "follow")
        for path in paths:
            hashes[str(path.relative_to(a.delivery)).replace("\\", "/")] = paths[path]
        listed_roots[name] = {int(path.name.split(".")[0].split("-")[-1]) for path in paths}
        codes = prov.get("code", prov.get("sha256"))
        assert all(sha(HERE / file) == value for file, value in codes.items())
    spec = json.loads((HERE / "OMEGA_V40_DKI_DEV_CONTRACT.json").read_text(encoding="utf8"))
    protected = [spec["roots"]["sealed"], *spec["previous_protected"]]
    for run, span in zip(main[:3], ("cal", "exp", "rep")):
        lo, hi = spec["roots"][span]
        assert listed_roots[run] == set(range(lo, hi + 1))
    assert listed_roots["dkiWitness001"] == {140201, 140248}
    assert listed_roots[follow[0]] == set(range(140401, 140433))
    assert listed_roots[follow[1]] == set(range(140501, 140533))
    active = [v for k, v in listed_roots.items() if k != "dkiWitness001"]
    assert len(set.union(*active)) == sum(map(len, active))
    assert not any(lo <= root <= hi for lo, hi in protected for root in set.union(*active))
    rep_paths = sorted((r / main[2]).glob("root-*"))
    rep_meta = [p for p in (r / main[2]).iterdir() if p not in rep_paths]
    zip_group(evidence / "DKI_DEV_REPLICATION_01.zip", a.delivery, rep_paths[:24] + rep_meta)
    zip_group(evidence / "DKI_DEV_REPLICATION_02.zip", a.delivery, rep_paths[24:] + rep_meta)
    zip_group(evidence / "DKI_DEV_CAL_EXP_WITNESS.zip", a.delivery,
              [p for n in (main[0], main[1], main[3]) for p in (r / n).iterdir() if p.is_file()])
    zip_group(evidence / "DKI_DEV_FOLLOWUPS.zip", a.delivery,
              [p for n in follow for p in (r / n).iterdir() if p.is_file()])
    for file in sorted(a.delivery.iterdir()):
        if file.suffix in (".json", ".csv", ".png"):
            shutil.copy2(file, evidence / file.name)
    for name in follow:
        shutil.copy2(r / name / "COMPLETE.json", evidence / (name + "-summary.json"))
    shutil.copy2(r / follow[0] / "CURVES.csv", evidence / "dkiReuse001-curves.csv")
    entries = {}
    for path in sorted(HERE.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            entries[path.relative_to(HERE).as_posix()] = {"sha256": sha(path), "bytes": path.stat().st_size}
    manifest = {"study": "H-OMEGA-DKI-001", "files": entries, "raw_files": hashes,
                "root_counts": {k: len(v) for k, v in listed_roots.items()},
                "novel_roots": sum(map(len, active)), "sealed_roots_executed": 0}
    with (evidence / "SHA256_MANIFEST.json").open("x", encoding="utf8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print("Verified", len(entries), "deliverable files;", len(hashes), "root artifacts")


if __name__ == "__main__":
    main()
