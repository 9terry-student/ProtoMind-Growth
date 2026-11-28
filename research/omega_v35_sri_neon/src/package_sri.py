"""Package raw runs and checkpoints, write the SHA-256 manifest of the study directory."""
import json
import zipfile

from common_sri import STUDY, dump, sha


def main():
    runs = STUDY / "runs"
    raw = STUDY / "SRI_CPU_DEV.zip"
    ck = STUDY / "SRI_CHECKPOINTS.zip"
    members = {"SRI_CPU_DEV.zip": {}, "SRI_CHECKPOINTS.zip": {}}
    with zipfile.ZipFile(raw, "w", zipfile.ZIP_DEFLATED) as zr, zipfile.ZipFile(ck, "w", zipfile.ZIP_DEFLATED) as zc:
        for p in sorted(runs.rglob("*")):
            if p.is_dir():
                continue
            rel = p.relative_to(STUDY).as_posix()
            data = p.read_bytes()
            if p.suffix == ".npz":
                zc.writestr(rel, data); members["SRI_CHECKPOINTS.zip"][rel] = sha(data)
            else:
                zr.writestr(rel, data); members["SRI_CPU_DEV.zip"][rel] = sha(data)
    files = {}
    for p in sorted(STUDY.rglob("*")):
        if p.is_file() and "runs" not in p.relative_to(STUDY).parts and p.name != "SHA256_MANIFEST.json" and "__pycache__" not in p.parts:
            files[p.relative_to(STUDY).as_posix()] = {"sha256": sha(p.read_bytes()), "bytes": p.stat().st_size}
    dump(STUDY / "SHA256_MANIFEST.json", {"files": files, "archive_members": members,
                                          "counts": {k: len(v) for k, v in members.items()}})
    print({k: len(v) for k, v in members.items()}, raw.stat().st_size, ck.stat().st_size)


if __name__ == "__main__":
    main()
