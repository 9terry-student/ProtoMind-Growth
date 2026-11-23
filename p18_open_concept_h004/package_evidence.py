"""Package exact H004 bytes and validate the raw evidence manifest."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .wire import file_hash


def verify_archive(path, manifest, manifest_bytes):
    from hashlib import sha256

    with ZipFile(path) as z:
        names = z.namelist()
        expected = manifest["files"]
        if len(names) != len(expected) + 1 or set(names) != set(expected) | {"MANIFEST.json"}:
            raise ValueError("archive membership changed")
        if z.read("MANIFEST.json") != manifest_bytes:
            raise ValueError("manifest bytes changed")
        for name, info in expected.items():
            body = z.read(name)
            if len(body) != info["bytes"] or sha256(body).hexdigest() != info["sha256"]:
                raise ValueError(f"archive member mismatch: {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("zip", type=Path)
    args = parser.parse_args()
    manifest_path = args.source / "evidence/MANIFEST.json"
    paths = {f"source/{p.relative_to(args.source).as_posix()}": p
             for p in args.source.rglob("*") if p.is_file() and "__pycache__" not in p.parts
             and p != manifest_path}
    for raw in ("dev-v1", "candidate-counterfactual"):
        paths.update({f"raw/{p.relative_to(args.evidence).as_posix()}": p
                      for p in (args.evidence / raw).rglob("*") if p.is_file()})
    manifest = {"research_id": "H-P18-VOI-NOISE-COUNTERFACTUAL-004", "scope": "DEVELOPMENT_ONLY",
                "source_base": "3d456c871039693c42d1f730d977515320559ffe",
                "files": {k: {"bytes": v.stat().st_size, "sha256": file_hash(v)} for k, v in sorted(paths.items())}}
    with manifest_path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, sort_keys=True, indent=2)
        handle.write("\n")
    with ZipFile(args.zip, "x", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for name, path in sorted(paths.items()):
            z.write(path, name)
        z.write(manifest_path, "MANIFEST.json")
    verify_archive(args.zip, manifest, manifest_path.read_bytes())
    print(json.dumps({"archive": str(args.zip.resolve()), "bytes": args.zip.stat().st_size,
                      "entries_verified": len(paths), "sha256": file_hash(args.zip),
                      "manifest_sha256": file_hash(manifest_path)}, sort_keys=True))


if __name__ == "__main__":
    main()
