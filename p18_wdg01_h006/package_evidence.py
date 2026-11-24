"""Archive H006 source + raw runs into a SHA-256-verified ZIP and verify exact readback."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from p18_open_concept_h004.wire import file_hash


def verify_archive(path, manifest):
    with ZipFile(path) as z:
        names = z.namelist()
        files = manifest["files"]
        if len(names) != len(files) + 1 or set(names) != set(files) | {"MANIFEST.json"}:
            raise ValueError("unexpected archive membership")
        if json.loads(z.read("MANIFEST.json")) != manifest:
            raise ValueError("archive manifest differs")
        for name, info in files.items():
            b = z.read(name)
            if len(b) != info["bytes"] or sha256(b).hexdigest() != info["sha256"]:
                raise ValueError(f"archive bytes differ at {name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("runs_root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()

    index = a.source / "evidence/MANIFEST.json"
    paths = {
        f"source/{fp.relative_to(a.source).as_posix()}": fp
        for fp in a.source.rglob("*")
        if fp.is_file() and "__pycache__" not in fp.parts and fp != index and fp.name != "PUBLICATION_RECEIPT.json"
    }
    # Include compact raw evidence from dev_v1, w4_aux_v1, and pilot runs (result.json, ORACLE_DIAGNOSTIC, locks, meta)
    for sub in ("dev_v1", "w4_aux_v1", "pilot_v1", "pilot_v2"):
        sub_dir = a.runs_root / sub
        if not sub_dir.exists():
            continue
        for fp in sub_dir.rglob("*.json"):
            rel = fp.relative_to(a.runs_root).as_posix()
            # Keep all top-level metadata, result.json, ORACLE_DIAGNOSTIC.json, SOURCE_RUN.json, and PREDICTION_LOCKS
            if (
                fp.parent == sub_dir
                or fp.name in ("result.json", "ORACLE_DIAGNOSTIC.json", "SOURCE_RUN.json", "passive.json")
                or fp.parent.name == "PREDICTION_LOCKS"
            ):
                paths[f"raw/{rel}"] = fp

    info = {
        "scope": "DEVELOPMENT_ONLY / SCIENTIFIC_HOLD",
        "run": "H-P18-H006-OPEN-MAPPING-KNOWLEDGE-TRANSFER",
        "codex_verification": "NOT_INDEPENDENTLY_VERIFIED",
        "files": {name: {"bytes": f.stat().st_size, "sha256": file_hash(f)} for name, f in sorted(paths.items())},
    }
    index.write_text(json.dumps(info, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(a.out, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for name, fp in sorted(paths.items()):
            z.write(fp, name)
        z.write(index, "MANIFEST.json")

    verify_archive(a.out, info)
    print(
        json.dumps(
            {
                "filename": str(a.out.resolve()),
                "sha256": file_hash(a.out),
                "size": a.out.stat().st_size,
                "manifest_sha256": file_hash(index),
                "entries": len(paths),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
