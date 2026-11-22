"""Build and verify a standalone archive of M1a code and development evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def pack(folder, destination):
    selected = sorted(
        {path for path in folder.rglob("*") if path.is_file()}
        | {path for path in Path("p18_m1a").rglob("*.py")}
        | set(Path("docs").glob("P18_M1A*.md"))
    )
    manifest = {}
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in selected:
            content = path.read_bytes()
            entry = path.as_posix()
            manifest[entry] = {"sha256": sha256(content), "bytes": len(content)}
            bundle.writestr(entry, content)
        bundle.writestr("SHA256_MANIFEST.json", json.dumps(manifest, indent=2).encode())
    with zipfile.ZipFile(destination) as bundle:
        assert bundle.testzip() is None
        for entry, spec in manifest.items():
            data = bundle.read(entry)
            assert len(data) == spec["bytes"] and sha256(data) == spec["sha256"], entry
    data = destination.read_bytes()
    return {"archive": destination.name, "bytes": len(data), "sha256": sha256(data),
            "md5": hashlib.md5(data, usedforsecurity=False).hexdigest(), "entries_verified": len(manifest)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("zip", type=Path)
    opts = parser.parse_args()
    print(json.dumps(pack(opts.run_directory, opts.zip), indent=2))
