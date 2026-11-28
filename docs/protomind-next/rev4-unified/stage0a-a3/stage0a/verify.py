"""Stage 0a input verification: raw ZIP SHA-256 (or byte-ordered parts), frozen source manifest,
extraction of source/ to a read-only working copy. Fail-closed."""
import argparse, hashlib, json, os, stat, sys
from pathlib import Path
from zipfile import ZipFile
from .common import RAW_SHA256, RAW_BYTES, SOURCE_MANIFEST_SHA256, PARTS, sha_file, jdump
from .integrity import require


def assemble(parts_dir, out):
    h = hashlib.sha256()
    with open(out, "wb") as w:
        for name, size, ps in PARTS:
            p = Path(parts_dir) / name
            require(p.stat().st_size == size, f"wrong part size: {name}")
            part_hash = hashlib.sha256()
            with open(p, "rb") as r:
                while True:
                    b = r.read(1 << 24)
                    if not b:
                        break
                    h.update(b); part_hash.update(b); w.write(b)
            require(part_hash.hexdigest() == ps, f"wrong part digest: {name}")
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path); ap.add_argument("--parts", type=Path)
    ap.add_argument("--assemble-to", type=Path); ap.add_argument("--source-out", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rec = {}
    require((a.raw is None) != (a.parts is None), "select exactly one raw input mode")
    if a.raw is not None:
        raw = a.raw; rec["raw_from"] = "zip"
        digest = sha_file(raw)
    else:
        require(a.assemble_to is not None, "need --assemble-to for parts")
        digest = assemble(a.parts, a.assemble_to); raw = a.assemble_to; rec["raw_from"] = "parts"
    rec["raw_bytes"] = raw.stat().st_size; rec["raw_sha256"] = digest
    require(rec["raw_bytes"] == RAW_BYTES and digest == RAW_SHA256, f"original ZIP mismatch: {rec}")
    with ZipFile(raw) as z:
        man = z.read("source/SOURCE_MANIFEST.json")
        rec["source_manifest_sha256"] = hashlib.sha256(man).hexdigest()
        require(rec["source_manifest_sha256"] == SOURCE_MANIFEST_SHA256, "original source manifest mismatch")
        files = json.loads(man)["files"]
        for k, v in files.items():
            b = z.read("source/" + k)
            require(hashlib.sha256(b).hexdigest() == v, f"original source file mismatch: {k}")
            p = a.source_out / k; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b)
            os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        (a.source_out / "SOURCE_MANIFEST.json").write_bytes(man)
        rec["source_files_verified"] = len(files); rec["source_files_sha256"] = files; rec["members"] = len(z.namelist())
    rec["raw_path"] = str(raw); rec["passed"] = True
    jdump(a.out, rec); print(json.dumps(rec))


if __name__ == "__main__":
    main()
