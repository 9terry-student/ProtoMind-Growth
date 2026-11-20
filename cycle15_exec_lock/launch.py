"""Trusted handoff entrypoint for a frozen fixture-only packet."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import stat
import sys

ROOT = Path(__file__).resolve().parent
MANIFEST = "MANIFEST.json"


def redirected(path):
    info = path.lstat()
    return path.is_symlink() or bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def verify_source(root, expected):
    members = list(root.rglob("*"))
    if redirected(root) or any(redirected(path) for path in members):
        raise ValueError("redirected member in packet")
    raw = (root / MANIFEST).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("manifest SHA-256 mismatch")
    manifest = json.loads(raw)
    observed = {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest()
                for p in members if p.is_file() and p != root / MANIFEST}
    if len({name.casefold() for name in observed}) != len(observed) or manifest["files"] != observed:
        raise ValueError("packet member roster or bytes mismatch")
    return manifest


def main():
    if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and not sys.flags.optimize):
        raise SystemExit("use python -I -S -B with the packet path")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "fixtures"))
    parser.add_argument("manifest_sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "fixtures" and args.output is None:
        parser.error("fixtures requires a new output file outside the packet")
    if args.output is not None and args.output.resolve().is_relative_to(ROOT):
        parser.error("outputs must be outside the packet")
    manifest = verify_source(ROOT, args.manifest_sha256)
    sys.path.insert(0, str(ROOT))
    from runner import verify_runtime
    verify_runtime(manifest)
    if args.action == "verify":
        print(f"verified {len(manifest['files'])} members")
        return
    from checks import run
    from wire import canonical
    raw = canonical(run(ROOT, manifest)) + b"\n"
    with args.output.open("xb") as out:
        out.write(raw)


if __name__ == "__main__":
    main()
