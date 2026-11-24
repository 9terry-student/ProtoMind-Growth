
"""Check WDG evidence ZIP bytes, tracked evidence and uncompressed checkpoints."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile


def hexdigest(content):
    return sha256(content).hexdigest()


def check_zip(path):
    with ZipFile(path) as z:
        assert z.testzip() is None
        names = [n for n in z.namelist() if not n.endswith("/")]
        prefix = "wdg_c5/evidence/"
        manifest = json.loads(z.read(prefix + "MANIFEST.json"))
        expected = manifest["sha256"]
        assert len(set(names)) == len(names)
        assert set(names) == set(expected) | {prefix + "MANIFEST.json"}
        for n, h in expected.items():
            assert hexdigest(z.read(n)) == h, n
        states = json.loads(z.read(prefix + "state_custody.json"))
        for state in states.values():
            payload = gzip.decompress(z.read(prefix + state["path"]))
            assert len(payload) == state["bytes"] and hexdigest(payload) == state["sha256"], state["path"]
    return len(expected), len(states)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("download", type=Path, nargs="?")
    a = parser.parse_args()
    digest = hexdigest(a.original.read_bytes())
    files, states = check_zip(a.original)
    if a.download:
        assert hexdigest(a.download.read_bytes()) == digest
        assert check_zip(a.download) == (files, states)
    print(json.dumps({"archive_sha256": digest, "archive_bytes": a.original.stat().st_size,
                      "manifest_files": files, "state_binaries": states,
                      "independent_download_exact": a.download is not None}, indent=2))


if __name__ == "__main__":
    main()
