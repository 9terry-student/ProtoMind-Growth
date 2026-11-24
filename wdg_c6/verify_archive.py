
"""Verify the 01c6 evidence ZIP and all compressed complete states."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile


def hashed(raw):
    return sha256(raw).hexdigest()


def inspect(path):
    prefix = "wdg_c6/evidence/"
    manifest_path = prefix+"MANIFEST.json"
    with ZipFile(path) as z:
        assert z.testzip() is None
        names = [n for n in z.namelist() if not n.endswith("/")]
        m = json.loads(z.read(manifest_path))["sha256"]
        assert len(names)==len(set(names)) and set(names)==set(m)|{manifest_path}
        for k,h in m.items():
            assert hashed(z.read(k))==h,k
        states = json.loads(z.read(prefix+"state_custody.json"))
        for state in states.values():
            raw = gzip.decompress(z.read(prefix+state["path"]))
            assert hashed(raw)==state["sha256"] and len(raw)==state["bytes"],state["path"]
    return {"archive_sha256":hashed(path.read_bytes()),"zip_bytes":path.stat().st_size,
            "manifest_entries":len(m),"state_binaries":len(states)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("original",type=Path)
    p.add_argument("readback",type=Path,nargs="?")
    a = p.parse_args()
    verified = inspect(a.original)
    if a.readback:
        assert inspect(a.readback)==verified
    print(json.dumps({**verified,"api_readback_match":a.readback is not None},indent=2))
