
"""Validate the published archive against its complete manifest and state digests."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile


def hash_bytes(data):
    return sha256(data).hexdigest()


def inspect(path):
    prefix="wdg_c7/evidence/"
    manifest=prefix+"MANIFEST.json"
    with ZipFile(path) as z:
        assert z.testzip() is None
        expected=json.loads(z.read(manifest))["sha256"]
        names=[x for x in z.namelist() if not x.endswith("/")]
        assert len(names)==len(set(names)) and set(names)==set(expected)|{manifest}
        for f,v in expected.items():
            assert hash_bytes(z.read(f))==v,f
        states=json.loads(z.read(prefix+"state_custody.json"))
        for s in states.values():
            raw=gzip.decompress(z.read(prefix+s["path"]))
            assert hash_bytes(raw)==s["sha256"] and len(raw)==s["bytes"],s["path"]
    return {"archive_sha256":hash_bytes(path.read_bytes()),"archive_bytes":path.stat().st_size,
            "manifest_entries":len(expected),"state_snapshots":len(states)}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("original",type=Path)
    p.add_argument("readback",type=Path,nargs="?")
    a=p.parse_args()
    r=inspect(a.original)
    if a.readback:
        assert inspect(a.readback)==r
    print(json.dumps({**r,"api_readback_matches":bool(a.readback)},indent=2))
