
"""Verify the complete 01c8 archive, researcher seals and state snapshots."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile


def h(b):
    return sha256(b).hexdigest()


def inspect(path):
    prefix="wdg_c8/evidence/"
    manifest=prefix+"MANIFEST.json"
    with ZipFile(path) as z:
        assert z.testzip() is None
        files=json.loads(z.read(manifest))["sha256"]
        names=[x for x in z.namelist() if not x.endswith("/")]
        assert len(names)==len(set(names)) and set(names)==set(files)|{manifest}
        for n,s in files.items():
            assert h(z.read(n))==s,n
        states=json.loads(z.read(prefix+"state_custody.json"))
        for s in states.values():
            raw=gzip.decompress(z.read(prefix+s["path"]))
            assert len(raw)==s["bytes"] and h(raw)==s["sha256"],s["path"]
        locked=json.loads(z.read(prefix+"researchers/LOCKED_PROPOSALS.json"))
        for f,v in locked.items():
            assert h(z.read(f))==v,f
    return {"archive_sha256":h(path.read_bytes()),"archive_bytes":path.stat().st_size,
            "manifest_entries":len(files),"state_snapshots":len(states),"sealed_researcher_files":len(locked)}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("original",type=Path)
    p.add_argument("readback",type=Path,nargs="?")
    args=p.parse_args()
    r=inspect(args.original)
    if args.readback:
        assert r==inspect(args.readback)
    print(json.dumps(r|{"api_readback_matches":args.readback is not None},indent=2))
