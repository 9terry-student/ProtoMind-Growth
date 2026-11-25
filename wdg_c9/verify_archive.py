"""Independently read every publication ZIP entry and uncompressed state hash."""
import argparse
import gzip
from hashlib import sha256
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent
MANIFEST="wdg_c9/evidence/MANIFEST.json"


def checksum(data):
    return sha256(data).hexdigest()


def snapshot_map(entries):
    ledger={}
    for path in entries:
        prefix,_,name=path.rpartition("/")
        if not name.endswith(".json.gz") or not name.endswith(("_primary.json.gz","_replay.json.gz")):
            continue
        panel,_,side=name[:-8].rpartition("_")
        for row in json.loads(gzip.decompress(entries[path])):
            if row["status"]!="COMPLETED":
                continue
            kind=f"{panel}_states"
            ext=".json.gz" if panel=="f4" else ".bin.gz"
            base=f"{prefix}/{kind}/{side}_{row['root']}"
            ledger[base+ext]=row["state"]
            if panel=="f4" and row["restore"]:
                ledger[base+"_phase4"+ext]=row["restore"]["checkpoint"]
    return ledger


def inspect(path):
    data=path.read_bytes()
    with ZipFile(path) as z:
        assert z.testzip() is None
        manifest=json.loads(z.read(MANIFEST))["sha256"]
        names=[n for n in z.namelist() if not n.endswith("/")]
        assert len(names)==len(set(names)) and set(names)==set(manifest)|{MANIFEST}
        entries={p:z.read(p) for p in manifest}
    for p,stamp in manifest.items():
        assert checksum(entries[p])==stamp,p
    states=snapshot_map(entries)
    for p,stamp in states.items():
        raw=gzip.decompress(entries[p])
        assert len(raw)==stamp["bytes"] and checksum(raw)==stamp["sha256"],p
    return {"archive_bytes":len(data),"archive_sha256":checksum(data),"manifest_entries":len(manifest),
            "valid_state_hashes":len(states),"preserved_technical_failure_blobs":sum("/failed_" in n for n in manifest)}


def write_manifest():
    names=subprocess.check_output(["git","ls-files","-z","--","wdg_c9"],cwd=ROOT.parent)
    files=sorted(n.decode() for n in names.split(b"\0") if n)
    values={name:checksum(subprocess.check_output(["git","show",":"+name],cwd=ROOT.parent))
            for name in files if name!=MANIFEST}
    (ROOT.parent/MANIFEST).write_text(json.dumps({"sha256":values},indent=2)+"\n",encoding="utf-8",newline="\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path,nargs="?")
    p.add_argument("readback",type=Path,nargs="?")
    p.add_argument("--manifest",action="store_true")
    a=p.parse_args()
    if a.manifest:
        write_manifest()
        return
    r=inspect(a.archive)
    if a.readback:
        assert r==inspect(a.readback),"API readback differs"
    print(json.dumps(r|{"api_readback":a.readback is not None},indent=2))

if __name__=="__main__":
    main()
