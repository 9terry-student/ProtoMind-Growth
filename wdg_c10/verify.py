"""Release verification over canonical Git blobs, archive bytes and state receipts."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
PREFIX="wdg_c10/"
MANIFEST=PREFIX+"evidence/MANIFEST.json"


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)


def h(data):
    return sha256(data).hexdigest()


def make_manifest():
    values={name:h(git("show",":"+name)) for name in
            sorted(n.decode() for n in git("ls-files","-z","--","wdg_c10").split(b"\0") if n)
            if name!=MANIFEST}
    (ROOT/MANIFEST).write_text(json.dumps({"sha256":values},indent=2)+"\n",encoding="utf-8",newline="\n")


def verify(path,commit):
    names={x.decode() for x in git("ls-tree","-rz","--name-only",commit,"wdg_c10").split(b"\0") if x}
    with ZipFile(path) as z:
        actual=[n for n in z.namelist() if not n.endswith("/")]
        assert names==set(actual) and len(actual)==len(names) and z.testzip() is None
        manifest=json.loads(z.read(MANIFEST))["sha256"]
        assert set(manifest)|{MANIFEST}==names
        for name in names:
            entry=z.read(name)
            assert git("show",commit+":"+name)==entry,name
            if name!=MANIFEST:
                assert h(entry)==manifest[name],name
        states=0
        for panel in ("policy","structure"):
            for side in ("primary","replay"):
                data=json.loads(gzip.decompress(z.read(PREFIX+f"evidence/{panel}_{side}.json.gz")))
                for row in data:
                    if row["status"]!="COMPLETED":
                        continue
                    source=PREFIX+f"evidence/{panel}_states/{side}_{row['root']}"
                    events=[(source+".json.gz",row["state"])]
                    restore=row["result"].get("restore")
                    if restore:
                        events.append((source+"_checkpoint.json.gz",restore["checkpoint"]))
                    for name,s in events:
                        raw=gzip.decompress(z.read(name))
                        assert len(raw)==s["bytes"] and h(raw)==s["sha256"],name
                        states+=1
    return {"commit":commit,"archive_bytes":path.stat().st_size,"archive_sha256":h(path.read_bytes()),
            "manifest_members":len(manifest),"git_entries":len(names),"states":states}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--make-manifest",action="store_true")
    p.add_argument("--commit")
    p.add_argument("--archive",type=Path)
    p.add_argument("--readback",type=Path)
    a=p.parse_args()
    if a.make_manifest:
        make_manifest()
        return
    result=verify(a.archive,a.commit)
    if a.readback:
        assert a.archive.read_bytes()==a.readback.read_bytes() and result==verify(a.readback,a.commit),"Drive mismatch"
    print(json.dumps(result|{"api_readback":a.readback is not None},indent=2))


if __name__=="__main__":
    main()
