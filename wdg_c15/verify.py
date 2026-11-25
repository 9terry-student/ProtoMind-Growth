"""Verify canonical Git bytes and the state receipts from four selective-revision panels."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
PREFIX="wdg_c15/"
MANIFEST=PREFIX+"evidence/MANIFEST.json"


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)


def h(data):
    return sha256(data).hexdigest()


def manifest():
    vals={n:h(git("show",":"+n)) for n in sorted(x.decode() for x in git("ls-files","-z","--","wdg_c15").split(b"\0") if x)
          if n!=MANIFEST}
    (ROOT/MANIFEST).write_text(json.dumps({"sha256":vals},indent=2)+"\n",encoding="utf-8",newline="\n")


def archive(path,commit):
    expected={x.decode() for x in git("ls-tree","-rz","--name-only",commit,"wdg_c15").split(b"\0") if x}
    with ZipFile(path) as z:
        names=[n for n in z.namelist() if not n.endswith("/")]
        assert z.testzip() is None and len(names)==len(set(names)) and set(names)==expected
        values=json.loads(z.read(MANIFEST))["sha256"]
        assert set(values)|{MANIFEST}==expected
        for name in names:
            entry=z.read(name)
            assert git("show",commit+":"+name)==entry,name
            if name!=MANIFEST:
                assert h(entry)==values[name],name
        snapshots=0
        for family in ("stable","local_contact","primitive_change","hidden_contact"):
            for side in ("primary","replay"):
                raw=json.loads(gzip.decompress(z.read(PREFIX+f"evidence/{family}_{side}.json.gz")))
                for row in raw:
                    if row["status"]!="COMPLETED":
                        continue
                    path_base=PREFIX+f"evidence/{family}_states/{side}_{row['root']}"
                    linked=[(path_base+".json.gz",row["state"])]
                    if row["restoration"]:
                        linked.append((path_base+"_checkpoint.json.gz",row["restoration"]["checkpoint"]))
                    for loc,receipt in linked:
                        raw_state=gzip.decompress(z.read(loc))
                        assert len(raw_state)==receipt["bytes"] and h(raw_state)==receipt["sha256"],loc
                        snapshots+=1
    return {"commit":commit,"archive_bytes":path.stat().st_size,"archive_sha256":h(path.read_bytes()),
            "manifest_members":len(values),"git_entries":len(expected),"states":snapshots}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--make-manifest",action="store_true")
    p.add_argument("--commit")
    p.add_argument("--archive",type=Path)
    p.add_argument("--readback",type=Path)
    a=p.parse_args()
    if a.make_manifest:
        manifest()
        return
    original=archive(a.archive,a.commit)
    if a.readback:
        assert a.archive.read_bytes()==a.readback.read_bytes() and original==archive(a.readback,a.commit),"API bytes"
    print(json.dumps(original|{"api_readback":a.readback is not None},indent=2))


if __name__=="__main__":
    main()
