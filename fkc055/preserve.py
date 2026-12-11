"""Produce committed FKC-055 bytes and exact incremental Git bundle privately."""
import argparse
import json
from hashlib import sha1
from pathlib import Path
import subprocess
from zipfile import ZipFile

from fkc054.run import checksum
from .source import PARENT, BRANCH


def git(*args):
    return subprocess.check_output(["git",*map(str,args)])


def preserve(stage):
    stage = stage.resolve(); stage.mkdir()
    ref = "refs/heads/"+BRANCH
    current = git("rev-parse",ref).decode().strip()
    short=current[:7]
    if git("diff","--name-only",PARENT,current,"--",".",":(exclude)fkc055"):
        raise ValueError("predecessor ancestry changed")
    bundle=stage/f"fkc055_{short}.bundle"
    git("bundle","create",bundle,ref,"^"+PARENT)
    git("bundle","verify",bundle)
    if git("bundle","list-heads",bundle).decode().strip()!=f"{current} {ref}":
        raise ValueError("unwanted bundle refs")
    zip_path=stage/f"FKC-055_{short}_COMMITTED.zip"
    git("archive","--format=zip","--output="+str(zip_path),current,"fkc055")
    objects={}
    for line in git("ls-tree","-r",current,"--","fkc055").decode().splitlines():
        attrs,name=line.split("\t")
        objects[name]=attrs.split()[2]
    with ZipFile(zip_path) as z:
        if z.testzip() is not None or {i.filename for i in z.infolist() if not i.is_dir()}!=objects.keys():
            raise ValueError("committed archive shape")
        for n,oid in objects.items():
            d=z.read(n)
            if sha1(f"blob {len(d)}\0".encode()+d).hexdigest()!=oid:
                raise ValueError(f"not the committed blob: {n}")
        z.extractall(stage)
    manifest=stage/f"FKC-055_{short}_SHA256SUMS.txt"
    hashes={n:checksum(stage/n) for n in sorted([*objects,zip_path.name,bundle.name])}
    manifest.write_text("".join(f"{h}  {n}\n" for n,h in hashes.items()))
    return {"commit":current,"parent":PARENT,"branch":BRANCH,"bundle":bundle.name,"bundle_sha256":hashes[bundle.name],
            "mirror_zip":zip_path.name,"mirror_sha256":hashes[zip_path.name],"manifest":manifest.name,
            "manifest_sha256":checksum(manifest),"files":len(hashes)}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__); a.add_argument("destination",type=Path)
    print(json.dumps(preserve(a.parse_args().destination)),flush=True)
