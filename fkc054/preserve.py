"""Prepare committed bytes, a verified exact incremental bundle and SHA256 inventory."""
import argparse
from hashlib import sha1
import json
from pathlib import Path
import subprocess
from time import perf_counter
from zipfile import ZipFile

from .run import BASE, BRANCH, checksum


def git(*a):
    return subprocess.check_output(["git", *map(str, a)])


def export(stage):
    start = perf_counter()
    stage = stage.resolve()
    stage.mkdir()
    ref = "refs/heads/"+BRANCH
    head = git("rev-parse", ref).decode().strip()
    if git("diff", "--name-only", BASE, head, "--", ".", ":(exclude)fkc054"):
        raise ValueError("historical file changed")
    b = stage/f"fkc054_{head[:7]}.bundle"
    git("bundle", "create", b, ref, "^"+BASE)
    git("bundle", "verify", b)
    if git("bundle", "list-heads", b).decode().strip() != f"{head} {ref}":
        raise ValueError("wrong incremental Git ref")
    zpath = stage/"FKC-054-committed-export.zip"
    git("archive", "--format=zip", "--output="+str(zpath), head, "fkc054", "protomind_core")
    blobs = {}
    for row in git("ls-tree", "-r", head, "--", "fkc054", "protomind_core").decode().splitlines():
        meta, name = row.split("\t")
        blobs[name] = meta.split()[2]
    with ZipFile(zpath) as z:
        if z.testzip() is not None or {i.filename for i in z.infolist() if not i.is_dir()} != blobs.keys():
            raise ValueError("bad export manifest")
        for n, oid in blobs.items():
            d = z.read(n)
            if sha1(f"blob {len(d)}\0".encode()+d).hexdigest() != oid:
                raise ValueError("archive differs from committed Git blob: "+n)
        z.extractall(stage)
    items = sorted([*blobs, zpath.name, b.name])
    manifest = stage/f"FKC-054_FINAL_{head[:7]}_SHA256SUMS.txt"
    manifest.write_text("".join(f"{checksum(stage/i)}  {i}\n" for i in items))
    return {"commit": head, "base": BASE, "branch": ref, "files": len(items),
            "bundle": b.name, "bundle_sha256": checksum(b), "bundle_bytes": b.stat().st_size,
            "manifest": manifest.name, "manifest_sha256": checksum(manifest), "export_wall_s": perf_counter()-start}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    print(json.dumps(export(p.parse_args().stage)), flush=True)
