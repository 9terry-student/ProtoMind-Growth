"""Export committed bytes and a verified incremental bundle. No push/Drive side effect."""
import argparse,subprocess,hashlib,json,time
from pathlib import Path
from zipfile import ZipFile
BASE="17717c06a83c21cbed0c88939ca57c96e3fb661f"
BRANCH="refs/heads/research/protomind-fkc-053-periodic-construction-relations"
def g(*xs):return subprocess.check_output(["git",*map(str,xs)])
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def export(stage):
    start=time.perf_counter();stage=stage.resolve();stage.mkdir(parents=True,exist_ok=False)
    head=g("rev-parse",BRANCH).decode().strip();short=head[:7];bundle=stage/f"fkc053_{short}.bundle"
    if g("diff","--name-only",BASE,head,"--",".",":(exclude)fkc053"):raise ValueError("frozen predecessor changed")
    g("bundle","create",bundle,BRANCH,"^"+BASE);g("bundle","verify",bundle)
    if g("bundle","list-heads",bundle).decode().strip()!=f"{head} {BRANCH}":raise ValueError("wrong bundle head")
    path=stage/"export.zip";g("archive","--format=zip",f"--output={path}",head,"fkc053","protomind_core")
    names={}
    for l in g("ls-tree","-r",head,"--","fkc053","protomind_core").decode().splitlines():
        meta,n=l.split("\t");names[n]=meta.split()[2]
    with ZipFile(path) as z:
        assert z.testzip() is None and {e.filename for e in z.infolist() if not e.is_dir()}==set(names)
        for n,oid in names.items():
            data=z.read(n);assert hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()==oid,n
        z.extractall(stage)
    items=sorted([*names,bundle.name,path.name])
    manifest=stage/f"FKC-053_FINAL_{short}_SHA256SUMS.txt"
    manifest.write_text("".join(f"{h(stage/n)}  {n}\n" for n in items))
    for n in items:assert h(stage/n) in manifest.read_text()
    return {"commit":head,"branch":BRANCH,"base":BASE,"manifest":manifest.name,"manifest_sha256":h(manifest),
            "objects":len(items),"export_wall_s":time.perf_counter()-start}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",type=Path);print(json.dumps(export(p.parse_args().stage)))

