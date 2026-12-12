"""Checkpoint forecasts. No allocations, translations of results or deletions."""
from pathlib import Path
import json,shutil,subprocess
from .source import ROOT,BASE

LIMITS=dict(archive=28852416,stage=32859767,git=36088549,lock=8248478,side=2800000,release=180000000)
def snapshot(home):
    home=home.resolve(strict=True)
    assert home.name=="fkc102-machine" and home.parent==ROOT.parents[1]
    lock=home/"locked-storage.json"
    retained=json.loads(lock.read_bytes())["retained_bytes"]if lock.is_file()else 0
    assert 0<=retained<=LIMITS["lock"]
    # Only ordinary files on the durable device count. Hardlinks are the
    # original sealed packages, not another copy of their bytes.
    pool={};seen={};extras={}
    dev=home.stat().st_dev
    for root in (ROOT,home):
        for f in root.rglob("*"):
            if f.is_symlink()or not f.is_file():continue
            st=f.stat()
            if st.st_dev!=dev:continue
            if f.suffix==".zip":pool[st.st_ino]=st.st_size
            elif root==ROOT:seen[st.st_ino]=st.st_size
            else:extras[st.st_ino]=st.st_size
    archive=sum(pool.values());existing=archive+sum(seen.values());side=sum(extras.values())
    objects=subprocess.check_output(["git","rev-list","--objects","--no-object-names",BASE+"..HEAD"],cwd=ROOT)
    sizes=subprocess.check_output(["git","cat-file","--batch-check=%(objectsize:disk)"],cwd=ROOT,input=objects)
    git=sum(map(int,sizes.split()))
    used=dict(stage=existing,archive=archive,git=git,lock=retained,side=side)
    remain={k:LIMITS[k]-v for k,v in used.items()}
    required=sum(remain[k]for k in ("stage","git","lock","side"))+LIMITS["release"]
    free=shutil.disk_usage(home).free
    return dict(used=used,remaining=remain,required=required,free=free,margin=free-required)
def check(home,incoming=0):
    q=snapshot(home)
    if (q["margin"]<0 or min(q["remaining"].values())<0 or
        incoming>min(q["remaining"]["archive"],q["remaining"]["stage"]) or
        q["free"]-incoming<LIMITS["release"]):
        raise OSError("capacity guard stops before next output: "+str(q))
    return q
if __name__=="__main__":
    import sys
    print(json.dumps(check(Path(sys.argv[1])),sort_keys=True))
