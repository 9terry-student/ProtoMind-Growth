"""Hard, disjoint physical accounting. Immutable earlier sources are not a reserve.

The original pilot package and its original primary commit remain independently
present. Only the new pre-committed 12 mature paths omit a second checkout copy.
"""
from pathlib import Path
import json,shutil,subprocess,os
from .source import ROOT,BASE

PILOT=5143650
MATURE=36500000
LIMITS=dict(archive=PILOT+MATURE,stage=10000000,git=51000000,lock=8248478,side=2800000,release=180000000)
TREE_LIMIT=LIMITS["stage"]+MATURE
def snapshot(home):
    home=home.resolve(strict=True)
    assert home.name=="fkc102-machine" and home.parent==ROOT.parents[1]
    lock=home/"locked-storage.json"
    retained=json.loads(lock.read_bytes())["retained_bytes"]if lock.is_file()else 0
    assert type(retained)is int and 0<=retained<=LIMITS["lock"]
    pool={};seen={};extras={};escrow={};mature=0
    dev=home.stat().st_dev
    repo=home/"retention.git"
    for root in (ROOT,home):
        for f in root.rglob("*"):
            if f.is_symlink()or not f.is_file():continue
            st=f.stat()
            if st.st_dev!=dev:continue
            if f.is_relative_to(repo):
                escrow[st.st_ino]=st.st_blocks*512
            elif f.suffix==".zip":pool[st.st_ino]=st.st_size
            elif root==ROOT or f.is_relative_to(home/"outputs"):seen[st.st_ino]=st.st_size
            else:extras[st.st_ino]=st.st_size
    if repo.exists():
        from .retention import journal
        j=journal(home)
        records=j.git("for-each-ref","--format=%(objecttype) %(objectsize) %(refname)","refs/fkc102/evidence/").decode().splitlines()
        for line in records:
            kind,size,name=line.split()
            assert kind=="blob"and j.ref(name.split("/")[-1])==name
            mature+=int(size)
    assert sum(pool.values())==PILOT
    archive=sum(pool.values())+mature;existing=PILOT+sum(seen.values());side=sum(extras.values())
    objects=subprocess.check_output(["git","rev-list","--objects","--no-object-names",BASE+"..HEAD"],cwd=ROOT)
    sizes=subprocess.check_output(["git","cat-file","--batch-check=%(objectsize:disk)"],cwd=ROOT,input=objects)
    git=sum(map(int,sizes.split()))+sum(escrow.values())
    used=dict(stage=existing,archive=archive,git=git,lock=retained,side=side)
    remain={k:LIMITS[k]-v for k,v in used.items()}
    required=sum(remain[k]for k in ("stage","git","lock","side"))+LIMITS["release"]
    free=shutil.disk_usage(home).free
    return dict(used=used,remaining=remain,required=required,free=free,margin=free-required,
                complete_stage_so_far=existing+mature,isolated_git_allocated=sum(escrow.values()))
def check(home,incoming=0):
    q=snapshot(home)
    if (q["margin"]<0 or min(q["remaining"].values())<0 or incoming<0 or
        incoming>q["remaining"]["archive"] or
        (incoming and incoming+incoming//100+65536>q["remaining"]["git"]) or
        q["complete_stage_so_far"]+incoming>TREE_LIMIT or q["free"]-incoming<LIMITS["release"]):
        raise OSError("capacity guard stops before next output: "+str(q))
    return q
if __name__=="__main__":
    import sys
    print(json.dumps(check(Path(sys.argv[1])),sort_keys=True))
