"""Storage checks only. No scientific actor, reader, tally, or prior inputs."""
from pathlib import Path
import os,json,stat,gzip
from .retention import HOME,results
from .source import ROOT
from .pack import card,canon,zipbytes,encode,restore
from .capacity import check
from .archive import put_atomic
from .stage_guard import validate
from .proof_log import verify

TRIALS=("mock_17_D.zip","mock_18_D.zip","mock_19_D.zip")
FORMS=("archive_receipts","resource_and_scope","verification")
DUMMY=TRIALS+tuple("mock_"+k+".json" for k in FORMS)
MARKER="MOCK_ONLY.json"

def path_state(p):
    s=p.lstat()
    return dict(kind="dir" if stat.S_ISDIR(s.st_mode) else "other",symlink=p.is_symlink(),
        resolved=str(p.resolve(strict=True)),expected=str(p),device=s.st_dev,inode=s.st_ino,
        mode=stat.S_IMODE(s.st_mode),owner=s.st_uid,caller=os.getuid(),
        writable=os.access(p,os.W_OK),searchable=os.access(p,os.X_OK),
        contents=sorted(e.name for e in p.iterdir()))

def planned(stage):
    if stage=='mock':return ["gate-proof"]
    ids=[1590001] if stage=="pilot" else list(range(1590002,1590007))
    return sorted([f"{stage}_{s}_D.zip"for s in ids]+[f"{stage}_{k}.json" for k in FORMS+("observed_cost",)])

def readiness(stage):
    check(HOME,65536)
    assert results(stage)==ROOT/"results"
    payload=dict(source=path_state(HOME),destination=path_state(results(stage)),reservation=planned(stage))
    assert validate(stage,payload) is True

def absent(f):
    return not f.exists() and not f.is_symlink()

def sync_parent(f):
    fd=os.open(f.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return True

def link_verified(source,target,expected):
    """Shared handoff path: submit a new link only, no replacement/reuse."""
    assert target.parent.is_dir() and not target.parent.is_symlink() and source.is_file() and not source.is_symlink()
    assert absent(target) and absent(target.with_name(target.name+".preparing"))
    assert source.read_bytes()==expected
    before=source.stat()
    assert before.st_nlink==1 and before.st_dev==target.parent.stat().st_dev
    target.hardlink_to(source)
    assert sync_parent(target)
    after=target.lstat()
    assert stat.S_ISREG(after.st_mode) and (before.st_ino,before.st_dev)==(after.st_ino,after.st_dev)
    assert source.stat().st_nlink==after.st_nlink==2 and source.read_bytes()==target.read_bytes()==expected
    return before.st_nlink

def write_verified(target,expected):
    assert target.parent.is_dir() and not target.parent.is_symlink()
    tmp=target.with_name(target.name+".preparing")
    assert absent(target) and absent(tmp)
    put_atomic(target,expected)
    assert absent(tmp) and target.lstat().st_nlink==1 and not target.is_symlink()
    assert sync_parent(target) and target.read_bytes()==expected

def paths():
    return HOME/"gate-source", results("mock")/"gate-proof"

def readback(src,dst,plans,counts):
    assert list(plans)==list(DUMMY)
    rows=[]
    for name in DUMMY:
        f=dst/name
        assert f.is_file() and not f.is_symlink()
        st=f.lstat()
        b=f.read_bytes()
        origin=None
        if name in TRIALS:
            parent=src/name
            assert not parent.is_symlink() and parent.is_file()
            w=parent.lstat()
            origin=dict(device=w.st_dev,inode=w.st_ino,nlink_before=counts[name],nlink_after=w.st_nlink,source=card(parent.read_bytes()))
            assert parent.read_bytes()==b
        rows.append(dict(name=name,kind="hardlink"if origin else"atomic",planned=plans[name],
            returned=card(b),device=st.st_dev,inode=st.st_ino,links=st.st_nlink,
            parent_sync=sync_parent(f),tmp_absent=absent(f.with_name(f.name+".preparing")),
            unchanged=plans[name]==card(b),origin=origin))
    assert verify(rows) is True
    return rows

def run(stage):
    assert stage in ('mock','pilot','confirmatory')
    readiness(stage)
    src,dst=paths()
    if stage!='mock':
        assert not src.is_symlink()and not dst.is_symlink()and not (dst/MARKER).is_symlink()
        assert sorted(p.name for p in src.iterdir())==sorted(TRIALS)
        assert sorted(p.name for p in dst.iterdir())==sorted(DUMMY+(MARKER,))
        ev=json.loads((dst/MARKER).read_bytes())
        assert ev['scope']=='STORAGE_MOCK_ONLY' and len(ev['records'])==6
        plans={e['name']:e['planned'] for e in ev['records']}
        counts={e['name']:e['origin']['nlink_before'] for e in ev['records'] if e['name'] in TRIALS}
        assert ev['records']==readback(src,dst,plans,counts)
        print("PREFLIGHT_ONLY",stage,"eligible",card((dst/MARKER).read_bytes()))
        return
    assert absent(src) and absent(dst)
    src.mkdir(mode=0o700);dst.mkdir(mode=0o700)
    assert sync_parent(src) and sync_parent(dst)
    plans={};receipts=[];counts={}
    for i,name in enumerate(TRIALS,17):
        fake=canon({"no_experiment":True,"label":"STORAGE_MOCK_ONLY","index":i})
        raw=zipbytes([(f"{i}/D.json.gz",gzip.compress(fake,compresslevel=5,mtime=0))],"raw")
        b=encode(raw,"raw","pilot",i,("D",))
        assert restore(b,card(b),"raw","pilot",i,("D",))==raw
        write_verified(src/name,b);plans[name]=card(b)
        receipts.append(dict(name=name,ordinal=i-16,scope="STORAGE_MOCK_ONLY",**card(b)))
        counts[name]=link_verified(src/name,dst/name,b)
    group=[receipts,dict(scope="STORAGE_MOCK_ONLY",bytes=sum(r['bytes']for r in receipts)),
           dict(scope="STORAGE_MOCK_ONLY",receipt_hash=card(canon(receipts)),votes=None,science=False)]
    for name,item in zip(DUMMY[3:],group,strict=True):
        b=canon(item)
        plans[name]=card(b)
        write_verified(dst/name,b)
        assert json.loads((dst/name).read_bytes())==item
    rows=readback(src,dst,plans,counts)
    # The immutable artifact commits the locally observed device and inode;
    # it is not a reusable permission to run a future copy on another mount.
    marker=canon(dict(scope="STORAGE_MOCK_ONLY",records=rows))
    write_verified(dst/MARKER,marker)
    print("MOCK_ONLY",len(rows),len(marker),card(marker)["sha256"])

if __name__=="__main__":
    import sys
    run(sys.argv[1])
