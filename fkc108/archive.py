"""Seal actual original ZIPs only. No score or feedback enters the codec."""
import gzip,json,os,fcntl
from io import BytesIO
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from .operational.formation import canonical as blob
from .operational.formation import exact as need
from .source import ARMS
from . import pack,capacity,retention

def put_atomic(path,data):
    if path.exists():
        need(path.read_bytes()==data,"refusing to replace completed evidence")
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name(path.name+".preparing")
    with tmp.open("xb")as f:
        f.write(data);f.flush();os.fsync(f)
    tmp.replace(path)
    d=os.open(path.parent,os.O_DIRECTORY)
    try:os.fsync(d)
    finally:os.close(d)
    need(path.read_bytes()==data,"byte drift after sync")

def logical(path,r,kind,c,s):
    need(r["name"]==path.name and r["cohort"]==c and r["seeds"]==[s],"unbound package")
    data=retention.physical(path)
    original=pack.restore(data,{a:r[a]for a in ("bytes","sha256")},kind,c,s,ARMS)
    need(pack.card(original)==r["logical_zip"],"independent logical pin mismatch")
    return original

def save(home,target,record,docs,kind,c,s):
    original=pack.zipbytes(list(docs.items()),kind)
    pin=pack.card(original)
    data=pack.encode(original,kind,c,s,ARMS)
    r=dict(name=target.name,seeds=[s],cohort=c,**pack.card(data),logical_zip=pin,
           members={name:pack.hashof(b)for name,b in docs.items()})
    # Exclusive only across the tiny physical commit. No concurrent planner,
    # actor or verifier can influence another's scheduling or evidence.
    with (home/"allocation.guard").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        capacity.check(home,len(data))
        put_atomic(target,data)
        capacity.check(home)
        need(logical(target,r,kind,c,s)==original,"not a reversible seal")
        put_atomic(record,blob(r)+b"\n")
    return r

def package(p,directory,seed):
    cohort=p["cohort"];folder=directory/cohort/str(seed);out=directory/(cohort+"-pack")
    out.mkdir(parents=True,exist_ok=True)
    target=out/f"{cohort}_{seed}.zip";record=out/f"{seed}.json"
    docs={f"{seed}/{key}.json.gz":(folder/(key+".json.gz")).read_bytes() for key in ARMS}
    r=save(directory,target,record,docs,"raw",cohort,seed)
    print("SEALED",seed,r["bytes"],r["sha256"],flush=True)
    return r

def read(p,home,s,focus=None):
    c=p["cohort"];d=home/(c+"-pack")
    r=json.loads((d/f"{s}.json").read_bytes());path=d/f"{c}_{s}.zip"
    docs={}
    with ZipFile(BytesIO(logical(path,r,"raw",c,s)))as z:
        need(len(z.namelist())==len(ARMS) and set(z.namelist())==set(r["members"]),"arm omission")
        for m in ARMS:
            k=f"{s}/{m}.json.gz";data=z.read(k)
            need(sha256(data).hexdigest()==r["members"][k],"changed observation")
            if focus is None or m==focus:docs[m]=json.loads(gzip.decompress(data))
    return docs,r
