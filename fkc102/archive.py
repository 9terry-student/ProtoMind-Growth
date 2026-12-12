"""Seal actual original and replay ZIPs. No score or feedback enters the codec."""
import gzip,json,os,fcntl
from io import BytesIO
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from fkc054.run import checksum
from fkc046.run import blob
from fkc053.verify import need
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
        if c=="confirmatory":
            capacity.check(home,len(data))
            retention.protect(home,target,data)
            capacity.check(home)
        else:
            put_atomic(target,data)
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

def proof_zip(home,c,s):
    report=home/(c+"-reports")/f"{s}.json"
    out=home/f"FKC-102_{c}_{s}_reproof.zip"
    d=json.loads(report.read_bytes());seal=home/(c+"-pack")/f"{s}.json"
    need(d["status"]=="PASSED" and d["seed"]==s and d["cohort"]==c and
         d["binding"]==json.loads(seal.read_bytes()),"unverified report")
    docs={str(x.relative_to(home)):x.read_bytes() for x in (report,seal)}
    for arm in ARMS:
        for label,ext in (("summary",".json"),("chronology",".trace.json.gz")):
            f=home/(c+"-replay")/str(s)/(arm+ext);data=f.read_bytes()
            need(sha256(data).hexdigest()==d["replay_binding"][arm][label],"reconstruction drift")
            docs[str(f.relative_to(home))]=data
    r=save(home,out,out.with_suffix(".json"),docs,"proof",c,s)
    print(out.name,r["bytes"],r["sha256"],flush=True)
    return out
