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

def logical(path,r,kind,c,s,m):
    need(r["name"]==path.name and r["cohort"]==c and r["seeds"]==[s] and m in ARMS,"unbound package")
    data=retention.physical(path)
    original=pack.restore(data,{a:r[a]for a in ("bytes","sha256")},kind,c,s,(m,))
    need(pack.card(original)==r["logical_zip"],"independent logical pin mismatch")
    return original

def package(p,directory,s,m):
    c=p["cohort"];folder=directory/c/str(s);out=directory/(c+"-pack")
    out.mkdir(parents=True,exist_ok=True)
    need(s in p["seeds"] and m in ARMS,"not a registered original")
    target=out/f"{c}_{s}_{m}.zip";record=out/f"{s}_{m}.json"
    body=(folder/(m+".json.gz")).read_bytes()
    need(pack.card(body)==json.loads((folder/(m+".seal")).read_bytes()),"missing or changed terminal")
    name=f"{s}/{m}.json.gz"
    original=pack.zipbytes([(name,body)],"raw")
    data=pack.encode(original,"raw",c,s,(m,))
    r=dict(name=target.name,seeds=[s],cohort=c,**pack.card(data),logical_zip=pack.card(original),
           members={name:pack.hashof(body)})
    with (directory/"allocation.guard").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        capacity.check(directory,len(data))
        put_atomic(target,data);capacity.check(directory)
        need(logical(target,r,"raw",c,s,m)==original,"not a reversible seal")
        put_atomic(record,blob(r)+b"\n")
    print("SEALED",s,m,r["bytes"],r["sha256"],flush=True)
    return r
