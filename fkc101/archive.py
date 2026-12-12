"""Seal independent original arm data before opening its result adjudication."""
import gzip,json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from fkc054.run import checksum
from fkc046.run import blob
from fkc053.verify import need
from .source import ARMS


def put_atomic(path,data):
    if path.exists():
        need(path.read_bytes()==data,"refusing to replace completed evidence")
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        tmp=path.with_suffix(".preparing");tmp.write_bytes(data);tmp.replace(path)


def package(p,directory,seed):
    cohort=p["cohort"];folder=directory/cohort/str(seed);out=directory/(cohort+"-pack")
    out.mkdir(parents=True,exist_ok=True)
    target=out/f"{cohort}_{seed}.zip";record=out/f"{seed}.json"
    entries={f"{seed}/{key}.json.gz":folder/(key+".json.gz") for key in ARMS}
    members={k:checksum(v) for k,v in entries.items()}
    if not target.exists():
        stage=target.with_suffix(".preparing")
        with ZipFile(stage,"w") as z:
            for k,v in entries.items():
                z.writestr(ZipInfo(k,date_time=(2026,12,12,0,0,0)),v.read_bytes())
        stage.replace(target)
    r={"name":target.name,"seeds":[seed],"cohort":cohort,"bytes":target.stat().st_size,
       "members":members,"sha256":checksum(target)}
    put_atomic(record,blob(r)+b"\n")
    print("SEALED",seed,r["bytes"],r["sha256"],flush=True)
    return r


def read(p,home,s,focus=None):
    c=p["cohort"];d=home/(c+"-pack")
    r=json.loads((d/f"{s}.json").read_bytes());path=d/f"{c}_{s}.zip"
    need(r["sha256"]==checksum(path) and r["seeds"]==[s] and r["cohort"]==c and
         r["bytes"]==path.stat().st_size,"original record mismatch")
    docs={}
    with ZipFile(path) as z:
        need(len(z.namelist())==len(ARMS) and set(z.namelist())==set(r["members"]),"arm omission")
        for m in ARMS:
            k=f"{s}/{m}.json.gz";data=z.read(k)
            need(sha256(data).hexdigest()==r["members"][k],"changed observation")
            if focus is None or m==focus:docs[m]=json.loads(gzip.decompress(data))
    return docs,r


def proof_zip(home,c,s):
    report=home/(c+"-reports")/f"{s}.json"
    out=home/f"FKC-101_{c}_{s}_reproof.zip"
    d=json.loads(report.read_bytes());seal=home/(c+"-pack")/f"{s}.json"
    need(d["status"]=="PASSED" and d["seed"]==s and d["cohort"]==c and
         d["binding"]==json.loads(seal.read_bytes()),"unverified report")
    docs={str(x.relative_to(home)):x.read_bytes() for x in (report,seal)}
    for arm in ARMS:
        for label,ext in (("summary",".json"),("chronology",".trace.json.gz")):
            f=home/(c+"-replay")/str(s)/(arm+ext);data=f.read_bytes()
            need(sha256(data).hexdigest()==d["replay_binding"][arm][label],"reconstruction drift")
            docs[str(f.relative_to(home))]=data
    if not out.exists():
        tmp=out.with_suffix(".prepared")
        with ZipFile(tmp,"w") as z:
            for k,v in docs.items():z.writestr(ZipInfo(k,date_time=(2026,12,12,0,0,0)),v,compress_type=ZIP_DEFLATED)
        tmp.replace(out)
    with ZipFile(out) as z:
        need(set(z.namelist())==set(docs) and all(z.read(k)==v for k,v in docs.items()),"proof archive mismatch")
    print(out.name,out.stat().st_size,checksum(out),flush=True)
    return out
