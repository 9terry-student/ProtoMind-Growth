"""An independent, same-budget exposure for each omission; never touch the native state."""
from collections import defaultdict
import argparse,fcntl,gzip,json,os,sys,subprocess
from pathlib import Path
from time import process_time
from fkc045 import verify as V
from fkc046.run import blob
from fkc047.observe import digest
from fkc053.verify import need
from fkc054.run import checksum
from fkc056.counterfactual import show
from fkc075.probe import response
from fkc077.space import Algebra,substitute
from fkc077.checks import coverage
from .choice import get,old_input,path
from .run import plan_for
from .source import ROOT


def meaning(a,key):
    u,v=V.parse_key(key)
    if not (V.is_app(u) and V.is_app(v) and u!=v and V.tvars(u) and V.tvars(v) and len(V.tvars(u)|V.tvars(v))==1):
        return False
    x,y=map(a.symbol,(substitute(u),substitute(v)))
    if x is None or y is None:return None
    need(x==y,"returned unary equation is false")
    return x


def grade(a,bundle,target,book,live,record,direct):
    key=target["key"];v=meaning(a,key)
    need(v and digest(v)==target["meaning"],"changed target operation")
    hits=direct.get(v,[]);exact=key in bundle["raw"]
    need((key in hits)==exact,"lost exact operation")
    alias=book.get(v)
    row={"key":key,"meaning":target["meaning"],"exact":exact,"equivalent_unary_keys":hits}
    if hits:
        need(alias is not None,"whole proof missing from full response repertoire")
        row["status"]="DIRECT_EXACT" if exact else "DIRECT_ALIAS"
    elif alias is not None:
        row.update(status="EMBEDDED_ALIAS",representative=[V.J(alias[0]),alias[1],alias[2]])
    else:
        issue=a.separate(tuple(substitute(side) for side in V.parse_key(key)),book,live,record["unknown"])
        ok=coverage(issue,record)
        row.update(status="ABSENT_CERTIFIED" if ok else "CENSORED",witnesses=issue)
    return row


def assay(p,cfg,all_cp,out):
    a=Algebra(p,{"online_theory":{"teids":cfg["old_tool_eids"]}},all_cp)
    book,live,record=a.book(set(out["raw"]));record.update(old_tool_eids=cfg["old_tool_eids"],order=a.order)
    direct=defaultdict(list);unresolved=[]
    for ev in out["events"]:
        k=ev["key"];need(k in out["raw"],"unrecorded proof")
        v=meaning(a,k)
        if v is None:unresolved.append(k)
        elif v is not False:direct[v].append(k)
    need(len(out["events"])==len(out["raw"])==len(set(z["key"] for z in out["events"])),"returned equation census")
    result=[grade(a,out,x,book,live,record,direct) for x in cfg["ordered_targets"]]
    need(not unresolved or not any(z["status"]=="ABSENT_CERTIFIED" for z in result),"unknown direct response")
    return {"targets":result,"stats":dict(a.stats),"unresolved_direct":unresolved,"book":record}


def run(c,folder,s,indices):
    p=plan_for(c);cfg=get(p,s);j=str(p["boundary"]);seal=checksum(path(c))
    if c=="confirmatory":
        for name in ("CONFIRMATORY.json","CONFIRMATORY_CONDITIONS.json"):
            need(subprocess.check_output(["git","show","HEAD:fkc078/registry/"+name],cwd=ROOT.parent)
                 ==(ROOT/"registry"/name).read_bytes(),"uncommitted protocol")
    cp,log,sha=old_input(p,s);obs=log["constructor_inputs_exact"][j];orig=log["calls"][j]
    show(obs,orig)
    need(cfg["trace"]==sha and log["state_digest"]==cfg["state_digest"] and digest(obs)==cfg["full_input"]
         and digest(orig["raw"])==cfg["native_raw"],"changed scientific input")
    folder=folder/str(s);folder.mkdir(exist_ok=True,parents=True)
    need(len(indices)==len(set(indices)) and set(indices)<=set(range(len(cfg["conditions"]))),"bad condition")
    for i in indices:
        condition=cfg["conditions"][i];label=condition["label"]
        b={"id":f"078/{c}/{s}/{j}/{label}","label":label,"omitted":condition["omitted"],"input":cfg["full_input"],
           "plan_digest":digest(p),"assignment":seal,"seed":s,"period":int(j)}
        with (folder/(label+".lock")).open("a") as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            fn,r=response(folder,b,cp,obs,orig);score=folder/(label+".assessment.json.gz")
            binding={"condition":b,"original_shadow":checksum(fn),"output":r["output_digest"]}
            if not score.exists():
                t=process_time();z=assay(p,cfg,cp,r["output"])
                data=blob({"binding":binding,"assessment":z,"digest":digest(z),"cpu_s":process_time()-t})
                temp=score.with_suffix(".prepared");temp.write_bytes(gzip.compress(data,compresslevel=6,mtime=0))
                need(gzip.decompress(temp.read_bytes())==data,"assessment write")
                temp.replace(score);del data,z
            v=json.loads(gzip.decompress(score.read_bytes()))
            need(v["binding"]==binding and v["digest"]==digest(v["assessment"]),"bad assessment")
            if label=="baseline":need(all(k["exact"] for k in v["assessment"]["targets"]),"baseline lost a target")
            print("checked",s,i,label,len(r["output"]["raw"]),[x["status"] for x in v["assessment"]["targets"]],flush=True)
            del r,v
    need(digest(obs)==cfg["full_input"] and digest(orig["raw"])==cfg["native_raw"] and seal==checksum(path(c)),"exposure changed")


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort",choices=["pilot","confirmatory"])
    a.add_argument("folder",type=Path);a.add_argument("seed",type=int);a.add_argument("numbers",nargs="+",type=int);z=a.parse_args()
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="0" or sys.version_info[:2]!=(3,13):a.error("frozen environment")
    run(z.cohort,z.folder,z.seed,z.numbers)
