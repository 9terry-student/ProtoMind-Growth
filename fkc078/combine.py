"""Read sealed held-out interventions and check the all-returned-operation loss criterion."""
import argparse,gzip,json,os,sys
from collections import Counter
from pathlib import Path
from fkc047.observe import digest
from fkc053.verify import need
from fkc054.run import checksum
from fkc058.run import write
from fkc075.probe import archive
from fkc077.checks import coverage
from .choice import path,get
from .run import plan_for
from .source import ROOT

DIRECT={"DIRECT_EXACT","DIRECT_ALIAS"}
KINDS=DIRECT|{"EMBEDDED_ALIAS","CENSORED","ABSENT_CERTIFIED"}


def decide(minus,sham):
    need(len(minus)==len(sham)==2 and set(minus+sham)<=KINDS,"incomplete paired omissions")
    if "CENSORED" in minus+sham:return "CENSORED"
    if not all(v in DIRECT for v in sham):return "CONTROL_SENSITIVE"
    if all(v=="ABSENT_CERTIFIED" for v in minus):return "TWO_FUNCTIONAL_LOSSES"
    if any(v=="EMBEDDED_ALIAS" for v in minus):return "ACCESS_IN_RETURNED_TERMS"
    return "OTHER_WHOLE_PROOF"


def verdict(cfg,runs):
    conditions=cfg["conditions"]
    need(len(runs)==len(conditions) and {z["label"] for z in conditions}==set(runs),"condition count")
    by_key={}
    for cond in conditions:
        z=runs[cond["label"]]
        need(z["omitted"]==cond["omitted"] and [r["key"] for r in z["targets"]]==[x["key"] for x in cfg["ordered_targets"]],"changed order")
        by_key[cond["label"]]={r["key"]:r["status"] for r in z["targets"]}
    decisions=[]
    for target in cfg["ordered_targets"]:
        k=target["key"];need(by_key["baseline"][k]=="DIRECT_EXACT","baseline is not exact")
        i,j=(cfg["participants"].index(target[role]) for role in ("new_key","old_key"))
        need(i!=j,"shared parent slot")
        minus=[by_key[f"minus_{n}"][k] for n in (i,j)]
        sham=[by_key[f"sham_{n}"][k] for n in (i,j)]
        decisions.append({"key":k,"ordinal":target["ordinal"],"parent_indices":[i,j],"minus_new_old":minus,
                          "sham_new_old":sham,"decision":decide(minus,sham)})
    return decisions


def summarize(p,folder,s):
    cfg=get(p,s);c=p["cohort"];t=p["boundary"];j=str(t)
    directory=folder/str(s);seal=checksum(path(c));files=[path(c)];runs={}
    for condition in cfg["conditions"]:
        label=condition["label"];fn=directory/(label+".json.gz");score=directory/(label+".assessment.json.gz")
        original=json.loads(gzip.decompress(fn.read_bytes()));row=json.loads(gzip.decompress(score.read_bytes()))
        b={"id":f"078/{c}/{s}/{j}/{label}","label":label,"omitted":condition["omitted"],"input":cfg["full_input"],
           "plan_digest":digest(p),"assignment":seal,"seed":s,"period":int(j)}
        need(b==original["binding"]==row["binding"]["condition"] and row["binding"]["original_shadow"]==checksum(fn)
             and digest(original["output"])==original["output_digest"]==row["binding"]["output"]
             and digest(row["assessment"])==row["digest"],"counterfactual readback")
        out=original["output"];a=row["assessment"];actual=list(out["raw"])
        if label=="baseline":need(digest(out["raw"])==cfg["native_raw"],"different native baseline")
        book=a["book"];short=[]
        need(book["old_tool_eids"]==cfg["old_tool_eids"] and book["counts"]["keys"]==len(actual),"wrong comparison population")
        for expected,z in zip(cfg["ordered_targets"],a["targets"],strict=True):
            need(z["key"]==expected["key"] and z["meaning"]==expected["meaning"] and z["status"] in KINDS
                 and z["exact"]==(z["key"] in out["raw"])==(z["status"]=="DIRECT_EXACT")
                 and bool(z["equivalent_unary_keys"])==(z["status"] in DIRECT)
                 and all(k in out["raw"] for k in z["equivalent_unary_keys"]),"direct status mismatch")
            w={k:v for k,v in z.items() if k!="witnesses"}
            if z["status"] in ("CENSORED","ABSENT_CERTIFIED"):
                cert=z["witnesses"];ok=coverage(cert,book)
                need(ok==(z["status"]=="ABSENT_CERTIFIED") and (not ok or not a["unresolved_direct"]),"unverified absence")
                w["separation"]={k:cert[k] for k in ("outputs","unresolved_old_symbolic","unseparated_live","input_censored")}
                w["separation"].update(comparators=len(cert["by_comparator"]),usable_inputs=[x[0] for x in cert["inputs"]])
            if z["status"]=="EMBEDDED_ALIAS":need("representative" in z,"missing embedded witness")
            short.append(w)
        files.extend([fn,score])
        runs[label]={"omitted":condition["omitted"],"returned_count":len(actual),"output_digest":original["output_digest"],
                     "assessment_digest":row["digest"],"targets":short,"call_cpu":original["elapsed"]["cpu_s"],
                     "assessment_cpu":row["cpu_s"],"counts":a["stats"],"comparison":book["counts"]}
    votes=verdict(cfg,runs)
    final=archive(directory,s,files,c)
    res={"status":"PASSED","cohort":c,"seed":s,"plan_digest":digest(p),"assignment":seal,"runs":runs,"decisions":votes,
         "H1":any(z["decision"]=="TWO_FUNCTIONAL_LOSSES" for z in votes),"archive":final}
    write(ROOT/"results"/f"{c}_{s}_contrasts.json",res)
    print(s,final["bytes"],[x["decision"] for x in votes],flush=True)


def compare(p):
    c=p["cohort"];summaries=[];labels=Counter()
    for i in p["target_counts"]:
        s=int(i);cfg=get(p,s)
        x=json.loads((ROOT/"results"/f"{c}_{s}_contrasts.json").read_bytes())
        q=verdict(cfg,x["runs"])
        need(x["status"]=="PASSED" and x["plan_digest"]==digest(p) and x["assignment"]==checksum(path(c))
             and x["seed"]==s and x["decisions"]==q and len(q)==p["target_counts"][i]
             and x["H1"]==any(a["decision"]=="TWO_FUNCTIONAL_LOSSES" for a in q),"altered contrast")
        labels.update(a["decision"] for a in q)
        summaries.append({"seed":s,"H1":x["H1"],"decisions":q,"archive":x["archive"],
                          "cpu_s":sum(v["call_cpu"]+v["assessment_cpu"] for v in x["runs"].values())})
    return {"classifications":dict(labels),"worlds":[r["seed"] for r in summaries if r["H1"]],"evidence":summaries}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort",choices=["pilot","confirmatory"])
    a.add_argument("folder",type=Path);a.add_argument("seed",type=int);z=a.parse_args()
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="0" or sys.version_info[:2]!=(3,13):a.error("frozen environment")
    summarize(plan_for(z.cohort),z.folder,z.seed)
