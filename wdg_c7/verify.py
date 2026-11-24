
"""Verify sealed journals and state snapshots, archive both runs, and apply fixed gates."""
import gzip
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

from wdg01a.common import check,digest,encode
from wdg_c3.analyze import normalize_journal,failed_journals
from wdg_c7.run import HERE,read

DST=HERE/"evidence"
HOME=Path.home()/".local/state"


def save(path, blob):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as f:
        f.write(blob)


def write(name,val):
    save(DST/name,(json.dumps(val,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode())


def normalized(row):
    if row["status"]!="COMPLETED":
        return None
    ret={k:v for k,v in row.items() if k not in ("journal","isolation","cost")}
    ret["journal"]=normalize_journal(row["journal"])
    ret["isolation"]={k:v for k,v in row.get("isolation",{}).items() if k!="mount"}
    return ret


def group(rows, kind):
    x=[r for r in rows.values() if r["kind"]==kind and r["status"]=="COMPLETED"]
    if not x:
        return {}
    arms=("prospective","immediate","signed","rff_replay","passive_only","route_block")
    return {"n":len(x),"first_approval":sum(r["attempts"][0]["verdict"]["approved"] for r in x),
        "ever_approved":{a:sum(len(r["bank"][a])>1 for r in x) for a in ("prospective","immediate","signed")},
        "approval_step1_to_step2":{f"{a}->{b}":sum(r["attempts"][0]["verdict"]["approved"]==a
             and r["attempts"][1]["verdict"]["approved"]==b for r in x) for a in (False,True) for b in (False,True)},
        "replaced_previous":sum(v["verdict"].get("replaced") is not None for r in x for v in r["attempts"]),
        "regret_first":{a:mean(r["scores"]["1"][a]["mean_regret"] for r in x) for a in arms},
        "regret_second":{a:mean(r["scores"]["2"][a]["mean_regret"] for r in x) for a in arms},
        "regret_flipped":{a:mean(r["scores"]["sensor_flip"][a]["mean_regret"] for r in x) for a in arms},
        "legacy_mse_delta_worst":mean(max(r["scores"][c]["prospective"]["mse_by_context"]["0"]
               for c in ("1","2"))-r["scores"]["anchor"]["prospective"]["mse_by_context"]["0"] for r in x)}


def main():
    cfg=read(HERE/"design.json")
    native=read(HERE/"frozen_native.json")["roots"]
    main=[str(r["root"]) for r in cfg["roots"]]
    native_ids=[f"{k}-{r}" for k,n in native.items() for r in n]
    evaluated={}
    stores={}
    for label,dirname,keys in (("f2","wdg-c7",main),("native","wdg-c7-native",native_ids)):
        sets={}
        resource={}
        for block in ("primary","replay"):
            base=HOME/f"{dirname}-{block}-v1"
            rows={}
            for key in keys:
                case=base/key
                r=read(case/"result.json")
                rows[key]=r
                if r["status"]!="COMPLETED":
                    r["partial_journals"]=failed_journals(case)
                    continue
                if label=="f2":
                    state=(case/"state.json").read_bytes()
                    check(sha256(state).hexdigest()==r["state"]["sha256"] and len(state)==r["state"]["bytes"],"full state bytes")
                    s=json.loads(state)
                    for report,attempt in zip(r["attempts"],s["attempts"],strict=True):
                        check(report["fit_input_sha"]!=report["validation_input_sha"]
                              and attempt["validation_sha256"],"independent validation receipt")
                    names={key:state}
                elif r["study"]=="h":
                    names={key+"-"+arm:encode(st) for arm,st in r["result"]["states"].items()}
                    check(all(digest(st["state"])==st["sha256"] for st in r["result"]["states"].values()),"native H010 state seal")
                else:
                    names={}
                for n,s in names.items():
                    loc=f"states/{label}/{block}/{n}.json.gz"
                    save(DST/loc,gzip.compress(s,mtime=0))
                    stores[label+"/"+block+"/"+n]={"path":loc,"sha256":sha256(s).hexdigest(),"bytes":len(s)}
            sets[block]=rows
            save(DST/f"{label}_{block}.json.gz",gzip.compress(encode(rows)+b"\n",mtime=0))
            good=[r["cost"] for r in rows.values() if r["status"]=="COMPLETED"]
            resource[block]={"learner_cpu":sum(c["cpu"] for c in good),
                             "learner_peak_kib":max((c["rss"] for c in good),default=None),
                             "eval_cpu":sum(c.get("evaluator_cpu",0.) for c in good) if label=="f2" else None}
        match={k:(normalized(sets["primary"][k])==normalized(sets["replay"][k])
                 if sets["primary"][k]["status"]==sets["replay"][k]["status"]=="COMPLETED" else "TECHNICAL_HOLD") for k in keys}
        evaluated[label]={"matches":match,"resources":resource,"primary":sets["primary"]}
    p=evaluated["f2"]["primary"]
    g={s["kind"]:group(p,s["kind"]) for s in cfg["roots"]}
    thresholds=cfg["primary"]
    positives=[r for r in p.values() if r["kind"] in thresholds["positives"] and r["status"]=="COMPLETED"]
    negatives=[r for r in p.values() if r["kind"] in thresholds["nulls"] and r["status"]=="COMPLETED"]
    neo=sum(r["attempts"][0]["verdict"]["approved"] for r in positives)
    fp=sum(len(r["bank"]["prospective"])>1 for r in negatives)
    fp_immediate=sum(len(r["bank"]["immediate"])>1 for r in negatives)
    fp_signed=sum(len(r["bank"]["signed"])>1 for r in negatives)
    pos_regret=mean(r["scores"]["1"]["prospective"]["mean_regret"]-r["scores"]["1"]["rff_replay"]["mean_regret"] for r in positives)
    preservation=mean(max(r["scores"][c]["prospective"]["mse_by_context"]["0"] for c in ("1","2"))
                      -r["scores"]["anchor"]["prospective"]["mse_by_context"]["0"] for r in positives)
    checks={"positive_fraction":neo/len(positives)>=thresholds["min_positive_fraction"],
            "rare":g["rare"]["first_approval"]>=thresholds["min_rare"],
            "false_absolute":fp<=thresholds["max_false_roots"],
            "false_reduction":fp_immediate-fp>=thresholds["min_immediate_to_prospective_false_reduction"],
            "regret":pos_regret<=thresholds["max_mean_first_regret_excess_vs_rff"],
            "memory":preservation<=thresholds["max_mean_legacy_mse_increase"]}
    ok=all(x is True for x in evaluated["f2"]["matches"].values())
    status=("SUPPORTED_DEV" if all(checks.values()) else "FALSIFIED_DEV") if ok else "INCONCLUSIVE"
    nset={}
    for k,row in evaluated["native"]["primary"].items():
        if row["status"]!="COMPLETED":
            nset[k]=row
            continue
        r=row["result"]
        nset[k]={f:v for f,v in r.items() if f not in ("events","states","learned","label_pair")}
    summary={"gate":{"status":status,"checks":checks,"first_positive":neo,"positive_roots":len(positives),
               "false_prospective_roots":fp,"false_immediate_roots":fp_immediate,"false_signed_roots":fp_signed,
               "negative_roots":len(negatives),"regret_excess":pos_regret,"legacy_mse_delta":preservation},
             "f2_groups":g,"native":nset,
             "restore":p[str(cfg["restore_root"])]["restored"],
             "replay":{k:{n:v[n] for n in ("matches","resources")} for k,v in evaluated.items()}}
    write("state_custody.json",stores)
    write("summary.json",summary)
    print(json.dumps({"gate":summary["gate"],"states":len(stores),"replay":{
        k:sum(v is True for v in val["matches"].values()) for k,val in evaluated.items()}},indent=2))


if __name__=="__main__":
    main()
