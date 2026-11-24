
"""Verify root denominators, journal chains, restoration and archive all traces."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from wdg01a.common import check,encode
from wdg_c3.analyze import normalize_journal,failed_journals
from wdg_c8.run import HERE,read

DST=HERE/"evidence"
STATE=Path.home()/".local/state"


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def js(path,row):
    save(DST/path,(json.dumps(row,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode())


def gz(path,row):
    save(DST/path,gzip.compress(encode(row)+b"\n",mtime=0))


def clinical(row):
    if row["status"]!="COMPLETED":
        return None
    out={k:v for k,v in row.items() if k not in ("cost","isolation","journal","result")}
    if "journal" in row:
        out["chain"]=normalize_journal(row["journal"])
        out["isolation"]={k:v for k,v in row["isolation"].items() if k!="mount"}
    else:
        out["result"]={**row["result"],"history":normalize_journal(row["result"]["history"])}
    return out


def experiment(kind,contents,version,custody):
    runs={}
    for part in ("primary","replay"):
        d=STATE/f"wdg-c8-{kind}{part}-{version}"
        gathered={}
        for key in contents:
            p=d/key
            row=read(p/"result.json")
            gathered[key]=row
            if row["status"]!="COMPLETED":
                row["raw_prefix"]=failed_journals(p)
                continue
            if kind=="":
                raw=(p/"state.json").read_bytes()
                check(len(raw)==row["state"]["bytes"] and sha256(raw).hexdigest()==row["state"]["sha256"],"state hash")
                state=json.loads(raw)
                check(len(state["rows"])==232 and not state["pending"] and len(state["events"])==2,"stage identity")
                check(all(e["fit_sha"]!=e["independent_sha"] for e in state["events"]),"fit reuse")
            else:
                raw=encode(row["result"]["snapshot"])
            z=f"states/{'native' if kind else 'f3'}/{part}/{key}.json.gz"
            save(DST/z,gzip.compress(raw,mtime=0))
            custody[kind+part+"/"+key]={"path":z,"sha256":sha256(raw).hexdigest(),"bytes":len(raw),
                                        "scope":"native_component_only" if kind else "full_f3_state"}
        runs[part]=gathered
        gz(f"{'native' if kind else 'f3'}_{part}_raw.json.gz",gathered)
    compare={k:bool(clinical(runs["primary"][k]) and clinical(runs["primary"][k])==
                   clinical(runs["replay"][k])) for k in contents}
    costs={}
    for part,v in runs.items():
        x=[r["cost"] for r in v.values() if r["status"]=="COMPLETED"]
        costs[part]={"learner_cpu":sum(t["cpu"] for t in x),"rss_kib":max(t["rss"] for t in x),
                     "eval_cpu":sum(t["eval_cpu"] for t in x) if not kind else None}
    return runs["primary"],compare,costs


def regret(r,stage,arm):
    return r["scores"][stage]["arms"][arm]["regret"]


def main():
    cfg=read(HERE/"design.json")
    roots=[str(r["root"]) for r in cfg["roots"]]
    native=[str(r) for r in read(HERE/"frozen_native_execution.json")["roots"]]
    box={}
    f3,matched,costs=experiment("",roots,"v1",box)
    upstream,native_replay,native_costs=experiment("native-",native,"v2",box)
    for k in ("primary","replay"):
        base=STATE/f"wdg-c8-native-{k}-v1"
        bad={r:{**read(base/r/"result.json"),"prefix":failed_journals(base/r)} for r in native}
        check(all(x["status"]=="TECHNICAL_FAILURE" and not any(x["prefix"].values()) for x in bad.values()),
              "startup prefix reached data")
        gz(f"native_{k}_startup_failed.json.gz",bad)
    ns={s:read(STATE/f"wdg-c8-noise-{s}-v1.json") for s in ("primary","replay")}
    check(ns["primary"]==ns["replay"],"noise Replay mismatch")
    for k,r in ns.items():
        gz(f"noise_{k}.json.gz",r)
    p=cfg["primary"]
    positive=[r for r in f3.values() if r["kind"] in p["rescue"] and r["status"]=="COMPLETED"]
    negative=[r for r in f3.values() if r["kind"] in p["negative"] and r["status"]=="COMPLETED"]
    gain=lambda c: mean(regret(r,s,c)-regret(r,s,"f3") for r in positive for s in ("1","2"))
    first=sum(r["events"][0]["approved"] for r in positive)
    rescued=sum(r["events"][0]["approved"] and regret(r,"1","frozen")>=p["source_failure_regret"]
                and regret(r,"1","f3")<regret(r,"1","frozen") for r in positive)
    false=sum(any(r["scores"][s]["archive_use_on_changed"]>0 for s in ("1","2")) for r in negative)
    recur=mean(regret(r,"2","f3") for r in positive if r["kind"]=="recurrence")
    checks={"first":first>=p["min_first_approved_roots"],"rescue":rescued>=p["min_successful_falsified_source_roots"],
            "discard":gain("discard")>=p["min_gain_vs_discard"],
            "content":gain("content_shuffle")>=p["min_content_effect"],
            "replay":-gain("full_replay")<=p["mean_excess_vs_replay"],"negative":false<=p["max_false_reuse_roots"],
            "recurrence":recur<=p["max_mean_recurrence_regret"]}
    status=("SUPPORTED_DEV" if all(checks.values()) else "FALSIFIED_DEV") if all(matched.values()) else "INCONCLUSIVE"
    sections={}
    for kind in dict.fromkeys(x["kind"] for x in cfg["roots"]):
        rs=[r for r in f3.values() if r["kind"]==kind and r["status"]=="COMPLETED"]
        sections[kind]={"n":len(rs),"approved":[sum(r["events"][j]["approved"] for r in rs) for j in range(2)],
            "regret_by_stage":{s:{a:mean(regret(r,s,a) for r in rs) for a in rs[0]["scores"][s]["arms"]} for s in ("A","1","2")},
            "uses_legacy_and_changed":[[sum(r["scores"][s][f] for r in rs) for f in
                     ("archive_use_on_physical_legacy","archive_use_on_changed","true_legacy")] for s in ("1","2")]}
    native_result={}
    for kind in ("rescue","negative"):
        rs=[r["result"] for r in upstream.values() if r["status"]=="COMPLETED" and r["result"]["kind"]==kind]
        native_result[kind]={"n":len(rs),"globally_failed_in_adapt":sum(r["globally_failed_in_adapt"] for r in rs),
            "expected_logloss":{a:mean(r["measure"][a]["expected_logloss"] for r in rs)
                                 for a in rs[0]["measure"]}}
    result={"f3_gate":{"status":status,"checks":checks,"positive_n":len(positive),"first":first,"rescued":rescued,"false":false,
        "discard_gain":gain("discard"),"content_gain":gain("content_shuffle"),"strong_replay_gain":gain("full_replay"),
        "route_block_gain":gain("route_block"),"recurrence_regret":recur},
        "f3_groups":sections,"upstream":native_result,"noise":ns["primary"]["counts"],
        "state_snapshots":len(box),"restore":f3[str(cfg["restore_root"])]["restore"],
        "match":{"f3":matched,"native":native_replay,"noise_exact":True},
        "costs":{"f3":costs,"native":native_costs}}
    js("summary.json",result)
    js("state_custody.json",box)
    print(json.dumps({k:v for k,v in result.items() if k not in ("match","f3_groups")},indent=2))


if __name__=="__main__":
    main()
