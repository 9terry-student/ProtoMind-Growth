"""Validate the saved trials and export only enrolled, authorized learner state."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from wdg01a.common import check,encode
from wdg_c3.analyze import failed_journals,normalize_journal

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/"wdg_c4"
D=Path.home()/".local/state"


def read(path):
    return json.loads(path.read_bytes())


def comparable(item):
    if isinstance(item,list):
        return [comparable(x) for x in item]
    if isinstance(item,dict):
        return {k:(comparable(normalize_journal(v)) if k=="journal" else comparable(v))
                for k,v in item.items()
                if k not in {"cpu","rss","cost","resources","learn_cpu","wall","boundary","boundaries",
                             "checkpoint","artifacts","base","mount_ns","world_seal","evaluator_sha256"}}
    return item


def read_trial(kind,part,seed):
    label="v2"
    if kind=="tb" and seed==1000027040119:
        label="v3"
    if kind=="h007":
        label="v2"
    path=D/f"wdg-c4-{kind}-{part}-{label}"/str(seed)
    return path,read(path/"result.json")


def tb_summary(r):
    if r["status"]!="COMPLETED":
        return r
    out={}
    for name,view in r["branches"].items():
        on=view["after"]["goals"]
        needed=str(view["slot_needed"])
        slot="slot:"+needed
        gains=[i for i,(n,b) in enumerate(zip(on["native"],on.get(slot,on["native"])))
               if n["qualified"] and n["success"] and not b["success"]]
        harms=[i for i,(n,b) in enumerate(zip(on["native"],on.get(slot,on["native"])))
               if not n["success"] and b["success"]]
        e=view["test_probes"]
        out[name]={"initial_slots":view["initial"]["slots"],"final_slots":view["final"]["slots"],
                   "initial_gate":view["initial"]["gate"],"final_gate":view["final"]["gate"],
                   "physical_separation":[w["without_best"] for w in view["targets"]],
                   "needs":[w["qualified"] for w in view["targets"]],"gains":gains,"harms":harms,
                   "target_slot":view["slot_needed"],"gate_changed_plan":view["gates_changed_plan"],
                   "gate_changed_probes":sum(x["native"]!=x["gate_bypassed"] for x in e),
                   "goals_before":view["before"],"goals_after":on,
                   "alias_confirmed":view["alias"] is not None}
    return out


def p18_summary(r):
    if r["status"]!="COMPLETED":
        return r
    out={}
    for name,x in r["views"].items():
        old=r["archives"]["monitor" if name.startswith("W4_") else "ordinary"]["before"]
        result=x["stages"]["24"]["metrics"]
        gain=result["SEPARATE_MODELS"]["mse"]-result["H006_NATIVE"]["mse"]
        a_delta=x["retention"]["A"]["native"]["mse"]-old["A"]["native"]["mse"]
        b_delta=x["retention"]["B"]["native"]["mse"]-old["B"]["native"]["mse"]
        hit={k:v["score"] for k,v in x["goals"].items()}
        native,forced=(x["goals"][k]["records"] for k in ("H006_NATIVE","H006_GATE_DISABLED"))
        out[name]={"A_delta":a_delta,"B_archive_delta":b_delta,"mse_gain_vs_separate":gain,
                   "goals":hit,"regret":{k:v["regret"] for k,v in x["goals"].items()},
                   "eligible_shared_gate":a_delta<=.025 and gain>=.005 and hit["H006_NATIVE"]>=hit["SEPARATE_MODELS"],
                   "learn_cpu":x["final"]["learn_cpu"],
                   "observations":len(x["observed"]),"learned_state_bytes":x["checkpoint"]["bytes"],
                   "routing":{n:r["routing"] for n,r in x["stages"].items()},
                   "mse":{n:{a:m["mse"] for a,m in stage["metrics"].items()} for n,stage in x["stages"].items()},
                   "hold_events":[e for e in x["final"]["events"] if e["event"]=="HOLD"],
                   "shift":x["shift"],"rejected_harms":sum(a["success"] and not b["success"] for a,b in zip(native,forced)),
                   "foregone_goals":sum(not a["success"] and b["success"] for a,b in zip(native,forced))}
    return out


def h007_summary(r):
    if r["status"]!="COMPLETED":
        return r
    m=r["snapshots"]["C"]["models"]["GROWTH_FULL"]
    return {"family":r["family"],"losses":r["losses"],"growth":m["growth_trace"],"revision":m["revision_events"],
            "graph":m["dependency_graph"],"question_modes":sorted(set(q["question"]["origin"] for q in r["queries"])),
            "restore":r["restore_equivalent"],"resource":r["resources"]}


def output(path,data):
    with path.open("xb") as f:
        f.write(gzip.compress(encode(data),mtime=0) if path.suffix==".gz" else
                (json.dumps(data,indent=2,ensure_ascii=False)+"\n").encode())


def checkpoint_records(kind,folder,r):
    if kind=="tb":
        for name,cut in r["base"].items():
            yield folder/name/"base.pt",cut
        for b in r["branches"].values():
            for cut in b["artifacts"].values():
                yield folder/cut["path"],cut
    elif kind=="p18":
        for b in r["views"].values():
            cut=b["checkpoint"]
            yield folder/cut["path"],cut
    else:
        yield folder/"learner/state.pkl",r["checkpoint"]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checks",action="store_true")
    args=p.parse_args()
    dest=HERE/"evidence"
    cfg=read(HERE/"design.json")
    summaries={}
    custody=[]
    evidence_states=dest/"states"
    def archive_state(kind,part,root,folder,path,cut):
        value=path.read_bytes()
        check(sha256(value).hexdigest()==cut["sha256"] and len(value)==cut["bytes"],
              "checkpoint custody file mismatch")
        relative=path.relative_to(folder).as_posix()
        package=evidence_states/kind/part/str(root)/(relative+".gz")
        package.parent.mkdir(parents=True,exist_ok=True)
        with package.open("xb") as f:
            f.write(gzip.compress(value,mtime=0))
        stored=package.relative_to(dest).as_posix()
        custody.append({"track":kind,"run":part,"root":root,"relative_worker_path":relative,
                        "raw_binary_sha256":cut["sha256"],"raw_bytes":len(value),
                        "archive":stored,"verified":True})
    for kind in ("tb","p18","h007"):
        roots=[r for _,r in read(HERE/"h007/plan.json")["paired_cases"]] if kind=="h007" else cfg[kind]["roots"]
        sets={}
        for part in ("primary","replay"):
            rows={}
            for root in roots:
                folder,row=read_trial(kind,part,root)
                if not args.checks and row["status"]=="COMPLETED":
                    for path,cut in checkpoint_records(kind,folder,row):
                        archive_state(kind,part,root,folder,path,cut)
                rows[str(root)]=row
            sets[part]=rows
            if not args.checks:
                output(dest/f"{kind}_{part}.json.gz",rows)
        match={root:(comparable(a)==comparable(sets["replay"][root]) if
                     a["status"]==sets["replay"][root]["status"]=="COMPLETED" else "TECHNICAL_HOLD")
               for root,a in sets["primary"].items()}
        summarize={"tb":tb_summary,"p18":p18_summary,"h007":h007_summary}[kind]
        summaries[kind]={"matched":match,"roots":{r:summarize(v) for r,v in sets["primary"].items()}}
    if not args.checks:
        output(dest/"summary.json",summaries)
        failures={}
        for part in ("primary","replay"):
            folder=D/f"wdg-c4-tb-{part}-v2"/"1000027040119"
            failures[part]={"result":read(folder/"result.json"),"preserved_prefix":failed_journals(folder)}
        failures["h007_v1"]={x.name:read(x/"result.json") for x in (D/"wdg-c4-h007-primary-v1").iterdir()}
        output(dest/"earlier_technical_failure.json.gz",failures)
        for kind,v,file in (("tb","v2","before.pt"),("p18","v1","state.pkl")):
            folder=D/f"wdg-c4-{kind}-smoke-{v}"
            row=read(folder/"smoke.json")
            path=folder/"original"/file
            archive_state(kind+"_smoke","primary","retention",folder,path,row["checkpoint"])
            output(dest/f"{kind}_restore_smoke.json",row)
        output(dest/"state_custody.json",custody)
        output(dest/"smoke_failure.json",{"tb_initial_issue":"Forecast and action restored; next update differed. Adapter observation sequence reset to 1.",
               "correction":"Use serialized knowledge revision + 1 to preserve evidence; create fresh adapter before loading shape to remove prior branch-only slots.",
               "initial_binary_sha256":sha256((D/"wdg-c4-tb-smoke-v1/original/before.pt").read_bytes()).hexdigest()})
    for k,v in summaries.items():
        print(k,v["matched"])


if __name__=="__main__":
    main()
