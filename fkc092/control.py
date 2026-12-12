"""Structural controls are not substitutes for naturally occurring trigger events."""
import argparse,ast,gzip,json,sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from resource import getrusage,RUSAGE_SELF
from time import process_time,perf_counter
from zipfile import ZipFile
from fkc046.run import blob,config
from fkc047.observe import digest
from fkc047.run import load
from fkc053.verify import need
from fkc083.reach import Closure,decide,full_check
from .operational import ProtoMindCore as Model,CoreConfig
from .operational.reconsider import component,periodic
from .operational.formation import project
from .archive import put_atomic
from .source import ROOT,plan_for
from .roles import stable


def denied(f):
    try:f()
    except (ValueError,KeyError):return 1
    raise ValueError("invalid control accepted")


def static():
    accepted=[];relative=[]
    for path in sorted((ROOT/"operational").glob("*.py")):
        tree=ast.parse(path.read_bytes())
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                accepted.extend(a.name.split(".")[0] for a in node.names)
            if isinstance(node,ast.ImportFrom):
                if node.level:
                    need(node.level==1,"outside package")
                    relative.append(node.module or "")
                else:accepted.append(node.module.split(".")[0])
            if isinstance(node,ast.Attribute):
                need(node.attr not in ("_getframe","monitoring","__code__","settrace","setprofile"),"dynamic hook")
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
                need(node.func.id not in ("exec","eval","__import__","open"),"source/evidence injection")
    need(set(accepted)<=sys.stdlib_module_names and
         set(relative)<={"","formation","reconsider","core","verifier","sk_engine"},"nonstandard import")
    return {"stdlib":sorted(set(accepted)),"local":sorted(set(relative))}


def control(home):
    p=plan_for("pilot");s=p["seeds"][0]
    cp=load(home/"pilot"/str(s)/"C.json.gz")["state"]
    a=Model.from_checkpoint(cp)
    document=a.formation.history()
    document[0]["receipts"].clear()
    need(a.checkpoint()==cp,"external history mutation leaked")
    evidence=[]
    for name in ("reverse_roles","drop_parent","extra_parent","omit_page","swap_pages","shift_tick",
                 "projection","debt","state","drop_history","tip","unknown_schema"):
        q=deepcopy(cp);b=q["joint_review"];pages=b["pages"]
        event=next(e for page in pages for e in page["receipts"] if len(set(e["parents"]))>=2)
        if name=="reverse_roles":event["parents"].reverse()
        if name=="drop_parent":event["parents"].pop(0)
        if name=="extra_parent":event["parents"].append(event["parents"][0])
        if name=="omit_page":pages.pop(1)
        if name=="swap_pages":pages[0],pages[1]=pages[1],pages[0]
        if name=="shift_tick":pages[-1]["period"]-=1
        if name=="projection":b["routing"]["edges"].pop(0)
        if name=="debt":b["routing"]["debt"].append("invented")
        if name=="state":q["exec_allocs"]+=1
        if name=="drop_history":q.pop("joint_review")
        if name=="tip":b["tip"]="0"*64
        if name=="unknown_schema":b["schema"]="legacy"
        # Check the chronological chain even if an exporter has recomputed the outer digest.
        if name not in ("debt","drop_history"):
            b["seal"]=digest({k:v for k,v in b.items() if k!="seal"})
        if denied(lambda:Model.from_checkpoint(q)):evidence.append(name)
    unopened=Model(CoreConfig.from_dict(config(p,s,"ERE").to_dict()))
    denied(lambda:periodic(unopened,[],[]))
    unopened.cfg.law_refresh_periods=[1,4]
    denied(unopened.step_period)
    need(not unopened.completed_periods,"invalid schedule began execution")
    # Shared co-parents are never treated as implicational arrows.
    edges={("d",("b","a","a")),("e",("d","f"))};domain=set("abcdefg")
    need(component(edges,["a"],domain,domain)==list("abdef") and
         component(edges,["g"],domain,domain)==[] and component(edges,[],domain,domain)==[] and
         component(edges,["d"],domain,{"f","b"})==["b","f"],"wrong co-participation")
    roles=[{"child":"d","parents":["b","a","a"]}]
    need(project([],roles,set("ad"))==[["d",["a","a"]]] and roles[0]["parents"]==["b","a","a"],
         "projection rewrote the event")
    k="(1,(2,3))==3";full=Closure(["(1,v0)==v0","(2,v0)==v0"],4096,80)
    none=Closure(["(1,v0)==v0"],4096,80);cut=Closure(["(1,v0)==v0"],1,80)
    yes=decide(full,k);no=decide(none,k);unk=decide(cut,k)
    full_check(no,k,none.other)
    need([yes["status"],no["status"],unk["status"]]==["MANY","NO","UNKNOWN"],"functional control")
    return {"reader_corruptions_rejected":evidence,"rejected_schedule":2,"frozen_read":True,
            "referral_cases":4,"ordered_duplicate_projection":True,"imports":static(),
            "functional_controls":[yes["status"],no["status"],unk["status"]]}


def migration(c):
    # Exactly one prior boundary per cohort, fixed in advance. No old learning steps or historical replay.
    sid,t=(54001,324) if c=="pilot" else (54101,364)
    directory=ROOT.parent/"fkc091/results"
    rows=json.loads((directory/(c+"_archive_receipts.json")).read_bytes())
    r,=[x for x in rows if x["seeds"]==[sid]]
    name=f"{sid}/shared-P{t}.checkpoint.json.gz"
    with ZipFile(directory/r["name"]) as z:
        raw=z.read(name);sha=sha256(raw).hexdigest()
        need(r["members"][name]==sha,"changed previous reference")
        previous=json.loads(gzip.decompress(raw))
    state=previous["final_checkpoint"];routes=previous["side_checkpoint"]
    need(state["completed_periods"]==t and state["config"]["seed"]==sid and previous["identity"]["seed"]==sid,
         "unexpected legacy boundary")
    original=digest([state,routes])
    x=Model.from_legacy_boundary(state,routes,original);cp=x.checkpoint()
    book=cp["joint_review"]
    need(book["origin"]=={"kind":"LEGACY_ROUTING_ONLY","period":t,"seed":sid,
                         "source":original,"prior_projection":routes["edges"]}
         and not book["pages"] and book["routing"]==routes and
         {**{k:v for k,v in cp.items() if k!="joint_review"},"core_version":"1.9.0"}==state,
         "legacy migration lost state or fabricated evidence")
    need(Model.from_checkpoint(cp).checkpoint()==cp and x.formation.due==t+4,"noncanonical legacy roundtrip")
    return {"seed":sid,"period":t,"input_sha256":sha,"binding":original,"route_entries":len(routes["edges"]),
            "legacy_label":book["origin"]["kind"],"attributed_historical_events":0,
            "learning_steps":0,"migrated_digest":digest(cp),"source_equivalent":True}


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("job",choices=("control","pilot","confirmatory"))
    a.add_argument("home",type=Path);x=a.parse_args()
    start=process_time();wall=perf_counter()
    if x.job=="control":out=control(x.home)
    else:
        plan_for(x.job)
        out=migration(x.job)
    out["resources"]={"cpu_s":process_time()-start,"wall_s":perf_counter()-wall,
                      "peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}
    put_atomic(x.home/("test-"+x.job+".json"),blob(out)+b"\n");print(out,flush=True)
