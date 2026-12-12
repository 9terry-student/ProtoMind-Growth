"""Bind the complete earlier retained cohort before any deletion, independent of later exposure."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile
from fkc047.observe import digest
from fkc053.verify import need,kpair,raw
from fkc054.run import checksum
from fkc056.counterfactual import show
from fkc058.run import write
from fkc075.screen import OpenForm,profile,choose_controls
from . import index
from .source import ROOT,PREVIOUS,operational,receipt,member


def path(c):
    return ROOT/"registry"/(c.upper()+"_CONDITIONS.json")


def old_input(p,s):
    t=p["boundary"];j=str(t);src,h=operational(p,s);fn,r,state=receipt(p["cohort"],s)
    with ZipFile(fn) as z:tr,sha=member(z,r,f"{s}/shared-P{t}.trace.json.gz")
    need(tr["seed"]==s and set(tr["relations"])=={j} and tr["state_digest"]==state["state_digest"]==src["state_digest"],"unverified exposure")
    return src["final_checkpoint"],tr,sha


def selection(p,s,record,bridges):
    c=p["cohort"];t=p["boundary"];j=str(t);cp,tr,sha=old_input(p,s)
    need(record["end_state_digest"]==tr["state_digest"] and bridges["trace"]==sha and bridges["period"]==t,"wrong handoff")
    d=record["detached"];scope=d["earlier_book"]
    obs=tr["constructor_inputs_exact"][j];call=tr["calls"][j];cy=tr["audit"][j]["cycle"];show(obs,call)
    entries={raw(x):[group,i] for group in ("red","bal") for i,x in enumerate(obs[group])}
    carried=set(cy["carried_in_keys"]);processed={"==".join(parts) for parts in obs["kw"]["delta_processed_keys"]}
    need(entries.keys()==set(cy["expansion_input_keys"]) and len(entries)==len(obs["red"])+len(obs["bal"])
         and carried<=entries.keys() and call["status"]["proved"]==len(call["events"])==len(call["raw"])
         and obs["kw"]["max_rounds"]==1 and len(obs["tools"])>=len(scope["old_tool_eids"])
         and obs["tools"][:len(scope["old_tool_eids"])]==scope["old_tool_eids"],"wrong native input boundaries")
    proofs=index.read(p,s)["proofs"]
    need(entries.keys()<=proofs.keys(),"unknown input age")
    complete=[x for x in d["selected"] if x["active_at_exit"] and x["assessment"]["status"]=="SEPARATED"]
    targets=bridges["ordered_candidates"]
    need([x["key"] for x in targets]==[x["key"] for x in complete] and len(complete)==p["target_counts"][str(s)],"target selection mismatch")
    ingredients=[]
    for z,mat in zip(targets,complete,strict=True):
        a,b=z["new_key"],z["old_key"];ev=call["events"][z["ordinal"]-1]
        role=[kpair(w) for w in ev["evidence"]["parent_laws"]]
        need(ev["key"]==z["key"] and z["meaning"]==digest(mat["meaning"]) and set(role)=={a,b} and role[z["old_slot"]]==b
             and {a,b}<=entries.keys() and a not in carried and b in carried and proofs[a][0]==t>proofs[b][0]
             and z["key"] in cy["active_out_keys"],"unsealed or altered target")
        for k in (a,b):
            if k not in ingredients:ingredients.append(k)
    n=OpenForm(cp,obs["tools"]);ctls=choose_controls(entries,carried,processed,proofs,ingredients,t,n)
    need(ctls and len(ctls)==len(ingredients),"no matched omission class")
    conditions=[{"label":"baseline","omitted":None}]
    for i,(k,m) in enumerate(zip(ingredients,ctls,strict=True)):
        need(m["key"] not in ingredients and m["group"]==entries[k][0] and m["participant"]==k,"participant control")
        conditions.append({"label":f"minus_{i}","omitted":k,"age":proofs[k],"group":entries[k][0],
                           "position":entries[k][1],"carried":k in carried,"processed":k in processed,"profile":profile(k)})
        conditions.append({"label":f"sham_{i}","omitted":m["key"],"match":m})
    need(len({q["omitted"] for q in conditions})==len(conditions),"duplicate condition")
    return {"seed":s,"cohort":c,"period":t,"state_digest":tr["state_digest"],"trace":sha,
            "checkpoint":p["source_sha256"][str(s)],"old_tool_eids":scope["old_tool_eids"],
            "full_input":digest(obs),"native_raw":digest(call["raw"]),"native_count":len(call["raw"]),
            "ordered_targets":targets,"participants":ingredients,"conditions":conditions}


def bind(c,unopened):
    p=index.plan(c);m=PREVIOUS.parent/"retrospective"/"bridges.json"
    v=PREVIOUS/f"{c}_verification.json";all_rows=json.loads(v.read_bytes())
    r=json.loads(m.read_bytes())[c]
    need(not unopened.exists() and not path(c).exists() and all_rows["status"]=="PASSED" and all_rows["complete"]
         and all_rows["worlds_with_active_separation"]==[int(k) for k in p["target_counts"]]==[a["seed"] for a in r],"changed selection or exposure")
    records={x["seed"]:x for x in all_rows["lineages"]}
    rows=[selection(p,z["seed"],records[z["seed"]],z) for z in r]
    out={"source":p["parent"],"cohort":c,"prior_report":checksum(v),"prior_bridges":checksum(m),"lineages":rows}
    write(path(c),out)
    for h in rows:print(h["seed"],len(h["ordered_targets"]),len(h["conditions"]),[z["match"]["shape_gap"] for z in h["conditions"] if "match" in z],flush=True)


def get(p,s):
    k=path(p["cohort"])
    if p["cohort"]=="confirmatory":need(checksum(k)==p["frozen_conditions"],"changed exposure assignment")
    z=json.loads(k.read_bytes())
    need(z["source"]==p["parent"] and z["cohort"]==p["cohort"],"wrong assignment")
    return next(r for r in z["lineages"] if r["seed"]==s)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort",choices=["pilot","confirmatory"]);a.add_argument("unopened",type=Path)
    x=a.parse_args();bind(x.cohort,x.unopened)
