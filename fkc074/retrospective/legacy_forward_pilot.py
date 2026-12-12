"""Forward-only authentication of the eight retrospective pilot inverse witnesses.

Check that substitutions can be spelled over actual prior named tools and
pre-existing exact raw applications, not just arbitrary hypothetical IDs.
"""
import json,sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
from fkc045 import verify as V
from fkc053 import lambda_check as L
from fkc053.verify import equation,need,kpair
from fkc058.run import write
from fkc070.bank import closed_values
from fkc073 import source as prior_source
from fkc074.bank import historical_plan
from fkc074.source import member,previous
from fkc074.legacy_alias import quotient,equal,fill,Absent

def spell(ids,rows):
    known={eid:i for i,eid in enumerate(ids)}
    edges=[tuple(row) for row in rows if row[2] is not None]
    while True:
        start=len(known)
        for f,a,r in edges:
            if r not in known and f in known and a in known:known[r]=(known[f],known[a])
        if len(known)==start:return known

def verify(s,d):
    raw=json.loads((d/f"old-pilot-instance-{s}.json").read_bytes());t=raw["review"]
    p=historical_plan("pilot");old,fn,r,state=previous(p,s)
    with ZipFile(fn) as z:
        cp=member(z,r,f"{s}/shared-P{t}.checkpoint.json.gz")[0]["final_checkpoint"]
        day=member(z,r,f"{s}/shared-P{t}.trace.json.gz")[0]
        if t-4 in old["blocks"]: prior=member(z,r,f"{s}/shared-P{t-4}.checkpoint.json.gz")[0]["final_checkpoint"]
        else:
            _,fn0,r0,_=prior_source.previous(old,s)
            with ZipFile(fn0) as w:prior=member(w,r0,f"{s}/shared-P{t-4}.checkpoint.json.gz")[0]["final_checkpoint"]
    env=L.tool_terms(cp,day["calls"][str(t)]["context"]["tools"]);closed=closed_values(cp)
    rows=cp["app_cache"]
    ld=SimpleNamespace(rows=rows,pairs={(f,a):(i,w) for i,(f,a,w) in enumerate(rows)})
    need(rows[:len(prior["app_cache"])]==prior["app_cache"],"historical cache not a prefix")
    checks=[]
    for label,ids,cut in (("preceding_snapshot",prior["online_theory"]["teids"],len(prior["app_cache"])),
                          ("constructor_entry",day["calls"][str(t)]["context"]["tools"],raw["snapshot_cut"])):
        reconstruct=spell(ids,rows[:cut])
        def realize(x):
            if type(x) is int:
                if x not in reconstruct:raise Absent("unspellable native entity")
                return reconstruct[x]
            if x[0]=="V":return tuple(x)
            return tuple(map(realize,x))
        for z in raw["cases"]:
            if z["origin"]!="POSSIBLE_INSTANCE":continue
            target=z["child"];source=z["earlier"]
            result={"period":t,"source":source,"target":target,"graph":label,"cut":cut,
                    "source_first":z["earlier_record"],"source_in_input":z["active_input"]}
            try:
                m={int(k):realize(v) for k,v in z["substitution"].items()}
                a=tuple(fill(u,m) for u in V.parse_key(source));b=V.parse_key(target)
                x,rx=quotient(a,ids,cut,ld,closed);y,ry=quotient(b,ids,cut,ld,closed)
                if not equal(x,y,len(cp["id_key"])):raise Absent("not established at this cut")
                need(L.opens([V.J(z) for z in a],env) and L.opens(equation(target),env),"invalid pure S/K truth")
                result.update(status="WITNESSED",named_substitution={str(k):V.J(x) for k,x in m.items()},
                              prior_application_rows=rx,target_application_rows=ry,joined_open_form=y)
            except Absent as e:result.update(status="NOT_ESTABLISHED",reason=str(e))
            checks.append(result)
    return {"scope":"RETROSPECTIVE_073_PILOT_ONLY","seed":s,"checks":checks}

if __name__=="__main__":
    d=Path(sys.argv[1])
    for s in (54001,54007):
        out=d/f"old-pilot-forward-{s}.json"
        if out.exists():raise ValueError("preserve old diagnostic")
        q=verify(s,d);write(out,q)
        for label in ("preceding_snapshot","constructor_entry"):
            xs=[a for a in q["checks"] if a["graph"]==label]
            print(s,label,len(xs),sum(a["status"]=="WITNESSED" for a in xs),[a.get("reason") for a in xs if a["status"]!="WITNESSED"],flush=True)
