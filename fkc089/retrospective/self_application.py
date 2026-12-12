"""Retrospective pilots only. An opaque name and what happens on self-application."""
from collections import Counter
from pathlib import Path
import gzip,json
from zipfile import ZipFile
from hashlib import sha256
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc076.retrospective.bounded_beta import Referee,Censored
from fkc088.sampling import shape,symbols
from fkc089.run import plan_for
from fkc089.source import ROOT,operational
from fkc089.index import read
from .whole import halves,inspect

I=("L",("B",0));T=("L",("L",("A",("B",0),("B",1))))
TT=L.norm(("A",T,T));KI=L.norm(("A",L.K,I));KKI=L.norm(("A",L.K,KI))
PALETTE=[I,TT,L.K,L.S,KI,KKI]


def instantiate(head,proof,argument):
    vs,body=proof[-2:]
    def go(t):
        if t==(head,head):return argument
        if V.is_var(t):return "B",len(vs)-vs.index(t[1])-1
        if V.is_app(t):return "A",go(t[0]),go(t[1])
        raise ValueError("unbound name")
    q=go(body)
    for _ in vs:q=("L",q)
    return Referee(100000).full(q)


def compare(key,name,value,hidden):
    sides=V.parse_key(key)
    table=list(hidden)
    if not hidden:
        top=max(V.tvars(sides[0])|V.tvars(sides[1])|{0})+1
        table=[("F",top+i) for i in range(max(symbols(sides)|{name})+1)]
    table[name]=value
    try:
        lowered=[L.lower(t,table) for t in sides]
        ans=[Referee(100000).full(t) for t in lowered]
        need(ans==[L.norm(t) for t in lowered],"semantic disagreement")
        return "TRUE" if ans[0]==ans[1] else "FALSE"
    except (Censored,RecursionError):return "?"


def model(row,prior,hidden):
    a,b=row["first"],row["second"];f=row["target"]
    p=instantiate(f,a,None)
    phi=lambda x:instantiate(f,b,x)
    z=phi(p)
    need(z==hidden[f] and L.norm(("A",z,z))==p,"wrong inferred name")
    only_a=L.norm(("A",L.K,p));only_b=None
    for q in PALETTE:
        if q==p:continue
        candidate=phi(q)
        try:
            if Referee(100000).full(("A",candidate,candidate))==q:
                only_b=candidate;break
        except (Censored,RecursionError):pass
    if only_b is None:return None
    names=[z,only_a,only_b]
    need([[compare(k,f,x,[]) for k in (a[0],b[0])] for x in names]==
         [["TRUE","TRUE"],["TRUE","FALSE"],["FALSE","TRUE"]],"invalid alternatives")
    return {"f":f,"laws":[a[0],b[0]],"ages":[prior[a[0]][0],prior[b[0]][0]],"fixed":p,
            "alternative":q,"names":names}


def supporting(before,prior,trace,p,s,active):
    n=len(before["online_theory"]["teids"]);hidden=L.tool_terms(before,before["online_theory"]["teids"])
    result={"seed":s,"active_diagnostic":inspect(active,n),"history_diagnostic":inspect(prior,n),"models":[]}
    pairs=halves(prior,n)
    result["roles"]=dict(Counter(z["role"] for z in pairs))
    seen=set(map(shape,prior))
    keys=[]
    for i,ev in enumerate(trace["relations"][str(p["periods"])]["events"],1):
        key=ev["child"];id_=shape(key)
        if id_ not in seen:keys.append((i,ev["lane"],key))
        seen.add(id_)
    for r in pairs:
        if r["role"]!="self":continue
        rec=model(r,prior,hidden)
        if rec is None:continue
        rec["active"]=[a in active for a in rec["laws"]];total=Counter();examples={}
        for i,lane,k in keys:
            sides=V.parse_key(k)
            if rec["f"] not in symbols(sides) or not all(V.tvars(t) for t in sides):continue
            total["open"]+=1
            d=[compare(k,rec["f"],x,hidden) for x in rec["names"]]
            if d!=["TRUE","FALSE","FALSE"]:continue
            total["separate"]+=1;examples.setdefault("separate",[i,lane,k])
            if compare(k,rec["f"],rec["names"][0],[])=="TRUE":
                total["sufficient"]+=1;examples.setdefault("sufficient",[i,lane,k])
        rec.update(counts=dict(total),examples=examples);result["models"].append(rec)
    return result


def main():
    p=plan_for("pilot");d=ROOT/"results"
    r=json.loads((d/"pilot_access.json").read_bytes())
    a=json.loads((d/"pilot_archive_receipts.json").read_bytes());out=[]
    for q in r["results"]:
        s=q["seed"];before=operational(p,s)[0]["final_checkpoint"]
        z,=(g for g in a if g["seeds"]==[s])
        member=f"{s}/shared-P316.trace.json.gz"
        with ZipFile(d/z["name"]) as arc:raw=arc.read(member)
        need(sha256(raw).hexdigest()==z["members"][member],"pilot trace")
        trace=json.loads(gzip.decompress(raw))
        old=read(p,s);need(not old["extra_observations"],"unexpected extra")
        data=supporting(before,old["proofs"],trace,p,s,q["origins"])
        print(s,data,flush=True);out.append(data)
    with (d/"pilot_self_application.json").open("x") as f:json.dump(out,f,sort_keys=True,separators=(",",":"))


if __name__=="__main__":main()
