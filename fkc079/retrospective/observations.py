"""Inspect only the newly observed forecast hits for pre-existing more general spellings."""
import json
from zipfile import ZipFile
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc058.run import write
from fkc065.ground import Ledger
from fkc076.retrospective.bounded_beta import Referee
from fkc077.assay import active
from fkc077.space import X,Algebra
from fkc079 import index
from fkc079.future import sealed_bank
from fkc079.source import ROOT,operational,member
from fkc079.run import plan_for


def investigate(p,row,bank,r):
    f=ROOT/"results";s=row["seed"];j=str(p["periods"]);b=p["boundary"]
    original,_=operational(p,s);world=original["final_checkpoint"];earlier=index.read(p,s)["proofs"]
    with ZipFile(f/r["name"]) as z:
        cp,_=member(z,r,f"{s}/shared-P{j}.checkpoint.json.gz")
        tr,h=member(z,r,f"{s}/shared-P{j}.trace.json.gz")
    need(tr["state_digest"]==cp["state_digest"]==row["end_state_digest"],"future state")
    terminal=cp["final_checkpoint"];a=Algebra(p,world,terminal);ld=Ledger({b:world,int(j):terminal},[b,int(j)])
    candidates=[(k,V.parse_key(k)) for k in sorted(active(world)) if "v1" in k and k.endswith("==v0")]
    links={(i,j):[t,k] for i,j,t,k,*_ in bank["active"]}
    cy=tr["audit"][j]["cycle"]
    out=[]
    for q in row["future"]["cases"]:
        if q["category"] not in {"MOTIF_IDENTITY","CONTROL_IDENTITY"} or q["proper_check"]!="PROPER":continue
        pos=q["event"];ev=tr["relations"][j]["events"][pos-1];k=ev["child"]
        need(q["key"]==k and q["lane"]==ev["lane"] and k not in earlier,"wrong observation")
        i,l=q["ids"];path=q["forecast"][3];support=[]
        if path:
            aa,cc=path
            support=[links[i,aa],links[cc,aa],links[cc,l]]
        lhs,rhs=V.parse_key(k);older_matches=[]
        for old,(left,right) in candidates:
            env={}
            if not V.match(left,lhs,env) or V.subst(right,env)!=rhs:continue
            need(V.subst(left,env)==lhs and len(env)>=2 and any(not V.is_var(t) for t in env.values()),"not a proper instance")
            # Distinct free arguments must not accidentally be identified.
            v=a.m.normal(left,budget=a.sl);u=Referee(a.sr).full(L.lower(left,a.values))
            need(v==u==("F",0) and right==X and a.symbol(lhs)==a.symbol(rhs)==u,"invalid universal proof")
            older_matches.append({"key":old,"earliest":earlier[old],"instantiation":{str(n):V.J(t) for n,t in env.items()},
                                  "carried":old in cy["carried_in_keys"],"base":old in cy["base_keys"],
                                  "in_context":old in cy["expansion_input_keys"],"active_after":old in cy["active_out_keys"]})
        examples=[]
        if ev["source"]=="shared_abs":
            for tree,idx in ev["typed"]["witness_sample"]:
                logs=[]
                def observe(t):
                    if type(t) is int:return ld.tools[t]
                    u,v=map(observe,t);ix,y=ld.pairs[u,v]
                    need(y is not None,"unsuccessful observation")
                    logs.append(ix);return y
                need(observe(V.T(tree))==ld.tools[idx] and V.T(tree)==V.subst(lhs,{0:idx}),"wrong support")
                end=logs[-1];per=next((int(n) for n,t in tr["law_provenance"]["periods"].items() if t["app"][0]<=end<t["app"][1]),None)
                examples.append([idx,end,per])
        out.append({"key":k,"event":pos,"kind":ev["source"],"trace":h,"path_count":q["forecast"][2],
                    "first_path":support,"active_after":q["active_after"],"base":k in cy["base_keys"],"in_context":q["in_context"],
                    "D":bank["forms"][i],"E":bank["forms"][l],"sampled_observations":examples,"active_schemas":older_matches})
    return {"seed":s,"hits":out}


if __name__=="__main__":
    p=plan_for("confirmatory");b=sealed_bank(p);d=ROOT/"results"
    z=json.loads((d/"confirmatory_verification.json").read_bytes())
    receipts={r["seeds"][0]:r for r in json.loads((d/"confirmatory_archive_receipts.json").read_bytes())}
    result=[]
    for row,bank in zip(z["lineages"],b["results"],strict=True):
        if not row["future"]["forecast_observed"]:continue
        r=investigate(p,row,bank,receipts[row["seed"]]);result.append(r)
        print(r["seed"],[(q["event"],q["key"],q["active_after"],len(q["active_schemas"])) for q in r["hits"]])
    write(ROOT/"retrospective"/"observations.json",result)
