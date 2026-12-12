"""After-lock interpretation only. Compare the resulting operation, not the equality."""
import argparse,json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
from fkc045 import verify as V
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc058.run import write
from fkc075 import atlas
from fkc075.run import plan_for
from fkc075.source import ROOT,member
from .pilot_semantics import canonical


def closed(t,d=0):
    if t[0]=="F":return False
    if t[0]=="B":return t[1]<d
    return all(closed(q,d+int(t[0]=="L")) for q in t[1:])


def image(t,u):
    env={}
    def match(a,b):
        if a[0]=="F":
            if b[0]!="F" and not closed(b):return False
            return env.setdefault(str(a[1]),b)==b
        if a[0]=="B":return a==b
        return a[0]==b[0] and all(match(m,n) for m,n in zip(a[1:],b[1:],strict=True))
    return env if match(t,u) else None


def study(p,s,case):
    c=p["cohort"];t=p["periods"];j=str(t)
    receipt,=(x for x in json.loads((ROOT/"results"/f"{c}_archive_receipts.json").read_bytes()) if x["seeds"]==[s])
    with ZipFile(ROOT/"results"/receipt["name"]) as z:
        state,h=member(z,receipt,f"{s}/shared-P{t:02d}.checkpoint.json.gz")
        tr,w=member(z,receipt,f"{s}/shared-P{t:02d}.trace.json.gz")
    obs=tr["constructor_inputs_exact"][j];cycle=tr["audit"][j]["cycle"]
    values=L.tool_terms(state["final_checkpoint"],obs["tools"])
    frame=atlas.read(p,s)
    need(not frame["extra_observations"],"coverage")
    known=frame["proofs"];unknown=[]
    @lru_cache(maxsize=None)
    def semantic(t):
        try:return canonical(L.norm(L.lower(t,values)))
        except (AssertionError,RecursionError):
            unknown.append(V.J(t));return None,0
    k=case["child"];target,n=semantic(V.parse_key(k)[0])
    need(target is not None and semantic(V.parse_key(k)[1])==(target,n),"open normalization disagreement")
    found={}
    def classify(t,term,kind,birth,key):
        if not term:return
        equivalent=term==target
        m=image(term,target)
        if m is None:return
        ck=("exact_behavior" if equivalent else "literal_binding_image")+"_"+kind
        if ck not in found:
            found[ck]={"first_proof":birth,"earlier_key":key,"expression":V.J(t),
                       "canonical_earlier_value":term,"live_or_closed_bindings":m}
    seen=set()
    def inspect(t,key,birth,top):
        if not V.tvars(t):return
        kind="side" if top else "proper_subterm"
        if (t,kind) in seen:return
        seen.add((t,kind));term,arity=semantic(t)
        if arity:classify(t,term,kind,birth,key)
        if V.is_app(t):
            inspect(t[0],key,birth,False);inspect(t[1],key,birth,False)
    for eq in sorted(known,key=lambda k:(known[k][0],k)):
        for z in V.parse_key(eq):inspect(z,eq,known[eq],True)
    operands=[]
    for z in case["participants"]:
        v=semantic(V.parse_key(z["key"])[0])[0]
        operands.append({"key":z["key"],"value":v,"result_by_literal_binding":image(v,target)})
    return {"seed":s,"target":k,"active":k in cycle["active_out_keys"],"dormant":k in cycle["dormant_out_keys"],
            "target_normal_form":target,"live_arity":n,"operands":operands,"earlier_proof_keys":len(known),
            "comparisons":found,"unresolved_subterms":len(unknown),"checkpoint":h,"trace":w}


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("cohort");x=a.parse_args()
    doc=json.loads((ROOT/"results"/f"{x.cohort}_verification.json").read_bytes())
    p=plan_for(x.cohort);result={"purpose":"post-lock descriptive behavior comparison only; not an H1 rule","lineages":[]}
    need(doc["complete"] and doc["status"]=="PASSED","only after complete scoring")
    for r in doc["lineages"]:
        d=r["detached"]
        if not d["conditions"]:continue
        case,=(v for v in d["screen"]["reviewed"] if v["status"]=="SELECTED")
        u=study(p,r["seed"],case);result["lineages"].append(u)
        print(u["seed"],u["active"],u["dormant"],u["live_arity"],list(u["comparisons"]),u["unresolved_subterms"],flush=True)
    write(ROOT/"retrospective"/f"{x.cohort}_interpretation.json",result)
