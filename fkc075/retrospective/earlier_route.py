"""Postselected proof compression versus actual provenance; not a historical rerun."""
from zipfile import ZipFile
from functools import lru_cache
import json
from fkc045 import verify as V
from fkc053.verify import need
from fkc053 import lambda_check as L
from fkc058.run import write
from fkc064.algebra import match,independent_has,checked_application,encode
from fkc075 import atlas
from fkc075.run import plan_for
from fkc075.source import ROOT,member
from .lazy_sk import Machine,Bound
from .pilot_semantics import canonical


def freeze(q):
    return tuple(map(freeze,q)) if isinstance(q,list) else q


def context(s):
    p=plan_for("confirmatory");c=p["cohort"];t=p["periods"];j=str(t)
    r,=(x for x in json.loads((ROOT/"results"/f"{c}_archive_receipts.json").read_bytes()) if x["seeds"]==[s])
    with ZipFile(ROOT/"results"/r["name"]) as z:
        state,h=member(z,r,f"{s}/shared-P{t:02d}.checkpoint.json.gz")
        tr,w=member(z,r,f"{s}/shared-P{t:02d}.trace.json.gz")
    cp=state["final_checkpoint"];ids=tr["constructor_inputs_exact"][j]["tools"]
    return atlas.read(p,s)["proofs"],tr["audit"][j]["cycle"],Machine(cp,ids),L.tool_terms(cp,ids)


def alternative():
    s=54113
    history,cy,machine,values=context(s)
    axis=json.loads((ROOT/"retrospective"/"cross_axis.json").read_bytes())
    g=axis["generalization"];u,v=V.parse_key(g)
    p="((19,v0),v1)==(5,(v0,v1))";q="(5,((18,v0),v1))==(v0,(5,v1))"
    w=V.parse_key(q)[0];proof=[]
    for h,pair in ((p,(u,w)),(q,(w,v))):
        law=V.parse_key(h);assn=match(law,pair)
        need(history[h][0]==124 and independent_has(law,pair) and checked_application(law,pair,assn),"earlier two-step chain missing")
        left,right=law
        need(machine.normal(left)==machine.normal(right)==L.norm(L.lower(left,values))==L.norm(L.lower(right,values)),
             "earlier witness is false")
        proof.append({"source":h,"first":history[h],"instance":V.key(*pair),"binding":encode(assn),
                      "observed_in_cycle":{k:h in cy[k] for k in ("carried_in_keys","dormant_in_keys","expansion_input_keys","active_out_keys","dormant_out_keys")}})
    need(machine.normal(u)==machine.normal(w)==machine.normal(v),"semantic transitivity")
    return {"seed":s,"target":g,"proof":proof,"interpretation":"valid two-step route from previously proved equations; not attributed to the actual constructor"}


def earlier_values(s,r):
    # Verify the new comparison with a direct combinator machine, not a second run of older proof checks.
    known,cy,m,values=context(s)
    target=freeze(r["target_normal_form"])
    a,b=V.parse_key(r["target"])
    need(m.normal(a)==m.normal(b) and canonical(m.normal(a))[0]==target,"independent target mismatch")
    x=r["comparisons"].get("exact_behavior_side")
    if x:
        name=x["earlier_key"];t=V.T(x["expression"])
        need(name in known and known[name]==x["first_proof"] and t in V.parse_key(name)
             and canonical(m.normal(t))[0]==target,"incorrect earlier behavior citation")
        return {"seed":s,"case":"prior_side","source":name,"birth":known[name],"expression":x["expression"]}
    @lru_cache(maxsize=None)
    def check(t):
        if not V.tvars(t):return
        need(canonical(m.normal(t))[0]!=target,"earlier represented behavior found")
        if V.is_app(t):check(t[0]);check(t[1])
    for h in known:
        for t in V.parse_key(h):check(t)
    return {"seed":s,"case":"no_equal_prior_proof_side_or_subterm_under_live_variable_renaming",
            "keys":len(known),"unique_subterms_seen_including_closed_boundaries":check.cache_info().currsize}


if __name__=="__main__":
    r=ROOT/"retrospective";x=json.loads((r/"confirmatory_interpretation.json").read_bytes())
    out={"earlier_route":alternative(),"behavior_check":[earlier_values(v["seed"],v) for v in x["lineages"]]}
    write(r/"earlier_route.json",out);print(out,flush=True)
