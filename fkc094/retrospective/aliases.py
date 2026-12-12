"""Exploratory pre-study sensitivity; no training and no additions to the frozen operating policy.
Could an already stored operand expression and already active knowledge retrieve the answer?
A retrieval opportunity is NOT a trial actually solved by that policy."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from resource import getrusage,RUSAGE_SELF
from time import process_time,perf_counter
from zipfile import ZipFile
import json,sys
from protomind_core.core import PersistentEndoState,rewrite_with_trace,build_rule_index
from fkc045 import verify as V
from fkc046.run import blob
from fkc053.verify import raw,need
from fkc053 import lambda_check as L
from fkc070.bank import closed_values
from fkc076.retrospective.bounded_beta import Referee
from ..source import ROOT,plan_for,source
from ..archive import put_atomic


def inspect(p,z):
    s=z["seed"];cohort=p["cohort"]
    cp,check,expected=source(p,s)
    need(check==z["anchor_sha"] and expected==z["origin"],"not the exact earlier I")
    ids=cp["online_theory"]["teids"];snap=cp["online_law_snapshot"]
    ext=PersistentEndoState.from_dict(cp["online_endo_state"])
    values=closed_values(cp)
    pairs={(f,a):(i,y)for i,(f,a,y)in enumerate(cp["app_cache"])}
    active=[(x["lhs"],x["rhs"])for x in snap["laws"]]
    limit=cp["config"]["online_rewrite_max_steps"]
    index=build_rule_index(active)
    prior=V.NF([(V.T(a),V.T(b))for a,b in active],limit)
    meanings=L.tool_terms(cp,ids)
    @lru_cache(None)
    def correct(i):
        f,a,y=cp["app_cache"][i]
        term=("A",values(f),values(a))
        need(y is not None and L.norm(term)==values(y)==Referee(5000000).run(term),"wrong stored operand")
    @lru_cache(None)
    def known(t):
        if type(t)is int:return ids[t],()
        a=known(t[0]);b=known(t[1])
        if not a or not b:return None
        hit=pairs.get((a[0],b[0]))
        if not hit or hit[1] is None:return None
        correct(hit[0])
        return hit[1],a[1]+b[1]+(hit[0],)
    @lru_cache(None)
    def test_law(j):
        need(L.opens(active[j],meanings),"unproved stored action")
        return raw(snap["laws"][j])
    def serve(e):
        f,a,y=e["application"]
        need((f,a) not in pairs,"original table already had the attempted operation")
        if f not in ext.rep_tree or a not in ext.rep_tree:return {"status":"missing_operands"}
        left,right=V.T(ext.rep_tree[f]),V.T(ext.rep_tree[a])
        query=left,right
        ca,cb=known(left),known(right)
        if not ca or not cb:return {"status":"incomplete_expression"}
        need((ca[0],cb[0])==(f,a),"representative changed an operand")
        rewritten,which,_,steps=prior.path(query)
        ctrl,path=rewrite_with_trace(V.J(query),active,max_steps=limit,rule_index=index)
        need(V.T(ctrl)==rewritten and [(h["law_idx"],tuple(h["path"]))for h in path]==[(i,d)for i,d,_ in steps],
             "independent prioritization mismatch")
        out={"term":V.J(query),"operands":[list(ca[1]),list(cb[1])]}
        if not steps or V.size(rewritten)>=V.size(query):return dict(out,status="no_shortcut")
        answer=known(rewritten)
        if not answer:return dict(out,status="rewrite_needs_new_experience")
        target=answer[0];root=("A",values(f),values(a))
        need(L.norm(root)==values(target)==Referee(5000000).run(root),"failed closed computation")
        trail=[[test_law(j),list(d),V.J(k)]for j,d,k in steps]
        if y is not None:need(target==y,"different raw return ID")
        return dict(out,status="retrievable",trace=trail,returned=target,from_rows=list(answer[1]))
    sections={};trigger=z["outcome"]["details"]
    with ZipFile(ROOT/"results"/f"FKC-094_{cohort}_{s}_reproof.zip")as f:
        for m in ("G","I","P"):
            data=f.read(f"{cohort}-replay/{s}/{m}.json")
            need(sha256(data).hexdigest()==z["replay_binding"][m]["summary"],"proof record")
            aux=json.loads(data)
            scores=Counter();records=[];gap={x["row"]:x["gap"]for x in trigger[m]["trials"]}
            for e in aux["selection"]["execution"]:
                observation=e["status"]
                if observation not in ("COUNTEREXAMPLE","AGREEMENT"):continue
                i=e["row"];test=serve(e)
                scores["total_"+observation]+=1
                if gap[i]:scores["gap_"+observation]+=1
                if test["status"]=="retrievable":
                    scores["retrievable_"+observation]+=1
                    if gap[i]:scores["retrievable_gap_"+observation]+=1
                records.append({"q":e["plan"]["proposal"],"row":i,"period":e["period"],
                                "trial":observation,"gap":gap[i],"existing":test})
            implicated=[]
            by={item["row"]:item for item in records}
            for item in trigger[m]["formations"]:
                if not item["principal"]:continue
                rows=[x["row"]for x in item["observations"]]
                was=[r for r in rows if by[r]["existing"]["status"]=="retrievable"]
                implicated.append({"law":item["key"],"supporting_rows":rows,"retrievable_rows":was})
                scores["principal"]+=1
                if was:scores["prior_route_to_principal_rows"]+=1
            sections[m]={"counts":dict(scores),"trials":records,"principal":implicated}
    return {"seed":s,"arms":sections}


def run(c):
    begin=process_time();start=perf_counter()
    v=json.loads((ROOT/"results"/(c+"_verification.json")).read_bytes())
    need(v["status"]=="PASSED" and v["complete"],"incomplete")
    p=plan_for(c);groups=[inspect(p,q)for q in v["lineages"]]
    summary={}
    for m in ("G","I","P"):
        total=Counter()
        for q in groups:total.update(q["arms"][m]["counts"])
        summary[m]=dict(total)
    rec={"cohort":c,"prestudy":p["boundary"],"scope":"EXPLORATORY. Only cached prior operand expressions + active rules and cached prior answers. Evidence for latent access is not autonomous behavior.",
         "counts":summary,"histories":groups,"cpu_s":process_time()-begin,"wall_s":perf_counter()-start,
         "peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}
    path=ROOT/"retrospective"/(c+"_alternatives.json")
    if path.exists():need(json.loads(path.read_bytes())["histories"]==groups,"trace disagreement")
    else:put_atomic(path,blob(rec)+b"\n")
    print(c,summary,rec["cpu_s"])
if __name__=="__main__":run(sys.argv[1])
