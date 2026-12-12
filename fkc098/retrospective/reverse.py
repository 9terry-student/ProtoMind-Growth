"""Supplemental prior proof and a representation limit, not a prospective vote."""
from collections import Counter
from pathlib import Path
from resource import RUSAGE_SELF,getrusage
from time import process_time,perf_counter
from hashlib import sha256
import json,sys
from fkc045 import verify as V
from fkc046.run import blob
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc098.archive import put_atomic,read
from fkc098.source import plan_for,ROOT
from fkc098.retrospective.function_of_knowledge import beta,label,place
from fkc098.retrospective.values import Observations

SEED=92143
KEY="((4,30),(19,v0))==(19,(30,(30,v0)))"

def justify(view):
    cp=view.cp;ids=cp["online_theory"]["teids"];tools=L.tool_terms(cp,ids)
    pages=cp["joint_review"]["pages"]
    held=pages[136//4-1]["held"]
    rules={k:V.parse_key(k)for k in held[1]}
    def normal(k):
        x,y=[beta(L.lower(z,tools))for z in L.parse_eq(k)]
        need(x==y,"not equivalent")
        return x
    def event(t,no):
        p=pages[t//4-1];need(p["period"]==t,"wrong period")
        return p["receipts"][no]
    goal=normal(KEY);left,right=V.parse_key(KEY)
    paths=[]
    for position in ((4,43),(128,1190)):
        trace=[];z=left;explain=[]
        for where,path,d in ((position,[0],"bwd"),((32,17),[],"fwd"),((64,29),[1],"fwd"),((64,29),[],"fwd")):
            k=event(*where)["child"]
            normal(k);need(k in rules,"not previously balanced")
            a,b=rules[k]
            step=dict(rule_lhs=V.J(a),rule_rhs=V.J(b),path=path,direction=d)
            z=V.apply_step(z,step);need(z is not None,"not an application")
            trace.append(dict(**step,to=V.J(z)))
            explain.append({"receipt":where,"law":k})
        output,status=V.replay(left,trace,{},rules)
        need(z==right==output,"not an earlier proof")
        paths.append(dict(chronology=explain,steps=trace))
    receipt=event(140,32)
    need(receipt["child"]==KEY and not receipt["parents"] and receipt["lane"]=="extract","not an extraction")
    rows=[];cap=cp["config"]["limits"]["max_arity"];need(cap==6,"unexpected budget")
    def apply(t):
        if type(t)is int:return tools[t]
        return ("A",apply(t[0]),apply(t[1]))
    for p in (137,138,139):
        pg=view.page[p]
        for j in range(2):
            q,r=pg["plans"][j],pg["plans"][j+2]
            need(q["ground"]==r["ground"]and q["proposal"]==r["proposal"]==KEY,"trial pairing")
            raw=[view.lookup[tuple(v["pair"])]for v in (q,r)]
            a,b=map(lambda v:beta(apply(v)),q["ground"])
            need(a==b,"a failed relation")
            key=label(a);v=view.ids.get(digest(key))
            for (i,y),trial in zip(raw,[pg["trials"][j],pg["trials"][j+2]]):
                need(trial["before"]<=i<trial["after"],"different observation")
                if y is None:need(trial["status"]=="NO_RESULT" and v is None and key[0]>cap,"not missing")
                else:need(y==v and view.verify(i)=="CHECKED" and a==view.close(y),"result mismatch")
            rows.append(dict(period=p,binding=q["assignment"][0],rows=raw,normal=key,
                             above_arity_cap=key[0]>cap,not_in_bank_by_end=v is None))
    need(len(rows)==6 and len([r for r in rows if r["above_arity_cap"]])==1,"different scope")
    valid=[x["binding"]for x in rows if x["rows"][0][1]is not None]
    old=[];supports=[]
    for role,terms in receipt["typed"]["threshold_roles"]:
        k,=terms
        a,b=V.parse_key(k);env={}
        need(V.match(left,a,env) and V.match(right,b,env) and role=="shared_abs","not a support")
        m=env[0];supports.append(m)
        if m not in valid:old.append(m)
    need(len(old)==1 and sorted(supports)==sorted(old+valid),"different premise attribution")
    return dict(hypothesis=KEY,cut=136,earlier_proof=paths,actual_held_status={q:[i for i,g in
               enumerate(pages[q//4-1]["held"])if KEY in g]for q in [136,140,144]},
               ordinary_receipt=receipt,existing_support=old,new_support=valid,
               probes=rows,callable_id=view.ids.get(digest(label(beta(("L",place(goal)))))),
               max_arity=cap,scope="The proof reverses a balanced equation, unlike the locked gate. The arity bound is sufficient to prevent representation, not an attributed row-level stop code. NO_RESULT is unchanged.")

def run(home):
    start=process_time();clock=perf_counter();p=plan_for("confirmatory")
    docs,binding=read(p,home,SEED)
    output=justify(Observations(p,docs["P"]))
    return dict(seed=SEED,binding=binding,details=output,
                costs=dict(cpu_s=process_time()-start,wall_s=perf_counter()-clock,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss))

if __name__=="__main__":
    h=run(Path(sys.argv[1]))
    put_atomic(ROOT/"retrospective"/"prior_92143.json",blob(h)+b"\n")
    print(h["seed"],h["details"]["actual_held_status"],[r for r in h["details"]["probes"]if r["above_arity_cap"]],h["costs"])
