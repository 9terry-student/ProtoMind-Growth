"""Post-lock positive witness reconstruction. No unscreened rows are accessed or added."""
from collections import Counter
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc058.run import write
from fkc070.bank import closed_values,closed_receipt
from fkc075.retrospective.lazy_sk import Machine
from fkc076.evidence import actual
from fkc076.future import sealed_bank
from fkc076.run import plan_for
from fkc076.source import ROOT,operational


def explain():
    p=plan_for("confirmatory");a=sealed_bank(p);rows=a["result"]["candidates"]
    origin,h=operational(p,p["focus"]);cp=origin["final_checkpoint"];ld=actual(cp,p["boundary"])
    closed=closed_values(cp);decoder=Machine(cp,[1]);cases=[];sources=Counter()
    for r in rows:
        if r["status"]!="ALTERNATIVE":continue
        alt=r["without_G"]
        need(alt["law"]=="base_S" and alt["side"]==0,"different registered alternative")
        f,y,pred=r["target"];u,v,w=(alt["witness"][str(i)] for i in range(3))
        need(w==y and (f,y) not in ld.pairs,"different target pair")
        evidence=[]
        def edge(a,b):
            k,q=ld.pairs[a,b]
            need(q is not None,"missing support for founding S")
            evidence.append(closed_receipt(ld,k,closed))
            return q
        need(edge(edge(1,u),v)==f and edge(edge(u,w),edge(v,w))==pred,"S-root explanation failed")
        X,Y,Z=("V",0),("V",1),("V",2)
        p1=decoder.normal((((0,X),Y),Z),{0:u,1:v,2:w})
        p2=decoder.normal(((X,Z),(Y,Z)),{0:u,1:v,2:w})
        need(p1==p2==closed(pred) and digest(p1)==r["calculation"]["result_digests"][0],"alternate S semantics")
        pair=(u,v);sources[pair]+=1
        cases.append({"ordinal":r["ordinal"],"root":r["target"],"S_u_v_w":[u,v,w],
                      "positive_rows_in_evaluation_order":evidence,"normal_form_sha256":digest(p1),
                      "learned_proof_support_rows_also_used":sorted({q[0] for q in evidence}&{q[0] for q in r["calculation"]["support"]})})
    return {"status":"POSTLOCK_WITNESS_ONLY","basis":"S","receipt_set":"P300 only","source_sha256":h,
            "bank_digest":a["result_digest"],"S_partial_applications":[[*x,n] for x,n in sorted(sources.items())],
            "cases":cases}


if __name__=="__main__":
    q=explain();write(ROOT/"retrospective"/"alternative.json",q)
    print(q["S_partial_applications"],len(q["cases"]),q["cases"][0],flush=True)
