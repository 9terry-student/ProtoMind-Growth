"""Post hoc: one actual development path, plus an exact algebraic derivation from the cited premises."""
import json
from zipfile import ZipFile
from fkc045 import verify as V
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import X,Algebra
from fkc086.source import ROOT,member,operational
from fkc086.run import plan_for
from fkc086.index import read


def trace():
    d=ROOT/"results";p=plan_for("confirmatory");seed=54133
    receipts=json.loads((d/"confirmatory_archive_receipts.json").read_bytes())
    receipt,=(q for q in receipts if q["seeds"]==[seed])
    with ZipFile(d/receipt["name"]) as z:tr,h0=member(z,receipt,"54133/shared-P344.trace.json.gz")
    doc=json.loads((d/"confirmatory_verification.json").read_bytes())
    row,=(r for r in doc["lineages"] if r["seed"]==seed)
    need(doc["complete"] and row["future"]["scores"]["H2"] and tr["state_digest"]==row["end_state_digest"],"wrong continuation")
    old=read(p,seed);start=operational(p,seed)[0]["final_checkpoint"];a=Algebra(p,start,start)
    steps=tr["relations"]["344"]["events"];cycle=tr["audit"]["344"]["cycle"]
    actual=[steps[k-1] for k in (25,50,70)]
    earlier="(v0,(8,(32,v1)))==((9,v0),v1)";older="((9,6),v0)==v0"
    for k,t in ((earlier,76),(older,72)):
        need(old["proofs"][k][0]==t and k in cycle["carried_in_keys"] and k in cycle["expansion_input_keys"],"not carried")
    def h(t):return (8,(32,t))
    def L(t):return (11,(1,t))
    def F(t):return L((32,t))
    def Y(t):return L(((9,32),t))
    fresh=V.key(F(X),(6,X));pair=V.key(Y(X),(6,h(X)));final=V.key(Y(X),X)
    need(all(k not in old["proofs"] and k not in old["extra_observations"] for k in [fresh,pair,final]),"not fresh")
    need([(t["lane"],t["child"],t["parents"]) for t in actual]==
         [("extract",fresh,[]),("expand",pair,[earlier,fresh]),("revision",final,[pair,earlier,older])],"wrong ordered proof")
    cases=row["future"]["trial"]["report"]["tests"]
    need(len(cases)==2 and all(z["keys"][3]==final and z["unused_in_all_previous"] for z in cases),"not these switches")
    support=actual[0]["typed"]["witness_sample"]
    need(len(support)==2 and [V.key(V.T(l),V.T(r)) for l,r in support]==
         [V.key(F(t),(6,t)) for t in (35,(16,28))],"not the registered abstraction")
    # Independently derive Y(x) = x via equalities, not by reading the final simplification.
    chain=[Y(X),F(h(X)),(6,h(X)),((9,6),X),X]
    need(all(a.symbol(t)==a.symbol(X) for t in chain),"different meaning")
    need(all(a.symbol(V.T(l))==a.symbol(V.T(r)) is not None for l,r in support),"ground support")
    return {"seed":seed,"trace_sha256":h0,"earlier":[[k,old["proofs"][k]] for k in [earlier,older]],
            "P344":[[j,r] for j,r in zip([25,50,70],actual)],"demonstration":[V.J(t) for t in chain],
            "reason_order":[earlier,fresh,earlier,older],"tests":[z["forms"] for z in cases],"checks":dict(a.stats)}


if __name__=="__main__":
    q=trace();d=ROOT/"results"/"posthoc_path.json";need(not d.exists(),"already recorded");write(d,q)
    print(q["seed"],q["demonstration"],q["checks"])
