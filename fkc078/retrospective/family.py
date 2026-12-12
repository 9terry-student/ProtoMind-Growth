"""Why did the older partners recur without the six tracked returns? Exploratory, no second run."""
from itertools import combinations
import json
from zipfile import ZipFile
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc065.ground import Ledger
from fkc077.space import X,Algebra
from fkc077.retrospective.splits import enter,reverse
from fkc077.retrospective.transport import authenticate
from fkc078.source import ROOT,member,operational
from fkc078.choice import get
from fkc078.run import plan_for
from fkc078 import index


def example():
    s=54139;p=plan_for("confirmatory");t=p["periods"];b=p["boundary"];j=str(t);f=ROOT/"results"
    base,_=operational(p,s);prior=index.read(p,s)
    rec,=(r for r in json.loads((f/"confirmatory_verification.json").read_bytes())["lineages"] if r["seed"]==s)
    receipt,=(r for r in json.loads((f/"confirmatory_archive_receipts.json").read_bytes()) if r["seeds"]==[s])
    with ZipFile(f/receipt["name"]) as z:
        cp,_=member(z,receipt,f"{s}/shared-P{t}.checkpoint.json.gz")
        tr,h=member(z,receipt,f"{s}/shared-P{t}.trace.json.gz")
    need(tr["state_digest"]==rec["end_state_digest"]==cp["state_digest"],"different source")
    origin=base["final_checkpoint"];world=cp["final_checkpoint"];a=Algebra(p,origin,world)
    d,e,r=(33,X),(1,(16,X)),((16,X),19);q=V.key(enter(d,r),X);rows=tr["relations"][j]["events"]
    present=tr["audit"][j]["cycle"]
    (m,z),=((i,ev) for i,ev in enumerate(rows,1) if ev["child"]==q)
    need(z["lane"]=="extract" and z["source"]=="shared_abs" and q not in prior["proofs"] and q not in prior["extra_observations"]
         and q in present["expansion_input_keys"] and q not in present["carried_in_keys"],"not newly extracted")
    lr=Ledger({b:origin,t:world},[b,t]);support=[]
    for tree,i in z["typed"]["witness_sample"]:
        need(V.T(tree)==enter(enter(d,r),i),"wrong support")
        uses=[]
        def lookup(t0):
            if type(t0) is int:return lr.tools[t0]
            u,v=map(lookup,t0);row,ans=lr.pairs[u,v]
            need(ans is not None,"failed example");uses.append([row,u,v,ans]);return ans
        need(lookup(V.T(tree))==lr.tools[i],"failed support")
        outer=uses[-1][0];per=next((int(n) for n,k in tr["law_provenance"]["periods"].items() if k["app"][0]<=outer<k["app"][1]),None)
        support.append([i,outer,per])
    ps=[enter(z,d) for z in (e,r)]
    for ee in (e,r):need(reverse(a,d,ee)[0]=="PROPER","not proper")
    for u in ps:
        for v in ps:need(a.symbol(enter(u,v))==a.symbol(u) is not None,"invalid absorption")
    def different(x,y):
        for i in a.order:
            u,v=a.probe(x,i),a.probe(y,i)
            if u is not None and v is not None and u!=v:return [i,digest(u),digest(v)]
        return None
    matched=[];original=[];later=[]
    for target in get(p,s)["ordered_targets"]:
        old=target["old_key"];a1=target["key"];first=V.parse_key(a1)[0]
        (pos,ev),=((i,w) for i,w in enumerate(rows,1) if w["parents"]==[q,old] and w["lane"]=="expand")
        k=ev["child"];second=V.parse_key(k)[0]
        need(ev["source"]=="crit_pair" and old in present["carried_in_keys"],"not a carried transport")
        site,value=authenticate(a,k,old,d,r)
        matched.append({"ordinal_P308":target["ordinal"],"role_P312":pos,"partner":old,"later":k,"active_after":k in present["active_out_keys"],
                        "older_key":k in prior["proofs"] or k in prior["extra_observations"],"path":site,
                        "hash":value,"contrast":different(first,second)})
        original.append(first);later.append(second)
    distinct={f"{l}:{u}":different((original+later)[l],(original+later)[u]) for l,u in combinations(range(8),2)}
    return {"status":"POST_HOC_OLD_PARTNER_RECURRENCE","seed":s,"trace":h,"key":q,"event":m,"examples":support,
            "active_after":q in present["active_out_keys"],"E1":a.symbol(e),"E2":a.symbol(r),"encoder_difference":different(e,r),
            "projection_difference":different(*ps),"both_products_equal_outer":True,"matches":matched,"pair_distinctions":distinct}


if __name__=="__main__":
    z=example();write(ROOT/"retrospective"/"family.json",z)
    print(z["examples"],z["active_after"],z["E2"],z["encoder_difference"],z["projection_difference"])
    print(sum(bool(v) for v in z["pair_distinctions"].values()),[(v["ordinal_P308"],v["role_P312"],v["older_key"],v["active_after"]) for v in z["matches"]])
