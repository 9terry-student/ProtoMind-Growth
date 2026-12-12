"""Post hoc diagnosis of two pre-registered effects. No constructor calls or learner edits."""
import inspect
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need,raw
from fkc058.run import write
from fkc077.space import X,Algebra
from fkc077.retrospective.splits import enter
from fkc078 import index
from fkc078.run import plan_for
from fkc078.choice import get,old_input
from fkc078.source import ROOT
from protomind_core.core import ProtoMindCore

Y=("V",1)


def case(c,s):
    p=plan_for(c);cfg=get(p,s);j=str(p["boundary"]);cp,tr,h=old_input(p,s)
    a=Algebra(p,cp,cp);earlier=index.read(p,s)["proofs"]
    obs=tr["constructor_inputs_exact"][j];cy=tr["audit"][j]["cycle"];kw=obs["kw"]
    processed={"==".join(q) for q in (kw["delta_processed_keys"] or [])}
    entries={raw(e):[group,i] for group in ("red","bal") for i,e in enumerate(obs[group])}
    f=inspect.signature(ProtoMindCore.expand_equational_knowledge).parameters
    lim={t:kw.get(t,f[t].default) for t in ("crit_pair_max_lhs_size","crit_pair_max_out_size","max_rounds")}
    def describe(k):
        l,r=V.parse_key(k)
        return {"key":k,"proof":earlier.get(k),"size":[V.size(l),V.size(r)],
                "held":entries.get(k),"processed":k in processed,"carried":k in cy["carried_in_keys"],
                "active_after":k in cy["active_out_keys"],"fits_critical_left":V.size(l)<=lim["crit_pair_max_lhs_size"]}
    target=cfg["ordered_targets"][0];x=target["new_key"];o=target["old_key"]
    report={"seed":s,"trace":h,"limits":lim,"delta_on":kw["delta_processed_keys"] is not None,
            "current":describe(x),"prior":describe(o)}
    if s==54113:
        k="((4,(1,18)),(18,v0))==((8,(1,18)),v0)"
        p1,p2=V.parse_key(k);n1,n2=V.parse_key(x);old1,old2=V.parse_key(o)
        need(p1[1]==n1[1]==(18,X) and p2[1]==n2[1]==X and old1==(18,(n1[0],X)),"wrong split")
        v=[a.symbol(q) for q in (p1,p2,n1,n2)];need(None not in v and len(set(v))==1,"different operation")
        # Q(F x)=J'(x), F(G x)=H(x) gives Q(H x)=J'(G x), even if never returned in the deletion.
        alt=((p1[0],old2),enter(p2,old1[1]));u=[a.symbol(q) for q in alt]
        need(u[0] is not None and u[0]==u[1] and digest(u[0])==target["meaning"],"not an alternate path")
        diff=[]
        for i in a.order:
            m,n=[a.probe((r,X),i) for r in (p1[0],n1[0])]
            if m is not None and n is not None and m!=n:
                diff=[i,digest(m),digest(n)];break
        report.update(other=describe(k),all_four_open_forms=v[0],old_outer_and_current_outer_distinction=diff,
                      old_outer=a.symbol(p1[0]),current_outer=a.symbol(n1[0]),consequence_only=V.key(*alt),
                      consequence_sizes=[V.size(t) for t in alt],consequence_target=target["ordinal"])
    else:
        W=("L",("L",("A",("A",("B",1),("B",0)),("B",0))))
        ids=[i for i,u in enumerate(a.values[:a.k]) if u==W]
        candidates=[V.key(((X,Y),Y),((t,X),Y)) for t in ids]
        generic=[]
        for k in earlier:
            if not k.startswith("((v0,v1),v1)==") and not k.endswith("==((v0,v1),v1)"):continue
            generic.append(describe(k))
        report.update(W_local_ids=ids,W_laws=[describe(k) for k in candidates],duplicate_lhs=generic)
        y,w=V.parse_key(o);need(y[1]==X and y[0][1]==X,"unexpected older partner")
        equivalents=[i for i in ids if a.symbol(((i,y[0][0]),X))==a.symbol(w)]
        report.update(duplicate_applied_to_D_equals_old_rhs=equivalents)
    return report


if __name__=="__main__":
    z=[case(c,s) for c,s in (("pilot",54001),("confirmatory",54113),("confirmatory",54139))]
    write(ROOT/"retrospective"/"access.json",z)
    for r in z:
        print(r["seed"],r["limits"],r.get("W_laws"),r.get("other"),len(r.get("duplicate_lhs",[])))
        print(r["delta_on"],r["prior"]["processed"],r["current"]["processed"],r.get("consequence_only"))
