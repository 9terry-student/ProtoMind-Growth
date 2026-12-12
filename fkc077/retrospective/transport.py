"""Post-lock literal overlap analysis; the two worlds never exchange terms or learned data."""
from collections import Counter
import json
from zipfile import ZipFile
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc065.ground import Ledger
from fkc077 import index
from fkc077.run import plan_for
from fkc077.source import ROOT,member,operational
from fkc077.space import Algebra,X
from .splits import enter,reverse


def locations(t,decoder):
    if t==decoder:yield ()
    if V.is_app(t):
        for j,k in enumerate(t):
            for path in locations(k,decoder):yield (j,)+path


def overlap(t,decoder,encoder,path):
    if not path:
        need(t==decoder and enter(t,encoder)==enter(decoder,encoder),"not the cancellation site")
        return X
    i=path[0];a=[enter(z,encoder) for z in t];a[i]=overlap(t[i],decoder,encoder,path[1:])
    return tuple(a)


def authenticate(a,child,mate,d,e):
    pair=V.parse_key(mate);goal=V.parse_key(child);paths=[]
    for i,t in enumerate(pair):
        for path in locations(t,d):
            out=list(enter(z,e) for z in pair);out[i]=overlap(t,d,e,path)
            if goal==tuple(out) or goal==tuple(out[::-1]):
                paths.append([i,list(path),goal==tuple(out[::-1])])
    need(paths and all(V.tvars(k)=={0} for k in pair),"child not the asserted one-site transport")
    v=[a.symbol(enter(t,e)) for t in pair]+[a.symbol(t) for t in goal]
    need(None not in v and len(set(v))==1,"transport semantic discrepancy")
    return paths,digest(v[0])


def evidence(c,s,d,e):
    p=plan_for(c);b=p["boundary"];t=p["periods"];j=str(t);f=ROOT/"results"
    verify=json.loads((f/f"{c}_verification.json").read_bytes())
    r,=(r for r in verify["lineages"] if r["seed"]==s);origin=operational(p,s)[0]["final_checkpoint"]
    seals,=(q for q in json.loads((f/f"{c}_archive_receipts.json").read_bytes()) if q["seeds"]==[s])
    with ZipFile(f/seals["name"]) as z:
        cp,_=member(z,seals,f"{s}/shared-P{t}.checkpoint.json.gz")
        tr,h=member(z,seals,f"{s}/shared-P{t}.trace.json.gz")
    need(r["end_state_digest"]==tr["state_digest"]==cp["state_digest"],"mixed results")
    cp=cp["final_checkpoint"];ld=Ledger({b:origin,t:cp},[b,t]);a=Algebra(p,origin,cp);q=r["detached"]
    k=V.key(enter(d,e),X);prior=index.read(p,s)
    need(k not in prior["proofs"] and k not in prior["extra_observations"],"not a first observation")
    (event,anchor),=((i,v) for i,v in enumerate(tr["relations"][j]["events"],1) if v["child"]==k)
    cycle=tr["audit"][j]["cycle"]
    need(k in cycle["active_out_keys"] and k in cycle["expansion_input_keys"] and k not in cycle["carried_in_keys"]
         and anchor["source"]=="shared_abs" and anchor["lane"]=="extract","not the actual new cancellation")
    terms=anchor["typed"]["witness_sample"];scope=tr["law_provenance"];support=[]
    need(anchor["typed"]["support"]==len(terms)==2,"not the observed threshold")
    for tree,i in terms:
        need(V.T(tree)==enter(enter(d,e),i),"other application")
        eid=ld.tools[i];rows=[]
        def read(t0):
            if type(t0) is int:return ld.tools[t0]
            fi=read(t0[0]);ai=read(t0[1]);row,out=ld.pairs[fi,ai]
            need(out is not None,"unsuccessful application");rows.append([row,fi,ai,out]);return out
        need(read(V.T(tree))==eid and a.probe(enter(d,e),i)==a.values[i],"bad support result")
        outer=rows[-1]
        period=next((int(n) for n,v in scope["periods"].items() if v["app"][0]<=outer[0]<v["app"][1]),None)
        feedback=any((v["fi"],v["ai"])==tuple(outer[1:3]) for rs in scope["feedback"].values() for v in rs) if period else None
        support.append({"input_tool":i,"rows":rows,"new_period_if_any":period,"successful_feedback_if_new":feedback})
    need(sum(q["new_period_if_any"] is not None for q in support)==1,"unexpected timing")
    label,diff=reverse(a,d,e);need(label=="PROPER","not a proper split")
    selected={u["ordinal"]:u for u in q["selected"] if u["assessment"]["status"]=="SEPARATED"}
    out=[];all_use=[]
    for z in q["screen"]:
        if k not in z["ordered_parents"]:continue
        all_use.append(z)
        if z["ordinal"] not in selected:continue
        item=selected[z["ordinal"]];mate,=(x for x in z["ordered_parents"] if x!=k)
        site,meaning=authenticate(a,z["key"],mate,d,e)
        need(meaning==digest(item["meaning"]) and z["active_at_exit"] and z["source"]=="crit_pair"
             and [v["key"] for v in z["prior_explicit_roles"]]==[mate],"changed partner")
        out.append({"ordinal":z["ordinal"],"key":z["key"],"prior_partner":mate,"earlier_role":prior["proofs"][mate],
                    "transport_sites":site,"meaning":meaning,"active_at_exit":True,
                    "input_examples":[i for i,_,_ in item["assessment"]["inputs"]],"results":item["assessment"]["outputs"]})
    forms={"D":a.symbol(d),"E":a.symbol(e),"tool_0":a.symbol(0),"tool_4":a.symbol(4),
           "reverse_on_4":a.probe(enter(e,d),4),"D_on_4":a.probe(d,4)}
    need(None not in forms.values(),"missing cross-observation form")
    return {"seed":s,"period":t,"trace":h,"anchor":k,"event":event,"cut":ld.cuts[b],"supports":support,
            "D":V.J(d),"E":V.J(e),"reverse_difference":diff,"forms":forms,"expansion_uses":len(all_use),
            "use_outcomes":dict(Counter(z["status"] for z in all_use)),"active_separated_transports":out}


if __name__=="__main__":
    pilot=evidence("pilot",54001,(28,X),((15,X),26))
    main=evidence("confirmatory",54139,(33,X),(1,(16,X)))
    a,b=(r["forms"] for r in (pilot,main))
    same={k:a[k]==b[k] for k in a}
    z={"status":"POST_HOC_NOT_IN_H1","pilot":pilot,"mature":main,"identical_open_or_ground_normal_forms":same}
    write(ROOT/"retrospective"/"transport.json",z);print(same)
    for q in (pilot,main):print(q["seed"],q["use_outcomes"],[x["ordinal"] for x in q["active_separated_transports"]])
