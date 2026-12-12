"""A representation lemma for the fixed consumer schema, checked against the old table only."""
from collections import Counter
from itertools import product
import json
from fkc045 import verify as V
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import Algebra,X
from fkc081.access import Assay
from fkc082.future import sealed_bank
from fkc082.run import plan_for
from fkc082.source import ROOT,operational
from .consumer import match,Y
from .vocabulary import ROLES


def test(p,r,z):
    need(r["seed"]==z["seed"] and z["resolved"]+len(z["unresolved"])==z["names_and_pairs"],"inventory")
    named=z["old_vocabulary"];all_names=set(range(named))
    need(z["names_and_pairs"]==named*(named+1) and all(type(k) is list for k in z["unresolved"]),"unresolved singleton")
    a=z["roles"]["projection"];d=z["roles"]["consumer"]
    need(a["pair"] and d["pair"],"missing closed representatives")
    cp,h=operational(p,r["seed"]);before=cp["final_checkpoint"]
    refs=Assay(r,before,Algebra(p,before,before))
    singles=[i for i in all_names if refs.form(i)==ROLES["consumer"]]
    need(singles==d["named"] and all(refs.form(i) is not None for i in all_names),"basis ambiguity")
    A=V.T(a["pair"][0]);D=V.T(d["pair"][0])
    samples=[]
    for g in [D]+singles:
        l=(X,(A,Y));q=((g,X),Y);k=V.key(l,q)
        need(refs.form(A)==ROLES["projection"] and refs.form(g)==ROLES["consumer"] and refs.valid(k)
             and V.size(l)==7 and V.size(q)==(5 if type(g) is int else 7),"invalid representative")
        samples.append({"word":k,"sizes":[V.size(l),V.size(q)]})
    active={};balanced=set();old=0
    for k in r["online"]:
        l,b=V.parse_key(k)
        need(V.size(l)>V.size(b),"weak orientation in online snapshot")
        if match(k):
            A0,D0=match(k)
            need(V.size(A0)==3 and D0 in singles and refs.form(A0)==ROLES["projection"],"different realized template")
            active[k]=r["origins"][k]
    for k in r["balanced"]:
        a1,a2=V.parse_key(k)
        for l,b in [(a1,a2),(a2,a1)]:
            left,right,_=V.norm_law(l,b)
            form=match(V.key(left,right))
            if form and all(V.size(y)==3 for y in form) and refs.form(form[0])==ROLES["projection"] and refs.form(form[1])==ROLES["consumer"]:
                balanced.add(k)
    aset=set(map(V.T,a["pair"]))
    need(all(match(k)[0] in aset for k in active),"missed pair")
    return {"seed":r["seed"],"named_consumers":singles,"min_nodes":1 if singles else 3,
            "K_pair_lower_bound":len(aset),"consumer_pair_lower_bound":len(d["pair"]),"unresolved_pairs":len(z["unresolved"]),
            "all_old_online_strict":len(r["online"]),"examples":samples,"active_template":active,
            "active_distinct_A":len(set(match(k)[0] for k in active)),"balanced_pair_forms":sorted(balanced)}


if __name__=="__main__":
    p=plan_for("confirmatory");bank=sealed_bank(p)
    earlier=json.loads((ROOT/"retrospective/vocabulary.json").read_bytes());out=[]
    for r,z in zip(bank["results"],earlier,strict=True):
        item=test(p,r,z);out.append(item)
        print(r["seed"],item["min_nodes"],item["active_distinct_A"],len(item["balanced_pair_forms"]),item["examples"][:1],flush=True)
    write(ROOT/"retrospective/threshold.json",out)
