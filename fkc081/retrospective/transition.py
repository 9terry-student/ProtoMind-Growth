"""Selected 54139 follow-up: loss of explicit special cases need not mean loss of ability."""
from collections import Counter
from zipfile import ZipFile
import json
from fkc045 import verify as V
from fkc053.verify import need,raw
from fkc058.run import write
from fkc077.space import X,Algebra
from fkc081.access import Assay,exact
from fkc081.checks import Search
from fkc081.index import read
from fkc081.future import sealed_bank
from fkc081.run import plan_for
from fkc081.source import ROOT,member,operational
Y=("V",1)
A=(35,19);B=(7,19);C=(12,0)
G=V.key(((A,X),Y),X)
H=V.key(((B,X),Y),X)
F=V.key((X,(B,Y)),((33,X),Y))
T=V.key(((B,X),(0,Y)),X)
J=V.key((C,X),(B,X))


def examine():
    p=plan_for("confirmatory");s=p["diagnostic_seed"];base=ROOT/"results"
    r,=(x for x in sealed_bank(p)["results"] if x["seed"]==s)
    q,=(x for x in json.loads((base/"confirmatory_verification.json").read_bytes())["lineages"] if x["seed"]==s)
    archive,=(z for z in json.loads((base/"confirmatory_archive_receipts.json").read_bytes()) if z["seeds"]==[s])
    with ZipFile(base/archive["name"]) as z:
        tr,_=member(z,archive,f"{s}/shared-P324.trace.json.gz")
        cp,_=member(z,archive,f"{s}/shared-P324.checkpoint.json.gz")
    start,h=operational(p,s)
    need(cp["state_digest"]==tr["state_digest"]==q["end_state_digest"] and h==q["initial_checkpoint_sha256"],"wrong state")
    before=start["final_checkpoint"];after=cp["final_checkpoint"];log=tr["relations"]["324"];cy=tr["audit"]["324"]["cycle"]
    f=q["future"];watch=f["watch"];bal=set(map(raw,after["online_theory"]["active_bal"]));old=set(r["online"])
    current=set(map(raw,after["online_law_snapshot"]["laws"]));ind=Search(r["online"]);post=Search(sorted(current))
    a=Assay(r,after,Algebra(p,before,after));idx=read(p,s);history=idx["proofs"].keys()|idx["extra_observations"].keys()
    need({G,F}<=old and {G,F,H,T}<=current and J in bal and not {J,H,T}&history,"inventory")
    e={i+1:v for i,v in enumerate(log["events"])}
    cases={};stats=Counter()
    for k,item in watch.items():
        if item["role"]!="specific":continue
        u,v=V.parse_key(k);z=u[1]
        need(u==((A,X),z) and v==X and not V.tvars(z) and k in old and k in cy["expansion_input_keys"] and
             all(k not in cy[box] for box in ["revision_input_keys","active_out_keys","dormant_out_keys"]) and k not in current,"loss scope")
        earlier=a.old.step(u);later=a.present.step(u)
        need((exact(earlier,k,X) or exact(earlier,G,X)) and exact(later,G,X),"priority outcome")
        need((G,0,(),X) in ind.reductions(u) and (G,0,(),X) in post.reductions(u) and a.valid(k),"not a general specialization")
        records=[w["position"] for w in item["slots"] if w["lane"]=="expand" and w["inherited"]]
        for j in records:
            need(e[j]["parents"]==[F,k] and e[j]["child"]==V.key((((33,A),X),z),(B,X)),"not a sibling expansion")
        label="case" if earlier["key"]==k else "general"
        stats[label+"_old_priority"]+=1;stats[label+"_expansions"]+=len(records)
        cases[k]={"op":V.J(z),"before":earlier,"after":later,"actual_expansions":records}
    need(len(cases)==19 and watch[G]["role"]=="general","family coverage")
    selected=[]
    def certify(expansion,revision,common,left,right,two,one,site,intermediates,final):
        e1=e[expansion];e2=e[revision];d=e1["child"]
        need(e1["lane"]=="expand" and e1["source"]=="crit_pair" and e2["lane"]=="revision" and e2["child"]==final
             and e1["parents"]==[two,one] and e2["parents"][0]==d and len(intermediates)==len(e2["parents"])-1,"ordered slots")
        need(V.parse_key(d) in ((left,right),(right,left)),"unverified expanded equation")
        # Event 35 is root against root: the first recorded premise yields the left branch.
        rec=([(common,two,site,left),(common,one,(),right)] if site==() else
             [(common,one,(),left),(common,two,site,right)]);term=right
        for (loc,x),k in zip(intermediates,e2["parents"][1:],strict=True):
            rec.append((term,k,loc,x));term=x
        need(V.parse_key(final) in ((left,term),(term,left)) and left!=term,"wrong endpoints")
        paths=[];form=a.form(common);need(form is not None and a.valid(d) and a.valid(final),"unknown result")
        for src,k,loc,dst in rec:
            need(k in old and (k,0,loc,dst) in ind.reductions(src) and (k,0,loc,dst) in set(a.old.moves(src))
                 and a.valid(k) and a.form(src)==a.form(dst)==form,"invalid earlier proof")
            paths.append({"from":V.J(src),"rule":k,"first":r["origins"][k],"site":loc,"to":V.J(dst),"retained":k in current})
        states=[{"term":V.J(t),"before":a.old.step(t),"after":a.present.step(t)} for t in (left,term)]
        need(all((z["before"] is None)==(not ind.reductions(t)) and (z["after"] is None)==(not post.reductions(t))
                 for t,z in zip((left,term),states,strict=True)),"incorrect terminality")
        selected.append({"expansion":[expansion,e1],"revision":[revision,e2],"common_normal_form":form,
                         "paths":paths,"endpoints":states,"all_old_steps_preserved":all(z["retained"] for z in paths)})
    certify(425,566,((A,(B,X)),Y),(B,X),(((33,A),X),Y),F,G,(0,),
            [((0,0),(((8,33),X),Y)),((),(C,X))],J)
    certify(35,610,((32,Y),(B,X)),((B,X),Y),((33,(32,Y)),X),
            V.key(((32,X),Y),(Y,X)),F,(),[((0,),((0,20),X)),((),X)],H)
    certify(290,727,((17,(16,(B,X))),Y),((B,X),(0,Y)),((17,((33,16),X)),Y),
            V.key((16,(B,X)),((33,16),X)),V.key(((17,(16,X)),Y),(X,(0,Y))),(0,1),
            [((0,),((A,X),Y)),((),X)],T)
    return {"seed":s,"earlier_general":G,"new_general":H,"new_specific":T,"new_balance":J,
            "old_cases":cases,"priority_counts":dict(stats),"proofs":selected}


if __name__=="__main__":
    out=examine();write(ROOT/"retrospective/transition.json",out);print(out["priority_counts"])
    for q in out["proofs"]:print(q["revision"][0],q["all_old_steps_preserved"],q["endpoints"])
