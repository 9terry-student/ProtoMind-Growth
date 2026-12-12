"""Descriptive only. Which family can the inherited priority rule expose?
No trajectory, prediction label, semantic solution or result is returned to a learner.
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from time import perf_counter,process_time
from resource import getrusage,RUSAGE_SELF
from pathlib import Path
from types import SimpleNamespace as View
from zipfile import ZipFile
import json,gzip,sys
from fkc045 import verify as V
from fkc053.verify import need
from fkc046.run import blob
from fkc047.observe import digest
from fkc096.source import ROOT,schedule,source
from fkc096.archive import put_atomic
from fkc096.choice_audit import priorities,flatten,work,draw,PriorEvidence,Evidence
from protomind_core.core import PersistentEndoState

def rank_probe(cp):
    t=cp["completed_periods"]+1;s=cp["config"]["seed"]
    ext=PersistentEndoState.from_dict(cp["online_endo_state"])
    names=cp["online_theory"]["teids"]
    cache={(a,b):y for a,b,y in cp["app_cache"]}
    view=View(cfg=View(**cp["config"]),actions=cp["actions"],app_cache=cache,id_pair=cp["id_pair"],
              _online_endo_state=ext,online_theory=View(teids=names),online_law_snapshot=cp["online_law_snapshot"])
    old={e["child"]for page in cp["joint_review"]["pages"] for e in page["receipts"]}
    skip=set(cp["inquiry"]["excluded"])
    seq=priorities(view,old,skip,None)
    one=Counter();allpool=Counter();near=Counter();top=Counter()
    for i,(d,n,h,k)in enumerate(seq):
        typ=ext.cand_src[k];lhs,rhs,v=ext.cand_eq[k]
        allpool[typ]+=1
        if i<384:top[typ]+=1
        if v!=1:continue
        one[typ]+=1
        if "v0"in k[1]:one["free_rhs"]+=1
        if (d,n)==(1,-2):
            near[typ]+=1;need(typ=="erase_abs"and "v0"not in k[1],"unexplained priority")
    for d,n,_,k in seq[:384]:
        need((d,n)>=(1,-2),"unknown higher tier")
    screen=PriorEvidence(view);proof=Evidence(screen)
    def menu(qs):
        choices=[];stats=Counter();visited=tried=0;held=set()
        for i,(_,n,_,k)in enumerate(qs):
            visited+=1
            x,y,v=ext.cand_eq[k]
            if v!=1:
                stats["other_arity"]+=1;continue
            key="==".join(k);terms=V.parse_key(key)
            for j in range(12):
                tried+=1
                u=next(draw(f"query/{s}/{t}/{key}/{j}",len(names)))
                ground=[V.subst(q,{0:u})for q in terms]
                cases=[work(flatten(z),view)for z in ground]
                if sorted(x[0]for x in cases)!=["cached","new"]:continue
                p=int(cases[0][0]=="cached");op=cases[p][1]
                if V.size(ground[p])>9 or tuple(op)in held:continue
                held.add(tuple(op));free="v0"in k[1]
                node={"pair":op,"ground":[V.J(a)for a in ground],"proposal":key,
                      "assignment":[u],"side":p,"prediction":cases[1-p][1]}
                kind=screen.classify(node)[0]
                if kind=="UNSETTLED":
                    if proof.general(key):kind="open_explanation"
                    elif proof.single(node):kind="one_input"
                stats[kind]+=1;stats["variable_rhs"]+=int(free)
                if free and kind=="UNSETTLED":
                    stats["live_variable_rhs"]+=1
                    if p==0:
                        earlier={};potential={}
                        for w in range(len(names)):
                            a,b=(V.subst(q,{0:w})for q in terms)
                            f,g=work(flatten(a),view),work(flatten(b),view)
                            if g[0]!="cached":continue
                            if f[0]=="cached"and f[1]==g[1]:earlier[w]=f[1]
                            if f[0]=="new" and V.size(a)<=9:potential[w]=g[1]
                        stats["two_answer_forms"]+=int(len(set(potential.values()))>=2)
                        stats["prior_agrees_different"]+=int(any(v!=node["prediction"]for v in earlier.values()))
                choices.append((key,op,kind));break
            if len(choices)>=64:break
        return dict(n=len(choices),digest=digest(choices),stats=dict(stats),visited=visited,assignments=tried)
    prior=menu(seq[:384]);tied=menu(sorted(seq,key=lambda x:x[2])[:384])
    return dict(seed=s,end=t-1,eligible=len(seq),all=dict(allpool),one=dict(one),top=dict(top),first_tier=dict(near),
                actual_order=prior,hash_order=tied)

def observed(d,c,b):
    archive=ROOT/"results"/d["proof"];seed=d["seeds"][0]
    need(sha256(archive.read_bytes()).hexdigest()==d["proof_sha256"],"changed evidence")
    out={}
    with ZipFile(archive)as z:
        report=json.loads(z.read(f"{c}-reports/{seed}.json"))
        for m in "NTU":
            raw=z.read(f"{c}-replay/{seed}/{m}.json")
            need(sha256(raw).hexdigest()==report["replay_binding"][m]["summary"],"incorrect replay")
            info=json.loads(raw);scores=Counter();stages={}
            for tick in report["outcome"]["details"][m]["trials"]:
                w=(tick["period"]+3)//4*4
                g=stages.setdefault(w,Counter())
                g["tried"]+=1
                if tick.get("strict_new_test"):
                    g["strict"]+=1;g[tick["status"]]+=1
                    if tick.get("redirected"):g["redirected"]+=1
            for entry in info["selection"]["menus"]:
                scores["shown"]+=len(entry["displayed"])
                scores["variable_rhs"]+=sum("v0"in x.split("==")[1] for x in entry["displayed"])
                scores["not_one_variable"]+=entry["search"]["other_arities"]
                scores["sealed_objections"]+=len(entry["objections"])
                scores["candidate_visits"]+=entry["search"]["visited"]
                for x in entry["options"]:
                    if x["index"]not in entry["policy"][m]:continue
                    q=x["question"]
                    scores["planned"]+=1;scores["selected_"+q["source"]]+=1
                    scores["planned_variable_rhs"]+=int("v0"in q["proposal"].split("==")[1])
                    scores["selected_sup"+str(q["support"])]+=1
            out[m]=dict(counts=dict(scores),by_review={str(w):dict(stages.get(w,{}))for w in range(b+4,b+(9 if c=="pilot"else 17),4)})
    return out

def run(c,dest,part):
    p=json.loads((ROOT/"registry"/(c.upper()+".json")).read_bytes())
    need(all(p[k]==v for k,v in schedule(c).items()),"unregistered schedule")
    cpu=process_time();wall=perf_counter()
    if part=="seam":
        sections=[rank_probe(source(p,s)[0])for s in p["seeds"]]
    elif part=="observed":
        receipts=json.loads((ROOT/"results"/(c+"_archive_receipts.json")).read_bytes())
        sections=[dict(seed=v["seeds"][0],menus=observed(v,c,p["boundary"]))for v in receipts]
    else:raise ValueError("part")
    data=dict(cohort=c,subject=part,sections=sections,
              scope="Exploratory, no replay or execution. Inherited priority vs same hash without the support weights at the seam. Variable spelling is not proof of a variable function.",
              cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss)
    put_atomic(dest/(c+"_"+part+".json"),blob(data)+b"\n")
    print(c,part,len(sections),data["cpu_s"],flush=True)
if __name__=="__main__":run(sys.argv[1],Path(sys.argv[2]),sys.argv[3])
