"""Exploratory opportunity diagnosis at the exact starting checkpoint.
Counts anonymous opportunities only; no new evaluation, no future trial or answer.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from resource import getrusage,RUSAGE_SELF
from time import perf_counter,process_time
import json,sys
from fkc045 import verify as V
from fkc046.run import blob
from fkc047.observe import digest
from fkc053.verify import need
from fkc097.operational import ProtoMindCore
from fkc097.operational.answer import Reasoner
from fkc097.operational.contrast import memory,rank
from fkc098.archive import put_atomic
from fkc098.choice_audit import priorities,flatten,work,draw
from fkc098.source import ROOT,plan_for,source

def cap(edges):
    # Need only distinguish 0/1/2/3/>=4. Backtracking on identities of physical roots.
    def more(begin,used,k):
        if k==0:return True
        if len(edges)-begin<k:return False
        for j in range(begin,len(edges)-k+1):
            if used.isdisjoint(edges[j]) and more(j+1,used|edges[j],k-1):return True
        return False
    return next(i for i in range(4,-1,-1)if more(0,set(),i))

def census(cohort,s):
    start=process_time();real=perf_counter()
    p=plan_for(cohort);cp,h,seam=source(p,s)
    c=ProtoMindCore.from_checkpoint(cp)
    need(c.checkpoint()==cp,"different boundary")
    k=c.completed_periods;ext=c._online_endo_state;te=c.online_theory.teids
    ids={v:i for i,v in enumerate(te)};old=c.notebook
    past={e["child"]for pg in cp["joint_review"]["pages"]for e in pg["receipts"]}
    all_keys=sorted(priorities(c,past,old.ignore,None),key=lambda r:r[2:])
    ordered=[x[3]for x in all_keys if "==".join(x[3]) not in old.deferred]
    first=set(ordered[:384])
    need(ordered[:384]==[q[3] for q in rank(c,old.ignore|old.deferred)],"different visible pool")
    # Evaluable anonymous codes are previously *measured* applications of two present names.
    # Never construct a name or ask for a new answer. One prior expression per observed ID.
    other={}
    for (u,v),r in c.app_cache.items():
        if r in (None,0,1)or r in ids or u not in ids or v not in ids:continue
        other.setdefault(r,(ids[u],ids[v]))
    global_count=Counter()
    out={tag:Counter() for tag in ("first_384","later_rank","deferred")}
    ready={tag:[]for tag in out}
    seen=set()
    for _,_,_,pair in all_keys:
        key="==".join(pair)
        tag="first_384" if pair in first else ("deferred" if key in old.deferred else "later_rank")
        g=out[tag];g["total"]+=1
        if ext.cand_eq[pair][2]!=1:continue
        g["unary"]+=1
        terms=V.parse_key(key)
        if not all(V.is_app(t)and V.tvars(t)=={0}for t in terms):continue
        g["both_nontrivial"]+=1
        if max(map(V.size,terms))>9:continue
        # Check the literal, because V.size alone is not the action horizon.
        g["shape_admitted"]+=1
        def legal(host):
            for x in host:
                grounded=[V.subst(z,{0:x})for z in terms]
                programs=[flatten(z)for z in grounded]
                if max(map(len,programs))>9:continue
                both=[work(program,c)for program in programs]
                if not all(a=="new"for a,b in both):continue
                roots={tuple(b)for a,b in both}
                if len(roots)!=2:continue
                data=[dict(proposal=key,ground=[V.J(z)for z in grounded],side=i,pair=both[i][1],
                           first_ground=ext.cand_witnesses[pair][0]) for i in range(2)]
                yield x,roots,data
        by_name=list(legal(range(len(te))))
        by_old=list(legal(other.values())) if tag=="first_384" else []
        if not by_name and not by_old:continue
        engine=Reasoner(c);note=old.notes.get(key)
        g["any_nominally_executable"]+=1
        named_counts=cap([q[1]for q in by_name])
        g["legal_named_"+str(named_counts)]+=1
        if tag=="first_384":g["legal_compound_"+str(cap([q[1]for q in by_old]))]+=1
        if note is not None and all(x in engine.active for x in note[2]["parents"]):
            g["previously_noted"]+=1;continue
        if engine.explain(key)is not None:
            g["own_open_explanation"]+=1;continue
        n=[];m=[];named_draw={}
        for x,roots,data in by_name+by_old:
            if any(engine.screen(q)!=["UNSETTLED"]or engine.instance(q)is not None for q in data):continue
            if memory(c,engine,data[0])is None:continue
            if type(x)is int:n.append(roots);named_draw[x]=roots
            else:m.append(roots)
        picked=set()
        for d in range(12):
            slot=next(draw(f"query/{s}/{k+1}/{key}/{d}",len(ids)))
            if slot in named_draw and picked.isdisjoint(named_draw[slot]):picked.update(named_draw[slot])
            if len(picked)==8:break
        g["first_draws_"+str(len(picked)//2)]+=1
        sizes=[cap(z)for z in (n,m,n+m)]
        g["unresolved_named_"+str(sizes[0])]+=1
        if tag=="first_384":
            g["unresolved_compound_"+str(sizes[1])]+=1
            g["unresolved_union_"+str(sizes[2])]+=1
        if any(sizes):
            ready[tag].append(dict(candidate=digest(key),source=ext.cand_src[pair],
                         successful_bindings=[len(n),len(m)if tag=="first_384"else None],
                         first_twelve_count=len(picked)//2,names_cap4=sizes[0],
                         compound_cap4=sizes[1]if tag=="first_384"else None,
                         union_cap4=sizes[2]if tag=="first_384"else None))
            need(key not in seen,"duplicate eligible")
            seen.add(key)
    return dict(cohort=cohort,seed=s,start=k,member=h,seam=seam,names=len(te),
                compound_options=len(other),pool=out,unresolved=ready,
                explanation="Counts over the same first boundary only, not claims of correct forecasts. No answer execution. Compound rows only in first_384. Capped at 4 pairwise disjoint pairs of roots.",
                resource=dict(cpu_s=process_time()-start,wall_s=perf_counter()-real,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss))

if __name__=="__main__":
    h=census(sys.argv[1],int(sys.argv[2]))
    put_atomic(ROOT/"retrospective"/f"{h['cohort']}_{h['seed']}_opportunities.json",blob(h)+b"\n")
    print(h["seed"],h["resource"],{k:(x["total"],x["both_nontrivial"],x["unresolved_named_4"],
          x["unresolved_compound_4"],x["unresolved_union_4"])for k,x in h["pool"].items()})
