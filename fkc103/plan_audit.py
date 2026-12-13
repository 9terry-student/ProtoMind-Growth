"""Replay planning from prior closures and an independent tuple proof interpreter.

There is no import from operational. In particular no planning mechanism has
access to this module, any alternative ordering or a held-out answer.
"""
from hashlib import sha256
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc053 import lambda_check as L
from fkc076.retrospective.bounded_beta import Referee
from .scope_audit import table

def witness(c,prior,rows):
    names=prior.ids
    # Least distances in the finite application hypergraph. A depth of four
    # binary nodes exhausts every path in a program costing at most nine.
    dist={i:(1,-1)for i in names}
    edges=sorted((i,l,r,w)for (l,r),(i,w)in rows.items())
    for _ in range(4):
        copy=dist.copy()
        for i,l,r,w in edges:
            if l not in dist or r not in dist:continue
            cost=1+dist[l][0]+dist[r][0]
            if cost<=9 and (cost,i)<copy.get(w,(10,-1)):copy[w]=(cost,i)
        dist=copy
    choice={i:k for k,i in enumerate(names)}
    feed={i:(a,b)for i,a,b,x in edges}
    for n in sorted(dist,key=dist.get):
        count,z=dist[n]
        if count==1:continue
        a,b=feed[z];choice[n]=(choice[a],choice[b])
        need(V.size(choice[n])==count,"invalid distance proof")
    for i,l,r,w in edges:
        if l in dist and r in dist:
            need(dist.get(w,(10,-1))<=(1+dist[l][0]+dist[r][0],i),"not a least recipe")
    return choice

def rebuild(c,when,born,ban,visited,prior,notes,denied,arm,ordinary):
    from .choice_audit import Evidence,work,priorities,flatten
    rep=Evidence(prior);ext=c._online_endo_state
    rows,_,_,signed=table(c)
    archive=list(c.app_cache.items())
    best=witness(c,prior,rows)
    candidates={v:V.T(r)for v,r in ext.rep_tree.items()
                if v not in set(prior.ids)|{0,1}and 1<V.size(V.T(r))<=9}
    seq=sorted((item for item in priorities(c,born,ban|visited,None)
             if ext.cand_eq[item[3]][2]==1),key=lambda h:h[2:])[:384]
    counts=dict(ranked=len(seq),arguments=len(candidates),recipes=len(best),prior_checks=0,prior_disproved=0,
                grounded=0,draws=0,one_unknown=0,long=0,cache_blocked=0,path=0,executable=0,open_route=0,screened=0)
    def cached(t):
        if V.tvars(t):return None,[]
        stack=[];trace=[]
        for op in flatten(t):
            if op!=0:stack.append(prior.ids[op-3])
            else:
                r=stack.pop();l=stack.pop()
                if (l,r)not in rows:return None,[]
                i,v=rows[l,r];stack.append(v);trace.append(i)
        need(len(stack)==1,"ambiguous recipe")
        return stack[0],trace
    def compact(t):
        done={};q=[((),t,False)];replacements=[]
        while q:
            path,node,process=q.pop()
            if not V.is_app(node):done[path]=node
            elif not process:q.extend([(path,node,True),(path+(1,),node[1],False),(path+(0,),node[0],False)])
            else:
                current=done[path]=(done[path+(0,)],done[path+(1,)])
                eid,trace=cached(current)
                if eid in best and V.size(best[eid])<V.size(current):
                    short=best[eid];other,after=cached(short)
                    need(eid==other,"identity")
                    done[path]=short
                    replacements.append([list(path),eid,V.J(current),V.J(short),trace,after])
        return done[()],replacements
    def answerable(t):return compact(prior.norm.path(compact(t)[0])[0])[0]
    offers=[]
    for rank,(gap,neg,_,source)in enumerate(seq):
        key="==".join(source);terms=V.parse_key(key)
        need(all(V.T(x)==y for x,y in zip(ext.cand_eq[source][:2],terms,strict=True)),"literal identity")
        yes,no=signed(terms)
        counts["prior_checks"]+=no[0][0]+1 if no else len(c.id_key)
        if no:counts["prior_disproved"]+=1;continue
        if not yes:continue
        counts["grounded"]+=1
        x,v,_,lp,rp=yes[0]
        assignment=sorted((sha256(f"{key}/{k}".encode()).hexdigest(),k)for k in candidates)[:48]
        for draw,(_,item)in enumerate(assignment):
            counts["draws"]+=1
            template=candidates[item];realized,binding=cached(template)
            need(realized==item,"counterfeit prior")
            calls=[V.subst(t,{0:template})for t in terms]
            answers=[cached(t)for t in calls]
            holes=[i for i,(w,_)in enumerate(answers)if w is None]
            if len(holes)!=1:continue
            counts["one_unknown"]+=1
            side=holes[0];tree=calls[side];prediction,opposite=answers[1-side]
            if V.size(tree)<10:continue
            counts["long"]+=1
            minimum,subs=compact(tree)
            if V.size(minimum)<10:continue
            counts["cache_blocked"]+=1
            rewritten,route=rep.normalized(tree)
            if not route:continue
            counts["path"]+=1
            final,swaps=compact(rewritten)
            code=flatten(final)
            status,pair=work(code,c)
            if len(code)>9 or status!="new":continue
            counts["executable"]+=1
            if not any(V.tvars(V.parse_key(k)[0])for k,_ in route):continue
            counts["open_route"]+=1
            doubt=dict(proposal=key,rank=rank,source=ext.cand_src[source],support=-neg,threshold=gap-neg,
                        first_ground=ext.cand_witnesses[source][0],draw=draw,assignment=[V.J(template)],
                        ground=list(map(V.J,calls)),side=side,prediction=prediction,pair=pair,actions=code)
            old=notes.get(key)
            if (old and set(old[2]["parents"])<=rep.live or rep.general(key)is not None
                    or answerable(terms[0])==answerable(terms[1])):break
            if prior.classify(doubt)!=["UNSETTLED"]:continue
            alt=list(calls);alt[side]=final
            if rep.single(dict(doubt,ground=list(map(V.J,alt))))is not None:continue
            levels=list(map(answerable,(tree,final,tuple(best[u]for u in pair))))
            if any(cached(h)[0]is not None for h in levels)or levels[0]==answerable(calls[1-side]):continue
            counts["screened"]+=1
            ions=[cached(v)for v in final]
            need(pair==[k for k,_ in ions],"operand proof")
            receipt=dict(input=item,binding=binding,old_agreement=[x,v,lp,rp],opposite=opposite,
                         cache_only=V.J(minimum),substitutions=subs,route=route,reduced=V.J(rewritten),
                         final=V.J(final),shorten=swaps,operands=ions[0][1]+ions[1][1])
            offers.append(dict(**doubt,bridge=receipt))
            break
    def schedule(skip):
        first={}
        for i,q in enumerate(offers):
            if q["proposal"]not in skip:first.setdefault(tuple(q["pair"]),i)
        return list(first.values())[:4]
    masked=schedule(set());informed=schedule(set(denied))
    selected=informed if arm=="W"else masked
    report=dict(tally=counts,menu=digest(offers),ordered=[[q["proposal"],q["pair"]]for q in offers],
                selected=selected,ordinary=digest(ordinary))
    # Verify every actual law used and every supporting observation, without
    # demanding a direct evaluation of an otherwise unobserved subprogram.
    checks=[];seen=set()
    def verify_observation(n):
        if n in seen:return
        (l,r),v=archive[n]
        exp=("A",prior.values(l),prior.values(r))
        need(v is not None and Referee(5000000).run(exp)==L.norm(exp)==prior.values(v),"wrong cache fact")
        seen.add(n)
    for i in selected:
        q=offers[i];b=q["bridge"]
        for key,site in b["route"]:rep.validate(key)
        for group in (b["binding"],*b["old_agreement"][2:],b["opposite"],b["operands"],
                      *(z for fact in b["substitutions"]+b["shorten"]for z in fact[-2:])):
            for n in group:verify_observation(n)
        # Withholding is a read-only diagnostic on precisely this point.
        # It does not relabel a run or veto the observation.
        picked=V.T(q["ground"][q["side"]])
        used={key for key,_ in b["route"]}
        accessible=[]
        for pool in ([(l,r)for l,r in prior.rules if V.key(l,r)not in used],
                     [(l,r)for l,r in prior.rules if not V.tvars(l)]):
            path=V.NF(pool,c.cfg.online_rewrite_max_steps)
            simpler,ob=compact(path.path(picked)[0]);code=flatten(simpler)
            kind,_=work(code,c)
            accessible.append("ANSWER" if kind=="cached"else "TRIAL" if kind=="new"and len(code)<=9 else "BLOCKED")
        checks.append(dict(index=i,without_selected=accessible[0],closed_only=accessible[1],
                     minimal_pair=[V.J(best[w]) for w in q["pair"]],
                     ordinary_pair=[rep.reps[w]for w in q["pair"]] if all(w in rep.reps for w in q["pair"])else None))
    roles={q["proposal"] for q in offers}&set(denied)
    restore=[[k,list(denied[k]),schedule(set(denied)-{k})]for k in sorted(roles)]
    extra=dict(informed=informed,masked=masked,restorations=restore,checked=checks,
               cache_certified=len(seen),open_certified=sorted(rep.tested),
               direct_schedule=[[q["proposal"],q["pair"]]for q in ordinary])
    return [offers[i]for i in selected],report,extra
