"""Empirical finite-tree editing from chronological, producer-disjoint examples.

No evaluator, de Bruijn substitution, rewriting, or supplied value identities.
Both channel orders, selected paths and a replaceable leaf value are learned.
"""
from collections import Counter,defaultdict,deque
from hashlib import sha256
from .transduction import locate,token,tuples
from .formation import exact

WINDOW=512
PATH=2
MAX_CODES=16
VIEWS=("structure","history","head","operand")
READINGS=VIEWS+("earliest","bare","preceding")

def partition(a):
    return sha256(("origin:"+str(a)).encode("ascii")).digest()[0]&1

def trees(view,forms):
    f,p,x=forms
    return {"structure":(f,x),"history":(p,x),"head":(f,f),"operand":(x,x)}[view]

def prefixes(z):
    todo=deque([((),z)])
    while todo:
        p,h=todo.popleft()
        yield p,h
        if type(h)is not int and len(p)<PATH:
            todo.extend((p+(i,),x)for i,x in enumerate(h))

def features(pair,sites,count):
    # Structural observations, never the answer. Site types are simply
    # (parent arity, child position) at changed leaves.
    yield ("count",count)
    yield ("sites",tuple(sorted(sites)))
    for i,t in enumerate(pair):
        for p,z in prefixes(t):yield ("input",i,p,token(z))

def change(t,h,material):
    # Finite bottom-up editing. No recursive modification of the new material.
    work=[(None,t,())];out=[];sites=set();count=0;binary=False
    while work:
        op,z,site=work.pop()
        if op is not None:
            n=op;v=tuple(out[-n:]);del out[-n:];out.append(v)
        elif type(z)is int:
            if z==h:
                count+=1;sites.add(site);out.append(material)
            else:out.append(z)
        else:
            w=len(z);binary|=w==2
            work.append((w,None,None))
            for i in reversed(range(w)):work.append((None,z[i],(w,i)))
    exact(len(out)==1,"malformed edit")
    if not count or not binary:return None
    return out[0],sites,count

def first_change(host,result):
    # A consistent all-occurrences edit, if it exists, must make exactly
    # this observed change at the first unequal leaf.
    work=[(host,result)]
    while work:
        x,y=work.pop()
        if x==y:continue
        if type(x)is int:return x,y
        if type(y)is int or len(x)!=len(y):return None
        work.extend(zip(reversed(x),reversed(y)))
    return None

def proposals(pair,target,cost):
    for s in (0,1):
        donors=defaultdict(list)
        for dp,t in prefixes(pair[1-s]):donors[t].append(dp)
        for hp,r in prefixes(pair[s]):
            if type(r)is int:continue
            cost["aligned"]+=1
            found=first_change(r,target)
            if found is None or found[1]not in donors:continue
            v,material=found
            cost["alignment_edits"]+=1
            result=change(r,v,material)
            if not result or result[0]!=target:continue
            for dp in donors[material]:
                yield (s,hp,v,dp),r,material

def execute(code,pair,valid):
    s,hp,v,dp=code
    host=locate(pair[s],hp);donor=locate(pair[1-s],dp)
    if host is None or donor is None or type(host)is int or donor==v:
        return None,"MISSING"
    z=change(host,v,donor)
    if z is None:return None,"MISSING"
    pred,sites,count=z
    if not valid(pred):return None,"OUT_OF_SCOPE"
    return (pred,host,donor,sites,count),"EMIT"

def witness(positives):
    # Chronological join; require actual variation in production paths,
    # original arguments, both selected regions, and full measured answers.
    for j,(i,b) in enumerate(positives):
        for k in range(j):
            t,a=positives[k]
            if all(x!=y for x,y in zip(a,b,strict=True)):return [t,i]
    return None

def visit(i,r,host,donor):
    _,_,a,f,_,x,y=r
    return (i,(a,f,x,y,host,donor))

def bits(indices):
    return format(sum(1<<k for k in indices),"x")

def identity(model):
    return (model["code"],model["guard"])if model else None

def select(rows,cases,view,previous,valid,cost):
    sample=[(trees(view,a),y)for a,y in cases]
    offered=defaultdict(list);ready=[];done=set()
    for i,(pair,y)in enumerate(sample):
        cost["proposal_rows"]+=1
        if not valid(y):continue
        matched=False
        for code,h,d in proposals(pair,y,cost):
            matched=True;cost["positive_entries"]+=1
            if code in done:continue
            v=visit(i,rows[i],h,d)
            if any(all(m!=n for m,n in zip(w[1],v[1],strict=True))for w in offered[code]):
                ready.append(code);done.add(code)
            offered[code].append(v)
        cost["positive_examples"]+=int(matched)
        if len(ready)>=MAX_CODES:break
    # Accounting only: no unavailable case is interpolated. A code's entries
    # stop accumulating once its first diverse witness pair has been found.
    cost["positive_codes"]=len(offered)
    cost["fully_varied"]=len(ready)
    for values in offered.values():
        cost["recurring"]+=int(len(values)>1)
        for j,label in enumerate(("producer","head","input","target","host","donor")):
            cost["varied_"+label]+=int(len({v[1][j]for v in values})>1)
    ready=ready[:MAX_CODES];trials=[];chosen=early=bare=None;best=loose=None
    for index,code in enumerate(ready):
        pos=defaultdict(list);neg=defaultdict(list);skipped=[]
        for i,(pair,y)in enumerate(sample):
            cost["training_edits"]+=1
            z,state=execute(code,pair,valid)
            if z is None:skipped.append(i);continue
            pred,h,d,sites,count=z
            for guard in (None,*features(pair,sites,count)):
                cost["tests"]+=1
                if pred==y:pos[guard].append(visit(i,rows[i],h,d))
                else:neg[guard].append(i)
        raw=witness(pos[None]);exact(bool(raw),"lost proposing pair")
        trial=dict(code=code,pair=raw,positive=bits(i for i,_ in pos[None]),
                   adverse=bits(neg[None]),unavailable=bits(skipped))
        trials.append(trial)
        for guard,support in pos.items():
            n=len(support);wrong=len(neg[guard]);score=n-2*wrong
            key=(-score,wrong,int(guard is not None),len(code[1])+len(code[3]),index,guard)
            if guard is not None and (score<2 or (best is not None and key>=best)):continue
            pair=witness(support)
            if pair is None:continue
            model=dict(index=index,code=code,guard=guard,pair=pair,
                    support=bits(i for i,_ in support),conflicts=bits(neg[guard]),
                    right=n,wrong=wrong,score=score)
            if guard is None:
                if early is None:early=model
                if loose is None or key<loose:loose=key;bare=model
            if score>=2 and (best is None or key<best):best=key;chosen=model
    status=("MAINTAIN"if identity(previous)==identity(chosen) else "REVISE"if previous else "PROPOSE"
           )if chosen else "WITHHOLD"if previous else "UNRESOLVED"
    return dict(candidates=trials,selected=chosen,earliest=early,bare=bare,
                status=status,attempts=dict(cost))

def learn(roles,prior,represent,valid):
    # The bucket for target producer a trains solely on the opposite bucket.
    ordered=sorted(([i,j,a,f,p,x,y] for a,group in roles.items()
                    for i,j,f,p,x,y in group),key=lambda z:z[1])
    out={}
    for k in (0,1):
        pool=[r for r in ordered if partition(r[2])!=k]
        rows=pool[-WINDOW:]
        cases=[((represent(f),represent(p),represent(x)),represent(y))
                for i,j,a,f,p,x,y in rows]
        views={}
        for v in VIEWS:
            before=prior[k]["views"][v]["selected"]if k in prior else None
            views[v]=select(rows,cases,v,before,valid,Counter())
        out[k]=dict(rows=rows,available=len(pool),views=views)
    return out

def restore(page):
    groups={}
    for k,part in page["tables"].items():
        for entry in part["views"].values():
            for model in ("selected","earliest","bare"):
                q=entry[model]
                if q:
                    q["code"]=tuples(q["code"])
                    if q["guard"]is not None:q["guard"]=tuples(q["guard"])
        groups[int(k)]=part
    return groups

def commit(a,forms,current,prior,valid,digest,cost):
    k=partition(a);present=current[k]["views"]
    readings={};state={}
    for view in READINGS:
        tag="edit_"+view+"_"
        cost[tag+"opportunities"]+=1;readings[view]=None
        name=view if view in VIEWS else "structure"
        if view=="preceding":
            m=prior[k]["views"][name]["selected"]if k in prior else None
        elif view in VIEWS:m=present[name]["selected"]
        else:m=present[name][view]
        if not m:state[view]="NO_FIT";continue
        cost[tag+"calculations"]+=1;pair=trees(name,forms)
        result,where=execute(m["code"],pair,valid)
        if result is None:state[view]=where;continue
        y,_,_,sites,count=result
        if m["guard"]is not None:
            cost[tag+"conditions"]+=1
            if m["guard"]not in features(pair,sites,count):
                state[view]="GUARD";continue
        readings[view]=digest(y);state[view]="EMIT"
    return dict(fold=k,readings=readings,states=state,through=len(current[k]["rows"]))
