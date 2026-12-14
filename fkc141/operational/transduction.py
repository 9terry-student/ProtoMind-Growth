"""Induce a structural calculation from pairs of *observed* input and answer trees.

Only generic quote, select, branch and binder operations. No evaluator,
callable syntax, task-facing table, verifier, combinators or beta rules.
"""
from collections import deque,Counter,defaultdict
from itertools import combinations

PROGRAM=32
PATH=5
SPLIT=4
PAIR_LIMIT=16

def relative(key):
    """Re-express stored syntax as nested relative variables without stack recursion."""
    arity,body=key
    jobs=[(0,body,arity)];out=[]
    while jobs:
        phase,z,d=jobs.pop()
        if phase==1:
            r=out.pop();l=out.pop();out.append((l,r))
        elif phase==2:
            t=out.pop()
            for _ in range(z):t=(t,)
            out.append(t)
        elif type(z)is int:
            if not 0<=z<d:raise ValueError("open observation")
            out.append(d-1-z)
        elif z[0]=="L":
            jobs.extend(((2,z[1],0),(0,z[2],d+z[1])))
        else:
            if len(z)!=2 or z[0]=="D":raise ValueError("not a closed canonical observation")
            jobs.extend(((1,0,0),(0,z[1],d),(0,z[0],d)))
    if len(out)!=1:raise ValueError("bad observation")
    value=out.pop()
    for _ in range(arity):value=(value,)
    return value

def tuples(x):
    return tuple(tuples(z)for z in x) if type(x)is list else x

def size(t):
    n=0;todo=[t]
    while todo:
        z=todo.pop();n+=1
        if type(z)is not int:todo.extend(z)
    return n

def locate(t,path):
    for q in path:
        if isinstance(t,int) or q>=len(t):return None
        t=t[q]
    return t

def token(t):
    if isinstance(t,int):return t
    return -len(t) if t is not None else None

def features(t):
    todo=deque([((),t)])
    while todo:
        pos,tree=todo.popleft()
        yield pos,token(tree)
        if not isinstance(tree,int) and len(pos)<SPLIT:
            todo.extend((pos+(i,),v)for i,v in enumerate(tree))

def induce(a,b):
    _,x1,y1=a;_,x2,y2=b
    if x1==x2 or y1==y2:return None
    selectors={};todo=deque([((),x1,x2)])
    while todo:
        path,lo,hi=todo.popleft()
        if lo==hi:continue
        selectors.setdefault((lo,hi),path)
        if not isinstance(lo,int)and not isinstance(hi,int)and len(path)<PATH:
            todo.extend((path+(i,),u,v)for i,(u,v)in enumerate(zip(lo,hi)))
    def align(u,v,budget):
        if budget<1:return None
        if u==v:
            n=size(u)+1
            return (("q",u),n) if n<=budget else None
        path=selectors.get((u,v))
        if path is not None:
            n=1+len(path)
            return (("s",path),n)if n<=budget else None
        if isinstance(u,int)or isinstance(v,int)or len(u)!=len(v):return None
        kids=[];cost=1
        for i,j in zip(u,v):
            sub=align(i,j,budget-cost)
            if sub is None:return None
            k,n=sub;kids.append(k);cost+=n
        return (("l" if len(u)==1 else "a",*kids),cost)
    return align(y1,y2,PROGRAM)

def one(x,y):
    """An independent first-example whole-argument substitution baseline."""
    found=False
    def visit(t):
        nonlocal found
        if t==x:found=True;return ("s",()),1
        if isinstance(t,int):return ("q",t),2
        kids=[visit(k)for k in t]
        if not any(uses(p,"s")for p,n in kids):return ("q",t),1+size(t)
        return ("l"if len(t)==1 else "a",*[p for p,n in kids]),1+sum(n for p,n in kids)
    p,n=visit(y)
    return (p,n) if found and n<=PROGRAM else None

def uses(prog,op):
    if prog[0]==op:return True
    if prog[0]in("q","s"):return False
    return any(uses(k,op)for k in prog[1:])

def apply(p,x):
    op=p[0]
    if op=="s":return locate(x,p[1])
    if op=="q":return p[1]
    a=apply(p[1],x)
    if a is None:return None
    if op=="l":return (a,)
    b=apply(p[2],x)
    return None if b is None else (a,b)

def proposals(examples):
    # Arrival order. Earliest distinct pair, latest distinct pair, then
    # chronological pairs among first and last three rows. Never labels at test.
    a=examples[0];b=examples[-1]
    second=next((z for z in examples[1:]if z[2]!=a[2]),None)
    if second is None:return []
    penult=next(z for z in reversed(examples[:-1])if z[2]!=b[2])
    chosen={(a[0],second[0]):(a,second),(penult[0],b[0]):(penult,b)}
    edges=list({z[0]:z for z in examples[:3]+examples[-3:]}.values())
    for u,v in combinations(edges,2):
        if u[2]!=v[2]:chosen[u[0],v[0]]=u,v
        if len(chosen)>=PAIR_LIMIT:break
    return list(chosen.values())

def guard_domain(pos,bad,feature,cost):
    forbidden={k for i,x,y in bad for k in feature(x)}
    candidates=defaultdict(list)
    for row,x,y in pos:
        for test in feature(x):
            if test not in forbidden:candidates[test].append((row,y))
    cost["tokens_scored"]+=len(candidates)
    legal=[(-len(s),len(test[0]),test) for test,s in candidates.items()
           if len(s)>=2 and any(v!=s[0][1]for _,v in s[1:])]
    if not legal:return None
    neg,_,criterion=min(legal)
    return criterion,[r for r,y in candidates[criterion]]

def compile_case(examples,prior,cost):
    """Return auditable roles; each case is one callable's ordered history."""
    pool={};first=None;probes=proposals(examples)
    e=examples[0];single=one(e[1],e[2])
    cost["pair_trials"]+=len(probes)
    for i,(a,b)in enumerate(probes):
        spec=induce(a,b)
        if spec is None:continue
        p,n=spec
        if i==0:first=dict(code=p,n=n,pair=[a[0],b[0]])
        pool.setdefault(p,(n,[a[0],b[0]]))
    if prior is not None:pool.setdefault(prior["code"],(prior["n"],prior["pair"]))
    cost["distinct_programs"]+=len(pool)
    filtered=[];unrestricted=[];trace=[];objections=[]
    fmap={}
    def feature(x):
        if x not in fmap:fmap[x]=tuple(features(x))
        return fmap[x]
    for rank,(prog,(n,pair))in enumerate(pool.items()):
        pos=[];bad=[];undefined=[]
        for row in examples:
            y=apply(prog,row[1])
            if y is None:undefined.append(row)
            elif y==row[2]:pos.append(row)
            else:bad.append(row)
        if prior and prior["code"]==prog:
            # Same screening pass: where did the previous guarded incumbent
            # actually predict an answer contradicted by a measured example?
            g=prior.get("guard")
            objections=[r for r,x,_ in bad if not g or token(locate(x,g[0]))==g[1]]
            cost["incumbent_objections"]+=len(objections)
        cost["training_applications"]+=len(examples)
        cost["training_weight"]+=n*len(examples)
        cost["adverse_predictions"]+=len(bad)
        cost["undefined"]+=len(undefined)
        good=[v[0]for v in pos]
        if not set(pair).issubset(good):raise ValueError("lost generating evidence")
        unrestricted.append((-len(pos),n,rank,dict(code=prog,n=n,pair=pair,correct=len(pos),
                                                  wrong=len(bad),undefined=len(undefined))))
        criterion=None;eligible=good
        if bad:
            fit=guard_domain(pos,bad+undefined,feature,cost)
            if fit is None:eligible=[]
            else:criterion,eligible=fit
        trace.append([pair,n,len(pos),len(bad),len(undefined),len(eligible)])
        if not eligible:continue
        p=dict(code=prog,n=n,pair=pair,guard=criterion,support=eligible,positive=good,
               adverse=[v[0]for v in bad],undefined=[v[0]for v in undefined],assembled=uses(prog,"a"))
        filtered.append((-len(eligible),n+(0 if criterion is None else 2+len(criterion[0])),rank,p))
    filtered.sort(key=lambda item:item[:3])
    learner=filtered[0][3] if filtered else None
    rival=filtered[1][3] if len(filtered)>1 else None
    cost["contested"]+=int(rival is not None)
    blind=min(unrestricted)[3]if unrestricted else None
    changed="UNRESOLVED"
    if prior is not None:
        if learner is None:changed="WITHDRAW"
        elif prior["code"]==learner["code"]and prior["guard"]==learner["guard"]:changed="MAINTAIN"
        else:changed="REVISE"
    elif learner is not None:changed="PROPOSE"
    cost[changed]+=1
    return dict(status=changed,training=len(examples),learner=learner,rival=rival,
                incumbent_objections=objections,unguarded=blind,early=first,
                single=None if single is None else dict(code=single[0],n=single[1],pair=[e[0]]),
                assessed=trace)

def prepare(history,previous):
    tally=Counter()
    table={}
    for f,examples in history.items():
        prior=previous[f]["learner"] if f in previous else None
        case=compile_case(examples,prior,tally)
        if case["learner"]is not None:tally["guarded"if case["learner"]["guard"]else "unconditional"]+=1
        table[f]=case
    return table,tally

def evaluate(f,x,models,prior,cost):
    """All alternatives are evaluated online on exactly the same new input."""
    result={}
    latest=models.get(f,{})
    def run(key,entry):
        if not entry:return None
        cost[key+"_calls"]+=1;cost[key+"_weight"]+=entry["n"]
        return apply(entry["code"],x)
    previous=prior.get(f,{}).get("learner")
    for name in ("single","early","unguarded"):result[name]=run(name,latest.get(name))
    for name,entry in (("learner",latest.get("learner")),("old",previous)):
        full=run(name,entry);test=entry.get("guard")if entry else None
        if name=="learner":result["ungated_self"]=full
        if test:
            cost[name+"_tests"]+=1
            if token(locate(x,test[0]))!=test[1]:full=None
        result[name]=full
    return result
