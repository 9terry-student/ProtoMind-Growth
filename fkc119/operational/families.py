"""First-use procedures learned on ordered, two-row observation histories.

The learner receives ordinary table rows, not evaluators or assigned tasks.
The joining key is a physical input ID of an earlier producing row. At a
new contact neither that producer's body nor the new head's body is an
argument of a transferred calculation. The two operands have fixed roles.
"""
from collections import Counter,defaultdict
from .transduction import compile_case,locate,token,apply,tuples
from .formation import exact

FITS=("joint","parameter","argument")
READOUTS=FITS+("early","previous","unrestricted","latest","mode")

def candidate(f,x,source):
    if f<2 or f==x or source is None:return False
    _,a,p=source
    return f!=a and f!=p and p!=a and x!=a

class Records:
    """No row is forgotten, even when the first contact yielded no answer."""
    def __init__(self):
        self.born={};self.heads=set();self.roles=defaultdict(list)
        self.size=0
    def add(self,r,f,x,y):
        exact(r==self.size,"nonchronological contact")
        self.size+=1
        if f not in self.heads:
            self.heads.add(f)
            h=self.born.get(f)
            if y is not None and candidate(f,x,h):
                j,a,p=h
                self.roles[a].append((j,r,f,p,x,y))
        if y is not None:
            self.born.setdefault(y,(r,f,x))

def channels(code):
    """Count sources visible to the program body; not to a guard."""
    tags=set();todo=[code]
    while todo:
        x=todo.pop()
        if x[0]=="s":tags.add(x[1][0] if x[1] else 2)
        elif x[0]!="q":todo.extend(x[1:])
    return sorted(tags)

def learner_at(table,a,k):
    return table.get(a,{}).get(k,{}).get("learner")

def learn(roles,prior,representation):
    tables={};cost={k:Counter()for k in FITS}
    for a,h in roles.items():
        # One successful first contact on each distinct eligible head.
        # Keep the physical producing row and the contact row in order.
        examples={k:[]for k in FITS}
        freq=Counter()
        for j,r,f,p,x,y in h:
            u,v,target=representation(p),representation(x),representation(y)
            for k,z in zip(FITS,((u,v),u,v),strict=True):
                examples[k].append((r,z,target))
            freq[y]+=1
        group={"rows":list(h),"latest":h[-1][-1],"mode":max(freq,key=freq.get)}
        for k in FITS:
            spec=compile_case(examples[k],learner_at(prior,a,k),cost[k])
            # Controls use their own fits and chronology, not the chosen
            # joint program applied to blank or invented training inputs.
            if spec["learner"] is not None and k=="joint":
                spec["learner"]["channels"]=channels(spec["learner"]["code"])
            group[k]=spec
        tables[a]=group
    return tables,{k:dict(v)for k,v in cost.items()}

def as_tables(page):
    # Pure decoding for an exact checkpoint; no fit or evaluation.
    current={}
    for ref,group in page["models"].items():
        for k in FITS:
            spec=group[k]
            for name in ("learner","unguarded","single","early"):
                q=spec[name]
                if q:
                    q["code"]=tuples(q["code"])
                    if q.get("guard"):q["guard"]=tuples(q["guard"])
        current[int(ref)]=group
    return current

def emit(a,u,x,current,prior,represent,valid,encode,effort):
    """Commit each simultaneous forecast, including failures and abstention.

    No application of the physical callable; no access to actual results.
    Return only identity commitments and explicit opportunity states.
    """
    group=current.get(a)
    readings={};states={}
    for k in READOUTS:
        name="transfer_"+k
        effort[name+"_opportunities"]+=1
        readings[k]=None
        if group is None:
            states[k]="NO_FAMILY";continue
        if k in ("latest","mode"):
            readings[k]=encode(represent(group[k]))
            states[k]="HISTORY";effort[name+"_copies"]+=1
            continue
        if k in FITS:entry=group[k]["learner"]
        elif k=="previous":entry=learner_at(prior,a,"joint")
        elif k=="early":entry=group["joint"]["early"]
        else:entry=group["joint"]["unguarded"]
        if not entry:
            states[k]="NO_FIT";continue
        tree=u if k=="parameter" else x if k=="argument" else (u,x)
        test=entry.get("guard")
        if test is not None:
            effort[name+"_tests"]+=1
            if token(locate(tree,test[0]))!=test[1]:
                states[k]="GUARD";continue
        effort[name+"_evaluations"]+=1;effort[name+"_weight"]+=entry["n"]
        result=apply(entry["code"],tree)
        if result is None:
            states[k]="MISSING";continue
        if not valid(result):
            states[k]="OUT_OF_SCOPE";continue
        readings[k]=encode(result);states[k]="EMIT"
    return dict(outputs=readings,status=states,
                through_examples=len(group["rows"])if group else 0)
