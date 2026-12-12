"""Separate parsing and validation of the frozen denotations and ambiguity witnesses."""
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc075.retrospective.lazy_sk import Machine,Bound
from fkc076.retrospective.bounded_beta import Referee,Censored


def group_keys(prior):
    result={}
    for key,origin in prior.items():
        # Only a repeated application of the same literal can qualify.
        a,b=(L.tree(v) for v in L.parse_eq(key))
        for j,(h,t) in enumerate(((a,b),(b,a))):
            vars_=[]
            while L.app(h) and L.var(h[1]):
                vars_.insert(0,h[1][1]);h=h[0]
            if not vars_ or len(set(vars_))!=len(vars_):continue
            if L.app(h) and type(h[1]) is int and h[0]==h[1]:f=h[0];letter="A"
            elif type(h) is int:f=h;letter="B"
            else:continue
            seen=False;ok=True;agenda=[t]
            while agenda:
                r=agenda.pop()
                if L.var(r):
                    if r[1] not in vars_:ok=False;break
                elif r==(f,f):seen=True
                elif L.app(r):agenda.extend(r)
                else:ok=False;break
            if not (ok and seen==(letter=="B")):continue
            result.setdefault(f,{"A":[],"B":[]})[letter].append([origin[0],key,j,vars_,t])
    return {f:{k:sorted(v) for k,v in x.items()} for f,x in result.items()}


def select(g,keys):
    best=None
    for a in g["A"]:
        if a[1] not in keys:continue
        for b in g["B"]:
            if b[1] not in keys or a[1]==b[1]:continue
            item=(max(a[0],b[0]),min(a[0],b[0]),a,b)
            if best is None or item<best:best=item
    return list(best[2:]) if best else None


def pure(q):
    return tuple(pure(x) for x in q) if isinstance(q,(list,tuple)) else q


def equation(k,f):
    pair=tuple(L.tree(x) for x in L.parse_eq(k))
    def go(t):
        if type(t) is int:need(t==f,"another head");return
        if not L.var(t):go(t[0]);go(t[1])
    for t in pair:go(t)
    return pair


def inspect(p,prior,active,online,q,before):
    groups=group_keys(prior);selected=[]
    need([x["name"] for x in q["index"]]==sorted(groups) and digest(q["index"])==q["group_digest"],"different roles")
    for row in q["index"]:
        f=row["name"];g=groups[f]
        need(digest(row["sets"])==digest(g),"different role sets")
        for name,source in [("all",prior),("active",active),("online",online)]:
            need(digest(row[name])==digest(select(g,source)),"later preferred pair")
        if row["all"]:selected.append((f,row["all"]))
    ids=before["online_theory"]["teids"];oracle=Machine(before,ids);hidden=L.tool_terms(before,ids)
    need(len(selected)==len(q["tests"]),"unexamined self-equation")
    for (f,pair),test in zip(selected,q["tests"],strict=True):
        need(test["f"]==f and digest(test["pair"])==digest(pair),"different selected roles")
        a,b=pair;keys=[a[1],b[1]];templates=[equation(k,f) for k in keys]
        if test["status"]!="IDENTIFIED":
            need(test["values"] is None,"partial result with complete witnesses");continue
        forms=list(map(pure,test["values"]));z,x,y=forms
        need(len(set(forms))==3 and z==hidden[f]==oracle.normal(f,budget=p["symbolic_limits"][0]),
             "wrong or non-distinct actions")
        a0=pure(test["p"]);b0=pure(test["selected_q"])
        need(a0!=b0 and L.norm(("A",z,z))==a0==L.norm(("A",x,x))
             and L.norm(("A",y,y))==b0 and test["trials"][-1][1]=="FIXED","changed solution parameter")
        # Independently bind the specified alternatives, not merely any discriminating functions.
        ident=("L",("B",0));turn=("L",("L",("A",("B",0),("B",1))))
        const=lambda z:L.norm(("A",L.K,z))
        opts=[("I",ident),("TT",L.norm(("A",turn,turn))),("K",L.K),("S",L.S),("KI",const(ident)),("KKI",const(const(ident)))]
        trials=test["trials"];expected=[(label,v) for label,v in opts if v!=a0]
        need(x==const(a0) and pure(test["unique"])==z and len(trials)<=len(expected)
             and [row[0] for row in trials]==[t[0] for t in expected[:len(trials)]]
             and b0==expected[len(trials)-1][1],"wrong alternative or search order")
        template=templates[1][1-b[2]]
        def mapped(t,q):
            if t==(f,f):return q
            if L.var(t):return "B",len(b[3])-1-b[3].index(t[1])
            return "A",mapped(t[0],q),mapped(t[1],q)
        for j,(label,state) in enumerate(trials):
            model=mapped(template,expected[j][1])
            for _ in b[3]:model=("L",model)
            try:
                candidate=L.norm(model);result=L.norm(("A",candidate,candidate))
                condition="FIXED" if result==expected[j][1] else "NOT_FIXED"
                need(condition==state or state=="UNRESOLVED","different fixed-point classification")
                if condition=="FIXED":need(j==len(trials)-1 and y==candidate,"different first fixed point")
            except (RecursionError,AssertionError):
                need(state=="UNRESOLVED","unconfirmed candidate")
        truth=[]
        for v in forms:
            values={f:v};status=[]
            for eq in templates:
                lowered=[L.lower(t,values) for t in eq]
                one=[L.norm(t) for t in lowered];two=[Referee(100000).full(t) for t in lowered]
                need(one==two,"different countermodel values")
                status.append(one[0]==one[1])
            truth.append(status)
        need(truth==[[True,True],[True,False],[False,True]],"premise did not distinguish alternatives")
        for eq in templates:
            left,right=(oracle.normal(t,budget=p["symbolic_limits"][0]) for t in eq)
            need(left==right,"invalid actual source")
    return True
