"""Nonvoting distinction between a first shape and a literal instance of an earlier proof."""
import json
from collections import Counter,defaultdict
from itertools import combinations
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc058.run import write
from fkc075.retrospective.lazy_sk import Machine,Bound
from fkc088.sampling import symbols
from fkc090.source import operational,ROOT
from fkc090.run import plan_for
from fkc090.index import read


def length(pair):
    return sum(V.size(t) for t in pair)


def bind(k,orient,child):
    # Second match: constraints on all leaves sharing the same pattern variable.
    lr=[L.tree(t) for t in L.parse_eq(k)];rhs=[L.tree(t) for t in L.parse_eq(child)]
    stack=list(zip(lr[::1-2*orient],rhs,strict=True));grouped=defaultdict(list)
    while stack:
        a,b=stack.pop()
        if L.var(a):grouped[a[1]].append(b)
        elif type(a) is int:need(a==b,"different head")
        else:
            need(L.app(b),"shape disagreement")
            stack.extend(zip(a,b,strict=True))
    need(all(len(set(x))==1 for x in grouped.values()),"different images of a variable")
    return {v:targets[0] for v,targets in grouped.items()}


def build(prior):
    index=defaultdict(list)
    for k,meta in sorted(prior.items(),key=lambda z:(z[1][0],z[0])):
        q=V.parse_key(k)
        index[frozenset(symbols(q))].append((meta[0],k,length(q),q))
    def earliest(child):
        pair=V.parse_key(child);n=length(pair);syms=sorted(symbols(pair))
        answer=None
        # Literal substitution may insert names but can never erase a literal
        # occurrence already present. It cannot shrink a variable leaf either.
        for i in range(len(syms)+1):
            for s in combinations(syms,i):
                rows=index.get(frozenset(s),())
                for t,k,total,p in rows:
                    if answer and (t,k)>=answer[:2]:break
                    if total>n:continue
                    for rev in (0,1):
                        env={};u,v=p[::1-2*rev]
                        if V.match(u,pair[0],env) and V.match(v,pair[1],env):
                            need((V.subst(u,env),V.subst(v,env))==tuple(pair),"invalid literal transport")
                            answer=(t,k,rev,env);break
        if not answer:return None
        t,k,rev,env=answer
        need(env==bind(k,rev,child),"substitution changed")
        return [t,k,rev,[[v,V.fmt(env[v])] for v in sorted(env)]]
    return earliest


def cases(p,rec):
    s=rec["seed"];fs=rec["future"];trial=fs["trial"];c=Counter();out=[]
    need(digest(trial)==fs["trial_digest"],"wrong incidence data")
    events=[z for z in trial["tests"] if z["status"].startswith("SPLIT_")]
    if events:
        prove=build(read(p,s)["proofs"]);cp=operational(p,s)[0]["final_checkpoint"]
        ids=cp["online_theory"]["teids"];machine=Machine(cp,ids);truth=L.tool_terms(cp,ids);status={}
        for z in events:
            k=z["key"];found=prove(k)
            if found:
                a=found[1]
                if a not in status:
                    try:
                        x,y=V.parse_key(a)
                        need(machine.normal(x,budget=25000)==machine.normal(y,budget=25000)==
                             L.norm(L.lower(x,truth))==L.norm(L.lower(y,truth)),"invalid prior law")
                        status[a]="VERIFIED"
                    except (Bound,RecursionError,AssertionError):status[a]="LIMIT"
                label=status[a]
            else:label="NO_LITERAL_INSTANCE"
            c[label]+=1
            if z["active"]:c[label+"_active"]+=1
            if z["direct_parent"]:c[label+"_selected_parent"]+=1
            out.append([z["event"],z["name"],k,found,label])
    need(len(out)==len(fs["scores"]["hits"]),"uncovered discriminating case")
    return {"seed":s,"counts":dict(c),"events":out}


if __name__=="__main__":
    p=plan_for("confirmatory");d=ROOT/"results"
    data=json.loads((d/"confirmatory_verification.json").read_bytes());need(data["complete"],"too early")
    rows=[cases(p,x) for x in data["lineages"]]
    for r in rows:print(r["seed"],r["counts"])
    write(d/"posthoc_prior_instances.json",rows)
