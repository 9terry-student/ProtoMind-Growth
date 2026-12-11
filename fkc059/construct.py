"""Build genuine two-context restrictions from actual refutations and acquired tools."""
from collections import Counter
from functools import lru_cache

from fkc046 import verify as H
from fkc047.observe import digest
from fkc053.verify import kpair,need
from fkc057.transfer import meaning,tools
from protomind_core.verifier import VerifyStatus,db_normalize,_pat_to_db,is_valid_pat

X=("V",0)


def tup(x):
    return x if type(x) is int else tuple(tup(a) if isinstance(a,(list,tuple)) else a for a in x)


def j(t):
    if isinstance(t,tuple):
        return list(map(j,t))
    return t


def size(t):
    return 1 if type(t) is int or t[0]=="V" else 1+size(t[0])+size(t[1])


def subst(t,replacement):
    if type(t) is int:return t
    if t==X:return replacement
    need(t[0]!="V","a designated original has an extra variable")
    return tuple(subst(k,replacement) for k in t)


def body(pair,arg):
    return tuple(subst(t,arg) for t in pair)


def open_x(t,bound=0):
    if t[0]=="v":return t[1]==bound
    if t[0]=="l":return open_x(t[1],bound+1)
    return open_x(t[1],bound) or open_x(t[2],bound)


class Arena:
    def __init__(self,cp,ids,p):
        n=H.ledger_for(H.make_dag(cp,ids),ids)
        self.normal_stats={}
        self.n=len(n)
        caps={k:p["max_db_"+k] for k in ("steps","depth","ops")}
        @lru_cache(maxsize=18000)
        def nf(t):
            pat=j(t)
            need(is_valid_pat(pat,len(n)),"invalid candidate shape")
            code,norm=db_normalize(_pat_to_db(pat,n), **{"max_"+k:v for k,v in caps.items()},stats=self.normal_stats)
            return norm if code==VerifyStatus.PROVED else None
        self.nf=nf

    def verdict(self,eq):
        a,b=map(self.nf,eq)
        return "UNRESOLVED" if a is None or b is None else "PROVED" if a==b else "REFUTED"


def rank(obs,p):
    out={}
    for x in obs["kw"]["refuted_cands"]:
        l,r=tup(x["lhs"]),tup(x["rhs"])
        if x["nvars"]==1 and x["support"]>=p["min_support"] and size(l)+size(r)<=p["source_max_nodes"]:
            key=kpair(j((l,r)))
            out.setdefault(key,{"equation":(l,r),"key":key,"support":x["support"],
                                "source":x.get("source",""),"status":"RECORDED_REFUTED"})
    return sorted(out.values(),key=lambda e:(-e["support"],e["key"]))[:p["ref_limit"]]


def checked_negative(world,eq):
    if world.verdict(eq)!="REFUTED":
        return None
    for i in range(world.n):
        k=body(eq,i)
        if world.verdict(k)=="REFUTED":
            a,b=map(world.nf,k)
            return {"tool":i,"normal_form_hashes":[digest(a),digest(b)]}
    return None


def experiment(core,obs,known,p):
    ids=obs["tools"];r=rank(obs,p)
    a=Arena(core,ids,p);keys=tools(core,ids)
    unary={i:a.nf((i,X)) for i in range(a.n)}
    singles={}
    for i,h in unary.items():
        if h is not None:singles.setdefault(h,i)
    scope={"total_tools":a.n,"distinct_resolved_unary_actions":len(singles),
           "unresolved_unary_actions":sum(h is None for h in unary.values()),"raw_refuted_pool":len(obs["kw"]["refuted_cands"]),
           "selected_refuted_pool":len(r)}
    # If any one-tool action is unresolved, no proven global one-tool exclusion is possible.
    admitted={};counts=Counter()
    known_actions=set(singles)|{("v",0)}
    for f in singles.values():
        for g in singles.values():
            if f==g:continue
            counts["ordered_distinct_action_pairs"]+=1
            x=(f,(g,X));n=a.nf(x)
            if n is None:
                counts["unresolved_composite_action"]+=1
            elif not open_x(n):
                counts["constant_composite_action"]+=1
            elif n in known_actions:
                counts["already_single_or_identity_action"]+=1
            elif scope["unresolved_unary_actions"]:
                counts["scope_has_unresolved_single"]+=1
            else:
                admitted[f,g]=(x,n)
                counts["new_nonconstant_ordered_actions"]+=1
    scope.update(counts)
    scope["distinct_new_nonconstant_actions"]=len({h for _,h in admitted.values()})
    result=[]
    for x in r:
        row={k:v for k,v in x.items() if k!="equation"}
        eq=x["equation"];by=Counter();steps=[]
        base=a.verdict(eq)
        if base=="PROVED":
            raise ValueError("a recorded refutation is proved by the frozen normalizer")
        counter=checked_negative(a,eq)
        if counter is None:
            result.append({**row,"state":base,"base_counterexample":None,"counts":{"no_closed_base_counterexample":1},
                           "cases":[],"sample_failed_pairs":[]})
            continue
        negatives={}
        for h in singles.values():
            e=body(eq,(h,X));mark=a.verdict(e)
            if mark=="REFUTED":
                witnessed=checked_negative(a,e)
                if witnessed is None:
                    by["single_false_without_closed_counterexample"]+=1
                else:
                    negatives[h]=witnessed
            by["single_"+mark.lower()]+=1
        examples=[];seen=set()
        for (f,g),(arg,n) in admitted.items():
            if f not in negatives or g not in negatives:
                by["pair_without_two_single_counterexamples"]+=1
                continue
            e=body(eq,arg)
            if sum(map(size,e))>p["composed_max_nodes"]:
                by["pair_too_large"]+=1
                continue
            check=a.verdict(e);by["composite_"+check.lower()]+=1
            if check!="PROVED":
                if check=="REFUTED" and len(examples)<2:
                    examples.append({"roles":[f,g],"derived_equation":j(e),"verdict":check})
                continue
            key=kpair(j(e));rep=meaning(key,keys)
            if e[0]==e[1]:
                by["syntactically_identical"]+=1
                continue
            reverse=body(eq,(g,(f,X)));rv=a.verdict(reverse)
            rc=checked_negative(a,reverse) if rv=="REFUTED" else None
            by["reverse_"+rv.lower()]+=1
            same=rep in known
            if rep in seen:
                by["duplicated_exact_derived_representation"]+=1
            else:
                seen.add(rep)
                by["already_observed_distinct" if same else "novel_distinct"]+=1
            steps.append({"ordered_actions":[f,g],"domain_action":j(arg),"domain_normal_form_sha256":digest(n),
                          "result":key,"result_equation":j(e),"common_normal_form_sha256":digest(a.nf(e[0])),
                          "already_observed_exact_result":same,"single_counterexamples":[negatives[f],negatives[g]],
                          "reversed_equation":j(reverse),"reversed_verdict":rv,"reversed_closed_counterexample":rc})
        need(by["composite_proved"]==len(steps)+by["syntactically_identical"],"positive proof receipt lost")
        result.append({**row,"state":"REFUTED","base_counterexample":counter,"counts":dict(by),"cases":steps,
                       "sample_failed_pairs":examples})
    return {"scope":scope,"sources":result,"bounded_native_normalization":a.normal_stats}
