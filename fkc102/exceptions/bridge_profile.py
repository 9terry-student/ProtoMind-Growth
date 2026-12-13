"""Exploratory gate profile, not a counterfactual run or an evaluator-supplied solution.
No application, proof search, open-law test, candidate injection or feedback.
Compare what the earlier restriction profile could have seen from actual cache
rows with the *same* rows plus exact prior measured bridge evidence. No row is
added to the cache and no mechanically possible head is claimed successful.
"""
from collections import Counter
from fkc045 import verify as V
from fkc102.archive import read
from fkc102.retention import HOME
from fkc102.escrow import require as need

def census(row,arm):
    s=row["seed"];p="confirmatory"
    actors,seal=read({"cohort":p},HOME,s,focus=arm);d=actors[arm]
    need(seal==row["binding"]and row["status"]=="PASSED"and d["latest"]==row["terminal"][arm]["state_digest"],"not independently reconstructed")
    cp=d["state"];ids=cp["online_theory"]["teids"];raw=cp["app_cache"]
    need(len(ids)==len(set(ids))==36,"wrong names")
    pg={u["period"]:u for u in cp["inquiry"]["pages"]}
    obs=row["outcome"]["details"][arm]["observed"]
    out=[];denied={};seen=set()
    for u in obs:
        if u["decision"]=="BRIDGE_COUNTEREXAMPLE"and u["residual"]:denied.setdefault(u["key"],u["t"])
    for t in (180,184):
        questions=[k for k,a in denied.items()if a<t]
        if not questions:continue
        n=pg[t]["rows_before"];m=pg[t]["bank_before"]
        tape={(a,b):(i,y)for i,(a,b,y)in enumerate(raw[:n])}
        need(len(tape)==n,"not a cache")
        # Only physical images accessed before the review-period plan.
        positions={v:h for h,v in enumerate(ids)}
        images=[{} for a in ids]
        for (a,x),(i,y) in tape.items():
            if y is not None and a in positions:images[positions[a]].setdefault(y,i)
        compositions={}
        for f,outer in enumerate(images):
            for g,inner in enumerate(images):
                if f==g:continue
                chain={}
                for mid,i in inner.items():
                    j,y=tape.get((ids[f],mid),(None,None))
                    if y is not None:chain.setdefault(y,[i,j])
                if len(chain)>=2:compositions[f,g]=chain
        def value(a,x):
            if type(a)is int:return ids[a]
            if V.is_var(a):return x
            l=value(a[0],x)
            if l is None:return None
            r=value(a[1],x)
            return None if r is None else tape.get((l,r),(None,None))[1]
        def menu(ys,ns):
            single=[];double=[]
            for h,image in enumerate(images):
                if len(image)>=2 and not ns&image.keys()and len(ys&image.keys())>=2:single.append(h)
            for (f,g),image in compositions.items():
                if ns&images[f].keys()and not ns&image.keys()and len(ys&image.keys())>=2:double.append([f,g])
            return dict(singles=len(single),nested=len(double))
        for k in questions:
            terms=V.parse_key(k)
            need(set.union(*map(V.tvars,terms))=={0},"not unary")
            pos=set();neg=set();obsvals={}
            for x in range(m):
                a=value(terms[0],x)
                if a is None:continue
                b=value(terms[1],x)
                if b is None:continue
                (pos if a==b else neg).add(x)
                obsvals[x]=(a,b)
            used=[q for q in obs if q["t"]<t and q["key"]==k]
            yes=set(pos);no=set(neg);evidence=[]
            for u in used:
                q=pg[u["t"]]["plans"][u["j"]]
                x=u["argument"];r=u["row"];i=q["side"]
                need(x<m and r<n and q["bridge"]["input"]==x and
                     raw[r]==[*u["root"],u["answer"]]and u["answer"]is not None,"unwitnessed reply")
                genuine=obsvals.get(x)
                if genuine is not None:need(genuine[i]==u["answer"]and genuine[1-i]==u["forecast"],"inconsistent attribution")
                (yes if u["answer"]==u["forecast"]else no).add(x)
                evidence.append([r,x,genuine is not None,u["residual"],u["decision"]])
            need(not yes&no,"incompatible evidence")
            small=sum(map(V.size,terms))<=5
            one=max(V.size(V.subst(a,{0:(0,("V",0))}))for a in terms)
            two=max(V.size(V.subst(a,{0:(0,(1,("V",0)))}))for a in terms)
            act=menu(pos,neg);added=menu(yes,no)
            gates=not small and (one<=11 and added["singles"]>0 or two<=11 and added["nested"]>0)
            preceding=[[q["period"],ev["slot"]]for q in pg.values()if q["period"]<t for ev in q["trials"]
                    if ev["status"]=="COUNTEREXAMPLE"and q["plans"][ev["slot"]]["proposal"]==k]
            actual=[name for name in ("ranges","nested") if k in [u["parent"]for u in pg[t]["search"][name]["menu"]]]
            out.append(dict(t=t,key=k,first=t==min(h for h in (180,184)if h>denied[k]),first_objection=denied[k],
                size=[one,two],native_size=small,binding_count=m,cut=n,observations=evidence,ordinary_refuted=preceding,
                actual_docket=actual,physical=dict(positive=len(pos),negative=len(neg),**act),
                plus_bridge=dict(positive=len(yes),negative=len(no),**added),eligible_shape_and_two_hits=gates))
            seen.add(k)
    return dict(seed=s,arm=arm,cuts=out,censored=[q for q in denied if q not in seen])

def analyze(rows):
    data=[census(r,a)for r in rows for a in ("W","M")]
    result={}
    for a in ("W","M"):
        cuts=[z for r in data if r["arm"]==a for z in r["cuts"]]
        first=[z for z in cuts if z["first"]]
        def summary(xs):
            return dict(total=len(xs),ordinary_negative=sum(bool(z["ordinary_refuted"])for z in xs),
                challenge_still_nonphysical=sum(not any(x[2]and x[3]and x[4]=="BRIDGE_COUNTEREXAMPLE" for x in z["observations"])for z in xs),
                small=sum(z["native_size"]for z in xs),single_size_ok=sum(z["size"][0]<=11 for z in xs),
                nested_size_ok=sum(z["size"][1]<=11 for z in xs),
                two_cached=sum(z["physical"]["positive"]>=2 for z in xs),
                two_with_bridge=sum(z["plus_bridge"]["positive"]>=2 for z in xs),
                hits_with_negative_separation=sum(z["plus_bridge"]["singles"]+z["plus_bridge"]["nested"]>0 for z in xs),
                both_shape_and_hits=sum(z["eligible_shape_and_two_hits"]for z in xs),
                docket=sum(bool(z["actual_docket"])for z in xs))
        result[a]={"first":summary(first),"cuts_repeated":summary(cuts),
                   "right_censored":sum(len(r["censored"])for r in data if r["arm"]==a)}
    return dict(status="EXPLORATORY_PROFILE_ONLY",counts=result,histories=data,
        scope="Same witnessed images only, before the period of each calendar review. Distinct literal per history, first strictly subsequent review; repeated cuts not additional discoveries. A mechanical intersection neither schedules a proof nor shows existence of a valid law. No bridge entry can directly enter the actual stock docket.")
