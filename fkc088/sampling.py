"""Use actual ordered expansion returns. No proof or comparison enters acquisition."""
from collections import Counter
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need,raw
from fkc077.space import free,substitute
from fkc087.retrospective.basis import normal,walk,names,replace,values
from .second import rewrite,separate


def shape(key):
    lr=V.parse_key(key)
    return min(V.key(*V.norm_law(*p)[:2]) for p in (lr,lr[::-1]))


def neighbors(t,k):
    lr=V.parse_key(k)
    for path,sub in walk(t):
        for side in (0,1):
            p,q=lr[side],lr[1-side];env={}
            if V.match(p,sub,env) and V.tvars(q)<=env.keys():
                v=V.put_at(t,path,V.subst(q,env))
                if t!=v:yield v,[list(path),side]


def bridge(sides,parents):
    for start in (0,1):
        for j in (0,1):
            for middle,first in neighbors(sides[start],parents[j]):
                for target,second in neighbors(middle,parents[1-j]):
                    if target==sides[1-start]:
                        rewrite(sides[start],middle,first[0],parents[j],first[1])
                        rewrite(middle,target,second[0],parents[1-j],second[1])
                        return {"from":start,"first":j,"middle":V.J(middle),"positions":[first,second]}
    return None


def symbols(pair):return names(pair[0])|names(pair[1])


def countermodel(alg,retained,dropped,conclusion):
    mutable=symbols(conclusion)&symbols(dropped)-set().union(*(symbols(p) for p in retained))
    tried=[]
    for j in sorted(mutable):
        for label,new in values(alg).items():
            ans=[normal(alg,replace(v,{j:new})) for v in (*conclusion,*dropped)]
            if None in ans:state="UNKNOWN"
            elif ans[0]==ans[1]:state="NO_CHANGE"
            else:
                need(ans[2]!=ans[3],"changed conclusion without a changed premise")
                state="SEPARATED"
            tried.append([j,label,state])
            if state=="SEPARATED":
                separate(alg,retained,dropped,conclusion,[j],label,ans[:2])
                return {"trials":tried,"status":state,"witness":[j,label,ans[:2],ans[2:]]}
    return {"trials":tried,"status":"UNKNOWN" if any(r[2]=="UNKNOWN" for r in tried) else "NO_WITNESS","witness":None}


def tests(alg,row,role,selected):
    k=row["key"];j=row["slot"];parents=row["parents"];sides=V.parse_key(k)
    use=[V.parse_key(t) for t in selected];partner=V.parse_key(parents[1-j])
    path=bridge(sides,parents)
    claim={"ordinal":row["ordinal"],"role":role,"bridge":path,"models":[],"answers":[],"meaning":None}
    checked=[(normal(alg,l),normal(alg,r)) for l,r in [partner,sides]]
    if any(None in pair for pair in checked):return {**claim,"status":"UNKNOWN_OPEN"}
    need(all(x==y for x,y in checked),"false reported proof")
    claim["meaning"]=checked[1][0]
    if not free(claim["meaning"]):return {**claim,"status":"CONSTANT"}
    if not path:return {**claim,"status":"NO_TWO_STEP"}
    # Ground sanity check without identifying free variables in the open proof.
    diag=tuple(map(substitute,sides));seen=set()
    if all(alg.symbol(t) is not None for t in diag):
        for i in alg.order:
            x,y=(alg.probe(t,i) for t in diag)
            if None in (x,y):claim["answers"].append([i,None]);continue
            need(x==y,"ground disagreement");seen.add(x);claim["answers"].append([i,x])
            if len(seen)>=2:break
    claim["models"]=[countermodel(alg,use,partner,sides),
                     countermodel(alg,use[:role]+use[role+1:]+[partner],use[role],sides)]
    if len(seen)<2:state="GROUND_UNRESOLVED"
    elif all(v["status"]=="SEPARATED" for v in claim["models"]):state="VERIFIED"
    else:state="NO_DOUBLE_MODEL"
    return {**claim,"status":state}


def collect(p,r,alg,log,old,prior,start,end,events):
    j=str(p["periods"]);cy=log["audit"][j]["cycle"];rel=log["relations"][j]
    supplied=log["constructor_inputs_exact"][j]
    context={raw(h) for group in ("red","bal") for h in supplied[group]}
    sleep=set(cy["dormant_out_keys"]);snapshot=set(cy["active_out_keys"])
    need(snapshot==end and not end&sleep and context==set(cy["expansion_input_keys"]) and
         start==set(cy["carried_in_keys"]),"alignment of proof boundaries")
    incoming={e["child"] for e in rel["events"] if e["lane"]=="extract"}
    pre=context|start|incoming|set(cy["base_keys"])|set(cy["dormant_in_keys"])
    past={shape(k) for k in prior|pre}
    chosen=r["basis"]["levels"]["active"]["choice"] if r["basis"]["vote"] else []
    origins={};seen=set();data=[];witnesses=[]
    for pos,ev in enumerate(rel["events"],1):
        k=ev["child"];lane=ev["lane"]
        if lane=="extract" and k not in prior:origins.setdefault(k,[p["periods"],lane,ev["source"],pos])
        if lane!="expand":continue
        rec,=(v for v in events[k] if v["event"]==pos);parents=rec["parents"]
        sig=shape(k);fresh=sig not in past and sig not in seen;seen.add(sig)
        slots=[i for i,a in enumerate(parents) if a in chosen and i in rec["explicit"]]
        row={"ordinal":rec["ordinal"],"event":pos,"source":rec["source"],"key":k,"parents":parents,
             "explicit":rec["explicit"],"slots":slots,"younger":None,"fresh":fresh,"shape":sig,
             "active":k in end,"dormant":k in sleep}
        data.append(row)
        if not slots:row["status"]="NO_SOURCE";continue
        if len(slots)!=1 or len(parents)!=2 or rec["explicit"]!=[0,1] or rec["source"]!="crit_pair":
            row["status"]="NOT_AN_ORDERED_PAIR";continue
        u=slots[0];source,second=parents[u],parents[1-u];idx=chosen.index(source)
        need(source in start&context and second in context and source!=second,"unchanged actual roles")
        row.update(slot=u,role=idx);origin=old.get(second,origins.get(second))
        if origin is None or origin[0]<=old[source][0]:row["status"]="NOT_YOUNGER";continue
        row["younger"]=origin
        if not fresh:row["status"]="ALREADY_RECORDED";continue
        pair=V.parse_key(k);term=V.parse_key(second)
        if pair[0]==pair[1] or not all(V.tvars(v) for v in pair) or not any(V.tvars(z) for z in term):
            row["status"]="NOT_OPEN";continue
        if not (symbols(pair)|symbols(term))<=set(range(alg.k)):row["status"]="LATER_NAME";continue
        if len(witnesses)>=p["witness_cap"]:row["status"]="OUTSIDE_CAP";continue
        row["status"]="SELECTED";witnesses.append(tests(alg,row,idx,chosen))
    need(len(data)==len(log["calls"][j]["events"]),"incomplete native order")
    trial={"anchor_keys":chosen,"in_constructor":[k in context for k in chosen],"screen":data,"tests":witnesses,
            "earlier_and_pre":len(past),"terminal_active":sorted(end),"terminal_dormant":sorted(sleep),
            "first_extract":origins,"vocabulary":list(alg.ids[:alg.k]),"budget":p["witness_cap"]}
    from .checks import audit_screen
    need(audit_screen(r,trial,old,prior,pre,context),"different earlier census")
    return trial
