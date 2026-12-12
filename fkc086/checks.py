"""Independently enumerate forks from central links and verify selected programs and provenance."""
from collections import Counter,defaultdict
from itertools import product,combinations
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc085.algebra import chain
from fkc085.retrospective.factor import tup
from fkc085.retrospective.second import pack,run,divided,slice_at,noncommuting


def exact(tokens):
    stack=[]
    for t in reversed(tokens):
        if t=="A":stack.append(("A",stack.pop(),stack.pop()))
        elif t=="L":stack.append(("L",stack.pop()))
        elif t=="x":stack.append(("F",0))
        else:stack.append(("B",t))
    need(len(stack)==1,"bad prefix tree")
    return digest(stack[0])


def absent(word,marker):
    return not any(word[i:i+len(marker)]==marker for i,v in enumerate(word) if v=="L")


def validate(g,rec,p,probes,active,prior=None,previous=None):
    initial=previous is None;T=list(map(V.T,g["terms"]));edges={(u,v):key for u,v,key,*_ in g["edges"]}
    need(len(edges)==len(g["edges"]) and set(edges.values())<=active,"edge sources")
    H=rec["contexts"];atoms=rec["atoms"];forms=rec["forms"]
    need(H.keys()==forms.keys()=={q for q,v in g["forms"].items() if v[1]=="CLOSED_GROWTH"} and
         all(digest(t)==q for q,t in atoms.items()),"alphabet mismatch")
    A={q:pack(t) for q,t in atoms.items()};typed={k:pack(v) for k,v in H.items()}
    for k,h in typed.items():
        need(digest(H[k])==k and divided(h)==tuple(A[q] for q in forms[k]),"factor sequence")
    need(set(atoms)=={h for words in forms.values() for h in words},"extra atom")
    prior_atoms=set() if initial else set(previous["atoms"])
    gaps={(b,v):h for b,v,_,cat,h,*_ in g["gaps"] if cat=="CLOSED_GROWTH"}
    D=defaultdict(set);E=defaultdict(set)
    for u,v in edges:D[u].add(v);E[v].add(u)
    inputs=[(i,pack(z)) for i,z in probes];words={};nodes=Counter();ranks=[]
    eligible=set();fork_set=set();compared=0
    for i,j in edges:
        groups=defaultdict(dict)
        for b in E[j]-{i}:
            for v in D[i]-{j}:
                if (b,v) not in gaps:continue
                q=gaps[b,v];pair=(b,v)
                ks=[edges[u] for u in ((i,j),(i,v),(b,j))]
                sign=digest([g["terms"][t] for t in (i,j,b,v)])
                words[sign]=[q,*ks]
                if initial:label="initial"
                elif sign in previous["spelled"]:
                    need(previous["spelled"][sign]==words[sign],"changed label")
                    label="survived"
                elif ks[0] in previous["active"] and (
                        (ks[1] not in prior and ks[2] in previous["active"]) or
                        (ks[2] not in prior and ks[1] in previous["active"])):label="first"
                else:label="other"
                nodes[label]+=1
                if label=="other":continue
                for side in ((i,j,b,None),(i,j,None,v)):
                    fork_set.add(side);dest=groups[side,label]
                    token=(V.size(T[b])+V.size(T[v]),b,v)
                    dest[q]=min(dest.get(q,token),token)
        for side in {s for s,k in groups}:
            if initial:
                a=c=groups[side,"initial"];pairs=combinations(sorted(a),2)
            else:
                a=groups.get((side,"survived"),{});c=groups.get((side,"first"),{});pairs=product(a,c)
            for h,k in pairs:
                compared+=1;need(compared<=p["comparison_cap"],"different comparison budget")
                if h==k or not noncommuting(forms[h],forms[k]):continue
                if not initial and set(forms[k])<=prior_atoms:continue
                m=next((x for x,z in inputs if absent(typed[h],z) and absent(typed[k],z)),None)
                if m is None:continue
                _,b,v=a[h];_,d,w=c[k]
                price=sum(V.size(T[t]) for t in (i,i,i,j,j,j,b,v,d,w))
                ranks.append(((price,i,j,b,v,d,w,m),h,k));eligible.add(side)
    counts=rec["counts"]
    need(words==rec["spelled"] and dict(nodes)==rec["nodes"] and counts.get("compared",0)==compared and
         counts["eligible"]==len(ranks) and counts["forks_with_passive_link"]==len(fork_set) and
         counts["eligible_forks"]==len(eligible) and digest(sorted(ranks))==rec["ranking"],"coverage or roles")
    selected=sorted(ranks)[:p["witness_cap"]];tests=rec["tests"]
    need(len(tests)==len(selected),"selection length")
    passed=[]
    for index,(test,(token,h,k)) in enumerate(zip(tests,selected,strict=True)):
        _,i,j,b,v,d,w,m=token
        keys=[edges[t] for t in ((i,j),(i,v),(b,j),(i,w),(d,j))]
        need(tuple(test["choice"])==token and test["keys"]==keys and test["forms"]==[h,k] and ((b==d)!=(v==w)),"selection changed")
        if not initial:
            need(test["new_atoms"]==sorted(set(forms[k])-prior_atoms) and test["new_atoms"] and
                 set(keys[:3])<=set(previous["active"]) and len(set(keys)-prior)==1 and
                 test["unused_in_all_previous"]==all(absent(pack(t),dict(inputs)[m]) for t in previous["contexts"].values()),"old closure")
        y=test["witness"];maps=test["three_maps"]
        if y["status"]=="UNKNOWN":need(maps is None,"unverified projection");continue
        need(y["status"]=="VERIFIED" and len(maps)==4 and len(set(maps))==3 and
             (maps[0]==maps[2])==(v==w) and (maps[1]==maps[3])==(b==d) and
             [digest(z) for z in y["H"]]==[h,k] and y["atoms"]==[forms[h],forms[k]] and
             y["ground_marker"]==m and pack(y["ground_form"])==dict(inputs)[m] and
             y["entry"]==V.J(chain(T[j],m)) and y["premises"]==[digest(("F",0))]*5 and
             y["alphabet"]==[V.J(chain(T[j],T[bb],T[vv],T[i])) for bb,vv in ((b,v),(d,w))],"not the chosen projections")
        rows=y["readouts"];expected=[format(z,"b")[1:] for z in range(1,2**(p["short_bits"]+1))]
        need([e[0] for e in rows]==expected and len({e[1] for e in rows})==len({e[2] for e in rows})==len(rows),"words or collisions")
        for bits,x,z,n,r in rows:
            pure=("x",)
            for bit in reversed(bits):pure=run(typed[h if bit=="0" else k],pure)
            ground=run(pure,dict(inputs)[m])
            need(n==len(pure) and r==len(ground) and max(n,r)<=p["formula_node_cap"] and x==exact(pure) and z==exact(ground),"readout content or size")
        passed.append(index)
    return {"selected":len(tests),"verified":passed,"unknown":len(tests)-len(passed),"vote":bool(passed)}


def score(r,trial):
    d=Counter()
    for tag,t in [("initial",r),("terminal",trial)]:
        rec=t["report"];assessment=t["assessment"]
        for k,n in rec["counts"].items():d[tag+"_"+k]+=n
        d[tag+"_active_forms"]=len(rec["contexts"]);d[tag+"_atoms"]=len(rec["atoms"])
        d[tag+"_gaps_unknown"]=t["network_counts"].get("corner_UNKNOWN",0)
        d[tag+"_verified"]=len(assessment["verified"]);d[tag+"_unknown"]=assessment["unknown"]
        need(assessment["vote"]==bool(assessment["verified"]) and
             [i for i,x in enumerate(rec["tests"]) if x["witness"]["status"]=="VERIFIED"]==assessment["verified"],"witness mismatch")
    fresh=trial["fresh_links"];old=set(r["active_red"]+r["balanced"])
    now=set(trial["terminal"]["active_red"]+trial["terminal"]["balanced"])
    need(fresh.keys()<=now-old and all(x["key"]==k for k,x in fresh.items()),"new sources")
    for i in trial["assessment"]["verified"]:
        test=trial["report"]["tests"][i]
        need(len(set(test["keys"])&fresh.keys())==1 and set(test["keys"][:3])<=old&now and
             test["new_atoms"] and not set(test["new_atoms"])&r["report"]["atoms"].keys(),"no added atom")
    d["first_link_keys"]=len(fresh)
    d["new_passive_atoms"]=len(trial["report"]["atoms"].keys()-r["report"]["atoms"].keys())
    return {"counts":dict(d),"H1":r["assessment"]["vote"],"H2":trial["assessment"]["vote"]}
