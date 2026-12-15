"""Consecutive review bridges in the measured record. Never call the policy."""
from collections import Counter, defaultdict
from .cache_words import certify
from .use_log import kept
from .reentry_log import audit

from .evidence_log import audit as paired_audit
from hashlib import sha256
import json
TESTS=["practice","panel","evidence","different","assessed","target","credit","reachable","use","overall","conflict","specific"]
FORK_TESTS=["roots","direct","open","adjacent","body","certified","pair","opposed","target","switched","third","prior_heads"]
PRIOR_TESTS=["roots","eligible","proper","linked","retained","extended","target","closed","dual","switched","surplus","third"]
TRACK=["assigned","different","target","episode","x_hit","linked","third","opportunity","bridge","joined","favoured","after"]
WINDOWS=(20,24,28)

def inventory(samples,events,cuts,pages,cache):
    paths={}; full={}; accepted={}; menu={}
    for b in WINDOWS:
        menu[b]=pages[b]["actions"]
        assert all(q["actions"]==menu[b] for q in pages[b:b+4])
        before=pages[b]["rows_before"]
        full[b],=certify(menu[b],cache,[before])
        accepted[b]={}; paths[b]={}
        for note in samples:
            a=tuple(note["at"])
            if not b-4<a[0]<=b: continue
            m=events[a];u=m["pre"];f,x=u["pair"];y=m["answer"]
            if not(m["status"]=="ANSWER" and m["kind"]=="DIRECT" and y==u["bank"]
                   and note["readings"]["L"]==["available",m["returned"],True]):continue
            case=cuts[b]["procedures"].get(str(f)) or {}
            item=case.get("learner")
            if case.get("status")!="MAINTAIN"or not item or m["row"]not in item["support"]:continue
            assert y not in accepted[b]and m["row"]<before and cache[m["row"]]==[f,x,y]
            accepted[b][y]=a
            recipe=full[b].get(y)
            if recipe and len(recipe[0]) in (3,5,7):
                assert y not in menu[b]
                paths[b][y]=recipe
    assert sum(map(len,accepted.values()))==len(set().union(*accepted.values()))
    return paths,accepted,full

GROUPS=("all","equal","different","earned")
LABELS="LSEUXOG"

def compare(records):
    result={}
    fields="n changed head_changed recovered planned strict hits x_hits credits any_strict any_forecast no_copy measured_target censored".split()
    for k in GROUPS:
        g={lot:{f:0 for f in fields} for lot in "RB"}
        for rec in records:
            if k not in rec["groups"]:continue
            for f in fields:
                g[rec["lot"]][f]+=int(rec["flags"][f])
        r,b=g["R"],g["B"]
        g["assessed"]=min(r["n"],b["n"])>=3
        g["cross"]=r["strict"]*b["n"]-b["strict"]*r["n"]
        g["episode_cross"]=r["any_strict"]*b["n"]-b["any_strict"]*r["n"]
        g["positive"]=int(g["assessed"] and g["cross"]>0)
        g["episode_positive"]=int(g["assessed"] and g["episode_cross"]>0)
        g["x_cross"]=r["x_hits"]*b["n"]-b["x_hits"]*r["n"]
        g["x_positive"]=int(g["assessed"] and g["x_cross"]>0)
        result[k]=g
    return result

def strata(records):
    strata=defaultdict(Counter);rivals=defaultdict(Counter);joint=Counter()
    for r in records:
        test=r["baseline"]
        state=r["direction"]+"_"+test[1]+("_novel" if test[1]=="available" and test[3] else "_not_novel")
        diff="equal" if "equal" in r["groups"] else "different"
        key=f'{diff}:{r["length"]}:{state}:{r["lot"]}'
        strata[key].update({k:int(v)for k,v in r["flags"].items()})
        if r["flags"]["strict"]:
            for group in r["groups"]:
                for k,(status,answer)in r["ratings"].items():
                    rivals[group+":"+r["lot"]+":"+k].update(["n",status,answer])
            if r["flags"]["joined"]:
                joint["O:"+r["ratings"]["O"][1]+" G:"+r["ratings"]["G"][1]]+=1
    return dict(strata),dict(rivals),dict(joint)

def revised(samples,events,cuts,cache):
    """Independent reconstruction; only rows in the preceding four pages."""
    decisions={b:set() for b in WINDOWS}
    proof={}
    for b in WINDOWS:
        steps=Counter(); rows=[]
        current=cuts[b]["procedures"]; previous=cuts[b-4]["procedures"]
        for a in samples:
            at=tuple(a["at"])
            if not b-4<at[0]<=b: continue
            u=events[at]; z=u["pre"]; f,x=z["pair"]
            if u["status"]!="ANSWER" or u.get("kind")!="DIRECT" or f==x: continue
            steps["direct"]+=1
            old=(previous.get(str(f)) or {}).get("learner")
            case=current.get(str(f)) or {}
            body=case.get("learner")
            state,digest,_=a["readings"]["L"]
            if state!="available":continue
            steps["available"]+=1
            if u["returned"]==digest:continue
            steps["wrong"]+=1
            r=u["row"]; assert old and cache[r]==[f,x,u["answer"]]
            if case.get("status")!="REVISE" or not body:continue
            steps["revised"]+=1
            if body["code"]!=old["code"] or old["n"]!=body["n"]:continue
            steps["same_price_code"]+=1
            if body.get("guard")==old.get("guard") or r not in case["incumbent_objections"]:continue
            steps["witnesses"]+=1
            decisions[b].add(f)
            rows.append([f,r,list(at),digest,u["returned"]])
        proof[str(b)]=dict(funnel=dict(steps),witnesses=rows,heads=sorted(decisions[b]))
    return decisions,proof

def route_summary(seed,samples,events,trace,cuts,pages,cache,shapes,names,fresh,contains,later):
    paths,accepted,full=inventory(samples,events,cuts,pages,cache)
    challenged,proof=revised(samples,events,cuts,cache)
    probes=audit(seed,pages,later,cache,cuts,names,events,trace,paths,challenged,accepted)
    index={tuple(x["at"]):x for x in samples}
    episodes=defaultdict(list)
    for a,m in events.items():
        if a[0]>=21:episodes[a[:2]].append(a)
    def hit(a):
        m=events[a];return bool(fresh(m)and index[a]["readings"]["L"]==["available",m["returned"],True])
    def credit(a):
        return hit(a) and kept(index[a],events[a],cuts)
    debit=defaultdict(list)
    for page in pages:
        for e in page["debits"]:
            d=e["data"];debit[page["period"],d["ep"]].append(d)
    records=[];links={};rosters=[];windows={}
    for b in WINDOWS:
        ws=Counter()
        ws.update(accepted=len(accepted[b]),inventory=len(paths[b]),first_steps=sum(b<t<=b+4 for t,*_ in later))
        for y,(w,rows)in sorted(paths[b].items()):
            rosters.append(dict(cut=b,y=y,origin=accepted[b][y],recipe=w,rows=rows))
        prev={k:v for k,v in links.items() if v["review"]==b}
        for y,v in prev.items():
            assert y in accepted[b]and accepted[b][y]==tuple(v["at"])
            recipe=full[b].get(y);width=len(recipe[0])if recipe else 0
            v.update(width=width,accessible=y in paths[b])
            assert (width in (3,5,7))==v["accessible"]
            ws["previous"]+=1;ws["width_"+str(width)]+=1
        for d in probes:
            t,ep=d["period"],d["ep"]
            if not b<t<=b+4:continue
            y=d["y"];a=t,ep;ws["panels"]+=1
            touched=any(i[0] in challenged[b]for i in d["tests"])
            ws["changed_test"]+=int(touched)
            for slot,test in enumerate(d["tests"]):
                src=prev.get(d["look"][slot][0] if b==24 else y)
                if src is not None:
                    assert src["accessible"]
                    src["tested"]+=1;ws["tested_occurrences"]+=1
                    if src["first_test"]is None:src["first_test"]=[t,ep,test[0],test[1],test[2],test[3]]
            if d["lot"] is None:
                assert d["R"] is None and d["B"] is None
                ws["no_nominee"]+=1
                ws["no_aligned_pair" if b==24 else "no_novel_head"]+=1
                continue
            h=d["target"];lot=d["lot"];word=d["word"];n=len(word)
            assert y in paths[b] and list(paths[b][y][0])==word
            src=prev.get(y)
            if src is not None:assert src["tested"]and src["accessible"]
            actual=pages[t-1]["turns"][ep-1]
            ws["assigned"]+=1;ws[lot]+=1
            visible=sorted(episodes[a])
            strict=[e for e in visible if fresh(events[e])]
            actual_hits=[e for e in strict if hit(e)]
            contacts=[e for e in visible if y in events[e]["pre"]["pair"]]
            exact=[e for e in visible if events[e]["pre"]["pair"]==[h,y]]
            at=(t,ep,n+1)
            recovered=False;operand=False;birth=False;matches=False;supported=False
            z=row=None;root=None;plain=False;switched=False
            # Assignment is by input at a fixed receiver. Outside the
            # intervention interval both policies nominate the same action.
            same=b!=24
            assert lot in ("R","B")and h==d[lot]and pages[t-1]["actions"][actual[0]-1]==h
            group=["all","equal" if same else "different"]
            if same:
                assert not d["look"] and d["cue"] is None and d["R"]==d["B"]==h
                proposal=baseline=guarded=next(i for i in d["tests"] if i[0]==h)
            else:
                i,j=d["cue"][:2]
                assert d["R"]==h==d["B"] and 0<=i<4 and j==4+i and len(d["look"])==len(d["tests"])==8
                assert d["tests"][i][0]==h==d["tests"][j][0]
                assert d["look"][i if lot=="R" else j]==[y,n]
                guarded,baseline=d["tests"][i],d["tests"][j]
                proposal=guarded if lot=="R" else baseline
                if all(d["look"][k][0] in prev for k in (i,j)):group.append("earned")
            assert baseline[3] and baseline[1]=="available" and guarded[3] and guarded[1]=="available"
            assert proposal[3] and proposal[1]=="available" and proposal[0]==h
            direction="matched" if not same else "equal"
            if not same:ws["matched"]+=1
            xhit=False

            u=trace.get((t,ep,n));m=events.get(at)
            recovered=bool(u and u["mode"]=="cached" and u["answer"]==y)
            operand=bool(recovered and m and m["pre"]["pair"]==[h,y])
            assert (len(actual)>n)==recovered and (len(actual)>n+1)==operand
            assert len(debit[a])==min(len(actual),n+2) and debit[a][0]["ordinary"]==d["ordinary"]
            if operand:
                assert exact==[at]
                row=m["row"];z=m["answer"];birth=bool(fresh(m));matches=hit(at);supported=credit(at)
                plain=birth and not contains(shapes[z],shapes[y])
                assert index[at]["readings"]["X"]==["available",proposal[2],True]
                xhit=bool(birth and proposal[2]==m["returned"])
                assert matches==(xhit and proposal[1]=="available")
                if supported:
                    assert z not in links and h!=y and z!=y and row is not None
                    chain=(src["chain"] if src else [])+[z]
                    assert len(chain)==len(set(chain))
                    root=chain[0]
                    links[z]=dict(lot=lot,y=z,head=h,target=y,at=at,row=row,review=b+4,chain=chain,
                        width=None,accessible=None,tested=0,first_test=None,
                        nominations=[],operands=[],children=[],switches=[],other_contacts=[])
                    if src is not None:
                        assert src["row"]<row and b==src["review"]
                        src["children"].append(z)
                        switched=(h!=src["head"])
                        if switched:src["switches"].append(z)
            if src is not None:
                src["nominations"].append([t,ep,lot])
                if operand:src["operands"].append(at)
            changed=any(e["chosen"]!=e["ordinary"]for e in debit[a])
            ratings={}
            if birth:
                for k in LABELS:
                    state,dig,_=index[at]["readings"][k]
                    verdict=("abstain" if state!="available" else
                             "correct" if dig==m["returned"] else "wrong")
                    ratings[k]=[state,verdict]
            joined=supported and "earned" in group and lot=="R"
            favoured=bool(not same and lot=="R")

            flags=dict(n=True,changed=changed,head_changed=actual[0]!=d["ordinary"],recovered=recovered,planned=operand,strict=birth,hits=matches,x_hits=xhit,
                       credits=supported,no_copy=plain,switched=switched,any_strict=bool(strict),
                       any_forecast=bool(actual_hits),measured_target=bool(exact),censored=len(actual)<n+2,
                       joined=joined,favoured=favoured)
            records.append(dict(cut=b,at=a,head=h,target=y,origin=accepted[b][y],length=n,
                                lot=lot,proposal=proposal,
                                baseline=baseline,direction=direction,changed_test=touched,challenged_head=h in challenged[b],R=d["R"],B=d["B"],groups=group,
                                ordinary=pages[t-1]["actions"][d["ordinary"]-1],

                                actual=actual,row=row,answer=z,prior=src["at"]if src else None,
                                root=root,flags=flags,births=strict,forecast_hits=actual_hits,
                                ratings=ratings,measured=exact,contacts=contacts))
        for a,m in events.items():
            if not b<a[0]<=b+4:continue
            for u in set(m["pre"]["pair"]):
                if u in prev and a not in prev[u]["operands"]:
                    prev[u]["other_contacts"].append([*a,m["row"],bool(fresh(m))])
        windows[str(b)]=dict(ws)
    origins=[v for v in links.values() if v["review"]<32]
    assert all(v["accessible"] is not None for v in origins)
    groups=compare(records)
    third={x["chain"][0]for x in links.values() if len(x["chain"])==3}
    earned=groups["earned"];diff=groups["different"]
    for r in records:
        r["flags"]["after"]=bool(r["flags"]["joined"] and r["cut"]==24 and links[r["answer"]]["children"])
    counts=dict(assigned=len(records),
        different=sum(diff[k]["n"] for k in "RB"),target=diff["positive"],
        episode=diff["episode_positive"],linked=sum(bool(v["children"]) for v in origins),
        third=len(third),x_hit=diff["x_positive"],
        after=sum(bool(r["flags"]["after"]) for r in records),
        opportunity=int(earned["assessed"]),bridge=earned["positive"],
        joined=sum(r["flags"]["joined"]for r in records),
        favoured=sum(r["flags"]["favoured"]for r in records))
    assert set(counts)==set(TRACK)
    assert counts["assigned"]>=counts["different"]>=counts["joined"]>=counts["after"] and counts["favoured"]==diff["R"]["n"]
    assert len(origins)>=counts["linked"]>=counts["third"] and counts["opportunity"]>=counts["bridge"]
    assert counts["joined"]==earned["R"]["credits"]
    for k in ("R","B"):
        assert groups["all"][k]["n"]==groups["equal"][k]["n"]+diff[k]["n"]
        assert earned[k]["n"]<=diff[k]["n"]
        assert diff[k]["hits"]<=diff[k]["x_hits"]<=diff[k]["strict"]
    detail,rivals,joint=strata(records)
    assert sum(r["flags"]["credits"]for r in records)==len(links)
    assert len({tuple(e["at"])for e in records})==len(records)
    assert all(v["chain"][-1]==v["y"]and len(v["chain"])<=3 for v in links.values())
    return dict(counts=counts,prospect=prospect(probes,records,links,cuts,events,pages,windows,accepted,challenged[24],seed,paths[24]),proof=proof,roster=rosters,strata=detail,rivals=rivals,joint=joint,census=windows,groups=groups,records=records,
                credits=list(links.values()),third_roots=sorted(third),right_censored=len(links)-len(origins))

def _h(v):
    return sha256(json.dumps(v,separators=(",",":"),sort_keys=True,ensure_ascii=True,
                             allow_nan=False).encode("ascii")).hexdigest()

def panels145(seed,proof,samples,events,cuts,pages):
    """Independent eligibility and prior priority. No generation of forecasts."""
    panels={};logs={}
    for b in WINDOWS:
        evidence=proof[str(b)]
        heads=set(evidence["heads"])
        mistakes={(f,r) for f,r,_,_,_ in evidence["witnesses"]}
        entries=defaultdict(list)
        for i in samples:
            at=tuple(i["at"]);t,ep,j=at
            if not b-4<t<=b:continue
            e=events[at];h,x=e["pre"]["pair"]
            if h not in heads or h==x or e["status"]!="ANSWER" or e["kind"]!="DIRECT":continue
            state,pred,novel=i["readings"]["L"]
            if state!="available":continue
            row=e["row"]
            role="good" if pred==e["returned"] else "error"
            if role=="error" and (h,row) not in mistakes:continue
            entries[h,role,novel].append(row)
        audit_rows=[]
        ranked=[]
        for h in sorted(heads):
            case=cuts[b]["procedures"][str(h)]
            part=case["learner"]
            n=sum(len(part[x]) for x in ("positive","adverse","undefined"))
            cells=[[len(entries[h,k,u])for k in ("error","good")] for u in (False,True)]
            assert sum(x[0]for x in cells)==sum(f==h for f,r in mistakes)>0
            common=[bool(j) for j,v in enumerate(cells) if min(v)>0]
            a=dict(h=h,rows=n,pool=cells,stage="unpaired")
            audit_rows.append(a)
            if not common:continue
            if not 2<=n<=256:a["stage"]="size";continue
            v=min(common,key=lambda u:(_h(["stratum145",seed,b,h,u]),u))
            selected=[]
            for k in ("error","good"):
                selected.append(min(entries[h,k,v],key=lambda j:(_h(["row145",seed,b,h,k,j]),j)))
            item=[h,*selected,v]
            a.update(stage="cap",pair=item)
            ranked.append((_h(["panel145",seed,b,h]),item))
        panels[b]=sorted(z[1] for z in sorted(ranked)[:4])
        for a in audit_rows:
            if a.get("pair") in panels[b]:a["stage"]="enrolled"
        logs[str(b)]=audit_rows
        for page in pages[b:b+4]:
            opening=page["period"]==b+1
            for key,v in (("witness_heads",len(heads)),("witness_eligible",len(ranked)),
                          ("witness_scan",page["rows_before"] if panels[b] else 0)):
                assert page["cost"].get(key,0)==(v if opening else 0)
    return panels,logs

def decisions145(tags,index,events,fresh):
    """Only adjudicate choices anchored to the same actually observed root."""
    counters=Counter()
    matrix=Counter()
    rows=[]
    for at,(h,x,a,z) in sorted(tags.items()):
        t,ep,j=at
        e=events[at];u=index[at]
        assert t>=21 and h>=2 and h!=x and e["pre"]["pair"]==[h,x]
        assert type(a) is int and type(z) is int and a in (-1,0,1) and z in (-1,0,1)
        assert e["pre"]["om"]==(a+1)*3+(z+1)
        xs,xv,xn=u["readings"]["X"]
        assert xs in ("available","missing","bound")
        valid=e["status"]=="ANSWER" and e["kind"]=="DIRECT"
        counters["exposed"]+=1
        counters["pair_missing"]+=int(not a or not z)
        counters["a_missing"]+=int(not a)
        counters["b_missing"]+=int(not z)
        counters["no_truth"]+=int(not valid)
        counters["no_x"]+=int(xs!="available")
        rating="no_direct" if not valid else "no_x" if xs!="available" else ("right" if xv==e["returned"] else "wrong")
        outcome=[at,h,x,a,z,xs,xn,rating,False]
        rows.append(outcome)
        if rating not in ("right","wrong") or not a or not z:continue
        right=rating=="right"
        counters["direct"]+=1
        counters[rating]+=1
        counters["discord"]+=int(a!=z)
        matrix[rating+":"+(("+" if a==1 else "-")+("+" if z==1 else "-"))]+=1
        for label,gate in (("A",a),("B",z)):
            counters[label+"_score"]+=int(right==(gate==1))
            counters[label+"_accept"]+=int(right and gate==1)
            counters[label+"_veto"]+=int(not right and gate==-1)
        if a!=z:
            code=("rescue" if a==1 else "harm") if right else ("reverse" if a==1 else "shield")
            counters[code]+=1
            if right and xn and fresh(e):
                counters["construction" if a==1 else "lost"]+=1
                outcome[-1]=True
    c=counters
    assert c["exposed"]==len(rows)
    assert c["direct"]==sum(matrix.values())==c["right"]+c["wrong"]
    assert c["discord"]==c["rescue"]+c["shield"]+c["harm"]+c["reverse"]
    assert c["A_score"]-c["B_score"]==c["rescue"]+c["shield"]-c["harm"]-c["reverse"]
    ok=c["direct"]>=3 and min(c["wrong"],c["right"])>0
    c["opportunity"]=int(ok)
    c["target"]=int(ok and c["A_score"]>c["B_score"])
    c["safe"]=int(ok and c["A_veto"]>c["B_veto"] and c["A_accept"]>=c["B_accept"])
    return dict(c),dict(matrix),rows

def full_reference(tags,index,panels,cuts,pages,cache,shapes,names,events,fresh,totals,observations):
    """Join native permission to the two pre-existing mask decisions. No projection or refit."""
    from .reference_log import audit as native_permission
    from .flip_cells import classify
    signs=native_permission(tags,index,panels,cuts,pages,cache,shapes,names)
    assert set(signs)==set(tags) and len(tags)==len(observations)
    rows=[]
    for at,h,x,a,z,xs,xn,rating,strict_discord in observations:
        assert tags[at]==(h,x,a,z)
        fresh_hit=bool(rating=="right" and xn and fresh(events[at]))
        assert strict_discord==bool(fresh_hit and a and z and a!=z)
        rows.append([list(at),signs[at],a,z,rating,fresh_hit])
    tri=classify(rows)
    c=tri["counts"];s=tri["scores"]; exc=tri["excluded"]
    assert c["exposed"]==len(tags)==totals.get("exposed",0)
    assert c["direct"]==sum(tri["cells"].values())==totals.get("direct",0)
    assert c["error_only"]+c["correct_only"]==totals.get("discord",0)
    assert c["opportunity"]==totals["opportunity"]
    for k in ("right","wrong","A","B"):
        assert s[k]==totals.get(k+("_score" if k in ("A","B") else ""),0)
    for key,other in (("no_direct","no_truth"),("missing_A","a_missing"),
                      ("missing_B","b_missing"),("missing_either","pair_missing")):
        assert exc[key]==totals.get(other,0)
    assert exc["no_x"]<=totals.get("no_x",0)  # no_direct takes precedence here
    assert c["direct"]<=c["exposed"]-exc["no_x"]-exc["no_direct"]
    gain_A=s["F"]-s["A"]
    gain_B=s["F"]-s["B"]
    assert gain_B-gain_A==s["A"]-s["B"]
    return dict(rows=rows,full_minus_A=gain_A,full_minus_B=gain_B,**tri)

def _sites(l,r,rows,programs,head,shapes,lookup,work):
    """Only observed links. Never apply the recorded learner or evaluate a term."""
    from .frame_links import join
    from .shell import shell
    y,z=l["y"],r["y"]
    matches=join(l,r,programs[y][0],programs[z][0],rows["target"])
    assert len(matches)<=3840
    pos=bits=0;proof=None;sites=[];n=Counter()
    for i,t,k in rows["target"]:
        c,closed,size,mask=l["j"][i]
        p,q,u=r["s"][t];d=r["j"][k][0]
        assert p and c.startswith(p) and q.startswith(d) and len(q)>len(d)
        if c!=p:
            assert u>size
            continue
        assert size==u
        n["direct"]+=1
        local=None
        for j in range(len(l["s"])):
            if mask&(1<<j):
                a=matches[pos];pos+=1
                assert a[:4]==[i,t,k,j]
                w=a[5].replace("H","S")
                assert a[5].count("H")==1 and (local is None or local==w)
                local=w
        assert local and local[0]=="A"
        if closed:continue
        n["open"]+=1
        if q[:-1]!=d:continue
        n["adjacent"]+=1
        if c!="0":continue
        n["body"]+=1
        assert 0<=head<z and head!=y
        side=1<<int(q[-1])
        bits|=side
        work["queries"]+=1
        work["nodes"]+=sum(lookup(a,())[2] for a in (head,y,z))
        assert work["queries"]<=8192 and work["nodes"]<=3200000
        label,b=shell(shapes[head],shapes[y],shapes[z],q)
        assert label in ("context","unbound","head","proved") and type(b)is int and b>=0
        work[label]+=1
        if label=="proved":
            assert proof is None and b>0
            n["certified"]+=1
            proof=[i,t,k,side,local]
        sites.append([i,t,k,label,b])
    assert pos==len(matches) and len(sites)==n["body"]<=16
    assert n["certified"]<=n["body"]<=n["adjacent"]<=n["open"]<=n["direct"]
    return dict(parent=y,n=dict(n),sides=bits,proof=proof,sites=sites)

def structural(result,index,cuts,shapes,names,contains):
    """Two actual assemblies. Do not run any learner or issue new forecasts."""
    from .fragment_birth import index as build_index
    from .selector_trace import trace,same
    from .joint_build import build
    from .joint_link import link
    from .frame_tokens import normalize

    def path(s):
        return tuple(map(int,s))
    def sub(y,s):
        x=shapes[y]
        for j in path(s):
            x=x[j]
        return x
    def ratings(t):
        assert set(t)==set(LABELS) and t["X"]==t["L"]==["available","correct"]
        return [t[k][1] for k in LABELS]
    def mapped(left,right,i,r):
        c,closed,n,_=left["j"][i]
        p,q,_=right["s"][r]
        assert c.startswith(p)
        t=q+c[len(p):]
        y,z=left["y"],right["y"]
        assert lookup(y,path(c))==lookup(z,path(t))==(y,closed,n)
        assert same(sub(y,c),sub(z,t))
        return t

    links={x["y"]:x for x in result["credits"]}
    issued={r["answer"]:r for r in result["records"] if r["flags"]["credits"]}
    assert len(links)==len(issued)==len(result["credits"])<=768 and set(links)==set(issued)
    roots=sorted(y for y,x in links.items() if x["review"]<32)
    assert len(links)-len(roots)==result["right_censored"] and len(roots)<=512
    templates={};programs={};heads={}
    sites={};site_work=Counter();sites_seen=Counter()
    site_controls={c:{k:Counter() for k in LABELS} for c in ("body","certified")}
    _,lookup,work=build_index(shapes,[])
    receipts={};descriptors={};seen=Counter();clock=Counter()
    for y in sorted(links):
        v=links[y];at=tuple(v["at"]);a=issued[y];h,x,b=v["head"],v["target"],v["review"]-4
        assert b in WINDOWS and b<at[0]<=b+4 and 0<=x<y
        assert tuple(a["at"])==at[:2] and a["cut"]==b and x==a["target"]
        assert h==a["head"] and v["row"]==a["row"]
        j=index[at]
        assert j["cut"]==b and tuple(j["pair"])==(h,x)
        m=cuts[b]["procedures"][str(h)]["learner"]
        assert m is not None and _h([m["code"],m["guard"]])==j["learner"]
        assert j["readings"]["L"]==["available",names[y],True]
        tape=trace(m["code"],m["n"],shapes[x],shapes[y])
        receipt=build(x,y,shapes[y],tape,lookup)
        assert len(receipt["s"])==len(tape)
        assert receipt["x"]==x and receipt["y"]==y
        word,tree=normalize(m["code"],m["n"],receipt)
        assert 1<=len(word)<=m["n"]<=32 and word.count("A")<=15 and word.count("S")<=16
        assert _h(tree)==_h(m["code"]) and len(tape)==word.count("S")
        programs[y]=(word,tree);templates[str(y)]=[word,_h(tree)];heads[y]=h
        descriptors[y]=receipt
        receipts[str(y)]=dict(a=receipt,head=h,cut=b,at=at,row=v["row"],receiver=j["learner"],
                             ratings=ratings(a["ratings"]))
        seen["slots"]+=len(tape)
        seen["fresh"]+=len(receipt["j"])

    # Each credit child has one physical input. Keep just one target per outer
    # constructor (for composition), never a product of unrelated edge counts.
    arcs={};first_by_outer={};first_by_inner={}
    controls={c:{k:Counter() for k in LABELS} for c in ("all","target")}
    for y in roots:
        v=links[y];l=descriptors[y]
        for z in sorted(v["children"]):
            x=links[z];r=descriptors[z]
            assert z not in arcs and y==r["x"] and x["review"]==v["review"]+4
            assert v["row"]<x["row"] and v["review"]<x["at"][0]<=v["review"]+4
            yz=contains(shapes[z],shapes[y]);zy=contains(shapes[y],shapes[z])
            rows=link(l,r,yz,zy)
            for i,t in rows["retained"]:
                mapped(l,r,i,t)
                p=r["s"][t][0]
                seen["carried_proper" if p else "carried_whole"]+=1
            byk={};byi={}
            for i,t,k in rows["target"]:
                byk.setdefault(k,[i,t]);byi.setdefault(i,[t,k])
            first_by_outer[z]=byk;first_by_inner[z]=byi
            hit=bool(byk)
            rate=receipts[str(z)]["ratings"]
            for label in ("all","target")if hit else ("all",):
                seen["edges_"+label]+=1
                for key,status in zip(LABELS,rate,strict=True):
                    controls[label][key][status]+=1
            avail=all(rate[LABELS.index(k)]!="abstain" for k in "SEO")
            better=all(rate[LABELS.index(k)]=="wrong" for k in "SEO")
            assert not better or avail
            seen["seo_opportunity"]+=int(hit and avail)
            edge=_sites(l,r,rows,programs,heads[z],shapes,lookup,site_work)
            sites[z]=edge
            for label,number in edge["n"].items():
                sites_seen[label+"_sites"]+=number
                sites_seen[label+"_edges"]+=int(number>0)
            if edge["sides"]:
                sites_seen[("left","right","both")[edge["sides"]-1]+"_edges"]+=1
            for cond in site_controls:
                if not edge["n"].get(cond):continue
                assert hit
                for lab,status in zip(LABELS,rate,strict=True):
                    site_controls[cond][lab][status]+=1
                sites_seen[cond+"_opportunities"]+=int(avail)
                sites_seen[cond+"_triple_wrong"]+=int(better)
            closed=next((t for t in rows["target"] if l["j"][t[0]][1]),None)
            multi=next((t for t in rows["target"] if not l["j"][t[0]][1]),None)
            seen["open_target_edges"]+=int(multi is not None)
            seen["closed_target_edges"]+=int(closed is not None)
            clock[str(x["at"][0]-v["at"][0])]+=1
            for kind,values in rows.items():
                seen[kind]+=len(values)
            arcs[z]=dict(parent=y,contains_parent=yz,contains_child=zy,closed=closed,opened=multi,
                         n={k:len(t) for k,t in rows.items()},
                         first={k:t[0] for k,t in rows.items() if t},
                         switched=hit and x["head"]!=v["head"],surplus=hit and better,
                         available=hit and avail)

    census={};through={};total=Counter()
    flow={k:Counter() for k in ("all","eligible","proper","early_proper")}
    for y in roots:
        x=links[y];l=descriptors[y];kids=sorted(x["children"])
        f=dict.fromkeys(PRIOR_TESTS,False)
        f.update(roots=True,eligible=bool(l["j"]),proper=any(c for c,*_ in l["j"]),linked=bool(kids))
        for z in kids:
            a=arcs[z];assert a["parent"]==y
            for k in ("retained","extended","target","dual"):
                f[k]|=bool(a["n"][k])
            f["closed"]|=a["closed"] is not None
            for k in ("switched","surplus"):
                f[k]|=a[k]
            if x["review"]!=24 or y in through:continue
            r=descriptors[z]
            for w in sorted(links[z]["children"]):
                if y in through:break
                u=descriptors[w]
                common=sorted(set(first_by_outer[z])&set(first_by_inner[w]))
                if not common:continue
                k=common[0];i,t=first_by_outer[z][k];g,j=first_by_inner[w][k]
                atz=mapped(l,r,i,t);atw=mapped(r,u,k,g)
                d=r["j"][k][0]
                assert atz.startswith(d) and len(atz)>len(d)
                dest=atw+atz[len(d):];c=l["j"][i][0]
                assert lookup(w,path(dest))==lookup(y,path(c)) and same(sub(w,dest),sub(y,c))
                through[y]=[z,w,i,t,k,g,j,atz,atw,dest];f["third"]=True
        extra=dict(accessible=x["accessible"],tested=x["tested"]>0,nominated=bool(x["nominations"]),
                   operand=bool(x["operands"]),early=x["review"]==24,
                   seo=any(arcs[z]["available"]for z in kids))
        assert not f["linked"] or all(extra[k] for k in ("accessible","tested","nominated","operand"))
        assert f["proper"]<=f["eligible"] and f["target"]<=f["proper"]
        assert f["third"]<=f["target"]<=f["extended"]<=f["retained"]<=f["linked"]
        for sel,ok in zip(flow,(True,f["eligible"],f["proper"],f["proper"] and extra["early"]),strict=True):
            if ok:flow[sel].update({k:int(t) for k,t in {**f,**extra}.items()})
        census[str(y)]=dict(flags=f,exposure=extra)
        total.update({k:int(val) for k,val in f.items()})
    counts={k:total[k] for k in PRIOR_TESTS}
    assert counts["third"]==len(through) and seen["edges_all"]==len(arcs)<=512
    # Stream one parent at a time. All eligible occurrences for y refer to y[0].
    from .forks import forks
    forks_by_root={};sums=Counter();pairs=Counter()
    assert set(sites)==set(arcs)
    assert site_work["queries"]==sites_seen["body_sites"]
    assert site_work["proved"]==sites_seen["certified_edges"]==sites_seen["certified_sites"]
    for y in roots:
        f=dict.fromkeys(FORK_TESTS,False);f["roots"]=True
        table=[];v=links[y]
        for z in sorted(v["children"]):
            info=sites[z];assert info["parent"]==y
            for name,num in info["n"].items():
                f[name]|=num>0
            if not info["sides"]:continue
            side=via=0;word=""
            proof=info["proof"]
            if proof:
                i,t,k,side,word=proof
                r=descriptors[z];d=r["j"][k][0];q=r["s"][t][1]
                assert r["j"][k][3]&(1<<t) and q==d+str(side-1)
                assert descriptors[y]["j"][i][0]==r["s"][t][0]=="0"
                if v["review"]==24 and d=="0":
                    for w in sorted(links[z]["children"]):
                        proof2=sites[w]["proof"]
                        if proof2 is None or proof2[0]!=k:continue
                        g=proof2[1];dest=descriptors[w]["s"][g][1]+q[len(d):]
                        assert descriptors[w]["s"][g][0]==d
                        assert lookup(w,path(dest))==lookup(y,(0,))
                        assert same(sub(w,dest),sub(y,"0"))
                        via=w
                        break
            table.append([z,heads[z],info["sides"],side,word,via])
        assert len(table)<=256
        tally=forks(y,table)
        # Independent non-enumerative counts. Do not let repeated slots count
        # twice, and use the *same* certified pair for each intersection.
        left,right=({z:(h,a,vw) for z,h,_,t,a,vw in table if t==s} for s in (1,2))
        n=len(table);masks=Counter(t[2] for t in table)
        ambiguous=masks[3]
        nl,nr=(masks[i]+ambiguous for i in (1,2))
        L,R=len(left),len(right)
        W=Counter(a for h,a,vw in left.values())
        numbers=dict(pair=n*(n-1)//2,opposed=nl*nr-ambiguous*(ambiguous+1)//2,target=L*R,
                     switched=L*R-sum(W[a] for h,a,vw in right.values()),
                     prior_heads=sum(h<y for h,a,vw in left.values())*sum(h<y for h,a,vw in right.values()),
                     third=L*R-sum(not vw for h,a,vw in left.values())*sum(not vw for h,a,vw in right.values()))
        assert tally["n"]==numbers and set(tally["first"])==set(numbers)
        for k,num in numbers.items():
            assert bool(tally["first"][k])==(num>0)
            f[k]=num>0
        assert f["target"]<=f["opposed"]<=f["pair"]<=f["body"]<=f["adjacent"]<=f["open"]<=f["direct"]
        assert f["target"]<=f["certified"]<=f["body"] and f["direct"]<=census[str(y)]["flags"]["target"]
        assert not f["third"] or (f["target"] and y in through)
        assert set(f)==set(FORK_TESTS)
        forks_by_root[str(y)]=dict(flags=f,pairs=tally,rows=table)
        sums.update({k:int(a) for k,a in f.items()})
        pairs.update(numbers)
    assert pairs["pair"]<=65280
    detail=dict(counts={k:sums[k] for k in FORK_TESTS},census=forks_by_root,
                pair_counts={k:pairs[k] for k in ("pair","opposed","target","switched","prior_heads","third")},
                arcs={str(z):info for z,info in sites.items()},templates=templates,
                work=dict(site_work),seen=dict(sites_seen),
                controls={c:{k:dict(v) for k,v in cs.items()} for c,cs in site_controls.items()})
    parts=dict(counts=counts,census=census,receipts=receipts,arcs={str(k):v for k,v in arcs.items()},
                through={str(k):v for k,v in through.items()},work=work,seen=dict(seen),
                right_censored=result["right_censored"],lag=dict(clock),flow={k:dict(v) for k,v in flow.items()},
                controls={c:{k:dict(v) for k,v in cs.items()} for c,cs in controls.items()})

    return parts,detail

HORIZON_RATES=("target","distinct","credit","reachable","tested","nominated","operand","child")
HORIZON_FLAGS=("near far anchor partner different_head changed head_changed recovered planned "
               "censored strict hits target distinct credit reachable tested nominated operand child").split()

def rates(groups,arms="RB"):
    for table in groups.values():
        r,b=(table[k] for k in arms)
        table["assessed"]=min(r["n"],b["n"])>=3
        table["cross"]={k:r[k]*b["n"]-b[k]*r["n"] for k in HORIZON_RATES}
        table["wins"]={k:int(table["assessed"] and table["cross"][k]>0) for k in HORIZON_RATES}
    return groups

def prospect(probes,records,links,cuts,events,pages,windows,accepted,challenge,seed,visible):
    """One row per paid middle panel. All real policy allocations, including fallback."""
    def pack(x):return len(json.dumps(x,sort_keys=True,separators=(",",":")).encode("ascii"))
    def table(arms):
        return {arm:dict.fromkeys(["n"]+HORIZON_FLAGS,0) for arm in arms}
    def bill(bucket,flags):
        bucket["n"]+=1
        for name,num in flags.items():bucket[name]+=int(num)
    groups={k:table("EI") for k in ("all","different","near","far","agree","missing","tie","visible_only","immediate_only","aligned","conflict","strict_long","distinct","identical","immediate_long")}
    inner={k:table("RB") for k in ("all","E","I")}
    practice={k:[0,0,0] for k in (3,5,7)}
    indexed=0
    for d in probes:
        if not 21<=d["period"]<=24:continue
        indexed+=1
        if d["target"] is None:continue
        k=len(d["word"]);u=practice[k];u[0]+=1
        z=d["bank"];at=d["period"],d["ep"],k+1
        if accepted[24].get(z)!=at:continue
        m=events[at]
        projected=next(row for row in d["tests"] if row[3])
        if m["pre"]["pair"]==[d["target"],d["y"]] and m["returned"]==projected[2]:
            assert projected[0]==d["target"] and m["answer"]==z
            u[1]+=1
            u[2]+=int(z in visible)
    A,U,V=map(sum,zip(*practice.values()))
    assert 0<=V<=U<=A<=indexed<=256
    for key,val in zip(("indexed","appointments","supported","visible"),(indexed,A,U,V)):
        assert pages[24]["cost"].get("return_"+key,0)==val
    middle={tuple(r["at"]):r for r in records if r["cut"]==24}
    spent={k:Counter() for k in "LC"}
    count=Counter();rows=[]
    for d in probes:
        t,ep=d["period"],d["ep"]
        assert pack(dict(data=d,seal=_h(d)))<=2249
        tests=d["tests"];n=len(tests)
        assert 2<=n<=8 and 21<=t<=32
        for row in tests:spent["L"][row[1]]+=1
        if not 25<=t<=28:
            count["inputs"]+=1
            first=next((p for p in tests if p[3]),None)
            assert len(set(w[0] for w in tests))==n
            assert d["cue"] is None and not d["look"] and d["R"]==d["B"]==(first[0] if first else None)
            continue
        count["panel"]+=1;count["inputs"]+=n;count["middle_slots"]+=n
        head=tests[0][0];heads=[u[0] for u in tests];v=d["look"]
        assert n==len(v)==len({p[0] for p in v})==8 and heads[:4]==heads[4:]
        assert len(set(heads))==4
        policy=emp=imm=flag=route=None
        assert all(y in accepted[24] and y not in heads and (k in (3,5) if i<4 else k==7) for i,(y,k) in enumerate(v))
        count["comparisons"]+=4
        left=any(p[3] for p in tests[:4]);right=any(p[3] for p in tests[4:])
        count[("both" if right else "only_near") if left else ("only_far" if right else "neither")]+=1
        count["near_novel_slots"]+=sum(p[3] for p in tests[:4])
        count["far_novel_slots"]+=sum(p[3] for p in tests[4:])
        pairs=[(tests[i][2]==tests[i+4][2],i,i+4) for i in range(4) if tests[i][3] and tests[i+4][3]]
        count["possible_pairs"]+=len(pairs)
        count["off_diagonal"]+=int(left and right and not pairs)
        anchor=bool(tests[0][3] and tests[4][3])
        assert not anchor or pairs
        is_q=head in challenge
        flags=dict.fromkeys(HORIZON_FLAGS,False)
        flags.update(near=left,far=right,anchor=anchor,target=bool(pairs),
                     partner=bool(not anchor and pairs))
        lot=d["lot"];z=row=h=y=i=j=None
        if not pairs:
            assert d["R"] is d["B"] is d["target"] is lot is d["cue"] is None
            assert d["y"]==v[0][0] and not d["rows"] and not d["word"] and (t,ep) not in middle
            count["no_lot"]+=1
        else:
            same,i,j=min(pairs);h=heads[i];y=d["y"]
            assert d["R"]==d["B"]==d["target"]==h==heads[j]
            assert lot in ("R","B") and left and right
            payload=[seed,t,ep,h,v[i][0],v[j][0],d["before"],d["bank"]]
            toss=(i,j)[int(_h(["tie159"]+payload),16)%2]
            policy="EI"[int(_h(["policy159"]+payload),16)%2]
            n1,u1,v1=practice[v[i][1]];n2,u2,v2=practice[v[j][1]]
            dx=v1*n2-v2*n1;dz=u1*n2-u2*n1
            if min(n1,n2)<3:
                emp=imm=toss;flag=0
            else:
                emp=i if dx>0 else j if dx<0 else toss
                imm=i if dz>0 else j if dz<0 else toss
                if not dx and not dz:flag=1
                elif not dz:flag=2
                elif not dx:flag=3
                else:flag=4 if dx*dz>0 else 5
            route=("missing","tie","visible_only","immediate_only","aligned","conflict")[flag]
            count[route]+=1
            if flag in (2,4,5):count["prefer_near" if emp==i else "prefer_far"]+=1
            if flag in (3,4,5):count["instant_near" if imm==i else "instant_far"]+=1
            count["disagree" if emp!=imm else "agreement"]+=1
            assert d["cue"]==[i,j,n1,u1,v1,n2,u2,v2,emp,imm,flag,policy]
            slot=i if lot=="R" else j
            assert slot==(emp if policy=="E" else imm)
            rec=middle.pop((t,ep))
            assert rec["lot"]==lot and rec["head"]==h and rec["target"]==y
            assert rec["proposal"]==tests[slot] and [y,rec["length"]]==v[slot]
            assert rec["challenged_head"]==(h in challenge)
            assert ("earned" in rec["groups"])==all(v[k][0] in links and links[v[k][0]]["review"]==24 for k in (i,j))
            count["assigned"]+=1;count["rank"]+=2
            count["equal" if same else "distinct"]+=1
            count["three" if v[i][1]==3 else "five"]+=1
            f=rec["flags"];z=rec["answer"];row=rec["row"]
            prev=links[z] if f["credits"] else None
            if prev:
                assert prev["review"]==28 and tuple(prev["at"][:2])==(t,ep) and prev["row"]==row
                assert all(links[k]["review"]==32 and links[k]["target"]==z for k in prev["children"])
            flags.update({k:f[k] for k in ("changed","head_changed","recovered","planned","censored","strict","hits")})
            flags.update(different_head=h!=head,distinct=not same,credit=bool(prev),
                         reachable=bool(prev and prev["accessible"]),tested=bool(prev and prev["tested"]),
                         nominated=bool(prev and prev["nominations"]),operand=bool(prev and prev["operands"]),
                         child=bool(prev and prev["children"]))
            assert flags["planned"]!=flags["censored"] and flags["planned"]>=flags["strict"]>=flags["hits"]>=flags["credit"]
            assert flags["credit"]>=flags["reachable"]>=flags["tested"]>=flags["nominated"]>=flags["operand"]>=flags["child"]
            assert not flags["partner"] or flags["different_head"]
            for label in ("all",policy):bill(inner[label][lot],flags)
            for label in ("all",route):bill(groups[label][policy],flags)
            bill(groups["distinct" if flags["distinct"] else "identical"][policy],flags)
            if emp!=imm:
                assert flag in (2,3,5)
                if flag in (2,5) and emp==j:bill(groups["strict_long"][policy],flags)
                if flag in (3,5) and imm==j:bill(groups["immediate_long"][policy],flags)
                for label in ("different","near" if emp==i else "far"):
                    bill(groups[label][policy],flags)
            else:bill(groups["agree"][policy],flags)
        assert set(flags)==set(HORIZON_FLAGS) and all(type(k)is bool for k in flags.values())
        data=[t,ep,policy,head,is_q,lot,h,y,row,z,i,j,emp,imm,flag,
              "".join(str(int(flags[k])) for k in HORIZON_FLAGS)]
        assert pack(data)+1<=480
        rows.append(data)
    for k,cap in (("L",6144),("C",0)):
        u=spent[k];n=sum(u.values());real=n-u["outside"]
        units=sum(q["cost"].get("return_"+k+"_weight",0) for q in pages)
        assert 0<=real<=n<=cap and real<=units<=32*real
        assert real==sum(q["cost"].get("return_"+k+"_calls",0) for q in pages)
        u.update(attempts=n,active=real,weight=units)
    for key,cap in (("inputs",2560),("comparisons",1024),("rank",512)):
        assert sum(q["cost"].get("return_"+key,0) for q in pages)==count[key]<=cap
    count["first_steps"]=windows["24"]["first_steps"]
    count["capped"]=sum(len(q["turns"])-q["returns"][-1]["data"]["ep"] for q in pages[24:28] if len(q["returns"])==64)
    count["ineligible"]=count["first_steps"]-count["panel"]-count["capped"]
    assert count["capped"]>=0 and count["ineligible"]>=0
    assert not middle and count["assigned"]==count["both"]-count["off_diagonal"]==count["panel"]-count["no_lot"]<=256
    assert count["panel"]==len(rows)==sum(count[k] for k in ("both","only_near","only_far","neither"))
    assert count["assigned"]==count["equal"]+count["distinct"]==count["three"]+count["five"]
    full=groups["all"];diff=groups["different"]
    for arm in "EI":
        for k,v in full[arm].items():
            assert v==sum(groups[stage][arm][k] for stage in ("missing","tie","visible_only","immediate_only","aligned","conflict"))
            assert v==groups["distinct"][arm][k]+groups["identical"][arm][k]
            assert v==diff[arm][k]+groups["agree"][arm][k]
            assert diff[arm][k]==groups["near"][arm][k]+groups["far"][arm][k]
            assert v==sum(inner[arm][lot][k] for lot in "RB")
    assert count["assigned"]==sum(full[a]["n"] for a in "EI")
    assert count["visible_only"]+count["aligned"]+count["conflict"]==count["prefer_near"]+count["prefer_far"]
    assert count["immediate_only"]+count["aligned"]+count["conflict"]==count["instant_near"]+count["instant_far"]
    assert count["rank"]==count["assigned"]*2
    assert count["disagree"]==sum(diff[a]["n"] for a in "EI")
    assert count["assigned"]==count["agreement"]+count["disagree"]
    rates(groups,"EI");rates(inner)
    c=dict(practice=V,panel=count["assigned"],evidence=count["assigned"]-count["missing"],
           different=count["disagree"],assessed=int(diff["assessed"]),
           target=diff["wins"]["child"],credit=diff["wins"]["credit"],
           reachable=diff["wins"]["reachable"],use=diff["wins"]["operand"],
           overall=full["wins"]["child"],conflict=groups["conflict"]["wins"]["child"],
           specific=groups["strict_long"]["wins"]["child"])
    assert set(c)==set(TESTS)
    p=dict(counts=c,groups=groups,inner=inner,practice={str(k):v for k,v in practice.items()},
           panels=dict(count),spending=spent,flags=HORIZON_FLAGS,indexed=indexed,
           columns="t ep policy anchor challenged lot h y row z i j visible immediate evidence flags".split())
    assert pack(p)+12<=45000
    return dict(p,rows=rows)

def observe(seed,samples,events,trace,cuts,pages,cache,shapes,names,fresh,contains,later):
    result=route_summary(seed,samples,events,trace,cuts,pages,cache,shapes,names,fresh,contains,later)
    plans,ledger=panels145(seed,result["proof"],samples,events,cuts,pages)
    tags=paired_audit(seed,pages,cuts,plans,cache,shapes)
    index={tuple(u["at"]):u for u in samples}
    totals,table,observations=decisions145(tags,index,events,fresh)
    models=[];different=0
    for b in WINDOWS:
        for h,err,good,bit,left,right in pages[b]["witness"]["data"]["models"]:
            d=(left["mode"],left["guard"])!=(right["mode"],right["guard"])
            different+=int(d)
            models.append([b,h,err,good,bit,left,right,d])
    assert len(models)==sum(map(len,plans.values()))<=12
    continuity=result.pop("counts")
    tri=full_reference(tags,index,plans,cuts,pages,cache,shapes,names,events,fresh,totals,observations)
    pieces,forks=structural(result,index,cuts,shapes,names,contains)
    counts=result["prospect"]["counts"]
    assert pieces["counts"]["linked"]==continuity["linked"]
    assert forks["counts"]["direct"]<=pieces["counts"]["target"]
    assert forks["counts"]["third"]<=pieces["counts"]["third"]<=continuity["third"]
    assert len(json.dumps({"prospect":result["prospect"],"parts":pieces,"forks":forks},sort_keys=True,separators=(",",":")).encode("ascii"))<=4000000
    assert set(counts)==set(TESTS) and len(TESTS)==12
    result.update(counts=counts,parts=pieces,forks=forks,continuity=continuity,reference=tri,
                  omission=dict(census=ledger,models=models,observations=observations,matrix=table,
                                totals=totals,contrast=different))
    return result
