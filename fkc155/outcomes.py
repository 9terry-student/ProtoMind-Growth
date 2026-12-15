"""Consecutive review bridges in the measured record. Never call the policy."""
from collections import Counter, defaultdict
from .cache_words import certify
from .use_log import kept
from .reentry_log import audit

from .evidence_log import audit as paired_audit
from hashlib import sha256
import json
TESTS=["prior","recalled","alternative","different","assessed","credit","reachable","target","chain","distinct","specific","short"]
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
            src=prev.get(y)
            touched=any(i[0] in challenged[b]for i in d["tests"])
            ws["changed_test"]+=int(touched)
            for test in d["tests"]:
                if src is not None:
                    assert src["accessible"]
                    src["tested"]+=1;ws["tested_occurrences"]+=1
                    if src["first_test"]is None:src["first_test"]=[t,ep,test[0],test[1],test[2],test[3]]
            if d["lot"] is None:
                assert d["R"] is None and d["B"] is None
                ws["no_nominee"]+=1
                ws["neither"]+=1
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
            # Only already earned, immediately preceding credits define eligibility.
            same=d["R"]==d["B"]
            assert lot in ("R","B")and h==d[lot]and pages[t-1]["actions"][actual[0]-1]==h
            group=["all","equal"if same else"different"]
            baseline=next(i for i in d["tests"] if i[0]==d["B"])
            proposal=next(i for i in d["tests"] if i[0]==h)
            guarded=next(i for i in d["tests"] if i[0]==d["R"])
            assert baseline[3] and baseline[1]=="available" and guarded[3] and guarded[1]=="available"
            assert proposal[3] and proposal[1]=="available"
            direction="matched" if not same else "equal"
            if not same:
                assert b==24 and len(d["look"])==len(d["tests"]) and 2<=d["cue"]<y
                ws[direction]+=1

            if not same and src is not None:group.append("earned")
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
    return dict(counts=counts,prospect=prospect(probes,records,links,cuts,events,pages,windows,accepted),proof=proof,roster=rosters,strata=detail,rivals=rivals,joint=joint,census=windows,groups=groups,records=records,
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

HORIZON_GROUPS=("all","equal","different","earned","distinct","short")
HORIZON_RATES=("credit","reachable","target")
HORIZON_FLAGS=("recalled alternative matched distinct short chosen_joint changed head_changed recovered "
               "planned strict hits credit reachable tested nominated operand target").split()

def rates(groups):
    for table in groups.values():
        r,b=table["R"],table["B"]
        table["assessed"]=min(r["n"],b["n"])>=3
        table["cross"]={k:r[k]*b["n"]-b[k]*r["n"] for k in HORIZON_RATES}
        table["wins"]={k:int(table["assessed"] and table["cross"][k]>0) for k in HORIZON_RATES}
    return groups

def prospect(probes,records,links,cuts,events,pages,windows,accepted):
    """Audit historical co-use without calling the learner, scoring absent outcomes or conditioning on later events."""
    def pack(x):return len(json.dumps(x,sort_keys=True,separators=(",",":")).encode("ascii"))
    middle={};spent={k:Counter() for k in "LC"}
    count=Counter();attempts=Counter();total=Counter();joint=Counter();success={}
    origin={b:{y:events[a]["pre"]["pair"][0] for y,a in accepted[b].items()} for b in (20,24)}
    count["origin"]=sum(len(values) for values in origin.values())
    for d in probes:
        t,ep=d["period"],d["ep"]
        assert pack(dict(data=d,seal=_h(d)))<=2249
        tests=d["tests"];n=len(tests)
        assert 2<=n<=8 and len(set(w[0] for w in tests))==n
        first=next((p for p in tests if p[3]),None)
        for row in tests:spent["L"][row[1]]+=1
        if not 25<=t<=28:
            assert d["cue"] is None and not d["look"] and d["R"]==d["B"]==(first[0] if first else None)
            if t>28:continue
            assert 21<=t<=24
            count["indexed"]+=1
            if d["lot"] is None:continue
            p=origin[20][d["y"]];h=d["target"];z=d["bank"]
            attempts[h]+=1;count["appointments"]+=1
            at=(t,ep,len(d["word"])+1)
            if accepted[24].get(z)!=at:continue
            m=events[at]
            assert z not in success and m["pre"]["pair"]==[h,d["y"]] and m["answer"]==m["pre"]["bank"]==z
            assert h==first[0]==origin[24][z] and m["returned"]==first[2]
            assert m["status"]=="ANSWER" and m["kind"]=="DIRECT"
            success[z]=(p,h);total[h]+=1;joint[p,h]+=1
            continue
        count["panels"]+=1
        p=d["cue"]
        assert p==origin[24][d["y"]] and 2<=p<d["y"]
        v=[[attempts[row[0]],total[row[0]],joint[p,row[0]]] for row in tests]
        assert d["look"]==v and all(0<=b<=a<=m<=256 for m,a,b in v)
        count["counts"]+=3*n;count["comparisons"]+=n*(n-1)//2
        count["receivers"]+=n
        count["experienced_slots"]+=sum(a>0 for _,a,b in v)
        count["co_slots"]+=sum(b>0 for _,a,b in v)
        count["novel_slots"]+=sum(bool(row[3]) for row in tests)
        candidates={i for i,w in enumerate(tests) if w[3] and v[i][1]}
        yes={i for i in candidates if v[i][2]}
        no=candidates-yes
        rival=bool(yes and no)
        count["recalled"]+=bool(yes);count["alternative"]+=rival
        count["co_panel"]+=any(b for _,a,b in v)
        if not first:
            assert d["R"] is d["B"] is d["target"] is d["lot"] is None
            count["no_lot"]+=1
            continue
        pairs=[(tests[i][2]==tests[j][2],min(i,j),max(i,j),i,j)
               for i in yes for j in no if v[i][1]==v[j][1]]
        count["success_matched"]+=bool(pairs);count["success_pairs_possible"]+=len(pairs);pairs=[w for w in pairs if v[w[3]][0]==v[w[4]][0]];count["both_pairs_possible"]+=len(pairs)
        diff=bool(pairs)
        if diff:
            same,_,_,i,j=min(pairs)
            assert v[i][:2]==v[j][:2] and v[i][0]>=v[i][1]>=v[i][2]>0==v[j][2]
            count["different"]+=1
            count["distinct"]+=int(not same)
            count["short"]+=int(len(d["word"])<=5)
        else:
            i=j=tests.index(first);same=True
        assert d["R"]==tests[i][0] and d["B"]==tests[j][0]
        assert d["lot"] in ("R","B") and (t,ep) not in middle
        middle[t,ep]=(d,bool(yes),rival,diff,not same,v[i],v[j])
    count["prior"]=len(success)
    count["excluded_exposure"]=count["success_matched"]-count["different"]
    assert count["alternative"]>=count["success_matched"]>=count["different"] and sum(attempts.values())==count["appointments"]<=count["indexed"]<=256 and all(k<=attempts[h] for h,k in total.items())
    assert len(success)==sum(total.values())==sum(joint.values())<=count["indexed"]<=256
    count["success_heads"]=len(total);count["success_pairs"]=len(joint)
    for k,cap in (("L",6144),("C",0)):
        u=spent[k];n=sum(u.values());real=n-u["outside"]
        units=sum(q["cost"].get("return_"+k+"_weight",0) for q in pages)
        assert 0<=real<=n<=cap and real<=units<=32*real
        assert real==sum(q["cost"].get("return_"+k+"_calls",0) for q in pages)
        u.update(attempts=n,active=real,weight=units)
    for k,key in (("appointments","appointments"),("indexed","indexed"),("origin","origin"),("recall","panels"),("counts","counts"),("comparisons","comparisons")):
        assert sum(q["cost"].get("return_"+k,0) for q in pages)==count[key]
    assert count["counts"]<=6144 and count["comparisons"]<=7168
    count["first_steps"]=windows["24"]["first_steps"]
    count["no_slate"]=count["first_steps"]-count["panels"]
    count["assigned"]=len(middle)
    assert count["no_slate"]>=0 and len(middle)==count["panels"]-count["no_lot"]<=256
    assert count["panels"]>=count["co_panel"]>=count["recalled"]>=count["alternative"]>=count["different"]>=count["distinct"]
    groups={k:{lot:dict.fromkeys(["n"]+HORIZON_FLAGS,0) for lot in "RB"} for k in HORIZON_GROUPS}
    rows=[]
    for rec in records:
        if rec["cut"]!=24:continue
        at=tuple(rec["at"]);d,recall,rival,diff,distinct,rpair,bpair=middle.pop(at)
        key=rec["lot"];h=rec["head"];cue=d["cue"]
        assert key==d["lot"] and h==d[key] and rec["target"]==d["y"]
        subset=list(rec["groups"]);short=diff and rec["length"]<=5
        assert diff==("different" in subset)==(d["R"]!=d["B"])
        if distinct:subset.append("distinct")
        if short:subset.append("short")
        f=rec["flags"];z=rec["answer"]
        prev=links[z] if f["credits"] else None
        if prev:
            assert prev["review"]==28 and tuple(prev["at"][:2])==at and prev["row"]==rec["row"]
            assert all(links[i]["review"]==32 and links[i]["target"]==z for i in prev["children"])
        flags=dict(recalled=recall,alternative=rival,matched=diff,distinct=distinct,short=short,
                   chosen_joint=joint[cue,h]>0,
                   **{k:f[k] for k in ("changed","head_changed","recovered","planned","strict","hits")},
                   credit=bool(prev),reachable=bool(prev and prev["accessible"]),
                   tested=bool(prev and prev["tested"]),nominated=bool(prev and prev["nominations"]),
                   operand=bool(prev and prev["operands"]),target=bool(prev and prev["children"]))
        assert set(flags)==set(HORIZON_FLAGS) and (not diff or flags["chosen_joint"]==(key=="R"))
        assert bool(prev)>=flags["reachable"]>=flags["tested"]>=flags["nominated"]>=flags["operand"]>=flags["target"]
        for group in subset:
            bucket=groups[group][key];bucket["n"]+=1
            for col,v in flags.items():bucket[col]+=int(v)
        row=[*at,key,h,d["y"],rec["row"],z,d["B"],d["R"],cue,rpair,bpair,rec["length"],
             "".join(str(int(i in subset)) for i in HORIZON_GROUPS),"".join(str(int(flags[i])) for i in HORIZON_FLAGS)]
        assert pack(row)+1<=480
        rows.append(row)
    assert not middle and len(rows)==count["assigned"]
    rates(groups)
    diff=groups["different"];origin_group=groups["earned"];distinct=groups["distinct"]
    for col in ("different","short","distinct"):
        assert sum(groups[col][k]["n"] for k in "RB")==count[col]
    for key in "RB":
        assert groups["all"][key]["n"]==diff[key]["n"]+groups["equal"][key]["n"]
        assert diff[key]["n"]>=max(origin_group[key]["n"],distinct[key]["n"],groups["short"][key]["n"])
        assert diff[key]["n"]==diff[key]["matched"]
    c=dict(prior=count["prior"],recalled=count["recalled"],alternative=count["alternative"],
           different=count["different"],assessed=int(diff["assessed"]),**diff["wins"],
           chain=origin_group["wins"]["target"],distinct=int(distinct["assessed"]),
           specific=distinct["wins"]["target"],short=groups["short"]["wins"]["target"])
    assert set(c)==set(TESTS)
    p=dict(counts=c,groups=groups,panels=dict(count),spending=spent,flags=HORIZON_FLAGS,
           membership=HORIZON_GROUPS,columns="t ep lot h y row z B R producer R_counts B_counts length membership flags".split())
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
