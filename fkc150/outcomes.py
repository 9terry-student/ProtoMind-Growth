"""Consecutive review bridges in the measured record. Never call the policy."""
from collections import Counter, defaultdict
from .cache_words import certify
from .use_log import kept
from .reentry_log import audit

from .evidence_log import audit as paired_audit
from hashlib import sha256
import json
TESTS=["roots","nested","direct","id_switch","body_switch","template","frame","target","closed","dual","surplus","third"]
PRIOR_TESTS=["roots","eligible","proper","linked","retained","extended","target","closed","dual","switched","surplus","third"]
TRACK=["assigned","different","target","episode","x_hit","linked","third","opportunity","bridge","joined","stale_error","after"]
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
        test=r["stale"]
        state=r["direction"]+"_"+test[1]+("_novel" if test[1]=="available" and test[4] else "_not_novel")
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
    probes=audit(seed,pages,later,cache,cuts,names,events,trace,paths,challenged)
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
                    if src["first_test"]is None:src["first_test"]=[t,ep,test[0],test[1],test[2],test[4]]
            if d["lot"] is None:
                assert d["R"] is None or d["B"] is None
                ws["no_nominee"]+=1
                ws["C_only" if d["B"] is not None else "L_only" if d["R"] is not None else "neither"]+=1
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
            assert baseline[4] and baseline[2]=="available" and guarded[4] and guarded[1]=="available"
            assert proposal[4] and proposal[1 if lot=="R" else 2]=="available"
            direction="equal"
            if not same:
                first=next(i for i in d["tests"] if i[0] in (d["R"],d["B"]))
                assert touched and first[0] in challenged[b]
                direction="veto" if first[0]==d["B"] else "expansion"
                assert first[1 if direction=="veto" else 2]=="outside"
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
                assert index[at]["readings"]["X"]==["available",proposal[3],True]
                xhit=bool(birth and proposal[3]==m["returned"])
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
            stale_error=bool(direction=="veto" and lot=="B" and operand and m["status"]=="ANSWER"
                             and m.get("kind")=="DIRECT" and m["returned"]!=proposal[3])
            flags=dict(n=True,changed=changed,head_changed=actual[0]!=d["ordinary"],recovered=recovered,planned=operand,strict=birth,hits=matches,x_hits=xhit,
                       credits=supported,no_copy=plain,switched=switched,any_strict=bool(strict),
                       any_forecast=bool(actual_hits),measured_target=bool(exact),censored=len(actual)<n+2,
                       joined=joined,stale_error=stale_error)
            records.append(dict(cut=b,at=a,head=h,target=y,origin=accepted[b][y],length=n,
                                lot=lot,proposal=proposal,
                                stale=baseline,direction=direction,changed_test=touched,challenged_head=h in challenged[b],R=d["R"],B=d["B"],groups=group,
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
        stale_error=sum(r["flags"]["stale_error"]for r in records))
    assert set(counts)==set(TRACK)
    assert counts["assigned"]>=counts["different"]>=counts["joined"]>=counts["after"] and counts["stale_error"]<=diff["B"]["n"]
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
    return dict(counts=counts,proof=proof,roster=rosters,strata=detail,rivals=rivals,joint=joint,census=windows,groups=groups,records=records,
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

def _frame_edge(l,r,rows,programs,ids,better,seen,intersections):
    """Mark only actual selectors, one previously certified edge at a time."""
    from .frame_links import join
    from .joint_link import _dual_slots
    y,z=l["y"],r["y"]
    wa,ea=programs[y];wb,eb=programs[z]
    target=rows["target"]
    matches=join(l,r,wa,wb,target)
    assert len(matches)<=3840 and len(l["s"])<=16 and len(r["s"])<=16
    left=[_dual_slots(l["s"],c,m) for c,_,_,m in l["j"]]
    right=[_dual_slots(r["s"],d,m) for d,_,_,m in r["j"]]
    ids_changed=ids[y]!=ids[z]
    exact=ea!=eb;tpl=wa!=wb
    assert not tpl or exact
    i_out={};i_in={};n=Counter();first={};cases=[];cursor=0
    # Index every target triple, but never mark an ancestor containing c.
    for i,t,k in target:
        c,closed,size,mask=l["j"][i]
        p,q,units=r["s"][t]
        d=r["j"][k][0]
        assert p and c.startswith(p) and q.startswith(d) and len(q)>len(d)
        if p!=c:
            assert units>size
            seen["container_triples"]+=1
            continue
        assert units==size
        seen["direct_triples"]+=1
        for j in range(len(l["s"])):
            if not ((1<<j)&mask):continue
            item=matches[cursor];cursor+=1
            assert item[:4]==[i,t,k,j]
            fa,fb=item[4:]
            assert len(item)==6 and all(u.startswith("A") and u.count("H")==1 for u in (fa,fb))
            mark=fa!=fb;bare=fa.replace("H","S")!=fb.replace("H","S")
            ok=tpl and bare
            change=dict(direct=True,id_switch=ids_changed,body_switch=exact,template=tpl,
                        frame=mark,bare=bare,target=ok,closed=ok and closed,
                        dual=ok and bool(left[i]&(1<<j)) and bool(right[k]&(1<<t)),
                        surplus=ok and better)
            assert not bare or mark
            assert not ok or (exact and mark)
            cell="".join(str(int(bit)) for bit in (ids_changed,exact,tpl,mark,bare))
            intersections["witness"][cell]+=1
            pos=len(cases)
            for key,val in change.items():
                if val:
                    n[key]+=1
                    first.setdefault(key,pos)
            if pos in first.values():cases.append(item)
            if ok:
                # Keys record both exact shared outer and its carrier,
                # not two unrelated slots/children of the middle value.
                i_out.setdefault((k,t),(i,j))
                i_in.setdefault((i,j),(t,k))
    assert cursor==len(matches)==n["direct"] and n["target"]<=n["template"]
    if cursor:
        intersections["edge"]["".join(str(int(n[k]>0)) for k in
            ("id_switch","body_switch","template","frame","bare","target"))]+=1
        seen["id_only_edges"]+=int(ids_changed and not exact)
        seen["payload_only_edges"]+=int(exact and not tpl)
        seen["wrapper_only_edges"]+=int(tpl and not n["bare"])
        seen["mark_only_edges"]+=int(bool(n["frame"]) and not n["bare"])
    for name,value in n.items():
        seen[name+"_witnesses"]+=value
        seen[name+"_edges"]+=1
    return dict(parent=y,n=dict(n),first=first,cases=cases),i_out,i_in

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
    templates={};programs={};heads={};frame_arcs={};frame_inner={};frame_outer={}
    frame_control={c:{k:Counter() for k in LABELS} for c in ("direct","target")}
    metrics=Counter();intersections={"witness":Counter(),"edge":Counter()}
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
            fe,fo,fi=_frame_edge(l,r,rows,programs,heads,better,metrics,intersections)
            frame_arcs[z]=fe;frame_outer[z]=fo;frame_inner[z]=fi
            for cond in ("direct","target"):
                if not fe["n"].get(cond):continue
                assert hit
                for lab,status in zip(LABELS,rate,strict=True):
                    frame_control[cond][lab][status]+=1
                metrics[cond+"_opportunities"]+=int(avail)
                metrics[cond+"_triple_wrong"]+=int(better)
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
    frames={};frame_chains={};frame_totals=Counter()
    for y in roots:
        v=links[y];kids=sorted(v["children"])
        f=dict.fromkeys(TESTS,False)
        f.update(roots=True,nested=census[str(y)]["flags"]["target"])
        for z in kids:
            fd=frame_arcs[z]
            assert fd["parent"]==y
            for key in fd["n"]:
                if key!="bare":f[key]=True
            if v["review"]!=24 or y in frame_chains or not fd["n"].get("target"):continue
            r=descriptors[z]
            for w in sorted(links[z]["children"]):
                common=sorted(set(frame_outer[z])&set(frame_inner[w]))
                if not common:continue
                k,t=common[0]
                i,j=frame_outer[z][k,t]
                g,h=frame_inner[w][k,t]
                l=descriptors[y];u=descriptors[w]
                c=l["j"][i][0];d=r["j"][k][0]
                p,q,_=r["s"][t]
                assert c==p and d==u["s"][g][0] and c and d
                assert r["j"][k][3]&(1<<t) and l["j"][i][3]&(1<<j) and u["j"][h][3]&(1<<g)
                atz=mapped(l,r,i,t);atw=mapped(r,u,k,g)
                assert atz==q and atz.startswith(d) and len(atz)>len(d)
                dest=atw+atz[len(d):]
                assert lookup(w,path(dest))==lookup(y,path(c)) and same(sub(w,dest),sub(y,c))
                f["third"]=True;frame_chains[str(y)]=[z,w,i,t,k,j,g,h,atz,atw,dest]
                break
        assert set(f)==set(TESTS)
        assert f["third"]<=f["target"]<=f["direct"]<=f["nested"]
        assert f["target"]<=f["frame"] and f["target"]<=f["template"]<=f["body_switch"]
        assert not f["third"] or y in through
        assert not (f["closed"] or f["dual"] or f["surplus"]) or f["target"]
        frames[str(y)]=dict(flags=f)
        frame_totals.update({k:int(v) for k,v in f.items()})
    assert len(frame_chains)==frame_totals["third"]
    assert frame_totals["nested"]==counts["target"] and len(frame_arcs)==len(arcs)
    assert metrics["direct_witnesses"]==sum(intersections["witness"].values())
    assert metrics["direct_edges"]==sum(intersections["edge"].values())
    for which,group in frame_control.items():
        assert all(sum(status.values())==metrics[which+"_edges"] for status in group.values())
    detail=dict(counts={k:frame_totals[k] for k in TESTS},census=frames,templates=templates,
                arcs={str(k):v for k,v in frame_arcs.items()},through=frame_chains,seen=dict(metrics),
                cell_bits=dict(witness=["id_switch","body_switch","template","frame","bare"],
                               edge=["id_switch","body_switch","template","frame","bare","target"]),
                intersections={k:dict(v) for k,v in intersections.items()},
                controls={k:{c:dict(v) for c,v in group.items()} for k,group in frame_control.items()})
    parts=dict(counts=counts,census=census,receipts=receipts,arcs={str(k):v for k,v in arcs.items()},
                through={str(k):v for k,v in through.items()},work=work,seen=dict(seen),
                right_censored=result["right_censored"],lag=dict(clock),flow={k:dict(v) for k,v in flow.items()},
                controls={c:{k:dict(v) for k,v in cs.items()} for c,cs in controls.items()})

    return parts,detail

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
    pieces,frames=structural(result,index,cuts,shapes,names,contains)
    counts=frames["counts"]
    assert pieces["counts"]["linked"]==continuity["linked"]
    assert counts["third"]<=pieces["counts"]["third"]<=continuity["third"]
    assert len(json.dumps({"parts":pieces,"frames":frames},sort_keys=True,separators=(",",":")).encode("ascii"))<=4000000
    assert set(counts)==set(TESTS) and len(TESTS)==12
    result.update(counts=counts,parts=pieces,frames=frames,continuity=continuity,reference=tri,
                  omission=dict(census=ledger,models=models,observations=observations,matrix=table,
                                totals=totals,contrast=different))
    return result
