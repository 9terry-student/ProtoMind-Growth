"""Measure what the original programs actually recorded. No re-execution,
learned-model refit, menu reconstruction, counterfactual rollout or extra test.
"""
import json,gzip,gc,sys,resource,time
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
from .source import ARMS,plan_for,input_info
from .capacity import check
from .retention import HOME
from .pack import card,canon
from .archive import put_atomic

STATUS="ORIGINAL_LOG_CHECKED"
SIGNED={"TEST_AGREEMENT":1,"TEST_COUNTEREXAMPLE":0}

def digest(x):
    return sha256(canon(x)[:-1]).hexdigest()

def label(z):
    if type(z)is int:return str(z)
    if z[0]=="V":return "v"+str(z[1])
    return "("+label(z[0])+","+label(z[1])+")"

def ab(k):return tuple(sorted(k.split("==")))

def check_edges(doc,events):
    """Recorded terminal singleton ground edges and actual typed role coincidences.
    No re-inference of a prior registration or claim of counterfactual necessity.
    """
    cp=doc["state"];v=cp["online_endo_state"]
    assert v["v"]==2
    edges={(a,b,y):g for a,b,y,g in v["edge_to_gk"]}
    multiplicity=Counter(edges.values())
    pages=cp["joint_review"]["pages"];page=pages[-1]
    old={ab(e["child"])for p in pages[:-1]for e in p["receipts"]}
    byground=defaultdict(list)
    for i,e in enumerate(page["receipts"]):
        typed=e["typed"];key=e["child"]
        if ab(key)not in old and typed.get("threshold_roles")and e["lane"]=="extract":
            for j,(_,terms)in enumerate(typed["threshold_roles"]):
                for k in terms:
                    byground[k].append([i,j,key,typed["support"],[j for j,g in enumerate(page["held"])if key in g]])
        old.add(ab(key))
    for e in events:
        if e["sign"]is None:continue
        g=edges.get((*e["pair"],e["answer"]))
        if g is None:continue
        k="==".join(label(z)for z in v["gk_pair"][g])
        e["terminal_ground"]=dict(key=k,count=multiplicity[g],roles=byground[k])

def observe(doc,page,ix,q,series,kind):
    event=page["trials"][ix];sec=q["conditional"]
    assert event["slot"]==ix and len(q["actions"])<=9
    period=page["period"];cp=doc["state"];rows=cp["app_cache"]
    pair=tuple(q["pair"]);x=sec["value"];expected=q["prediction"]
    t0=doc["periods"][str(period)]
    assert t0[0]==page["rows_before"]<=event["before"]<=t0[1]
    assert len(pair)==2 and max(*pair,x,expected)<page["bank_before"]
    assert len(q["actions"])%2==1 and all(0<=a<=len(cp["actions"])for a in q["actions"])
    context=[sec[key][0] for key in ("E","B")]
    used=sec["binding"]+sec["opposite"]+sec["operands"]+sec["execution"]
    assert not set(context).intersection(used)
    assert all(0<=r<page["rows_before"]for r in used+context)
    for h in ("E","B"):
        r,value,bit,sign=sec[h]
        assert bit in (0,1)and sign in (0,1)and rows[r][2]==value and x in rows[r][:2]
    y=event.get("answer")
    state=event["status"];correct=SIGNED.get(state);slot=q.get("carry")
    out=dict(series=series,kind=kind,period=period,slot=ix,question=q["proposal"],
             x=x,side=q["side"],pair=list(pair),ref=expected,length=len(q["actions"]),
             actions=q["actions"],status=state,answer=y,sign=correct,
             prior_sign=[sec[h][-1]for h in ("E","B")],base=sec["base"],
             contexts=context,context_values=[sec[h][1]for h in ("E","B")],
             pair_identity=[digest(cp["id_key"][v])for v in pair],
             used_rows=sorted(set(used)),receipt=digest(q),cut=sec["cut"])
    if slot is not None:
        assert slot["series"]==series and slot["action"]==kind
        out.update(assignment=slot)
    if correct is None:return out
    assert type(y)is int and correct==int(y==expected)and len(event["sampled"])==len(q["actions"])
    assert event["before"]<=event["after"]<=t0[1]
    where=[j for j in range(event["before"],event["after"])if rows[j]==[*pair,y]]
    assert len(where)==1
    k=where[0];hits=[u["resolution_kind"]for u in doc["feedback"].get(str(period),[])
                    if [u["fi"],u["ai"]]==list(pair)]
    assert len(hits)<=1
    outside=not hits and all(v not in (y,expected)for v in out["context_values"])
    out.update(row=k,feedback=hits,answer_identity=digest(cp["id_key"][y]),
        high_specificity=outside,
        value_new_this_period=y>=page["bank_before"],
        own_creation_edge=cp["id_pair"][y]==list(pair),
        later_uses=[[j,f,a,r]for j,(f,a,r)in enumerate(rows[t0[1]:],t0[1])if y in (f,a)and r is not None][:8])
    return out

def extract(doc,p,seed,m):
    root,cut,end=p["boundary"],p["fork_period"],p["periods"]
    b=root if m in ("S","Q")else cut;e=cut if m=="S"else end
    cp=doc["state"];book=cp["inquiry"];turns=cp["joint_review"]["pages"]
    assert doc["seed"]==cp["config"]["seed"]==seed and doc["arm"]==m==book["header"]["mode"]
    assert doc["end"]==cp["completed_periods"]==e
    assert sorted(map(int,doc["ticks"]))==list(range(b+4,e+1,4))
    assert doc["restores"]==list(range(b+2,e+1,2))
    assert doc["ticks"][str(e)]["full"]==doc["latest"]
    assert doc["ticks"][str(e)]["joint"]==cp["joint_review"]["tip"]
    assert book["state"]==cp["joint_review"]["seal"]
    assert [r["period"]for r in turns if r["period"]>b]==list(range(b+4,e+1,4))
    assert all(len(r["assessment"])<=96 for r in turns if r["period"]>b)
    pages={r["period"]:r for r in book["pages"]if r["period"]>b}
    assert list(pages)==list(range(b+1,e+1))
    cache=cp["app_cache"];bank=cp["id_key"];actions=cp["actions"]
    assert len(actions)in (38,39)
    before=doc["periods"][str(b+1)];lo,n=before[0],before[2]
    for t,page in pages.items():
        u,v,a,z=doc["periods"][str(t)]
        assert u==page["rows_before"]==lo<=v and a==page["bank_before"]==n<=z
        assert len(page["plans"])==len(page["trials"])<=4
        assert page["commitment"]==digest({i:r for i,r in page.items()if i not in ("commitment","trials")})
        lo,n=v,z
    assert len(cache)==lo and len(bank)==n
    ticks=dict(seed=seed,period=e,formation_head=cp["joint_review"]["tip"],
               notebook_head=book["tip"],state_digest=doc["latest"])
    summary=dict(start=b,end=e,initial=doc["begin"],origin=doc["original"],steps=doc["periods"],
                 actions=actions,native_review_heads=doc["pairing"],terminal=ticks,
                 resource=dict(doc["resource"],restores=len(doc["restores"]),reviews=(e-b)//4,
                     physical_rows=lo-before[0],bank_growth=n-before[2],
                     proposed=sum(len(r["plans"])for r in pages.values()),
                     bytes=doc["ticks"][str(e)]["bytes"]),
                 events=[],receipts_valid=0)
    if m=="S":
        pg=pages[cut];work=pg["search"].get("conditional",{}).get("comparison",{})
        summary["funnel"]=work.get("counts",{});summary["disputes"]=[]
        if work:
            existing={tuple(r[:2])for r in cache[:pg["rows_before"]]}
            allocated=set()
            fitted=pages[b+1]["search"]["instrument"]["review"]
            assert work["origin"]==digest(fitted)
            for i,order in enumerate(work["orders"]):
                q=pg["plans"][i];case=fitted["cases"][order["question"]];g=case["models"][0]
                assert order["models"]==[g["E"],g["B"]]and order["source"]==q["proposal"]==case["key"]
                assert order["earned"]==[g["E"][-1],g["B"][-1]]and order["support"]==g["support"]
                assert 0<=order["earned"][0]-order["earned"][1]<=1
                assert len(order["choices"]) in (0,*range(2,13))
                assert len({len(a["actions"])for a in order["choices"]})<=1
                items=[q]+([order["keep"]]if order["keep"]else[])+order["choices"]
                assert len({tuple(z["pair"])for z in items})==len(items)
                assert len({z["conditional"]["value"]for z in items})==len(items)
                assert not ({x[0]for x in case["observed"]}&{z["conditional"]["value"]for z in items})
                assert all(z["proposal"]==q["proposal"]for z in items)
                for pending in items:
                    key=tuple(pending["pair"])
                    assert key not in allocated and key not in existing
                    allocated.add(key)
                    z=pending["conditional"]
                    assert z["cut"]==b and z["question"]==order["question"]
                    assert len(pending["actions"])<=9
                    for name in ("E","B"):
                        adr,cell,_,bits,_=g[name]
                        row,val,bit,sign=z[name]
                        assert row<pg["rows_before"]and bit==int(cell==val)and bits[bit]==sign
                        pair=[actions[adr//2+2],z["value"]]
                        if adr%2:pair.reverse()
                        assert cache[row]==[*pair,val]
                if order["requested"]:
                    assert order["request"][3]in q["pair"]and 39 in q["actions"]
                    assert order["request"][3]==actions[38]
                assert all(s["conditional"]["E"][-1]!=s["conditional"]["B"][-1] for s in items[:2 if order["keep"]else 1])
                summary["events"].append(observe(doc,pg,i,q,i,"teach"))
                summary["disputes"].append({**{k:order[k]for k in ("requested","request","question","earned","models","support")},
                    "reserved":len(order["choices"]),"matrix":[[len(r["actions"]),*r["pair"],r["conditional"]["E"][-1],
                           r["conditional"]["B"][-1]]for r in order["choices"]],
                    "held_out":order["keep"]is not None,"lesson_hash":digest(q),
                    "held_hash":digest(order["keep"])if order["keep"]else None,
                    "choices":[digest(r)for r in order["choices"]]})
        summary["precommit"]=pg["commitment"]
    if m in ("L","C"):
        summary["prefix"]=book["prior"]["tip"]
        first=pages[b+1];u,v,f,g=doc["periods"][str(b+1)]
        summary["pre_choice"]=dict(cache=digest(cache[:v]),bank=digest(bank[:g]),
             measurements=digest(first["trials"]),plan=digest([{k:v for k,v in r.items()if k!="carry"}for r in first["plans"]]),
             refit=first["search"]["instrument"]["fit"],period=doc["periods"][str(b+1)])
        lessons=[]
        for t,kind in ((b+1,"validate"),(b+2,"choose")):
            page=pages[t]
            for i,q in enumerate(page["plans"]):
                if "carry"not in q:continue
                series=q["carry"]["series"]
                a=observe(doc,page,i,q,series,kind)
                a["held_plan"]=digest({k:v for k,v in q.items()if k!="carry"})
                summary["events"].append(a)
            sec=page["search"]["instrument"]
            lessons.append(sec["work"]if sec.get("carried")else page["search"].get("deferred_comparison",[]))
        summary["notes"]=lessons
        summary["refit_training"]=[];summary["updated_conditions"]=[]
        prev=book["prior"]["pages"][-1]
        fit=first["search"]["instrument"]["review"]
        for j,issue in enumerate(prev["search"].get("conditional",{}).get("comparison",{}).get("orders",[])):
            q=prev["plans"][j]
            case=next((v for v in fit["cases"]if v["key"]==q["proposal"]),None)
            x=q["conditional"]["value"]
            if case is not None:
                hit=next((r for r in case["models"][0]["hits"]if r[0]==x),None)
                if hit:summary["refit_training"].append([j,hit])
                summary["updated_conditions"].append([j,case["models"][0]["E"],case["models"][0]["B"]])
    check_edges(doc,summary["events"])
    summary["receipts_valid"]=sum(v["sign"]is not None for v in summary["events"])
    return summary


def measure(z):
    a,b,q=z["L"],z["C"],z["Q"];s=z["S"]
    assert s["initial"]!=a["initial"] and a["initial"]==b["initial"]
    assert a["origin"]==b["origin"]==s["terminal"]["state_digest"]
    assert a["prefix"]==b["prefix"]==s["terminal"]["notebook_head"]
    assert a["pre_choice"]==b["pre_choice"]and a["refit_training"]==b["refit_training"]
    assert s["actions"]==a["actions"]==b["actions"]==q["actions"]
    assert s["origin"]==q["origin"]
    assert len(a["notes"])==len(b["notes"])==2
    counts=Counter();rows=[];targets={}
    for m in "LC":
        events=z[m]["events"]
        table={(e["series"],e["kind"]):e for e in events}
        assert len(table)==len(events)
        targets[m]=table
    for i,issue in enumerate(s["disputes"]):
        lesson=s["events"][i]
        assert lesson["series"]==i and lesson["kind"]=="teach"
        result=dict(index=i,question=lesson["question"],requested=issue["requested"],
                    check=False,changed=False,steering=False)
        rows.append(result)
        counts["filed"]+=1;counts["requests"]+=issue["requested"]
        counts["held_out"]+=issue["held_out"];counts["pools"]+=bool(issue["reserved"])
        if lesson["sign"]is None:continue
        scores=[r+int(y==lesson["sign"])for r,y in zip(issue["earned"],lesson["prior_sign"],strict=True)]
        learned=int(scores[1]>=scores[0])
        assert issue["earned"][0]>issue["earned"][1] and lesson["prior_sign"][0]!=lesson["prior_sign"][1]
        counts["lessons"]+=1;counts["answered_requests"]+=issue["requested"]
        counts["replacement"]+=learned
        result["preferred"]=learned
        for m in "LC":
            for work in z[m]["notes"]:
                entry=next(e for e in work if e["series"]==i)
                assert entry["usable"]and entry["from_page"]==s["precommit"]
                assert entry["score"]==scores and entry["learned"]==learned
                assert entry["observed"]==lesson["sign"]and entry["applied"]==(learned if m=="L"else 0)
        x=targets["L"].get((i,"validate"));y=targets["C"].get((i,"validate"))
        assert bool(x)==bool(y)
        if x is None:continue
        assert x["held_plan"]==y["held_plan"]==issue["held_hash"]
        assert x["status"]==y["status"]and x["answer"]==y["answer"]
        assert x["question"]==y["question"]==lesson["question"]and x["x"]!=lesson["x"]
        if x["sign"]is None:continue
        result["check"]=True;counts["checked"]+=1
        predicted=[]
        for m,o in (("L",x),("C",y)):
            assert o["assignment"]["forecast"]==o["prior_sign"][o["assignment"]["applied"]]
            predicted.append(o["assignment"]["forecast"])
        delta=predicted[0]!=predicted[1]
        assert delta==bool(learned)
        strict=x["high_specificity"]and lesson["high_specificity"]
        result.update(changed=delta,check_sign=x["sign"],prediction=predicted,base=x["base"],specific=strict)
        scores=[int(v==x["sign"])for v in [*predicted,x["base"]]]
        for k,f in zip(("L","C","base"),scores,strict=True):counts["correct_"+k]+=f
        counts["correct_rival_B"]+=int(x["prior_sign"][1]==x["sign"])
        counts["correct_repeat_answer"]+=int(x["sign"]==lesson["sign"])
        counts["teach_answered_yes_in_pair"]+=lesson["sign"]
        counts["nonrepeating_correction"]+=int(delta and scores[0] and x["sign"]!=lesson["sign"])
        counts["correct_all_negative"]+=1-x["sign"]
        counts["correct_all_positive"]+=x["sign"]
        counts["changed"]+=delta
        counts["specific"]+=strict
        counts["direct_motivation"]+=issue["requested"]
        counts["motivated_switch"]+=issue["requested"]and delta
        if delta:
            counts["gain"if scores[0]else"loss"]+=1
            if strict:counts["specific_gain"if scores[0]else"specific_loss"]+=1
        va=targets["L"].get((i,"choose"));vb=targets["C"].get((i,"choose"))
        assert bool(va)==bool(vb)
        if not va:continue
        counts["matched_choice"]+=1
        assert va["question"]==vb["question"]==x["question"]and va["length"]==vb["length"]
        for v in (va,vb):
            j=v["assignment"];n=j["chosen"]
            assert len(j["live"])>=2 and n in j["live"]and n==j["alternatives"][j["applied"]]
            assert v["held_plan"]==issue["choices"][n]
            assert v["assignment"]["forecast"]==v["prior_sign"][j["applied"]]
            assert v["x"]not in (x["x"],lesson["x"])and v["pair"]not in (x["pair"],lesson["pair"])
        assert va["assignment"]["live"]==vb["assignment"]["live"]
        assert va["assignment"]["alternatives"]==vb["assignment"]["alternatives"]
        distinct=va["pair"]!=vb["pair"]
        assert not distinct or delta
        counts["ordered_fork"]+=distinct
        if not distinct or va["sign"]is None or vb["sign"]is None:continue
        result["steering"]=True;counts["fork"]+=1;counts["motivated_fork"]+=issue["requested"]
        result["branch_answers"]=[va["answer"],vb["answer"]]
        for m,v in (("L",va),("C",vb)):
            counts[m+"_agreement"]+=v["sign"]
            counts[m+"_period_birth"]+=v["value_new_this_period"]and v["own_creation_edge"]
            counts[m+"_masked"]+=bool(v["feedback"])
            counts[m+"_Q_seen"]+=v["ordinary_Q"]["physical_row"]is not None
            counts[m+"_role_overlap"]+=bool(v.get("terminal_ground",{}).get("roles"))
        counts["gain_and_fork"]+=scores[0]and not scores[1]
        counts["loss_and_fork"]+=scores[1]and not scores[0]
    assert counts["gain"]+counts["loss"]==counts["changed"]
    return rows,dict(counts)

def ordinary(cp,doc,z,p):
    # Identify the same actual root in an independent branch by its two
    # canonical operational keys. IDs need not match across trajectories.
    base=p["boundary"]
    idx={digest(k):i for i,k in enumerate(cp["id_key"])}
    assert len(idx)==len(cp["id_key"])
    rows={(a,b):[j,y]for j,(a,b,y)in enumerate(cp["app_cache"])}
    plans=defaultdict(list)
    for r in cp["inquiry"]["pages"]:
        if r["period"]<=base:continue
        for j,v in enumerate(r["plans"]):plans[tuple(v["pair"])].append([r["period"],j])
    for m in "SLC":
        for v in z[m]["events"]:
            pair=tuple(idx.get(k)for k in v["pair_identity"])
            physical=rows.get(pair)
            v["ordinary_Q"]=dict(pair=list(pair),physical_row=physical,plan=plans.get(pair,[]),
                       value=idx.get(v.get("answer_identity")))

def analyse(c,home,seed):
    start=time.process_time();wall=time.monotonic()
    p=plan_for(c);check(home);assert home.resolve()==HOME
    _,_,origin=input_info(p,seed)
    folder=home/c/str(seed)
    pack=home/(c+"-pack")
    r=json.loads((pack/f"{seed}.json").read_bytes())
    assert r["cohort"]==c and r["seeds"]==[seed]and card((pack/r["name"]).read_bytes())=={k:r[k]for k in ("bytes","sha256")}
    z={}
    for m in ARMS:
        body=(folder/(m+".json.gz")).read_bytes()
        assert card(body)==json.loads((folder/(m+".seal")).read_bytes())
        assert sha256(body).hexdigest()==r["members"][str(seed)+"/"+m+".json.gz"]
        doc=json.loads(gzip.decompress(body));del body
        z[m]=extract(doc,p,seed,m)
        if m=="Q":ordinary(doc["state"],doc,z,p)
        del doc
        gc.collect()
    assert z["Q"]["origin"]==origin["state_digest"]
    rows,counts=measure(z)
    cost=dict(cpu_s=time.process_time()-start,wall_s=time.monotonic()-wall,
              peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    doc=dict(seed=seed,binding=r,cohort=c,status=STATUS,reproduced=False,
        history105=p["history105"][str(seed)],originals=z,issues=rows,counts=counts,log_cost=cost,
        terminal={m:u["terminal"]for m,u in z.items()})
    dest=home/(c+"-reports")/(str(seed)+".json")
    put_atomic(dest,canon(doc))
    print("LOGGED",seed,STATUS,counts,cost,flush=True)

if __name__=="__main__":analyse(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
