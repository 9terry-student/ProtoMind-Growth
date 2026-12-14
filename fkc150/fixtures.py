"""Prospective non-scientific tests. Never instantiate a learner or apply a program."""
from copy import deepcopy
from collections import Counter
from hashlib import sha256
import json,gzip,ast
from .source import ROOT,BASE,git,schedule,inputs
from .report import chronology,digest
from .head_log import audit
from .use_log import score,LABELS,TESTS,trace_models
from .operational import h7
from .outcomes import TESTS as CURRENT, route_summary as observe, compare
from .syntax import signature,nested,contains
from . import pack
from .operational import CoreConfig
from .operational.formation import canonical
def cold():
    p,q=schedule("pilot"),schedule("confirmatory")
    assert p["seeds"]==[1500001] and q["seeds"]==list(range(1500002,1500007))
    assert all(y["boundary"]==0 and y["periods"]==32 and not y["incoming_trajectory"] and y["acting_head"] and y["choice_limit"]==64 for y in (p,q))
    assert p["head_labels"]==list(LABELS) and set(CURRENT)==set(json.loads((ROOT/"registry/ENDPOINTS.json").read_bytes()))
    assert git("rev-parse","HEAD:fkc149")==git("rev-parse",BASE+":fkc149")
    cc=dict(inputs("pilot"),seed=37)
    assert CoreConfig(**cc).to_dict()==cc
    for name in ROOT.rglob("*.py"):
        ast.parse(name.read_text())
    member=gzip.compress(canonical({"mock":True}),compresslevel=5,mtime=0)
    data=pack.zipbytes([("37/D.json.gz",member)],"raw")
    envelope=pack.encode(data,"raw","pilot",37,("D",))
    assert pack.restore(envelope,pack.card(envelope),"raw","pilot",37,("D",))==data
    d={str(k):k for k in range(1,33)}
    assert list(json.loads(canonical(d)))==sorted(d)
    print("cold configuration, disjoint seeds, parent, metadata and physical round trip ok")
def example():
    # These are made-up ID transitions, not claims about the value of K or S.
    def term(n):
        z=0
        for _ in range(n):z=(z,0)
        return (z,)
    shapes=[term(i) for i in range(9)];names=list(map(signature,shapes))
    assert nested(shapes,{7,8})=={} and contains((shapes[7],shapes[5]),shapes[7])
    assert nested([(shapes[8],shapes[4]),shapes[8]],{1})=={1:[0,"0"]}
    owner=dict(code=["s",[]],n=1,guard=None)
    code=digest([owner["code"],None])
    vs=digest({k:code if k in "LX" else None for k in LABELS})
    def event(t,ep,j,inp,g,lo,hi,left,right,row,ans,kind="DIRECT"):
        cut=(t-1)//4*4
        pre=dict(ep=ep,step=j,pair=inp,g=g,before=lo,bank=left,review=cut)
        if t>16:
            pre["head"]=h7.commit(dict(cut=cut,versions=vs,readings={k:(["available",names[ans],True] if k in "LX"
                       else ["absent",None,False]) for k in LABELS}))
        return dict(pre=pre,seal=digest(pre),row=row,status="STOP" if row is None else "ANSWER",kind=kind,
                    after=hi,bank_after=right,answer=ans,returned=None if ans is None else names[ans])
    base=[2,1,0,2,0]
    pages=[];frontiers={};lo=0;bank=2
    cuts={}
    for n in range(1,33):
        cut=(n-1)//4*4
        row=dict(period=n,cut=cut,rows_before=lo,bank_before=bank,actions=[0,1],decisions=[],turns=[base],cost={})
        if n==1:
            row.update(turns=[base,[1,1,1,0,0],[1,2,0],base],decisions=[
                event(n,1,2,[1,0],None,0,1,2,3,0,2),
                event(n,1,4,[2,1],None,1,2,3,4,1,3),
                event(n,2,3,[0,0],0,2,3,4,5,2,4),
                event(n,2,4,[0,4],None,3,4,5,6,3,5),
                event(n,3,2,[0,1],None,4,4,6,6,None,None,"UNEVALUATED")])
            lo,bank=4,6
        if n==5:
            e=event(n,1,2,[1,1],None,4,6,6,7,5,6,"RULE")
            e["bridge"]=dict(refs=[[0,"zero"]],snapshot_index=0)
            row.update(turns=[[2,2,0]],decisions=[e]);lo,bank=6,7
        if n in (17,21,25,29):row["domain"]=dict(cut=cut,seed=37,G=None,through=lo)
        if n in (17,25):
            inp=[3,1] if n==17 else [7,0];seq=base+[2,0]+([] if n==17 else[1,0])
            e=event(n,1,len(seq)-1,inp,None,lo,lo+1,bank,bank+1,lo,bank)
            row.update(turns=[seq],decisions=[e],
                       cost={"head_"+k+v:1 for k in "LX" for v in ("_calls","_weight")})
            lo+=1;bank+=1
        pages.append(row)
        if n%4==0:
            models={}
            if n in(16,20):models["3"]=dict(learner=dict(owner,support=[6]),status="MAINTAIN")
            if n in(24,28):models["7"]=dict(learner=dict(owner,support=[7]),status="MAINTAIN")
            cuts[n]=dict(period=n,through=lo,procedures=models)
        frontiers[str(n)]=[row["rows_before"],lo,row["bank_before"],bank]
    cache=[[1,0,2],[2,1,3],[0,0,4],[0,4,5],[2,0,6],[1,1,6],[3,1,7],[7,0,8]]
    cp=dict(app_cache=cache,id_pair=[None,None]+[c[:2] for j,c in enumerate(cache) if j!=5],
            id_period=[0,0,1,1,1,1,5,17,25],inquiry=dict(pages=pages))
    return dict(state=cp,snapshots={"4":["zero"]},periods=frontiers),cuts,shapes,names
def run():
    cold()
    doc,cuts,shapes,names=example()
    cp=doc["state"];pages=cp["inquiry"]["pages"];q=pages[0]["decisions"]
    ev,stats,trace,ops=chronology(doc,shapes,names)
    assert len(ev)==8 and stats["STOP"]==stats["RULE"]==1 and stats["cached_root"]>=5
    assert trace[25,1,8]["input_steps"]==[[6,"cached"],[7,"push"]]
    print("32 pages, newborn left and right inputs; cached, rowless and nested chronology ok")
    def reject():
        try:chronology(doc,shapes,names)
        except (AssertionError,ValueError):return
        raise AssertionError("accepted a mutated physical ledger")
    for ref,key,bad in ((q[0],"bank_after",2),(q[1],"after",3),(q[0],"returned",names[1]),(q[4],"row",1),
        (cp["id_pair"],2,[0,1]),(cp["id_period"],7,21),(cp["app_cache"][4],2,7),
        (cp["app_cache"][4],0,6),(doc["periods"]["1"],3,5),
        (pages[4]["decisions"][0],"row",4),(pages[16],"bank_before",6),(q[2],"seal","a")):
        old=ref[key];ref[key]=bad;reject();ref[key]=old
    for i,x in ((1,2),(2,3),(3,7)):
        u=q[i]["pre"];old=u["bank"];u["bank"]=x;q[i]["seal"]=digest(u)
        reject();u["bank"]=old;q[i]["seal"]=digest(u)
    assert chronology(doc,shapes,names)==(ev,stats,trace,ops)
    print("15 malformed pre/post, operand, hidden row and boundary cases rejected")
    samples=audit(37,pages[16:],{a:e for a,e in ev.items() if a[0]>16},cuts,names)
    assert [s["at"][0] for s in samples]==[17,25]
    def mock(s=samples,mode=contains):
        return score(s,ev,trace,cuts,shapes,lambda m:m["kind"]=="DIRECT",mode)
    a=mock();c=a["counts"];assert all(c[k]==int(k not in ("contested","contrary")) for k in TESTS)
    assert a["productive_rows"]=={"7":[6]} and a["census"]["sources_returned_cached"]==1
    assert json.loads(json.dumps(a))["counts"]==c
    b=deepcopy(samples)
    for k in "GES":b[0]["readings"][k]=["available",names[6],False]
    altered=mock(b)["counts"]
    assert altered["contrary"]==altered["contested"]==1 and altered["silent"]==0
    cuts[28]["procedures"]["7"]["learner"]["support"]=[]
    assert mock()["counts"]["advanced"]==0 and mock()["counts"]["linked"]==1
    assert mock(mode=lambda a,b:True)["counts"]["productive"]==0
    assert sum(score([],{}, {},{}, [], None,None)["counts"].values())==0
    assert len(trace_models({k:dict(through=0,procedures={},observations=0,unanswered=0,effort={})
                              for k in range(4,33,4)},[]))==8
    data=[[2,0,3],[2,1,4],[2,2,None]]
    fit=dict(code=["s",[]],n=1,guard=None,pair=[0,1],support=[0,1],positive=[0,1],
             adverse=[],undefined=[])
    audits={}
    for c in range(4,33,4):
        status="MAINTAIN" if c>4 else "PROPOSE"
        model=dict(training=2,learner=fit,rival=None,early=None,single=None,incumbent_objections=[],status=status)
        audits[c]=dict(through=3,procedures={"2":model},observations=2,unanswered=1,effort={status:1})
    assert trace_models(audits,data)["32"]["states"]=={"MAINTAIN":1}
    fit["adverse"]=[0]
    try:trace_models(audits,data)
    except (AssertionError,ValueError):pass
    else:raise AssertionError("accepted conflicting evidence")
    print("seven-slot identity join, measured positions, crossing, advancement, silence, opposition, literal and empty controls ok")
def bridge(mode):
    from types import SimpleNamespace as NS
    from .operational.genesis import Genesis,digest as sig
    from .operational import reentry
    def lottery():
        # Artificial digest search over fake labels, no experimental seed or state.
        for s in range(11,99999):
            for j,t in enumerate((21,25,29)):
                y=j+4
                other=min((digest(["head144",s,t,1,y,h]),h) for h in (2,3))[1]
                if j<2 and other!=3:break
                if int(digest(["lot144",s,t,1,y,j+1+int(j==2),y+1]),16)%2!=int(not j or (j==2 and bool(mode))):break
            else:return s
        raise AssertionError("synthetic fixture")
    seed=lottery();menu=[0,1,2,3];names=[sig((j,))for j in range(12)]
    pages=[dict(period=t,cut=4*((t-1)//4),actions=menu,cost=Counter(),turns=[],returns=[],probes=[],seconds=[],decisions=[],
                debits=[],rows_before=0,bank_before=4) for t in range(1,33)]
    p=dict(n=3,code=["mock",3],guard=None,support=list(range(8)))
    p2=dict(p,code=["mock",2],guard=[[],-1]); case2=dict(learner=p2,status="MAINTAIN")
    case=dict(learner=p,status="MAINTAIN")
    old2=dict(learner=dict(p2,guard=None),status="MAINTAIN")
    replaced=dict(case2,status="REVISE",incumbent_objections=[3])
    cuts={b:dict(procedures={"2":old2 if b<28 else replaced if b==28 else case2,"3":case})for b in (16,20,24,28,32)}
    records={};tr={};samples=[];ops=[];cache=[]
    def fresh(t,ep,step,f,x,y):
        at=t,ep,step
        reads={k:["available",names[0],False] if k in "OG" else ["absent",None,False] for k in "LSEUXOG"}
        reads["L"]=["available",names[y],True]
        reads["X"]=list(reads["L"])
        if f==3: reads["O"]=list(reads["L"])
        if t==29 and mode:
            reads["L"]=["outside",None,False]
            reads["X"]=["available",names[y if mode==2 else 11],True]
            reads["O"]=list(reads["X"])
        if (f,x)==(2,0):
            reads["L"]=["available",names[11],True]
            reads["X"]=list(reads["L"])
        u=dict(pair=[f,x],before=len(cache),bank=y,ep=ep,step=step,
               head=dict(readings=reads))
        records[at]=dict(pre=u,status="ANSWER",kind="DIRECT",returned=names[y],row=len(cache),answer=y)
        if (f,x)==(2,0): u["bank"]=7
        pages[t-1]["decisions"].append(records[at])
        samples.append(dict(at=list(at),pair=[f,x],cut=(t-1)//4*4,learner=digest([["mock",f],p2["guard"] if t==29 and f==2 else None]),readings=u["head"]["readings"]))
        tr[at]=dict(mode="measured",row=len(cache),pair=[f,x],answer=y)
        cache.append([f,x,y])
    fresh(17,1,2,2,1,4)
    def fake(prog,word,bounded,cost,prefix):
        if prog.get("guard"):return "outside",None
        cost[prefix+"_calls"]+=1
        cost[prefix+"_weight"]+=prog["n"]
        return "available",(word[0]+1,) if prog["code"][-1]==3 or (mode==2 and word[0]==6) else (11,)
    saved=reentry.project
    reentry.project=fake
    try:
        for j in range(3):
            b=20+4*j;t=b+1;lo=4+j
            q=pages[b]
            q["cost"]["return_history"]=sum(len(a["decisions"])for a in pages[b-4:b])
            for entry in pages[b:b+4]:
                entry["rows_before"]=len(cache)+int(entry is not q)
                entry["bank_before"]=lo+1+int(entry is not q)
            paths=reentry.build(menu,{(u,v):w for u,v,w in cache},{lo},q["cost"])
            for ep,h in [(1,2 if mode and j==2 else 3)]:
                y=lo;bank=y+1
                c=NS(cfg=NS(seed=seed),actions=menu,id_key=range(bank),app_cache={(u,v):w for u,v,w in cache})
                obj=NS(active=q,current={2:old2 if j<2 else replaced,3:case},
                       previous={2:old2,3:case},challenged=({2} if j==2 else set()),through=0,known=set(),form=lambda c,i:(i,),rows=range(len(cache)),
                       choice_bytes=sum(len(canonical(r))for r in q["returns"]+q["debits"]),
                       review=b,open_event=None,predict_cpu=0.,path_menu=menu,route=None,episode=ep)
                obj._charge_ticket=lambda x:Genesis._charge_ticket(obj,x)
                obj.paths=paths
                turn=[];q["turns"].append(turn);stack=[]
                ops.append((t,ep,len(cache),bank))
                n=3+j*2
                assert len(obj.paths[y][0])==n
                for step in range(n+2):
                    legal=list(range(int(len(stack)<2),len(menu)+1 if len(stack)<9-step else 1))
                    obj.step=step-1
                    a=Genesis.attend(obj,c,step,legal,stack,legal[0]);turn.append(a)
                    if a:stack.append(menu[a-1]);continue
                    right=stack.pop();left=stack.pop()
                    if step<=n:
                        k=c.app_cache[left,right];stack.append(k)
                        tr[t,ep,step]=dict(mode="cached",row=cache.index([left,right,k]),pair=[left,right],answer=k)
                    else:
                        assert [left,right]==[h,y]
                        fresh(t,ep,step,h,y,bank)
                assert obj.route is None and obj.choice_bytes==sum(len(canonical(r))for r in q["returns"]+q["debits"])
            if j==1:
                # Second mock turn has just one remaining eligible receiver. No ticket.
                q["cost"]["return_visits"]+=1
                q["cost"]["return_pairs"]+=4
                q["turns"].append([3,1,0]);ops.append((25,2,3,7))
                fresh(25,2,2,2,0,1)
                for later in pages[b+1:b+4]:later["rows_before"]=4
    finally:reentry.project=saved
    def calc():
        return observe(seed,samples,records,tr,cuts,pages,cache,list(range(12)),names,
                       lambda m:bool(m and m["kind"]=="DIRECT"),lambda x,y:False,ops)
    z=calc()
    if mode:
        rec=z["records"][-1]
        assert rec["lot"]=="B" and "earned" in rec["groups"] and rec["head"]==2
        assert rec["proposal"][1:3]==["outside","available"] and rec["flags"]["strict"]
        assert rec["flags"]["x_hits"]==(mode==2) and not rec["flags"]["hits"] and not rec["flags"]["credits"]
        assert not z["third_roots"] and z["counts"]["linked"]==1 and z["counts"]["joined"]==0 and z["counts"]["stale_error"]==int(mode==1)
        assert z["groups"]["earned"]["B"]["x_hits"]==int(mode==2)
        return
    assert z["counts"]==dict(assigned=3,different=1,target=0,episode=0,linked=2,third=1,x_hit=0,after=0,opportunity=0,bridge=0,joined=1,stale_error=0)
    assert z["third_roots"]==[5] and z["credits"][-1]["chain"]==[5,6,7]
    assert z["right_censored"]==1 and z["groups"]["earned"]["assessed"] is False
    assert z["groups"]["earned"]["R"]["n"]==1 and z["groups"]["equal"]["B"]["n"]==1
    assert z["joint"]=={"O:correct G:wrong":1}
    assert json.loads(json.dumps(z))["counts"]==z["counts"]
    pages[28]["debits"][0]["data"]["chosen"]=0
    try:calc()
    except (AssertionError,ValueError):pass
    else:raise AssertionError("bad debit accepted")
    for r,n,ok in ((2,4,0),(4,2,0),(3,3,1),(5,3,1)):
        inp=[dict(lot=k,groups=["earned"],flags=Counter(n=1,strict=int(k=="R"),x_hits=int(k=="R")))for k in "RB"for _ in range(r if k=="R"else n)]
        a=compare(inp)["earned"]
        assert a["cross"]==r*n and a["positive"]==ok and a["episode_positive"]==0 and a["x_positive"]==ok and a["x_cross"]==r*n
    print("H7, equal/different B/R, 3/5/7-stock chains, adjacent support, one identifiable third root, same code stale-control error, floor checks passed")
def contradictory_equal_guard():
    """Separate coordinator integration case; never re-run the T worker fixture."""
    from collections import Counter
    from .operational import reentry
    menu=[0,1,2,3]
    case=dict(learner=dict(code=["dummy"],guard=[[0],3],n=2))
    seen=[]
    def fake(program,operand,bounded,bill,key):
        assert program is case["learner"]
        seen.append(key)
        if key=="return_L":return "outside",None
        return "available",(0,)
    saved=reentry.project
    try:
        reentry.project=fake
        try:
            reentry.offer(13,21,1,menu,1,5,1,{4:((3,2,0),(0,))},{(2,1):4},
                          {h:case for h in [2,3]}, {}, set(),lambda x:(x,),None,
                          lambda x:"0"*64,set(),Counter())
        except ValueError as err:
            assert str(err)=="inconsistent return states"
            assert seen==["return_L","return_C"]
        else:
            raise AssertionError("contradiction under identical gate was not refused")
    finally:
        reentry.project=saved
    print("Independent integration: contradictory states under identical gates refused")


def integrated_mask(seed,trees,cuts,q,passive,data):
    """Synthetic writer -> H7 -> shared reader -> enrolled pair audit."""
    from types import SimpleNamespace as NS
    from .operational import head_read,domain
    from .operational.genesis import Genesis,digest as name
    from .operational.formation import checksum
    from .evidence_log import audit as paired
    from .outcomes import decisions145,panels145

    names=[name(t) for t in trees]
    cache={}
    c=NS(app_cache=cache,id_key=names)
    gen=NS(rows={},open_event=None,choice=0,step=2,through=0,known=set(),predict_cpu=0,
           domain_bytes=0,head_bytes=0)
    gen.form=lambda c,x:trees[x]
    gen.remember=lambda i,f,x,y:gen.rows.__setitem__((f,x),i)
    gen._mask_charge=Genesis._mask_charge
    gen._commit_masks=lambda f,tree,cost:Genesis._commit_masks(gen,f,tree,cost)
    def fake(model,x,bounded,cost,prefix):
        if model is None:return "absent",None
        if model.get("guard") and type(x) is int:return "outside",None
        cost[prefix+"_calls"]+=1
        cost[prefix+"_weight"]+=model["n"]
        return "available",0
    cuts[12]=dict(procedures={})
    for b in (12,16,20,24,28,32):
        cuts[b].update(period=b,through=0 if b<20 else 4 if b==20 else 8)
    old=head_read.project,domain.project
    head_read.project=domain.project=fake
    try:
        for t in range(17,33):
            page=q[t-1];b=4*((t-1)//4)
            page.update(cut=b,rows_before=len(cache),bank_before=len(trees))
            if t==b+1:
                page["domain"]=dict(cut=b,through=len(cache),seed=seed,G=None,E=None,
                                    panels={},tables=[{} for _ in range(4)])
                gen.domain_block=page["domain"]
                gen.current={int(f):v for f,v in cuts[b]["procedures"].items()}
                gen.previous={int(f):v for f,v in cuts[b-4]["procedures"].items()}
                gen.passive=passive if b==20 else {}
                gen.review=b
            gen.active=page
            if t not in (20,21):continue
            rows=data if t==20 else [[2,7,2],[2,8,3],[2,9,3],[2,10,3]]
            for ep,(f,x,y) in enumerate(rows,1):
                gen.episode=ep
                Genesis.open(gen,c,2,7,[],f,x,None)
                pre=gen.open_event[0]["pre"]
                assert ("om" in pre)==(t==21) and "head" in pre
                cache[f,x]=y
                Genesis.close(gen,c,y,True,"RULE" if t==20 and ep>=3 else "DIRECT")
    finally:head_read.project,domain.project=old
    all_rows=[[f,x,y] for (f,x),y in cache.items()]
    assert all_rows[:4]==data
    def common(p):
        ev={(a["period"],m["pre"]["ep"],m["pre"]["step"]):m for a in p for m in a["decisions"]}
        return ev,audit(seed,p[16:],ev,cuts,names)
    ev,records=common(q)
    assert len(records)==8
    plan={str(b):dict(heads=[],witnesses=[]) for b in (20,24,28)}
    plan["20"]=dict(heads=[2],witnesses=[[2,0,[20,1,2],names[3],names[2]]])
    panels,_=panels145(seed,plan,records,ev,cuts,q)
    assert panels=={20:[[2,0,1,False]],24:[],28:[]}
    joined=paired(seed,q,cuts,panels,all_rows,trees)
    assert [m["pre"]["om"] for m in q[20]["decisions"]]==[2,8,8,2]
    tally,_,_=decisions145(joined,{tuple(r["at"]):r for r in records},ev,lambda m:False)
    assert tally["direct"]==4 and tally["shield"]==tally["harm"]==1
    from .outcomes import full_reference
    from .flip_cells import classify
    from .reference_log import audit as verify_full
    index={tuple(r["at"]):r for r in records}
    totals,_,entries=decisions145(joined,index,ev,lambda m:False)
    ref=full_reference(joined,index,panels,cuts,q,all_rows,trees,names,ev,lambda m:False,totals,entries)
    test=ref["counts"]
    assert test==dict(exposed=4,direct=4,opportunity=1,error_only=2,correct_only=0,
                      shared=0,shield=1,target=0,construction=0)
    assert ref["flips"]["error_only"]["right_veto"]==1
    assert ref["full_minus_A"]==ref["full_minus_B"]==0
    assert ref["cells"]=={"wrong:--+":1,"right:--+":1,"right:+++":2}
    for fault in range(6):
        local=deepcopy(cuts)
        scores=deepcopy(index)
        ids=names[:]
        subset=deepcopy(joined)
        origin=(21,1,2)
        gate=local[20]["procedures"]["2"]["learner"]
        if fault==0:gate["support"]=[2]
        if fault==1:gate["adverse"]=[0,1]
        if fault==2:gate["guard"]=[[],0]
        if fault==3:scores[origin]["readings"]["L"]=scores[origin]["readings"]["X"]
        if fault==4:ids[0]=ids[1]
        if fault==5:del subset[origin]
        try:verify_full(subset,scores,panels,local,q,all_rows,trees,ids)
        except ValueError:continue
        raise AssertionError("accepted modified native evidence")
    win=[[[21,1,1],-1,-1,1,"wrong",False],[[21,1,2],1,1,-1,"right",True],
         [[21,1,3],-1,-1,-1,"wrong",False]]
    assert classify(win)["counts"]["target"]==classify(win)["counts"]["construction"]==1
    loss=deepcopy(win)
    loss[0][1:4]=[1,1,-1]
    assert classify(loss)["counts"]["target"]==classify(win[:2])["counts"]["target"]==0
    assert classify([])["counts"]["exposed"]==0
    print("Synthetic full → paired: four cells assessed, six invalid joins rejected and endpoint boundaries checked.")
    for change in range(9):
        bad=deepcopy(q)
        m=bad[19 if change==0 else 20]["decisions"][0]
        pre=m["pre"]
        if change==0:pre["om"]=2
        elif change==1:pre["om"]=False
        elif change==2:pre["om"]=9
        elif change==3:pre["om"]=-1
        elif change==4:del pre["head"]
        elif change==5:pre["unknown"]=1
        elif change==6:pre["om"]=8
        elif change==7:del pre["om"]
        else:pre["om"]=3
        if change!=6:m["seal"]=checksum(pre)
        try:common(bad)
        except ValueError:
            assert change<=6
            continue
        assert change>=7
        try:paired(seed,bad,cuts,panels,all_rows,trees)
        except ValueError:continue
        raise AssertionError("accepted forged or missing enrollment")
    print("Synthetic committed observation + H7 + shared audit + paired audit: 8 events, 4 masked, 9 rejections")

def witness_mock():
    from types import SimpleNamespace as NS
    from .operational import evidence_masks as masks
    from .operational.genesis import Genesis
    from .outcomes import decisions145,panels145
    from .evidence_log import audit as paired
    seed=29; h=2
    q=[dict(period=i,rows_before=0 if i<=20 else 4,decisions=[],cost=Counter()) for i in range(1,33)]
    data=[[2,3,2],[2,4,3],[2,5,1],[2,6,0]]
    trees=[(0,), (1,), (0,0),0,1,(0,),(1,),0,(0,),(1,),0]
    same=dict(code=["mock"],n=1)
    case=dict(status="REVISE",learner=dict(same,positive=[1,2,3],adverse=[0],undefined=[],support=[2,3],guard=[[],-1]),
              incumbent_objections=[0])
    cuts={i:{"procedures":{}}for i in (16,20,24,28,32)}
    cuts[16]["procedures"]["2"]=dict(learner=dict(same,guard=None))
    cuts[20]["procedures"]["2"]=case
    inp=NS(cfg=NS(seed=seed),app_cache={(f,x):y for f,x,y in data})
    gen=NS(review=20,challenged={h},current={h:case},active=q[20],choice_bytes=0)
    gen.form=lambda c,x:trees[x]
    gen._charge_ticket=lambda bill:Genesis._charge_ticket(gen,bill)
    gen._mask_charge=Genesis._mask_charge
    mem=[]
    old=masks.guard_domain
    def prior(pos,bad,feature,cost):
        mem.append(([u[0]for u in pos],[u[0]for u in bad]))
        cost['tokens_scored']+=1
        if bad:return (((),-1),[2,3])
        return None
    masks.guard_domain=prior
    try:
        Genesis._enrol(gen,inp,{2:{("error",False):[0],("good",False):[1]}})
    finally:
        masks.guard_domain=old
    assert mem==[([2,3],[0]),([1,2,3],[])]
    fresh_pages,live=deepcopy(q),deepcopy(gen.passive)
    ev={};samples=[]
    for ep,(f,x,y) in enumerate(data[:2],1):
        coord=(20,ep,2)
        ev[coord]=dict(status="ANSWER",kind="DIRECT",pre=dict(pair=[f,x]),returned="b",row=ep-1)
        samples.append({"at":list(coord),"readings":{"L":["available","a" if ep==1 else "b",False]}})
    tags={}
    for ep,x in enumerate((7,8,9,10),1):
        v=Genesis._commit_masks(gen,h,trees[x],q[20]["cost"])
        assert v==(2 if x in (7,10) else 8)
        a=(21,ep,2)
        m=dict(pre=dict(ep=ep,step=2,head=[],pair=[h,x],om=v),status="ANSWER",kind="DIRECT",
               returned="z" if ep==1 else "y")
        q[20]["decisions"].append(m)
        tags[a]={"readings":{"X":["available","y",True]}}
        ev[a]=m
    for b in (24,28):
        gen.review=b;gen.active=q[b];gen.challenged=set()
        Genesis._enrol(gen,inp,{})
        assert not gen.passive
    for b in (24,28):fresh_pages[b]=deepcopy(q[b])
    integrated_mask(seed,trees,deepcopy(cuts),fresh_pages,live,data)
    proof={str(b):dict(witnesses=[],heads=[])for b in (20,24,28)}
    proof["20"]=dict(witnesses=[[2,0,[20,1,2],"a","b"]],heads=[2])
    plans,_=panels145(seed,proof,samples,ev,cuts,q)
    assert plans=={20:[[2,0,1,False]],24:[],28:[]}
    joined=paired(seed,q,cuts,plans,data,trees)
    assert len(joined)==4
    totals,matrix,rows=decisions145(joined,tags,ev,lambda m:True)
    assert totals["opportunity"]==1 and totals["shield"]==totals["harm"]==1 and totals["target"]==0
    ev[21,4,2]["status"]="STOP"
    totals,matrix,rows=decisions145(joined,tags,ev,lambda m:True)
    assert totals["direct"]==3 and totals["safe"]==totals["target"]==1 and totals["no_truth"]==1
    assert decisions145({}, {}, {}, None)[0]["target"]==0
    for i,bad in enumerate((deepcopy(q),deepcopy(q),deepcopy(q),deepcopy(q))):
        if i==0:bad[20]["decisions"][0]["pre"]["om"]=False
        if i==1:bad[20]["cost"]["mask_A_used"]+=1
        if i==2:bad[24]["witness"]["data"]["models"]=q[20]["witness"]["data"]["models"]
        if i==3:del bad[20]["decisions"][1]["pre"]["om"]
        try:paired(seed,bad,cuts,plans,data,trees)
        except (ValueError,AssertionError):continue
        raise AssertionError("accepted changed omission proof")
    print("Synthetic masking: matched omission, costs, paired scoring, ordinary and censored controls, no stale transfer")

def assembly_mock():
    from .outcomes import structural,_h
    def play(closed=True,prior=False,wrap=False,quote=False,changed=False):
        u=((0 if closed else 1),);v=((0,),);a=(u,v);y=((v,u),v)
        z=(4,y) if wrap else ((v,y[0]),v)
        if changed:z=(((v,),y[0]),v)
        w=((z[1],z[0]),z[1])
        shapes=[(y[0],7) if prior else 0,a,y,z,w]
        names=[signature(o) for o in shapes]
        idx={};cuts={};rows=[];rs=[]
        for f in range(2,5):
            b=12+4*f;h=9+f;at=(b+1,1,5)
            rows.append(dict(y=f,review=b+4,head=h,target=f-1,at=at,row=20+f,
                accessible=f!=4,tested=int(f!=4),nominations=[at],operands=[at],
                children=[f+1] if f!=4 else []))
            rates={k:["available","wrong" if k in "SEO" else "correct"] for k in LABELS}
            rs.append(dict(answer=f,flags=dict(credits=True),head=h,target=f-1,at=at[:2],
                           row=20+f,cut=b,ratings=rates))
            program=["a",["a",["s",[1]],["s",[0]]],["s",[1]]];n=8
            if f==2 and quote:
                program[1][1]=["q",v];n=10
            if changed and f==3:program[1][1]=['l',['s',[1]]];n=9
            if f==3 and wrap:program=["a",["q",4],["s",[]]];n=4
            idx[at]=dict(cut=b,pair=[h,f-1],learner=_h([program,None]),
                        readings={"L":["available",names[f],True]})
            cuts[b]=dict(procedures={str(h):dict(learner=dict(n=n,code=program,guard=None))})
        result=dict(credits=rows,records=rs,right_censored=1)
        def once():return structural(result,idx,cuts,shapes,names,contains)
        proof=once()
        for t in (21,25,29):
            for bad in ("cut","learner","pair"):
                m=idx[(t,1,5)];saved=m[bad];m[bad]=[1,1] if bad=="pair" else -1
                try:once()
                except (AssertionError,ValueError):pass
                else:raise AssertionError("stale transfer")
                m[bad]=saved
        return proof
    d,frm=play()
    c=frm['counts']
    assert c['nested']==c['direct']==c['id_switch']==c['frame']==2
    assert not any(c[k] for k in ("template","target","body_switch","third"))
    assert frm['seen']['id_only_edges']==2 and frm['seen']['direct_edges']==2
    assert all(v==(1 if k=="third" else 2) for k,v in d["counts"].items())
    assert d["through"]["2"][-3:]==["01","01","011"]
    o=play(closed=False)[0]["counts"]
    assert o["target"]==2 and not o["closed"] and o["third"]==1
    old=play(prior=True)[0]["counts"]
    assert old["target"]==1 and not old["third"]
    wrap=play(wrap=True)[0]["counts"]
    assert wrap["extended"]==1 and not wrap["target"]
    q,fr=play(quote=True);quoted=q["counts"];assert quoted["target"]==2 and quoted["dual"]==1
    assert fr['counts']['target']==1 and not fr['counts']['dual'] and not fr['counts']['third']
    d,fr=play(changed=True)
    assert fr['through']['2'][-3:]==["01","01","011"]
    assert all(v==(1 if k=="third" else 2) for k,v in fr["counts"].items())
    assert fr["seen"]["target_opportunities"]==fr["seen"]["target_triple_wrong"]==2
    assert fr["templates"]["3"][0]=="AALSSS" and len(fr["templates"]["3"][1])==64
    assert fr["through"]["2"][3:5]==[1,1]
    for arc in fr["arcs"].values():
        first=arc["cases"][arc["first"]["target"]]
        assert first[4].replace("H","S")!=first[5].replace("H","S")
        assert arc["n"]["direct"]==arc["n"]["target"]
    print("Frame checks: independent ID, fixed body, opposite marked sites, new local/full templates, matched two-edge occurrence, quotation and dual")
    null,frames=structural(dict(credits=[],records=[],right_censored=0),{}, {},[],[],contains)
    assert not any(null["counts"].values()) and not any(frames["counts"].values())
    print("Synthetic nested assembly: two joins, open/closed, prior, wrap, quote, empty, 45 stale commitments refused")

if __name__=="__main__":run();assembly_mock();witness_mock();contradictory_equal_guard();bridge(0);bridge(1);bridge(2);print("same-code guard veto with B correct and B wrong separately verified")
