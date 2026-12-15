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
from .outcomes import TESTS as CURRENT, route_summary as observe, compare,FORK_TESTS,rates,HORIZON_RATES
from .syntax import signature,nested,contains
from . import pack
from .operational import CoreConfig
from .operational.formation import canonical
def cold():
    p,q=schedule("pilot"),schedule("confirmatory")
    assert p["seeds"]==[1590001] and q["seeds"]==list(range(1590002,1590007))
    assert all(y["boundary"]==0 and y["periods"]==32 and not y["incoming_trajectory"] and y["acting_head"] and y["choice_limit"]==64 for y in (p,q))
    assert p["head_labels"]==list(LABELS) and set(CURRENT)==set(json.loads((ROOT/"registry/ENDPOINTS.json").read_bytes()))
    assert git("rev-parse","HEAD:fkc157")==git("rev-parse",BASE+":fkc157")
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
def experience():
    from .operational.genesis import appointments,accept,freeze
    # Fabricated receipts, including an early interruption and a later wrong-slot event.
    c=Counter();trained={k:[0,0,0] for k in (3,5,7)};seen={}
    prior=dict(period=21,returns=[])
    for i,k in enumerate((3,3,3,5,5,5,7,7,7,7,0),1):
        d=dict(period=21,ep=i,target=2 if k else None,bank=40+i,y=i+3,
               word=[1]*k,tests=[[2,"available",str(i),True]])
        prior["returns"].append(dict(data=d,seal=digest(d)))
    pending=appointments(prior,trained,c)
    for (ep,t),(k,pair,z,name) in pending.items():
        if ep==3:continue
        event=dict(pre=dict(ep=ep,step=t if ep!=4 else t-1,pair=pair),answer=z,returned=name)
        accept(pending,event,trained,seen,c)
    data=freeze(trained,seen,{41,42,45,47},c)
    assert data=={3:(3,2,2),5:(3,2,1),7:(4,4,1)}
    assert c==Counter(return_indexed=11,return_appointments=10,return_supported=8,return_visible=4)


def bridge(mode):
    from types import SimpleNamespace as NS
    from .operational.genesis import Genesis,digest as sig
    from .operational import reentry
    # Manufactured training rows only. No prior research data or projections.
    policy="E" if mode in (0,2,5,6,8) else "I"
    long=mode in (1,8)
    idx=1 if mode!=4 else 0
    menu=[0,1,2,3,4,5]
    def lottery():
        for s in range(37,9999):
            a=min((digest(["receiver157",s,25,1,k]),k) for k in menu[2:])[1]
            others=sorted((k for k in menu[2:] if k!=a),key=lambda k:(digest(["others157",s,25,1,a,k]),k))
            heads=[a]+others
            key=lambda y:(digest(["source157",s,25,1,a,y]),y)
            near=sorted(range(14,18),key=key);far=sorted(range(18,22),key=key)
            key0=[s,25,1,heads[idx],near[idx],far[idx],16,22]
            if int(digest(["tie159"]+key0),16)%2!=int(long):continue
            if "EI"[int(digest(["policy159"]+key0),16)%2]!=policy:continue
            return s,heads,near,far
        raise AssertionError("synthetic lottery fixture")
    seed,heads,near,far=lottery()
    names=[sig((j,)) for j in range(30)]
    pages=[dict(period=t,cut=4*((t-1)//4),actions=menu,cost=Counter(),turns=[],returns=[],probes=[],seconds=[],decisions=[],
                debits=[],rows_before=0,bank_before=6) for t in range(1,33)]
    def proc(b):
        return {h:dict(learner=dict(n=3,code=["mock",h],guard=None,support=list(range(30))),status="MAINTAIN") for h in menu[2:]}
    cuts={b:dict(procedures={str(h):v for h,v in proc(b).items()})for b in (16,20,24,28,32)}
    records={};tr={};samples=[];ops=[]
    cache=[[0,0,6],[0,1,7],[1,0,8],[1,1,9]]+[[i+2,i+6,i+10]for i in range(4)]
    def fresh(t,ep,step,f,x,y):
        at=t,ep,step
        reads={k:["available",names[0],False] if k in "OG" else ["absent",None,False] for k in "LSEUXOG"}
        reads["L"]=["available",names[y],True]
        reads["X"]=list(reads["L"])
        if f==3: reads["O"]=list(reads["L"])

        u=dict(pair=[f,x],before=len(cache),bank=y,ep=ep,step=step,
               head=dict(readings=reads))
        records[at]=dict(pre=u,status="ANSWER",kind="DIRECT",returned=names[y],row=len(cache),answer=y)

        pages[t-1]["decisions"].append(records[at])
        cut=(t-1)//4*4
        samples.append(dict(at=list(at),pair=[f,x],cut=cut,learner=digest([proc(cut)[f]["learner"]["code"],None]),readings=reads))
        tr[at]=dict(mode="measured",row=len(cache),pair=[f,x],answer=y)
        cache.append([f,x,y])
    def fake(prog,word,bounded,cost,prefix):
        assert prefix=="return_L"
        cost[prefix+"_calls"]+=1;cost[prefix+"_weight"]+=prog["n"]
        u=word[0];h=prog["code"][-1]
        if u==22:
            value=23 if h==3 else 1
        else:
            k=(near+far).index(u)
            assert h==heads[k%4]
            value=1
            if mode==2:
                if k in (1,4):value=22
            elif mode==7:pass
            elif mode==4:value=22
            elif k%4==1:value=22 if (k>=4)==long else 24
            elif mode==8 and k%4==0:value=25
        return "available",(value,)
    saved=reentry.project
    reentry.project=fake
    try:
        for j in range(3):
            b=20+4*j;t=b+1
            q=pages[b];q["cost"]["return_history"]=sum(len(a["decisions"])for a in pages[b-4:b])
            sources=[set(),set(range(14,21 if mode==3 else 22)),{22} if mode in (0,1,4,5,8) else set()][j]
            paths=reentry.build(menu,{(u,v):w for u,v,w in cache},sources,q["cost"])
            if b==24:
                assert all(len(paths[y][0])==(5 if y<18 else 7)for y in sources)
            if b==28:
                assert set(paths)==({22} if mode in (0,4,5) else set())
            if b==20:
                # No return sources; stock alone makes four accepted short and four long operands.
                turns=list(range(6,13 if mode==3 else 14))
            elif b==24:turns=[(far if long else near)[idx]]
            else:turns=[22]if paths else []
            q["rows_before"]=len(cache);q["bank_before"]=len(cache)+6
            for ep,y in enumerate(turns,1):
                bank=len(cache)+6
                c=NS(cfg=NS(seed=seed),actions=menu,id_key=range(bank),app_cache={(u,v):w for u,v,w in cache})
                obj=NS(active=q,current=proc(b),previous=proc(b-4),challenged=set(),through=0,known={(i,)for i in range(bank)},
                       form=lambda c,i:(i,),rows=range(len(cache)),choice_bytes=sum(len(canonical(r))for r in q["returns"]+q["debits"]),
                       review=b,open_event=None,predict_cpu=0.,path_menu=menu,route=None,episode=ep)
                obj._charge_ticket=lambda x:Genesis._charge_ticket(obj,x)
                obj.paths=paths
                obj.stats={k:(0,0,0) for k in (3,5,7)} if b==24 else {}
                turn=[];q["turns"].append(turn);stack=[];ops.append((t,ep,len(cache),bank))
                short=(b==24 and mode in (2,3,6,7))or (b==28 and mode==5)
                if b==20:
                    ii=(y-6)%4
                    h=2+(ii+1)%4
                    material=[ii//2+1,ii%2+1,0]
                    if y>=10:material=[ii+3]+material+[0]
                    ordinary=[h+1]+material+[0]
                    n=len(material)
                else:
                    h=heads[idx] if b==24 else 3
                    n=1 if mode==3 else len(paths[y][0])
                for step in range(1 if short else n+2):
                    legal=list(range(int(len(stack)<2),len(menu)+1 if len(stack)<9-step else 1))
                    obj.step=step-1
                    a=Genesis.attend(obj,c,step,legal,stack,ordinary[step] if b==20 else legal[0]);turn.append(a)
                    if a:stack.append(menu[a-1]);continue
                    right=stack.pop();left=stack.pop()
                    if step<=n:
                        k=c.app_cache[left,right];stack.append(k)
                        tr[t,ep,step]=dict(mode="cached",row=cache.index([left,right,k]),pair=[left,right],answer=k)
                    else:
                        assert [left,right]==[h,y]
                        fresh(t,ep,step,h,y,bank)
                assert (short or obj.route is None) and obj.choice_bytes==sum(len(canonical(r))for r in q["returns"]+q["debits"])
            for entry in pages[b+1:b+4]:
                entry["rows_before"]=len(cache);entry["bank_before"]=len(cache)+6
    finally:reentry.project=saved
    def calc():
        return observe(seed,samples,records,tr,cuts,pages,cache,list(range(30)),names,
                       lambda m:bool(m and m["kind"]=="DIRECT"),lambda x,y:False,ops)
    z=calc()
    p=z["prospect"];c=p["counts"];n=int(mode!=3);inner=int(mode not in (2,3,7))
    assert c["panel"]==inner and p["panels"].get("panel",0)==n and not c["assessed"] and not c["target"]
    assert p["panels"].get("missing",0)==inner and not c["evidence"] and not c["practice"]
    assert p["practice"]=={str(k):[0,0,0] for k in (3,5,7)}
    assert p["spending"]["C"]["active"]==0 and p["spending"]["L"]["attempts"]==8*n+4*int(mode in (0,4,5))
    u=p["groups"]["all"][policy]
    assert u["n"]==inner and u["target"]==inner and u["child"]==int(mode in (0,4))
    assert u["partner"]==int(mode in (0,1,5,6))
    assert u["credit"]==int(mode in (0,1,4,5,8)) and u["reachable"]==int(mode in (0,4,5))
    assert p["inner"]["all"]["B" if long else "R"]["n"]==inner
    if mode in (0,4):assert z["credits"][-1]["chain"]==[22,23]
    if mode==5:assert u["nominated"] and not u["operand"]
    if mode==6:assert not u["planned"] and z["records"][-1]["flags"]["censored"]
    if long:assert u["distinct"]==1 and z["credits"][-1]["width"]==9
    if mode==4:assert not u["distinct"] and u["anchor"]
    if mode==2:assert p["panels"]["off_diagonal"]==1
    if mode==3:assert p["panels"]["ineligible"]==1
    if mode==7:assert p["panels"]["neither"]==1
    if mode==8:assert u["anchor"] and u["different_head"] and not u["partner"]
    if mode:return
    tests=pages[24]["returns"][0]
    original=deepcopy(tests)
    prior=deepcopy(pages[24]["debits"])
    tests["data"]["cue"][10]=2;tests["seal"]=digest(tests["data"])
    for z0 in pages[24]["debits"]:
        z0["data"]["ticket"]=tests["seal"];z0["seal"]=digest(z0["data"])
    try:calc()
    except (AssertionError,ValueError):pass
    else:raise AssertionError("false experience accepted")
    tests["data"]["cue"][10]=0
    tests["data"]["look"][0][1]=7;tests["seal"]=digest(tests["data"])
    for z0 in pages[24]["debits"]:
        z0["data"]["ticket"]=tests["seal"];z0["seal"]=digest(z0["data"])
    try:calc()
    except (AssertionError,ValueError):pass
    else:raise AssertionError("inconsistent recipe accepted")
    pages[24]["debits"]=prior
    pages[24]["returns"][0]=original

    assert json.loads(json.dumps(z))["counts"]==z["counts"]
    pages[28]["debits"][0]["data"]["chosen"]=0
    try:calc()
    except (AssertionError,ValueError):pass
    else:raise AssertionError("bad debit accepted")
    for r,n,ok in ((2,4,0),(4,2,0),(3,3,1),(5,3,1)):
        inp=[dict(lot=k,groups=["earned"],flags=Counter(n=1,strict=int(k=="R"),x_hits=int(k=="R")))for k in "RB"for _ in range(r if k=="R"else n)]
        a=compare(inp)["earned"]
        assert a["cross"]==r*n and a["positive"]==ok and a["episode_positive"]==0 and a["x_positive"]==ok and a["x_cross"]==r*n
    for r,n,v,ok in ((2,4,2,0),(4,2,4,0),(3,3,2,1),(3,3,1,0),(3,4,0,0),(5,4,2,1)):
        u=rates({"k":{a:dict(n=b,**dict.fromkeys(HORIZON_RATES,d))for a,b,d in (("R",r,v),("B",n,1))}})["k"]
        assert u["cross"]["target"]==v*n-r and u["wins"]["target"]==ok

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
    from .forks import forks
    from .shell import shell
    from .frame_links import join
    I=(0,);K=((1,),);L=((((1,0),0),),);R=(((0,(1,0)),),)
    X=((0,0),);M=((0,0),0);Y=(M,);ZL=((M,0),);ZR=((0,M),);W=(((M,0),0),)
    shapes=[I,K,L,R,X,Y,ZL,ZR,W]
    names=[signature(o) for o in shapes]
    idx={};cuts={};rows=[];rs=[]
    for f,h,x,b,children in ((5,2,4,20,[6,7]),(6,2,5,24,[8]),(7,3,5,24,[]),(8,2,6,28,[])):
        at=(b+1,f,5)
        rows.append(dict(y=f,review=b+4,head=h,target=x,at=at,row=20+f,
            accessible=bool(children),tested=int(bool(children)),nominations=[at],operands=[at],
            children=children))
        rates={k:["available","wrong" if k in "SEO" else "correct"] for k in LABELS}
        rs.append(dict(answer=f,flags=dict(credits=True),head=h,target=x,at=at[:2],
                       row=20+f,cut=b,ratings=rates))
        sel=["s",[0]];lit=["q",0]
        program=["l",["a",sel,lit] if h==2 else ["a",lit,sel]]
        idx[at]=dict(cut=b,pair=[h,x],learner=_h([program,None]),readings={"L":["available",names[f],True]})
        cuts.setdefault(b,dict(procedures={}))["procedures"][str(h)]=dict(learner=dict(n=6,code=program,guard=None))
    result=dict(credits=rows,records=rs,right_censored=1)
    def once():return structural(result,idx,cuts,shapes,names,contains)
    parts,log=once()
    assert log["counts"]=={k:(3 if k=="roots" else 2 if k in ("direct","open","adjacent","body","certified") else 1) for k in FORK_TESTS}
    assert log["work"]["queries"]==log["work"]["proved"]==3
    assert log["seen"]["body_edges"]==log["seen"]["certified_triple_wrong"]==3
    main=log["census"]["5"]
    assert all(t==1 for t in main["pairs"]["n"].values())
    assert all(t==[6,7] for t in main["pairs"]["first"].values())
    assert main["rows"]==[[6,2,1,1,"ASQ",8],[7,3,2,2,"AQS",0]]
    assert parts["through"]["5"][-3:]==["00","00","000"]
    shapes[3]=((0,),);names[3]=signature(shapes[3])
    altered=once()[1]
    assert altered["counts"]["opposed"]==1 and not altered["counts"]["target"] and not altered["counts"]["third"]
    assert altered["work"]["context"]==1 and altered["work"]["proved"]==2
    shapes[3]=R;names[3]=signature(R)
    for m in idx.values():
        for bad in ("cut","learner","pair"):
            saved=m[bad];m[bad]=[1,1] if bad=="pair" else -1
            try:once()
            except (AssertionError,ValueError):pass
            else:raise AssertionError("stale transfer")
            m[bad]=saved
    left=parts["receipts"]["5"]["a"];right=parts["receipts"]["6"]["a"]
    def link(b):return join(left,b,"LASQ","LASQ",[[0,0,0]])
    assert link(right)==[[0,0,0,0,"AHQ","AHQ"]]
    bad1=deepcopy(right);bad1["j"][0][3]=2
    bad2=deepcopy(right);bad2["s"][0][1]=[0,0]
    bad3=deepcopy(main["rows"]);bad3[1][1]=2
    for fun,args in ((link,(bad1,)),(link,(bad2,)),(forks,(5,bad3)),
                     (shell,(R,Y,ZR,"00")),(shell,(L,Y,ZL,"01"))):
        try:fun(*args)
        except ValueError:pass
        else:raise AssertionError("bad slot or receiver accepted")
    assert shell(L,Y,ZL,"00")==shell(R,Y,ZR,"01")==("proved",1)
    assert shell(L,Y,ZR,"01")==("context",0)
    blank,empty=structural(dict(credits=[],records=[],right_censored=0),{}, {},[],[],contains)
    assert not any(blank["counts"].values()) and not any(empty["counts"].values())
    print("Observed-shell mocks: both orientations, common body, different templates/heads, third, changed context, empty, 17 stale or malformed refusals")

if __name__=="__main__":
    run();assembly_mock();witness_mock()
    experience()
    for mode in range(9):bridge(mode)
    print("Paid early exposure, acceptance, visibility, spread screening, policy draw under fallback, both lengths, stock, censored prefixes and tampering")
