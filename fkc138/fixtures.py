"""Prospective non-scientific tests. Never instantiate a learner or apply a program."""
from copy import deepcopy
from collections import Counter
from hashlib import sha256
import json,gzip,ast
from .source import ROOT,BASE,git,schedule,inputs
from .report import chronology,digest
from .head_log import audit
from .use_log import score,LABELS,TESTS,trace_models
from .intervention import score as ballot, TESTS as CHOICES, rates
from .outcomes import TESTS as CURRENT, observe, rates as new_rates
from .syntax import signature,nested,contains
from . import pack
from .operational import CoreConfig
from .operational.formation import canonical

def cold():
    p,q=schedule("pilot"),schedule("confirmatory")
    assert p["seeds"]==[1380001] and q["seeds"]==list(range(1380002,1380007))
    assert all(y["boundary"]==0 and y["periods"]==32 and not y["incoming_trajectory"] and y["acting_head"] and y["choice_limit"]==64 for y in (p,q))
    assert p["head_labels"]==list(LABELS) and set(CURRENT)==set(json.loads((ROOT/"registry/ENDPOINTS.json").read_bytes()))
    assert git("rev-parse","HEAD:fkc137")==git("rev-parse",BASE+":fkc137")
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
            pre["head"]=dict(cut=cut,versions=vs,readings={k:(["available",names[ans],True] if k in "LX"
                       else ["absent",None,False]) for k in LABELS})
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

def trials():
    doc,cuts,shapes,names=example()
    ev,stats,trace,ops=chronology(doc,shapes,names)
    pages=doc["state"]["inquiry"]["pages"]
    assert ops==[(17,1,3,6,7)]
    rec=audit(37,pages[16:],{a:e for a,e in ev.items() if a[0]>16},cuts,names)
    # Standalone arithmetic mock: position a strict birth after an indirect
    # route. The independent operational mock below exercises the actual join.
    old=(17,1,6);now=(17,1,8)
    vs={now if a==old else a:m for a,m in ev.items()}
    ts={now if a==old else a:m for a,m in trace.items()}
    vs[now]["pre"]["pair"]=[3,4];ts[now]["pair"]=[3,4]
    ts[17,1,7]=dict(mode="cached",answer=4,row=2,pair=[0,0])
    rec[0].update(at=list(now),pair=[3,4])
    d=dict(period=17,ep=1,step=5,f=3,cut=16,W=4,B=6,ordinary=2,chosen=1,
           model=rec[0]["learner"],tests=[[6,2,2,"outside","available",names[8],True],
               [4,1,1,"available","available",names[7],True]],lot="W",guarded=True,total=2)
    d["next"]=1
    def check(x,sec):
        return ballot([(x,sec)],rec,vs,ts,cuts,shapes,lambda m:m["kind"]=="DIRECT",contains)
    pair=dict(ordinary=1,chosen=1)
    y=check(d,pair)
    assert {k for k,v in y["counts"].items() if v}=={"available","disagreement","routed","changed","forecast","effective","use","linked"}
    assert y["productive_rows"]=={"7":[6]} and y["groups"]["different"]["W"]["tail_use"]==1
    assert not any(v["assessed"] for v in y["rates"].values())
    assert not check(dict(d,ordinary=1),pair)["counts"]["linked"]
    for lot in "WB":
        i=1 if lot=="W" else 2
        u=check(dict(d,ep=9,lot=lot,chosen=i,next=i),None)
        assert u["groups"]["all"][lot]["missing_step"]==1
    assert not check(dict(d,ep=9,B=4),None)["counts"]["disagreement"]
    assert not check(dict(d,W=None,lot=None,chosen=2),None)["counts"]["available"]
    assert sum(ballot([],[],{}, {},{},[],None,None)["counts"].values())==0
    test={"different":{x:dict(n=3,strict_hit=0,strict=0,productive=0,linked=0) for x in "WB"}}
    test["different"]["W"].update(strict_hit=1,strict=2,productive=1,linked=1)
    assert all(v["won"] for v in rates(test).values())
    test["different"]["B"].update(n=6,strict=4)
    assert not rates(test)["construction"]["won"] and not rates(test)["joint"]["won"]
    test["different"]["B"].update(n=2,strict=0)
    assert not rates(test)["construction"]["assessed"]
    print("route and disagreement denominators, censored, support, tail link, no-lot, ties and minimum sizes ok")

def wiring():
    from types import SimpleNamespace as NS
    from .operational.genesis import Genesis, digest as word_digest
    from .operational import route_offer
    from .route_log import audit as receipts
    old=route_offer.project
    def fake(prog,word,bounded,cost,prefix):
        if prog["guard"] and word==(2,):return "outside",None
        cost[prefix+"_calls"]+=1
        cost[prefix+"_weight"]+=prog["n"]
        return "available",(word,)
    pages=[dict(period=t,cut=4*((t-1)//4),actions=[0,1],cost=Counter(),turns=[],probes=[],seconds=[])for t in range(1,33)]
    q=pages[16];entry=dict(learner=dict(n=3,guard=[[],2],code=["mock"]))
    obj=NS(active=q,current={3:entry},through=0,known=set(),form=lambda c,i:(i,),rows=range(3),choice_bytes=0,
           review=16,open_event=None,step=4,predict_cpu=0.,pending_pair=None)
    obj._charge_ticket=lambda x:Genesis._charge_ticket(obj,x)
    cache=[[1,0,2],[2,1,3],[0,0,4]]
    core=NS(actions=[0,1],id_key=range(5),cfg=NS(seed=37),app_cache={(a,b):v for a,b,v in cache})
    route_offer.project=fake
    try:
        for ep in range(1,70):
            obj.episode=ep;obj.step=4
            q["turns"].append([2,1,0,2,0])
            action=Genesis.attend(obj,core,5,[1,2],[3],2)
            q["turns"][-1].append(action);obj.step=5
            nxt=Genesis.attend(obj,core,6,[0,1,2],[3,core.actions[action-1]],0)
            q["turns"][-1].append(nxt)
            assert obj.pending_pair is None and (nxt==1 if ep<=64 else nxt==0)
    finally:route_offer.project=old
    ops=[(17,ep,3,3,5)for ep in range(1,70)]
    names=[word_digest((i,))for i in range(5)]
    data=receipts(37,pages,ops,cache,{16:dict(procedures={"3":entry})},names,{}, {})
    assert len(data)==64 and {x["lot"] for x,_ in data}==set("WB") and all(z is not None for _,z in data)
    assert q["cost"]==dict(trial_pairs=256,trial_L_calls=64,trial_X_calls=128,trial_L_weight=192,trial_X_weight=384)
    z=ballot(data,[],{}, {},{},[],None,None)
    assert z["counts"]["available"]==64 and not any(v["won"] for v in z["rates"].values())
    assert obj.choice_bytes==sum(len(canonical(x))for x in q["probes"]+q["seconds"])
    print("69 fabricated contexts, 64 slates, 64 two-action receipts with censored outcomes, no manufactured response")


def paths():
    from types import SimpleNamespace as NS
    from .operational.genesis import Genesis,digest as word_digest
    from .operational import reentry
    from .reentry_log import audit as inspect
    saved=reentry.project
    menu=[0,1,2]
    cache=[[0,1,3],[3,1,4],[4,0,5],[4,1,6]]
    c=NS(cfg=NS(seed=37),actions=menu,id_key=range(7),app_cache={(x,y):z for x,y,z in cache})
    pages=[dict(period=t,cut=4*((t-1)//4),actions=menu,cost=Counter(),turns=[],returns=[],
                debits=[],rows_before=4,bank_before=7)for t in range(1,33)]
    q=pages[24]
    p=dict(n=3,code=["mock"],guard=None)
    case=dict(learner=p,status="MAINTAIN")
    obj=NS(active=q,current={2:case},through=0,known=set(),form=lambda c,i:(i,),rows=range(4),
           choice_bytes=0,review=24,open_event=None,predict_cpu=0.,path_menu=menu)
    obj._charge_ticket=lambda x:Genesis._charge_ticket(obj,x)
    obj.paths=reentry.build(menu,c.app_cache,{5,6},q["cost"])
    assert obj.paths=={5:((1,2,0,2,0,1,0),(0,1,2)),6:((1,2,0,2,0,2,0),(0,1,3))}
    def fake(prog,word,bounded,cost,prefix):
        cost[prefix+"_calls"]+=1
        cost[prefix+"_weight"]+=prog["n"]
        return "available",(999,) if word==(5,) else (0,)
    cases=[];ev={};tr={}
    reentry.project=fake
    try:
        for ep in range(1,21):
            obj.episode=ep;obj.route=None
            turn=[3];q["turns"].append(turn)
            cases.append((25,ep,2,4,7))
            stack=[2]
            for t in range(1,9):
                legal=list(range(int(len(stack)<2),4 if len(stack)<9-t else 1))
                ordinary=legal[-1];obj.step=t-1
                code=Genesis.pick(obj,c,t,legal,stack,ordinary);turn.append(code)
                if code:stack.append(menu[code-1]);continue
                b=stack.pop();a=stack.pop();key=25,ep,t
                if t!=8:
                    y=c.app_cache[a,b];stack.append(y)
                    tr[key]=dict(mode="cached",row=cache.index([a,b,y]),pair=[a,b],answer=y)
                else:
                    pre=dict(before=4,bank=7,ep=ep,step=t,pair=[a,b],head=dict(readings={"L":["available",word_digest((999,)if b==5 else (0,)),b==5]}))
                    ev[key]=dict(pre=pre,status="STOP",row=None,answer=None)
                    tr[key]=dict(mode="measured",row=None,pair=[a,b],answer=None)
    finally:reentry.project=saved
    names=[word_digest((i,))for i in range(7)];cuts={24:dict(procedures={"2":case})}
    def check():return inspect(37,pages,cases,cache,cuts,names,ev,tr,obj.paths)
    result=check()
    assert len(result)==20 and set(d["lot"]for d in result)==set("RB")
    assert all(d["R"]==5 and d["B"]==d["tests"][0][0] and d["target"]==d[d["lot"]] and d["width"]==2 for d in result)
    assert {(d["lot"],d["B"])for d in result}=={("R",5),("B",5),("R",6),("B",6)}
    assert obj.choice_bytes==sum(len(canonical(x)) for x in q["returns"]+q["debits"])
    q["debits"][0]["data"]["chosen"]=3
    try:check()
    except (ValueError,AssertionError):pass
    else:raise AssertionError("altered debit")
    for r,n,flag in [(2,3,0),(3,3,1),(4,4,1),(4,2,0)]:
        z=new_rates(dict(R=dict(n=r,strict=2,any_strict=2,new_no_literal=2,held=1),B=dict(n=n,strict=1,any_strict=1,new_no_literal=1)))
        assert z["benefit"]==flag==z["combined"]
    print("20 length-matched fabricated prospective choices; cached 7-opcode paths, stopping, alterations, identity and rate floors OK")

def matched_observation():
    from . import outcomes as m
    saved=m.roster,m.audit,m.kept
    picks=[("R",6,5),("B",6,5),("R",5,5),("B",5,5),("R",6,5),("B",6,5),
           ("R",6,5),("B",6,5)]
    pages=[dict(period=t,actions=[0,1,2],rows_before=2,debits=[],turns=[])for t in range(1,33)]
    queue=[];samples=[];tr={};events={}
    routes={5:((1,2,0),(0,)),6:((2,1,0),(1,))}
    for ep,(lot,b,r) in enumerate(picks,1):
        y=r if lot=="R" else b
        path=list(routes[y][0]);turn=[3]+path+[0]
        if ep==8:turn=turn[:3]
        q=pages[24];q["turns"].append(turn)
        for j,k in enumerate(turn[1:],1):
            q["debits"].append(dict(data=dict(ep=ep,ordinary=1,chosen=k)))
        x=10+ep
        blind=[b,"available",str(x) if b==5 else "0",b==5]
        if ep in(1,2):blind=[6,"missing",None,False]
        tests=[blind,[11-b,"available",str(x),True]]
        queue.append(dict(period=25,ep=ep,h=2,lot=lot,B=b,R=r,target=y,width=2,word=path,tests=tests))
        if ep==8:continue
        tr[25,ep,3]=dict(mode="cached",answer=y)
        fresh=y==5 or ep==2
        events[25,ep,4]=dict(status="ANSWER",pre=dict(pair=[2,y]),answer=x if fresh else 0,
            ok=fresh,row=ep,returned=str(x)if fresh else "0")
        samples.append(dict(at=[25,ep,4],readings={"L":next(k[1:]for k in tests if k[0]==y)}))
    events[29,1,5]=dict(pre=dict(pair=[11,22]),ok=False)
    events[30,1,3]=dict(pre=dict(pair=[15,18]),ok=True)
    base=dict(records=[dict(lot="W",flags=dict(effective=True),physical=dict(answer=5))],
              counts=dict(effective=1),groups={},census={})
    try:
        m.roster=lambda *args:({5:(19,1,6),6:(19,2,6)},routes)
        m.audit=lambda *args:queue
        m.kept=lambda *args:True
        x=m.observe(1,base,samples,events,tr,{},pages,[],list(range(32)),[],lambda v:v["ok"],lambda a,b:False,[])
    finally:m.roster,m.audit,m.kept=saved
    z=x["counts"]
    assert (z["assigned"],z["different"],z["hit"],z["source"],z["contact"],z["later"])==(8,6,3,3,2,1)
    assert x["rates"]["cross"]==6 and z["combined"]==1 and x["groups"]["different"]["B"]["censored"]==1
    assert x["groups"]["different"]["B"]["blind_unanswered"]==1 and x["groups"]["different"]["B"]["blind_correct"]==1
    print("paired denominator, prior prediction, abstention, truncation, P28 credit, tail contact and strict subset ok")

if __name__=="__main__":run();trials();wiring();paths();matched_observation()
