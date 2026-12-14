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
from .syntax import signature,nested,contains
from . import pack
from .operational import CoreConfig
from .operational.formation import canonical

def cold():
    p,q=schedule("pilot"),schedule("confirmatory")
    assert p["seeds"]==[1340001] and q["seeds"]==list(range(1340002,1340007))
    assert all(y["boundary"]==0 and y["periods"]==32 and not y["incoming_trajectory"] and y["acting_head"] and y["choice_limit"]==64 for y in (p,q))
    assert p["head_labels"]==list(LABELS) and set(CHOICES)==set(json.loads((ROOT/"registry/ENDPOINTS.json").read_bytes()))
    assert git("rev-parse","HEAD:fkc133")==git("rev-parse",BASE+":fkc133")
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
    assert not ops
    rec=audit(37,pages[16:],{a:e for a,e in ev.items() if a[0]>16},cuts,names)
    # Pure scoring fixture, not the actor: reposition the fabricated birth
    # from step six to the intervention receipt at step eight.
    old=(17,1,6);now=(17,1,8)
    vs={now if a==old else a:m for a,m in ev.items()}
    ts={now if a==old else a:m for a,m in trace.items()}
    rec[0]["at"]=list(now)
    d=dict(period=17,ep=1,step=7,f=3,cut=16,W=2,R=1,ordinary=1,chosen=2,
           model=rec[0]["learner"],tests=[[1,"outside","available",names[8],True],
               [2,"available","available",names[7],True]],lot="W")
    def check(x):
        return ballot([x],rec,vs,ts,cuts,shapes,lambda m:m["kind"]=="DIRECT",contains)
    y=check(d)
    assert {k for k,v in y["counts"].items() if v}=={"available","matched","changed","forecast","effective","use","linked"}
    assert y["productive_rows"]=={"7":[6]} and y["groups"]["matched"]["W"]["maintained"]==1
    assert not any(v["assessed"] for v in y["rates"].values())
    assert not check(dict(d,ordinary=2))["counts"]["linked"]
    # Outcomes cannot select the denominator. No observed operation counts
    # in n, but does not create a fictitious response.
    for lot in "NRW":
        u=check(dict(d,ep=9,lot=lot,chosen=2 if lot=="W" else 1))
        assert u["groups"]["all"][lot]["missing_step"]==1
    assert not check(dict(d,ep=9,R=None))["counts"]["matched"]
    assert not check(dict(d,W=None,lot=None,chosen=1))["counts"]["available"]
    assert sum(ballot([],[],{}, {},{},[],None,None)["counts"].values())==0
    test={k:{x:dict(n=3,strict_hit=0,strict=0,productive=0) for x in "WRN"}for k in ("all","matched")}
    for s in test.values():s["W"].update(strict_hit=1,strict=2,productive=1)
    assert all(v["won"] for v in rates(test).values())
    test["matched"]["R"].update(n=6,strict_hit=2)
    assert not rates(test)["specificity"]["won"] and not rates(test)["joint"]["won"]
    test["matched"]["R"].update(n=2,strict_hit=0)
    assert not rates(test)["specificity"]["assessed"]
    print("prospective denominators, matched and fallback, changed overlap, limits and ties ok")

def wiring():
    from types import SimpleNamespace as NS
    from .operational.genesis import Genesis, digest as word_digest
    from .operational import guard_choice
    from .choice_log import audit as receipts
    # Pure fabricated records. No actor instance, actual program or bank.
    old=guard_choice.project
    def fake(prog,word,bounded,cost,prefix):
        if prog["guard"] and word==(1,):return "outside",None
        cost[prefix+"_calls"]+=1
        cost[prefix+"_weight"]+=prog["n"]
        return "available",(word,)
    pages=[dict(period=t,cut=4*((t-1)//4),actions=[0,1],cost=Counter(),turns=[],probes=[])for t in range(1,33)]
    q=pages[16];entry=dict(learner=dict(n=3,guard=[[],2],code=["mock"]))
    obj=NS(active=q,current={2:entry},through=0,known=set(),form=lambda c,i:(i,),rows={},choice_bytes=0,
           review=16,open_event=None,step=6,predict_cpu=0.)
    core=NS(actions=[0,1],id_key=range(3),cfg=NS(seed=37),app_cache={})
    guard_choice.project=fake
    try:
        for ep in range(1,70):
            obj.episode=ep;q["turns"].append([1,1,0,1,0,1,0])
            action=Genesis.attend(obj,core,7,[1,2],[2],1)
            q["turns"][-1].append(action)
    finally:guard_choice.project=old
    ops=[(17,ep,2,0,3)for ep in range(1,70)]
    names=[word_digest((i,))for i in range(3)]
    data=receipts(37,pages,ops,[],{16:dict(procedures={"2":entry})},names,{}, {})
    assert len(data)==64 and {x["lot"] for x in data}==set("WRN")
    assert q["cost"]==dict(trial_L_calls=64,trial_X_calls=128,trial_L_weight=192,trial_X_weight=384)
    z=ballot(data,[],{}, {},{},[],None,None)
    assert z["counts"]["matched"]==64 and all(not v["won"] for v in z["rates"].values())
    assert obj.choice_bytes==sum(len(canonical(x))for x in q["probes"])
    print("one fabricated 69-slate join: 64 inspected, 5 beyond cap, all assignments censored, no wins")

if __name__=="__main__":run();trials();wiring()
