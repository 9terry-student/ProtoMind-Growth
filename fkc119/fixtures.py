"""Fabricated small structures only. No engine, checkpoint or study history."""
from .operational.policy import digest,bounded,mix,shift,mask,addresses
from .operational.transduction import relative
from .report import shape,signature,nested
from .collect import ballots
from pathlib import Path
import json

def check():
    y=0
    for _ in range(560):y=[0,y]
    deep=[1,y]
    for test in [deep,[1,[0,0]],[1,[0,["L",2,[1,2]]]],[2,0],[2,1]]:
        a=relative(test);b=shape(test)
        assert bounded(a)and a==b and signature(b)==digest(a)
    assert shape([2,0])==((1,),)and not bounded(((2,),))
    assert not bounded((0,(0,)))
    assert nested([((0,),(0,)),(0,)],[1])[1][0]==0
    assert addresses([9,3,4],[21,22],0)==(3,4,9)and addresses([4,6],[21,22],2)==(6,22,4)
    for k in range(4):
        d={0:2,2:1,5:2};h=shift([2,3,4,5],d,k)
        assert h[0]==d[0] and sorted(h.values())==sorted(d.values()) and (h==d)==(k==0)
        assert mask(h)[1]&1 and not mask(h)[0]&2
        for u in range(200):
            acts=range(6);w=[2]*6;val=(u+0.5)/200
            baseline=mix(acts,w,12,None,False,val)
            assert baseline==int(6*val)
            for signal in (False,True):
                x=mix(acts,w,12,d,signal,val);y=mix(acts,w,12,h,signal,val)
                assert bool(x)==bool(y)
                if signal and x:assert mix(acts,w,12,d,False,val)
    # Observer on made-up slot masks only. No actor, RNG, interpreter, fit,
    # stored trace or experiment is read or run by this transport test.
    from types import SimpleNamespace
    from collections import Counter,defaultdict
    from .operational.policy import ChoiceBook,freeze
    class CounterOnly:
        active={"cost":Counter()}
        def offer(self,c,fm,f,x,g,gm):
            if f==11 and x==8 and fm=="learner":return ((0,),None)
            if f==11 and x==12 and fm=="previous":return ((1,),None)
            if f==11 and x==12 and fm=="initial":return ((2,),None)
            if f==9 and x==11 and fm=="learner":return ((0,),None)
            return None
    toy=SimpleNamespace(actions=[8,8,12,15],app_cache={})
    opts=list(range(5));base=5;w=[1]*5
    for u in (0.01,0.25,0.5,0.72,0.95):
        act=ChoiceBook.shadow(CounterOnly(),toy,[9,11],opts,w,base,u,{0:1,1:1,2:1},1)
        assert act["head"]==11 and act["scores"]==[[8,0],[8,0],[9,0]]
        assert act["views"]==[mix(opts,w,base,x,False,u)for x in ({3:1},{3:1},{0:1,3:1})]
        assert act["focal"]==mix(opts,w,base,{0:1},False,u)
        assert act["projections"]==[freeze(None)]*3
    # Fabricated action/row IDs only; never open study state. No engine.
    from .operational.retrieval import witnesses,offers,Retrieval,LOTS
    from .operational.formation import checksum
    from .report import survey
    from copy import deepcopy
    lookup=[0,1,2,3]
    seen={(2,3):4,(3,2):5,(4,0):3,(4,1):5,(5,0):3,(5,1):4}
    make=lambda rows,role:dict(status=role,training=2,learner=dict(pair=rows,support=rows,
        code=("a",("s",()),("s",())),adverse=[]))
    models={4:make([2,3],"PROPOSE"),5:make([4,5],"MAINTAIN")}
    block,counts=offers(lookup,seen,models,4)
    assert counts["address_row_visits"]==18 and block["pre"]["candidates"]==[[4,"PROPOSE",3]]
    assert block["pre"]["options"][0]["R"]["route"]==[[3,2,None],[4,3,None],[0,4,0]]
    assert block["pre"]["options"][0]["C"]["route"]==[[4,3,None],[3,2,None],[0,5,1]]
    cascade={(0,1):2,(2,1):3,(3,0):4,(4,1):5,(2,2):None}
    paths,_=witnesses([0,1,0],cascade)
    assert paths[0]==[[1,0,None]] and [len(paths[k])for k in [2,3,4]]==[3,5,7] and 5 not in paths
    for j in range(3):
        c=SimpleNamespace(actions=lookup,app_cache=seen,rng=SimpleNamespace(random=lambda:0.11,randrange=lambda n:j),
                          id_key=[None]*6,exec_allocs=0,theory_allocs=0,cache_hits=0,total_steps=0)
        b=SimpleNamespace(review=4,episode=1,rows={k:i for i,k in enumerate(seen)},
                          active=dict(cost=Counter(),addresses=[]))
        a=Retrieval(block)
        fst=a.compete(c,b,[1,2,3,4],1,0.1)
        assert b.active["addresses"][0]["pre"]["route"]==LOTS[j] and not a.remaining
        if j==2:assert fst is None and a.pending is None;continue
        second=4 if j==0 else 3
        assert fst==(3 if j==0 else 4)
        assert a.step(c,b,1,[1,2,3,4],[lookup[fst-1]])==second
        assert a.step(c,b,2,[0,1,2,3,4],[lookup[fst-1],lookup[second-1]])==0
        c.total_steps=3;c.cache_hits=1
        assert a.step(c,b,3,[1,2,3,4],[4+j])is None and a.pending is None
        if not j:attempt=deepcopy(b.active["addresses"][0])
    from .operational.clock_view import omit
    from .operational.core import _strip_wall_clock
    from .operational.formation import canonical
    from .operational import issues
    from .operational.transduction import compile_case
    shaped={"wall_time":0.2,"s":[True,None,{"a":4,"firewall":2},{"wall_b":1}],
            "z":({"wall_in_tuple":True},),"3":{"text":"wall"}}
    assert canonical(omit(shaped))==canonical(_strip_wall_clock(shaped))and len(shaped["s"][2])==2
    assert omit(shaped["z"])is shaped["z"]
    # A small identity claim with an old dissenting result. A wrong
    # in-scope claim is reassessed at the ordinary screening pass.
    left=(0,);right=((1,),);third=((0,),)
    old=compile_case([(0,left,left),(1,right,right)],None,Counter())
    test=compile_case([(0,left,left),(1,right,right),(2,third,right)],old["learner"],Counter())
    assert test["incumbent_objections"]==[2]and test["status"]in("WITHDRAW","REVISE")
    def prog(code):
        return dict(code=code,n=2,pair=[0,1],guard=None,support=[0,1],
                    positive=[0,1],adverse=[],undefined=[],assembled=False)
    body={"learner":prog(("s",())),"rival":prog(("q",right))}
    assert issues.compare({4:body},4,right,bounded,digest,Counter())[0]=="agree"
    body["rival"]["guard"]=[(0,),1]
    assert issues.compare({4:body},4,left,bounded,digest,Counter())[0]=="disjoint"
    body["rival"]["guard"]=None
    assert issues.compare({4:body},4,left,bounded,digest,Counter())[0]=="dispute"
    # Fabricated signed receipts at a hypothetical contested push. No
    # physical computation or induction on measured data for these checks.
    bank=[[i+1,0]for i in range(9)]
    sigs=list(map(signature,map(shape,bank)))
    history=[[4,0,5],[4,1,6],[4,2,7],[4,3,8]]
    act=[0,1,2,3,4]
    prior=dict(period=4,through=2,procedures={})
    hdr=dict(measured=["previous","initial","local"],access=list(LOTS),witness_max=7,views=list("DHEN"),
            first_rival_cut=8,local_assignments=list(issues.LOTS),branches=issues.BRANCHES)
    past=dict(pages=[dict(period=0,review=dict(through=0,procedures={})),dict(period=4,review=prior)])
    iq=dict(pages=[],header=hdr,prior=past)
    fake=dict(seed=0,state=dict(actions=act,id_key=bank,app_cache=history,inquiry=iq),arm="D",periods={})
    plan=dict(boundary=4,periods=20,blocks=[8,12,16,20],retrieval=hdr["access"],
              developmental_shadows=hdr["measured"],first_rival_cut=8,local_assignments=list(issues.LOTS),horizon=9)
    qpre=dict(period=9,cut=8,episode=1,step=1,rows=2,bank=7,push=[3,4],
              options=[[3,4,2,sigs[5],sigs[7]]],branches=issues.BRANCHES)
    q=dict(pre=qpre,seal=checksum(qpre))
    fake["seed"]=next(i for i in range(100)if issues.number("issue_assignment",i,qpre)%3==0)
    u=0.32
    assert issues.choose(q,fake["seed"],range(1,6),[1]*5,5,{},u,2,shift)==3
    code=("a",("s",()),("s",()))
    body.update(status="PROPOSE",incumbent_objections=[])
    new=prog(code);new["support"]=[0,1,2];new["positive"]=[0,1,2]
    for t in range(5,21):
        lo=2+(t>9)+(t>13);hi=2+(t>=9)+(t>=13);cut=(t-1)//4*4
        page=dict(period=t,rows_before=lo,cut=cut,offers=[],addresses=[],address_remaining=[],
                  turns=[],decisions=[],cost=dict(choice_positions=0))
        if t==cut+1:
            p=dict(cut=cut,through=lo,candidates=[[4,"REVISE",1]]if t==13 else [],options=[])
            page["address_book"]=dict(pre=p,seal=checksum(p))
        if t in (9,13):
            proposal=(t==9);guess=[None,None]if proposal else[sigs[8],None]
            before=lo+5
            ticket=dict(ep=1,step=1 if proposal else 2,cut=cut,before=lo,bank=before,
                        f=4,x=lo,g=None,legal=[1,5]if proposal else [0,6],
                        views=[2]*4 if proposal else [0,0,1,1],rotation=0,possible=24 if proposal else 0,
                        scores=[[0,0]]*3 if proposal else [[1,0],[1,0],[0,0]],sampled="weighted",
                        draw=u.hex(),d=guess,e=[None,None])
            if proposal:
                ticket["issue"]=q
                page["cost"].update(questions=1,screen_dispute=1,menu_dispute=1,question_unmeasured=1)
            else:
                ticket["shadow"]=dict(head=3,views=[1,1,0],focal=None,
                        scores=[[0,0],[0,0],[1,0]],projections=[[None,None],[None,None],guess])
            ref=checksum(ticket)
            page["offers"].append(dict(pre=ticket,seal=ref))
            pre=dict(pair=[4,lo],before=lo,bank=before,review=cut,ep=1,step=2,
                     ticket=None if proposal else ref,g=None,d=guess,e=[None,None])
            if proposal:pre["issue"]=[q["seal"],0,sigs[5],sigs[7]]
            else:pre["prior_d"]=None
            event=dict(pre=pre,seal=checksum(pre),hits=[not proposal,False],status="ANSWER",kind="DIRECT",
                       answer=before,returned=sigs[before],row=lo,after=hi)
            if proposal:event["observation"]=["SECOND","contest_incumbent"]
            page.update(turns=[[5,lo+1,0]],decisions=[event])
            page["cost"]["choice_positions"]=3
        if t%4==0:
            case=body if t==8 else dict(learner=new,rival=None,status="REVISE"if t==12 else"MAINTAIN",
                                    incumbent_objections=[2]if t==12 else [])
            page.update(review=dict(period=t,previous_cut=cut,through=hi,
                        procedures={"4":case},effort=dict(contested=int(t==8),incumbent_objections=int(t==12))),
                        formation={})
        fake["periods"][str(t)]=[lo,hi,lo+5,hi+5]
        iq["pages"].append(page)
    from .operational import intent
    hdr.update(first_plan_cut=4,intent_limit=intent.MAX_PAIRS,intent_lots=list(issues.LOTS))
    plan.update(first_plan_cut=4,intent_limit=intent.MAX_PAIRS,intent_lots=list(issues.LOTS))
    # Synthetic unmeasured binding slots 2,3. Both disagree: a blind peer is
    # NOT filtered to make the focal target look better.
    body["learner"]["code"]=("q",shape(bank[5]))
    body["rival"]["code"]=("q",shape(bank[7]))
    def install(study):
        tab={};p0=study["state"]["inquiry"]["pages"]
        for page in p0:
            t=page["period"];page.update(expired=[],intents=[])
            if t%4==1:
                number=page["rows_before"];known={tuple(row[:2]):row[2]for row in history[:number]}
                block,counts=intent.inventory(study["seed"],t-1,act,known,number+5,tab,
                                    lambda x:shape(bank[x]),bounded,digest)
                page["intent_book"]=block;page["cost"].update(counts)
                left=list(range(len(block["pre"]["options"])))
            page["bank_before"]=page["rows_before"]+5;page["intent_remaining"]=left
            if t%4==0:tab={int(k):x for k,x in page["review"]["procedures"].items()}
    install(fake)
    frozen=json.loads(canonical(fake));record=survey(frozen,plan)
    assert [record["legacy"][s]for s in ("question","steering","investigation","distinction",
            "correction","development","use","advantage")]==[1]*7+[0]
    assert record["counts"]["matched"]==2 and record["counts"]["reachable"]==4
    for slot in range(3):
        study=deepcopy(fake)
        seed=next(n for n in range(2000) if intent.code("admit",n,9,1)%7==0 and
            intent.code("intent",n,9,1)%3==slot and intent.code("focal",n,8,4,1)%2==(slot==1))
        study["seed"]=seed;install(study)
        pages=study["state"]["inquiry"]["pages"];page=pages[4];block=page["intent_book"]
        x=intent.Intent(block)
        raw=dict(period=9,cost=Counter(),intents=[],expired=[])
        book=SimpleNamespace(review=8,active=raw,episode=1)
        c=SimpleNamespace(cfg=SimpleNamespace(seed=seed),id_key=bank[:7],actions=act,
             app_cache={(4,0):5,(4,1):6},exec_allocs=0,theory_allocs=0,total_steps=0,cache_hits=0)
        first=x.compete(c,book,[1,2,3,4,5],5 if slot==2 else 1)
        r=raw["intents"][0];r["end_paid"]=[3,0,0,3]
        event=page["decisions"][0];pr=event["pre"]
        del pr["issue"];del event["observation"]
        if slot==2:assert not x.pending and first is None
        else:
            assert first==5 and x.step(c,book,1,[1,2,3,4,5],[4])==3
            c.total_steps=2
            assert x.step(c,book,2,range(6),[4,2])is None
            r["choice"]=[0,"weighted",None]
            pr["intent"]=[r["seal"],issues.LOTS[slot],2,[sigs[5],sigs[7]]]
            event["planned"]=["SECOND","contest_incumbent"]
        event["seal"]=checksum(pr)
        page["intents"]=[r];page["offers"]=[]
        for k in ("questions","screen_dispute","menu_dispute","question_unmeasured"):del page["cost"][k]
        page["cost"].update(raw["cost"])
        for i in range(4,8):pages[i]["intent_remaining"]=[1]
        got=survey(json.loads(canonical(study)),plan)["counts"]
        assert got["n_"+issues.LOTS[slot]]==1 and got["reachable"]==4
        assert [got[s]for s in ballots({})]==[4,2]+[int(not slot)]*6+[0]
        if slot<2:
            broken=deepcopy(study);broken["state"]["inquiry"]["pages"][4]["intents"][0]["arrival"]["root"][1]=3
            try:survey(json.loads(canonical(broken)),plan)
            except AssertionError:pass
            else:raise AssertionError("tampered planned address went unnoticed")
        c.app_cache[4,2]=7
        y=intent.Intent(block);book.episode=next(k for k in range(1,60) if intent.code("admit",seed,9,k)%6)
        assert y.compete(c,book,[1,2,3,4,5],2)is None and y.left==[1]
        assert raw["expired"]==[[book.episode,0,3,["P"if slot==1 else"Q"]]]
    for flip in range(4):
        bad=deepcopy(frozen)
        pages=bad["state"]["inquiry"]["pages"]
        if flip==0:pages[4]["decisions"][0]["observation"][0]="FIRST"
        if flip==1:pages[4]["offers"][0]["pre"]["issue"]["lot"]="P"
        if flip==2:pages[7]["review"]["procedures"]["4"]["incumbent_objections"]=[]
        if flip==3:bad["state"]["app_cache"][2][1]=1
        try:survey(bad,plan)
        except AssertionError:continue
        raise AssertionError("changed trace not detected")
    endpoint=json.loads(Path(__file__).with_name("registry").joinpath("ENDPOINTS.json").read_text())
    assert len(endpoint)==9 and set(endpoint)==set(ballots({}))
    print("Synthetic plans, receipts, stale removal, slot, rival, objection, chronology, development, control and tamper checks passed.")
if __name__=="__main__":check()
