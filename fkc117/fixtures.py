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
    # Fabricated signed records demonstrate the two distinct rows for one
    # fresh law-mediated success. Neither a learner trajectory nor a rule test.
    from .operational.linked import VIEWS,address,predict
    from .operational.formation import canonical
    def dup(i):return [0,[["L",i,0],["L",i,0]]]
    bank=[[i+1,0]for i in range(5)]+[dup(i)for i in range(1,4)]+[[4,[0,1]]]
    shapes=list(map(shape,bank))
    history=[[4,0,5],[4,1,6],[2,2,3]]
    native={(f,x):y for f,x,y in history}
    rows={k:i for i,k in enumerate(native)}
    code=("a",("s",()),("s",()))
    body=dict(pair=[0,1],code=code,n=3,guard=None,support=[0,1],positive=[0,1],adverse=[],
              undefined=[],assembled=True)
    current={4:dict(status="MAINTAIN",learner=body,early=None,single=None,unguarded=body)}
    book=SimpleNamespace(active={"cost":Counter()},through=7,rows=rows,review=4,bridge_cpu=0.,
                         current=current,previous={},initial=current,form=lambda c,i:shapes[i])
    action=[0,1,2,3,4]
    snap=dict(period=4,laws=[dict(source="toy",revised=False)])
    c=SimpleNamespace(actions=action,id_key=bank[:7],online_law_snapshot=snap,app_cache=native)
    z=address([2,0],action[2:],native,rows,[3,2],Counter())
    assert z==("OPEN",(4,2),[])
    for term,kind in ((0,"LEAF"),([2,1],"OPEN"),([0,0],"KNOWN"),([1,0],"SAME"),
                      ([[2,0],0],"CHILD_UNAVAILABLE"),([[0,0],0],"SAME")):
        assert address(term,action[2:],native,rows,[3,2],Counter())[0]==kind
    def raw(pair,before,n,cut):
        pre=dict(pair=pair,before=before,bank=n,review=cut,ep=1,step=2,ticket=None,g=None,d=[None,None],e=[None,None])
        return dict(pre=pre,seal=checksum(pre),hits=[False,False])
    m=raw([3,2],3,7,4)
    trace=[dict(path=[],law_idx=0,direction="fwd",subst={})]
    book.open_event=(m,None)
    ChoiceBook.bridge(book,c,[[0,0],0],[2,0],trace,0,action[2:],["toy"])
    assert m["bridge"]["pre"]["via"]["learner"]["answer"]==digest(shapes[7])
    assert "answer"not in m and len(c.app_cache)==3
    m.update(status="ANSWER",kind="RULE",row=4,after=5,answer=7,returned=digest(shapes[7]))
    second=raw([7,2],5,8,8)
    second.update(status="ANSWER",kind="DIRECT",answer=8,returned=digest(shapes[8]),row=5,after=6)
    history.extend([[4,2,7],[3,2,7],[7,2,8]])
    fb=dict(period=5,fi=3,ai=2,resolution_kind="uncached_rewrite_exec",snapshot_idx=0,
            orig=[[0,0],0],rewritten=[2,0],trace=trace,resolved_eid=7,rule_sources=["toy"],
            rw_intermediate_evals=1,rw_intermediate_new_bank=1,used_derived_or_revised_law=True)
    methods=list(VIEWS)
    hdr=dict(measured=["previous","initial","local"],access=list(LOTS),witness_max=7,views=list("DHEN"),
             bridge_views=methods,acting_bridge=False,family_first_cut=4)
    prior=dict(period=4,through=3,procedures={"4":current[4]})
    past=dict(pages=[dict(period=0,review=dict(through=0,procedures={})),dict(period=4,review=prior)])
    iq=dict(pages=[],header=hdr,prior=past)
    fake=dict(initial_snapshot=["toy"],initial_snapshot_idx=0,feedback={"5":[fb]},snapshots={},
              state=dict(actions=action,id_key=bank,app_cache=history,inquiry=iq),arm="D",periods={})
    plan=dict(boundary=4,periods=16,blocks=[8,12,16],retrieval=hdr["access"],developmental_shadows=hdr["measured"],
              first_family_cut=4,bridge_views=methods,acting_bridge=False,horizon=9)
    for t in range(5,17):
        lo=3+2*(t>5)+(t>9);hi=3+2*(t>=5)+(t>=9)
        cut=(t-1)//4*4
        page=dict(period=t,rows_before=lo,cut=cut,offers=[],addresses=[],address_remaining=[],
                  turns=[],decisions=[],cost=dict(choice_positions=0))
        if t==cut+1:
            p=dict(cut=cut,through=lo,candidates=[],options=[])
            page["address_book"]=dict(pre=p,seal=checksum(p))
        if t in (5,9):
            page.update(turns=[[3,3,0]],decisions=[m if t==5 else second],cost=dict(choice_positions=3))
        if t%4==0:
            page.update(review=dict(period=t,previous_cut=cut,through=hi,procedures={}),formation={})
            fake["snapshots"][str(t)]=[]
        fake["periods"][str(t)]=[lo,hi,7+int(t>5)+int(t>9),7+int(t>=5)+int(t>=9)]
        iq["pages"].append(page)
    frozen=json.loads(canonical(fake))
    result=survey(frozen,plan)
    assert result["counts"]["joint"]==result["counts"]["extension"]==result["counts"]["beyond"]==1
    assert result["counts"]["specific"]==result["counts"]["advantage"]==1
    assert not result["counts"]["increment"] and not result["counts"]["opposition"]
    for flip in range(3):
        bad=deepcopy(frozen)
        if flip==0:bad["feedback"]["5"][0]["resolved_eid"]=6
        if flip==1:bad["state"]["app_cache"][3][0]=1
        if flip==2:bad["state"]["inquiry"]["pages"][0]["decisions"][0]["bridge"]["pre"]["rows"]=0
        try:survey(bad,plan)
        except AssertionError:continue
        raise AssertionError("altered bridge not detected")
    endpoint=json.loads(Path(__file__).with_name("registry").joinpath("ENDPOINTS.json").read_text())
    assert len(endpoint)==8 and set(endpoint)==set(ballots({}))
    print("Synthetic linkage, known/open alternatives, forecast digest, ordered fresh contact, later use, tamper rejection and endpoint arithmetic OK")
if __name__=="__main__":check()
