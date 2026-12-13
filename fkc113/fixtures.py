"""Inert receipt-structure checks only, no engine, notebook, fit or history."""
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
    from collections import Counter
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
    endpoint=json.loads(Path(__file__).with_name("registry").joinpath("ENDPOINTS.json").read_text())
    assert len(endpoint)==9 and set(endpoint)==set(ballots({}))
    print("inert syntax (560 levels), binding checks, physical action aliases, cyclic shifts, probability and gate identities OK")

if __name__=="__main__":check()
