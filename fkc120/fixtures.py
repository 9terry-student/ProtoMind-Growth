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
    from types import SimpleNamespace as S
    from collections import Counter
    from copy import deepcopy
    from .operational import forward as fw
    from .operational.formation import checksum
    from .report import audit_forward
    values=[((1,),),((0,),),((0,0),),((0,(0,0)),),(((0,0),0),)]
    values.extend([(values[0],),(values[1],)])
    assert all(bounded(v) for v in values)
    known=set(values);assert len(known)==7
    actions=[0,1,2,3,4]
    seen={(2,0):5,(2,1):6,(2,5):None,(2,6):None}
    cache=[[f,x,y]for (f,x),y in seen.items()]
    parent=dict(code=("s",()),n=1,guard=None)
    program=dict(code=("l",("s",())),n=2,guard=None,pair=[0,1],support=[0,1],
                 positive=[0,1],assembled=False)
    case=dict(status="REVISE",learner=program,early=None,single=None,rival=None,incumbent_objections=[0,1])
    baseline=dict(period=0,through=0,procedures={"2":{"learner":parent}})
    old=dict(prior=dict(pages=[{"review":baseline}]),pages=[])
    for t in range(1,13):
        a=dict(period=t,decisions=[],rows_before=0 if t==1 else 4)
        if t==1:
            for k in [0,1]:
                pre=dict(pair=[2,k])
                if k==0:pre["intent"]=["synthetic","Q",2,["x","y"]]
                a["decisions"].append(dict(status="ANSWER",kind="DIRECT",pre=pre,
                    row=k,answer=5+k,seal=checksum(pre),planned=["SECOND","contest_incumbent"]))
        if t%4==0:
            a["review"]=dict(period=t,through=4,procedures={"2":case if t==4 else dict(case,status="MAINTAIN")})
        old["pages"].append(a)
    active=fw.Acquisitions.from_native(old)
    assert active.live[2][0]["roles"]==[[0,"Q",True,True],[1,"direct",True,True]]
    assert active.live[2][0]["birth"]==4
    fake=deepcopy(active)
    fake.observe(dict(period=16,rows_before=4,decisions=[],review=dict(period=16,through=4,
        procedures={"2":dict(case,status="WITHDRAW",learner=None)})))
    assert not fake.live and 2 in active.live
    assert fw.project(dict(parent,guard=((),999)),values[4],bounded,Counter())==("outside",None)
    for order,lot in enumerate(fw.LOTS):
        seed=next(i for i in range(10000) if fw.code("new_admit",i,13,1)%6==0
                  and fw.code("new_assignment",i,13,1)%3==order)
        block,cost=fw.inventory(seed,12,actions,seen,7,{2:case},values.__getitem__,known,active,bounded,digest)
        assert len(block["pre"]["options"])==1 and cost["forward_unseen"]==2
        o=block["pre"]["options"][0];assert {o["T"]["x"],o["P"]["x"]}=={3,4}
        ctr=dict(cfg=S(seed=seed),exec_allocs=0,theory_allocs=0,cache_hits=0,total_steps=0,
                 actions=actions,id_key=values,app_cache=seen)
        c=S(**ctr)
        head=dict(period=13,cut=12,forward_book=block,forward_remaining=[],forward_expired=[],
                  turns=[],prospects=[],cost=cost,intents=[],decisions=[],rows_before=4,bank_before=7)
        book=S(active=head,review=12,episode=1)
        engine=fw.Prospects(block)
        legal=list(range(1,len(actions)+1))
        a=engine.compete(c,book,legal,2);ticket=head["prospects"][0]
        assert ticket["pre"]["lot"]==lot and not engine.left
        raw=list(cache);events={};by_ep={(13,1):[]};first={digest(y):j for j,y in enumerate(values)}
        if lot=="B":
            assert a is None
            head["turns"].append([2]);ticket["end_paid"]=[0,0,0,1]
        else:
            x=o[lot]["x"]
            assert a==3
            c.total_steps=1
            z=engine.step(c,book,1,legal,[2]);assert z==x+1
            c.total_steps=2
            assert engine.step(c,book,2,[0,*legal],[2,x])is None
            head["turns"].append([3,z,0]);ticket["choice"]=[0,"weighted",None]
            ticket["end_paid"]=[1,0,0,3]
            forecast=fw.observed_forecast(case,values[x],bounded,digest,known,cost)
            assert forecast==["available",digest((values[x],)),True,False]
            pre=dict(before=4,bank=7,d=[None,None],assembly=forecast,pair=[2,x],
                     prospect=[ticket["seal"],lot,2,o[lot]["forecast"]])
            m=dict(row=4,status="ANSWER",kind="DIRECT",answer=7,pre=pre,
                   returned=forecast[1],seal=checksum(pre),hits=[False,False])
            raw.append([2,x,7]);first[forecast[1]]=7;head["decisions"].append(m)
            events[13,1,2]=m;by_ep[13,1].append(((13,1,2),m))
            assert cost["assembly_calls"]==1 and cost["forward_calls"]==block["pre"]["counts"]["forward_calls"]
        pages=[head]
        for t in [14,15,16]:
            pages.append(dict(period=t,cut=12,rows_before=len(raw),decisions=[],cost={},turns=[],
                intents=[],prospects=[],forward_expired=[],forward_remaining=[]))
        end=dict(period=16,procedures={"2":dict(case,status="MAINTAIN")},through=len(raw))
        pages[-1]["review"]=end
        cuts={12:old["pages"][-1]["review"],16:end}
        params=dict(boundary=12,periods=16,horizon=9,forward_lots=["T","P","B"],first_forward_cut=12,
                    forward_limit=1<<23,reference=0)
        doc=dict(seed=seed,state=dict(actions=actions,inquiry=dict(prior=old,header=params)),
                 periods={str(j):[0,len(raw)]for j in range(13,17)})
        def read():
            return audit_forward(doc,params,pages,raw,cuts,events,{}, {},by_ep,
                {(f,x):j for j,(f,x,y)in enumerate(raw)},Counter(),
                lambda c,f,k:{"n":2},lambda m:True,lambda m:True,lambda m:m["row"],
                lambda a:actions[a-1]if a else -1,first)
        counts=read()["counts"]
        assert counts["issued"]==2 and counts["paired"]==1 and counts["n_"+lot]==1
        assert all(counts[k]==int(lot=="T")for k in
                   ("realized","increment","discretionary","repair","inquiry","specific"))
        assert not any(counts[k]for k in ("extension","advantage"))
        assert set(ballots(counts))==set(json.loads((Path(__file__).parent/"registry/ENDPOINTS.json").read_bytes()))
        ticket["pre"]["offered"]+=1
        try:read()
        except AssertionError:pass
        else:raise AssertionError("tampering accepted")
        expired=fw.Prospects(block)
        c.app_cache={**seen,(2,o["P"]["x"]):1};book.episode=2
        assert expired.compete(c,book,legal,3)is None
        assert head["forward_expired"]==[[2,0,5,["P"]]]
    print("designed small trees: admission / custody / expiry / readout / corruption checks complete")

if __name__=="__main__":check()
