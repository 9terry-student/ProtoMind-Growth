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
    old=dict(header=dict(frontier=baseline),pages=[])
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
                lambda a:actions[a-1]if a else -1,first,old)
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

def interface_check():
    # Handwritten closed trees and clock receipts; no physical engine, checkpoint or fit.
    from collections import Counter
    from types import SimpleNamespace as S
    from .operational.working_value import Carry,LOTS
    from .operational.intent import code
    from .operational.formation import checksum
    from .operational.ledger_link import reference,frontier
    from .carry_log import audit

    value=[(0,)]
    for i in range(10):value.append((value[-1],))
    for index,lot in enumerate(LOTS):
        seed=next(i for i in range(1,99) if code("carry_assignment",i,5,2)%4==index)
        cache=[];models={}
        for f in (2,3,4):
            pair=[len(cache),len(cache)+1]
            cache.extend([[f,0,1],[f,1,2]])
            item=dict(n=2,code=["l",["s",[]]],guard=None,
                      pair=pair,positive=pair,support=pair,assembled=False)
            models[str(f)]=dict(learner=item,early=None,rival=None,single=None)
        def restore(x):return tuple(restore(u)for u in x)if type(x)is list else x
        cut=dict(period=4,through=len(cache),procedures=models)
        older=dict(header={},pages=[dict(review=cut,period=4)],tip=checksum(cut))
        older["seal"]=checksum(older)
        assert reference(older)["seal"]==older["seal"] and frontier(older)["through"]==6
        altered=dict(older,tip="0"*64)
        try:reference(altered)
        except ValueError:pass
        else:raise AssertionError("accepted altered predecessor")
        actions=list(range(9));seen={(f,x):y for f,x,y in cache}
        c=S(id_key=value[:9],actions=actions,cfg=S(seed=seed),exec_allocs=0,
            theory_allocs=0,cache_hits=0,total_steps=0,app_cache=seen)
        page=dict(period=5,cut=4,rows_before=6,bank_before=9,cost=Counter(),
            turns=[],decisions=[],addresses=[],intents=[],prospects=[],offers=[])
        current={int(f):dict(r,learner=dict(r["learner"],code=restore(r["learner"]["code"])))
                 for f,r in models.items()}
        book=S(episode=1,current=current,active=page,form=lambda c,i:value[i],known=set(c.id_key),
               rows={tuple(r[:2]):i for i,r in enumerate(cache)})
        helper=Carry(c,book,bounded,digest)
        events={};by_ep={}
        def add(f,x,y,extra):
            ep=book.episode;key=5,ep,2
            prediction=digest(value[y])
            u=dict(ep=ep,step=2,review=4,before=len(cache),bank=y,pair=[f,x],ticket=None,
                   assembly=["available",prediction,True,False],**extra)
            m=dict(pre=u,seal=checksum(u),status="ANSWER",kind="DIRECT",row=len(cache),
                   after=len(cache)+1,answer=y,returned=prediction)
            page["decisions"].append(m);events[key]=m;by_ep[5,ep]=[(key,m)]
            book.rows[f,x]=len(cache);cache.append([f,x,y]);seen[f,x]=y
            c.id_key.append(value[y]);book.known.add(value[y])
        add(2,8,9,{})
        c.total_steps=3;page["turns"].append([3,9,0]);book.episode=2
        c.exec_allocs=1
        op=helper.compete(c,book,range(1,10),1)
        ticket,=page["carry"]
        assert ticket["pre"]["lot"]==lot
        if lot=="U":
            assert op==-1 and ticket["bottom"] is None
            c.total_steps+=1
            assert helper.read(c,book,0)==9 and helper.pending is None
            page["turns"].append([-1]);ticket["end_paid"]=[1,0,0,4]
        elif lot=="N":
            assert op is None and ticket["bottom"] is None;page["turns"].append([1])
            ticket["end_paid"]=[1,0,0,4]
        else:
            f=ticket["pre"][lot]["f"];assert op==f+1
            c.total_steps+=1
            assert helper.step(c,book,1,range(1,10),[f])==-1
            c.total_steps+=1
            assert helper.read(c,book,1)==9
            assert helper.step(c,book,2,range(10),[f,9])is None
            ticket["choice"]=[0,"weighted",None]
            add(f,9,10,dict(carry=[ticket["seal"],lot,2,ticket["pre"][lot]["forecast"]]))
            page["turns"].append([op,-1,0]);ticket["end_paid"]=[2,0,0,6]
        small=dict(seed=seed,state=dict(actions=actions),periods={"5":[6,len(cache),9,len(c.id_key)]})
        out=audit(small,dict(boundary=4,horizon=9),[page],cache,{4:cut},events,by_ep,book.rows,
                  page["cost"],lambda m:True,lambda m:True,lambda m:m["row"],
                  lambda a:actions[a-1]if a else -1,{digest(v):i for i,v in enumerate(c.id_key)})
        assert out["counts"]["paired"]==1 and out["counts"]["chain"]==int(lot=="A")
        assert out["counts"]["product_"+lot]==int(lot in ("A","C"))
    print("synthetic signed interface, route, register and parent integrity checked")

def echo_check():
    from .operational.forward import project
    from .report import check_echo, digest as identity
    from collections import Counter
    tests={"before":dict(code=("s",()),n=1,guard=None),
           "single":dict(code=("s",(1,)),n=2),
           "early":None,"rival":dict(code=("s",()),n=1,guard=((),-2))}
    controls=["before","early","single","rival"]
    cost=Counter();echo={};argument=(0,)
    for name in controls:
        item=tests[name]
        status,z=project(item,argument,bounded,cost,"echo_"+name)
        sig=identity([item["code"],item.get("guard")])if item else None
        echo[name]=[status,digest(z),sig]
    assert [echo[k][0]for k in controls]==["available","absent","missing","outside"]
    page=dict(period=9,cost=cost)
    cuts={4:dict(procedures={"2":{"learner":tests["before"]}}),
          8:dict(procedures={"2":tests})}
    pre=dict(assembly=["available",digest(argument),True,False],echo=echo,pair=[2,4],review=8)
    event=dict(pre=pre,seal=identity(pre))
    def check():
        return check_echo(dict(echo=controls),[page],cuts,{(9,1,0):event})
    assert check()["eligible"]==1
    cost["echo_before_calls"]+=1
    try:check()
    except AssertionError:pass
    else:raise RuntimeError("expected charge check")
    cost["echo_before_calls"]-=1
    echo["before"][2]=None
    event["seal"]=identity(pre)
    try:check()
    except AssertionError:pass
    else:raise RuntimeError("expected signature check")
    print("synthetic simultaneous signatures and charges checked")


def disputed():
    # Same measured pair has a passive comparison and an actual disagreement.
    # Mock only the scope of .open; no operational Core or real history.
    from .operational.policy import ChoiceBook
    from .operational.formation import checksum
    from types import SimpleNamespace as S
    from collections import Counter
    program=dict(n=2,code=("l",("s",())),guard=None)
    entry=dict(learner=program,rival=program)
    item=[0,2,3,"wanted","different"];prior="1"*64
    focus=S(step=2,choice=0,plan=None,open_event=None,pending_test=(2,prior,3,item),
        rows=[],through=4,current={2:entry},previous={},review=8,episode=7,
        form=lambda c,i:(0,),active=dict(cost=Counter(),decisions=[]),
        domain_block={"seed":911,"panels":{}},domain_bytes=0,contrast=S(commit=lambda *args:None),known=set(),carry_target=None,target=None,probe=None,shadow_cpu=0.,
        family_emit_cpu=0.,predict_cpu=0.,call_index=S(size=0,heads={2}))
    ChoiceBook.open(focus,S(app_cache={},id_key=[None]*4),2,7,[],2,3,None)
    m=focus.active["decisions"][0]
    pre=m["pre"]
    assert checksum(pre)==m["seal"] and pre["issue"]==[prior,3,"wanted","different"]
    assert pre["echo"]["rival"][2]==checksum([program["code"],None])!=prior
    assert pre["echo"]["rival"][1]==pre["assembly"][1]
    print("synthetic question and simultaneous comparison stay independent")

def first_application():
    from .bottom import audit
    from .first_slot import summarize
    from .operational.formation import checksum
    point=dict(at=[9,2,2],pair=[5,4],before=1,bank=6,paid=[1,0,0,5],
               draw="weighted",legal=6)
    arm=dict(slot=[9,2],lot="U",strict_source=True,source=[1,2,0,"origin",2,5],
             source_pair=[2,3],before=1,bank=6,paid_before=[1,0,0,3],paid=[1,0,0,3],
             bottom=dict(pre=point,seal=checksum(point)),route=[-1,5,0],ordinary=4)
    before=dict(ep=2,step=2,before=1,bank=6,review=8,pair=[5,4],
        transfer=dict(birth=[0,2,3],cut=8,through_examples=3,outputs={"joint":"word"},
                      status={"joint":"EMIT"}))
    m=dict(pre=before,answer=6,status="ANSWER",kind="DIRECT",row=1,
           returned="word",seal=checksum(before))
    use=dict(ep=3,step=2,before=2,bank=7,pair=[4,6])
    reuse=dict(pre=use,answer=7,status="ANSWER",kind="DIRECT",row=2,
               returned="four",seal=checksum(use))
    events={(9,2,2):m,(9,3,2):reuse};reg=dict(episodes=[arm])
    cache=[[2,3,5],[5,4,6],[4,6,7]]
    labels=list(range(8))
    def fresh(q):return bool(q and q["answer"]==q["pre"]["bank"])
    def contains(a,b):return a==b
    b=audit(reg,events,cache,list(range(5)),labels,fresh,fresh,contains,9)
    result=summarize(b,reg,events,cache,labels,fresh,contains,5)
    assert result["counts"]==dict(contact=1,first=1,production=1,change=1,weighted=1,
                                  joined=0,forecast=1,extension=1,gain=0)
    assert result["records"][0]["later"][0]["role"]=="right"
    assert not result["gain"]["eligible"]
    z=b["groups"];z["N"].update(strict=5,strict_steps=25,strict_allocs=2,strict_productive=1)
    z["U"].update(strict=5,strict_steps=32,strict_allocs=4,strict_productive=2)
    # Fabricated cost arithmetic only. A tied rate cannot win.
    def costs():return summarize(b,reg,events,cache,labels,fresh,contains,5)["counts"]["gain"]
    assert not costs()
    z["U"]["strict_allocs"]=3
    assert costs()==1
    print("synthetic chronological application, sibling, extension and strict cross products")

def durable():
    # Synthetic arithmetic only: old displaced versus current, not the immediately prior cut.
    from .progress import score
    def version(origin,head,end,retired=None):
        return dict(origin=origin,f=head,rows=[1],support=[],adverse=[1],through=end,
                    retired=retired,old="b"*64,new="c"*64,code_change=True)
    cases=[version(12,2,24),version(16,3,20,24),version(20,4,24),version(24,7,24)]
    events={}; contacts=[]
    def add(at,f,x,answer,cut,origin,right,wrong,next_support=False):
        d={key:["absent",None,None] for key in ("early","single","rival")}
        d.update(curr=[("available" if right else "outside"),right,"c"*64],
                 old=[("available" if wrong else "outside"),wrong,"b"*64])
        v=dict(review=cut,pair=[f,x],contrast=dict(through=cut,origin=origin,readings=d))
        m=dict(pre=v,row=answer+100,status="ANSWER",kind="DIRECT",answer=answer,
               returned=str(answer),seal="d"*64)
        events[at]=m
        contacts.append(dict(origin=origin,f=f,cut=cut,held=cut>=origin+4,at=list(at),
            next_support=next_support,distinct=True))
    add((17,1,2),2,5,8,16,12,"8","a",True)
    add((17,2,2),3,5,9,16,16,"9","a")
    add((18,1,2),2,6,10,16,12,None,"a")
    add((21,2,2),3,8,11,20,16,"11",None)
    def test():
        return score(dict(cases=cases,contacts=contacts),events,list(range(20)),
                     lambda w:True,lambda a,b:a==b,16)
    m=test()
    assert m["counts"]==dict(revision=3,maintenance=2,exposure=3,shield=1,
                coverage=1,correction=1,advantage=1,absorption=1,extension=1,crossing=1)
    add((22,2,3),2,11,12,20,12,"a","12")
    assert test()["counts"]["advantage"]==0
    contacts[0]["next_support"]=False
    v=test()["counts"]
    assert v["extension"]==1 and v["crossing"]==v["absorption"]==0
    print("synthetic sustained positive, censoring, crossing, withholding, reversal and tie")

def transfer_example():
    # Synthetic shapes and a deliberately reversible-label association.
    from collections import Counter
    from .operational.domain import fit,commit
    from .operational.policy import bounded,digest
    from .operational.formation import checksum
    from .domain_log import audit
    from .transfer_readout import score
    from .texture import _occurrences
    from json import loads,dumps
    def serial(x):return loads(dumps(x))
    seed=911;b=16
    forms=[(0,),(1,)]
    def add(z):
        assert bounded(z)
        forms.append(z);return len(forms)-1
    def wrap(z,d):
        for i in range(d):z=(z,)
        return z
    def form(d,i):
        return wrap((wrap(i,40),wrap(i+8,40)),d)
    def addpair(a,e,i):
        return add(form(a,i)),add(form(e,16+i))
    def result(f,x,positive):
        return add((forms[x],forms[f]) if positive else (forms[f],forms[x]))
    cache={};events={};pages=[]
    # Two discovery cells. Four qualification cells, two per label.
    for a,e,good in [(2,2,1),(7,3,1),(1,4,1),(8,5,1),(2,4,0),(4,2,0)]:
        for i in range(8):
            f,x=addpair(a,e,i);cache[f,x]=result(f,x,good)
    cuts={b:dict(through=len(cache),period=b,procedures={})}
    for i,cut in enumerate((b,b+4)):
        block=fit(seed,cut,cache,forms.__getitem__,bounded,digest)
        assert block["eligible"]==6 and len(block["donors"])==2
        assert block["tables"][3]["/"]==[32,16,16]
        r0=len(cache);tally=Counter();ms=[]
        for ep,(a,ok) in enumerate(((1 if i==0 else 9,True),(2,False)),1):
            f,x=addpair(a,5,8+i);r=len(cache)
            pre=dict(pair=[f,x],before=r,bank=len(forms),ep=ep,step=2,review=cut)
            note=pre["domain"]=commit(block,f,x,{},forms.__getitem__,bounded,digest,tally)
            assert note["bucket"][:3]==[0,8,8*int(ok)]
            y=result(f,x,ok)
            assert (note["readings"]["G"][1]==digest(forms[y])) is ok
            cache[f,x]=y
            m=serial(dict(pre=pre,seal=checksum(pre),row=r,answer=y,status="ANSWER",
                          kind="DIRECT",returned=digest(forms[y])))
            events[cut+1,ep,2]=m;ms.append(m)
        cuts[cut+4]=dict(through=len(cache),period=cut+4,procedures={})
        for dt in range(1,5):
            record=dict(period=cut+dt,cut=cut,cost={},decisions=[],rows_before=r0 if dt==1 else len(cache))
            if dt==1:record.update(domain=serial(block),cost=dict(tally),decisions=ms)
            if dt==4:record["review"]=cuts[cut+4]
            pages.append(record)
    rows=[[f,x,y] for (f,x),y in cache.items()]
    registration=audit(seed,b,pages,events,rows,cuts,forms)
    scored=score(registration,events,forms,lambda r:True,lambda a,b:_occurrences(b,a)>0,b,pages,rows)
    n=scored["counts"]
    assert (n["recurrent"],n["qualified"],n["opportunity"],n["selective"],n["novel"],n["independent"],n["repeat"])==(2,2,4,2,2,2,1)
    assert not (n["advantage"] or n["contrast"] or n["use"])
    altered=serial(pages);altered[0]["domain"]["proof"][0][-1]=not altered[0]["domain"]["proof"][0][-1]
    try:audit(seed,b,altered,events,rows,cuts,forms)
    except (ValueError,AssertionError):pass
    else:raise RuntimeError("unverified qualification evidence")
    print("synthetic three-way split, kept and rejected calls, no fictitious superiority, new held cell")

def volume_example():
    from .joint_volume import card,raw,verify,rejoin,rejoin_input,reduce_volume,SCHEMA
    from copy import deepcopy
    seed=911;b=12
    origin=dict(kind="FRESH",prior_projection=[],period=0,seed=seed)
    def series(t):
        pages=[];last=card(raw([SCHEMA,origin]))["sha256"]
        for i in range(4,t+1,4):
            frame=dict(period=i,assessment=[seed],previous=last)
            pages.append(frame);last=card(raw(frame))["sha256"]
        out=dict(schema=SCHEMA,origin=origin,pages=pages,tip=last,routing={},state="1"*64)
        out["seal"]=card(raw(out))["sha256"]
        return out
    a=series(b);z=series(b+32)
    blob=raw({"state":{"joint_review":a}})
    shared=b"".join(raw(page)+b","for page in a["pages"][:-1])
    who=dict(stage=126,arm="D",terminal=dict(period=b,seed=seed,formation_head=a["tip"]),raw=card(blob))
    ref=dict(type="joint-pages.JREF1",authority=who,
             prefix=dict(**card(shared),offset=blob.index(shared),count=b//4-1,through=b-4))
    ent=dict(reference=ref,pin=card(raw(ref)),joint_bytes=len(raw(a)),joint_seal=a["seal"],
             terminal_frame=card(raw(a["pages"][-1])))
    ent["previous"]=dict(begin=b+24,end=b+32,tip=z["tip"],seal=z["seal"],prefix_sha256=ref["prefix"]["sha256"],
                          full=card(raw(z)),prior_pin=ent["pin"],frames=[card(raw(q))for q in z["pages"][-9:]],
                          prior_pages=b//4-1)
    prior=dict(config=dict(seed=seed),completed_periods=b+32,joint_review=deepcopy(z))
    prior["joint_review"]["pages"]=prior["joint_review"]["pages"][-9:]
    prior["joint_review"]["archive"]=deepcopy(ref)
    assert rejoin_input(ent,a,prior)==card(raw(z)) and prior["joint_review"]==z
    w=series(b+40)
    cp=dict(config=dict(seed=seed),completed_periods=b+40,joint_review=deepcopy(w))
    pin=reduce_volume(ent,cp)
    assert pin==card(raw(w)) and len(cp["joint_review"]["pages"])==11
    for i in range(11):
        other=deepcopy(cp)
        other["joint_review"]["pages"][i]["assessment"]=[]
        try:rejoin(ent,z,other)
        except AssertionError:pass
        else:raise RuntimeError("unverified frame")
    assert rejoin(ent,z,cp)==pin and cp["joint_review"]==w
    print("synthetic 126 prefix + 130 nine + 131 two frames, complete authority and eleven negatives")

def earned_example():
    """Fabricated decision only: no Core, interpreter, learner, prior result or RNG stream."""
    from collections import Counter
    from types import SimpleNamespace as NS
    from .operational.policy import ChoiceBook
    from .operational.formation import checksum
    from .operational.domain import _prefix,_role
    from .endorsement_log import audit
    from .earned_readout import score,_balance,LOTS
    syn=[(((0,),),),((1,),),(0,),((0,),)]
    value=((0,(0,)),);G=dict(code=["l",["a",["s",[0,0]],["s",[1,0]]]],n=8)
    key=_prefix(syn[2],9)+"/"+_prefix(syn[3],5)
    seed=next(i for i in range(200)if _role(i,key)=="Z")
    for lot in LOTS:
        ep=next(i for i in range(1,201)if LOTS[int(checksum(["endorsement",seed,9,i]),16)%3]==lot)
        for right in (2,3):
            at=(9,ep,2);cfg=NS(seed=seed,hindsight_epsilon_explore=0.,hindsight_backoff_weights=dict(stack_sig=1.))
            c=NS(actions=[0],app_cache={},cfg=cfg,rng=NS(random=lambda:.6),_pol_stk={},_pol_marg=[1.,1.],
                  id_key=syn,cache_hits=0,total_steps=2,exec_allocs=2,theory_allocs=0)
            pages=[dict(period=t,cut=8 if t<13 else 12,rows_before=0,bank_before=4,
                        endorsements=[],offers=[],addresses=[],intents=[],prospects=[],carry=[],turns=[],cost=Counter())
                   for t in range(9,17)]
            for k in (0,4):
                pages[k]["domain"]=dict(seed=seed,cut=pages[k]["cut"],through=0,G=G,tables=[{},{},{},{"/":[4,right,0]}])
            page=pages[0]
            p=NS(header=dict(endorsement_lots=list(LOTS)),step=1,open_event=None,plan=None,active=page,synchronize=lambda c:None,
                 access=NS(pending=None),intention=NS(pending=None),prospects=NS(pending=None),carry=NS(pending=None),
                 episode=ep,questioned=False,review=8,start=8,offer=lambda *args:None,response=None,
                 slot=0,mode="D",pending_test=None,endorsed=None,through=4,domain_block=page["domain"],
                 form=lambda c,i:syn[i],known=set(syn),shadow=lambda *args:None,shadow_cpu=0.,policy_cpu=0.)
            action,_=ChoiceBook.decide(p,c,2,(),[0,1],[2,3])
            expected=(lot=="novelty" or lot=="scope" and right==3)
            assert action==int(not expected) and p.endorsed is not None
            p.endorsed["end_paid"]=[3,0,0,3]
            assert p.endorsed["pre"]["forecast"]==digest(value)
            page["turns"]=[[1]]*(ep-1)+[[1,1,action]]
            offer=page["offers"][0];events={};shapes=syn[:];cache=[]
            if expected:
                pre={k:offer["pre"][k]for k in ("ep","step","g","d","e","before","bank")}
                pre.update(pair=[2,3],review=8,ticket=offer["seal"],
                           domain=dict(cut=8,key=key,bucket=[3,4,right,0],readings={"G":["available",digest(value)]}))
                events[at]=dict(pre=pre,seal=checksum(pre),answer=4,returned=digest(value),status="ANSWER",kind="DIRECT",after=1,row=0)
                cache.append([2,3,4]);shapes.append(value)
                for z in pages[1:]:z.update(rows_before=1,bank_before=5)
                pages[4]["domain"]["through"]=1
            rows=audit(seed,8,pages,events,cache,shapes,{at:offer},[0],[digest(v)for v in shapes])
            results=score(rows,events,shapes,lambda m:True,lambda a,b:False,8,9,2)
            assert len(rows)==1 and rows[0]["lot"]==lot and rows[0]["applied"]==expected
            assert results["counts"]["hit"]==int(lot=="scope" and expected)
            assert not results["counts"]["matched"]
            json.dumps(results,sort_keys=True)
    widths={3:{k:Counter(n=n,productive=x,steps=n*2,allocs=n)for k,n,x in zip(LOTS,[3,4,2],[2,2,1])}}
    d=_balance(widths,2)
    assert d["matched"] and d["eff"] and d["sums"]["scope"]["productive"]==[4,3]
    widths[3]["scope"]["allocs"]=6
    assert not _balance(widths,2)["eff"] and _balance(widths,2)["lift"]
    assert not _balance({},2)["matched"]
    print("mocked stack endorsement, tied trust, all lots, retained receipts, exact mixed widths")

def twice_example():
    # Invented tuples, not a world or policy call. The second reply is
    # recorded after both forecasts and not returned to commit.
    from .operational import twice,domain
    from .operational.formation import checksum
    from .twice_log import audit
    from .twice_readout import score
    from .texture import _occurrences
    from collections import Counter
    forms=[((((0,),),),),(((1,),),),(0,),((0,),),((1,),)]
    y=((0,(0,)),)
    z=(((1,),(0,(0,))),)
    assert all(bounded(v)for v in forms+[y,z])
    G=dict(code=["l",["a",["s",[0,0]],["s",[1,0]]]],n=8)
    def key(a,c):return domain._prefix(a,9)+"/"+domain._prefix(c,5)
    seed=next(i for i in range(9999)if domain._role(i,key(forms[2],forms[3]))==
              domain._role(i,key(forms[4],y))=="Z")
    tables=[{},{},{},{"/":[7,4,2]}]
    pages=[dict(period=t,cut=(t-1)//4*4,rows_before=0 if t==9 else 2,cost=Counter(),
                decisions=[],turns=[])for t in range(9,17)]
    cuts={t:dict(period=t,through=0 if t==8 else 2,procedures={})for t in (8,12,16)}
    for i in (0,4):
        pages[i]["domain"]=dict(seed=seed,cut=8+i,through=0 if not i else 2,G=G,E=G,panels={},tables=tables)
    block=pages[0]["domain"];bill=pages[0]["cost"]
    pages[0]["turns"]=[[1,1,1,0,0]]
    events={}
    for r,(f,x,g,w) in enumerate(((2,3,4,y),(4,5,None,z))):
        pre=dict(ep=1,step=3+r,pair=[f,x],g=g,bank=len(forms),before=r,review=8)
        pre["domain"]=domain.commit(block,f,x,{},forms.__getitem__,bounded,digest,bill)
        a=twice.commit(block,f,x,g,{},forms.__getitem__,bounded,digest,set(forms),bill)
        if a is not None:
            assert r==0 and a["readings"]["G2"]==["available",digest(z),True]
            pre["twice"]=a
        m=dict(pre=pre,seal=checksum(pre),answer=len(forms),row=r,after=r+1,
               returned=digest(w),status="ANSWER",kind="DIRECT")
        events[9,1,r+3]=m;pages[0]["decisions"].append(m);forms.append(w)
    rows=audit(seed,8,pages,events,cuts,forms,[digest(y)for y in forms])
    def judge():
        return score(rows,events,pages,forms,lambda v:bool(v),lambda a,b:_occurrences(b,a)>0,8)
    out=judge();json.dumps(out)
    assert len(rows)==1 and all(out["counts"][k]==int(k not in ("dispute","use"))for k in out["counts"])
    assert out["controls"]["P"]["silent"]==out["controls"]["E"]["right"]==1
    events.pop((9,1,4));lost=judge()
    assert lost["counts"]["first"]==1 and not lost["counts"]["handoff"] and not lost["counts"]["double"]
    print("synthetic advance pair, both held, bypass contrast, early tie, guarded silence and missing handoff")

if __name__=="__main__":check();twice_example();earned_example();interface_check();echo_check();disputed();first_application();durable();transfer_example();volume_example()
