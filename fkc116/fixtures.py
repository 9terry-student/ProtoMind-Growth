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
    # Purely synthetic ordered heterogeneous producers. Arbitrary bracket
    # words and closed trees, no world or oracle.
    from .operational import edits
    from .operational.formation import canonical
    ch=defaultdict(list)
    aa=[i for i in range(30,64)if edits.partition(i)==1][:4]
    other=next(i for i in range(30,64)if edits.partition(i)==0)
    def br(n,v):
        w=v
        for _ in range(n):w=(w,v)
        return (w,)
    data={}
    for i,a in enumerate(aa):
        data[3*i]=br(i+2,0)
        data[3*i+1]=br(i+1,0)
        data[3*i+2]=br(i+2,data[3*i+1])
        ch[a].append((2*i,2*i+1,3*i,3*i+1,3*i+1,3*i+2))
    r=edits.execute((0,(),0,()),(br(4,0),br(2,0)),bounded)
    assert r[1]=="EMIT" and r[0][0]==br(4,br(2,0))
    tables=edits.learn(ch,{},data.__getitem__,bounded)
    first=tables[0]["views"]["structure"]
    assert first["selected"] and first["selected"]["right"]==4
    assert first["attempts"]["fully_varied"]>0 and first["attempts"]["positive_examples"]==4
    assert not tables[1]["rows"] and tables[1]["views"]["structure"]["selected"]is None
    z=edits.restore(json.loads(canonical(dict(tables={str(i):q for i,q in tables.items()}))))
    forms=(br(6,0),br(1,0),br(5,0))
    read=edits.commit(other,forms,z,{},bounded,digest,Counter())
    assert read["states"]["structure"]=="EMIT" and read["readings"]["structure"]==digest(br(6,br(5,0)))
    assert read["states"]["preceding"]=="NO_FIT"
    assert all(v=="NO_FIT"for v in edits.commit(aa[0],forms,z,{},bounded,digest,Counter())["states"].values())
    more=edits.learn(ch,z,data.__getitem__,bounded)
    assert more[0]["views"]["structure"]["status"]=="MAINTAIN"
    assert edits.commit(other,forms,more,z,bounded,digest,Counter())["readings"]["preceding"]==read["readings"]["structure"]
    # Training from one producer must never qualify even if the code fits.
    unit={aa[0]:[r for q in ch.values()for r in q]}
    assert edits.learn(unit,{},data.__getitem__,bounded)[0]["views"]["structure"]["selected"]is None
    # Ordered family deliberately combines two distinguishable inputs.
    # These synthetic syntax labels need not arise from a real execution.
    from .operational.families import Records,READOUTS,learn,emit,candidate,as_tables
    from .operational.formation import canonical
    records=Records()
    bank=[[i+6,i]for i in range(15)]
    for i,t in enumerate([[0,0],[0,[0,0]],[0,[0,[0,0]]]],3):bank[i]=[1,t]
    for i,t in enumerate([[[0,0],0],[[0,0],[0,0]],[[[0,0],0],0]],9):bank[i]=[1,t]
    def leaf(i):
        def up(x):return x+1 if type(x)is int else list(map(up,x))
        return ["L",1,up(bank[i][1])]
    for j in range(3):bank[12+j]=[1,[[0,leaf(j+9)],leaf(j+3)]]
    history=[[2,3,6],[6,9,12],[2,4,7],[7,10,13],[2,5,8]]
    for i,r in enumerate(history):records.add(i,*r)
    assert records.roles[2]==[(0,1,6,3,9,12),(2,3,7,4,10,13)]
    assert candidate(8,11,records.born[8])and not candidate(8,2,records.born[8])
    def form(i):return relative(bank[i])
    models,effort=learn(records.roles,{},form)
    prior=dict(through=5,period=4,procedures={},effort={})
    empty=[None,None];header=dict(views=["D","H","E","N"],measured=["previous","initial","local"],
        access=list(LOTS),witness_max=7,scheme="pure-sk/observed-structure/1",acting_transfer=False,
        family_inputs=["parameter","argument"],family_readouts=list(READOUTS),family_first_cut=8,edit_views=list(edits.READINGS),bucket_count=2,edit_window=512,edit_path=2,edit_max_codes=16,acting_edit=False)
    entry=dict(birth=list(records.born[8]),cut=8,**emit(2,form(5),form(11),models,{},form,bounded,digest,Counter()))
    assert entry["outputs"]["joint"]==digest(form(14))
    assert models[2]["joint"]["learner"]["channels"]==[0,1]
    assert entry["status"]["previous"]=="NO_FIT"
    cold=Records()
    for i,r in enumerate(history+[[8,0,None],[8,11,14]]):cold.add(i,*r)
    assert cold.roles==records.roles
    tables=edits.learn(records.roles,{},form,bounded)
    read=edits.commit(2,(form(8),form(5),form(11)),tables,{},bounded,digest,Counter())
    pre=dict(edit=read,pair=[8,11],ep=1,step=2,g=None,before=5,bank=14,review=8,ticket=None,d=empty,e=empty,transfer=entry)
    event=dict(pre=pre,seal=checksum(pre),after=6,status="ANSWER",kind="DIRECT",answer=14,
               row=5,returned=digest(form(14)),hits=[False,False])
    history.append([8,11,14]);records.add(5,8,11,14)
    plan=dict(boundary=4,periods=16,blocks=[8,12,16],horizon=9,retrieval=list(LOTS),
              developmental_shadows=header["measured"],first_family_cut=8,**{k:header[k]for k in
              ("family_inputs","family_readouts","acting_transfer","edit_views","bucket_count","edit_window","edit_path","edit_max_codes","acting_edit")})
    iq=dict(pages=[],header=header,prior=dict(pages=[dict(period=0,review=dict(through=2)),dict(period=4,review=prior)]))
    cp=dict(actions=[8,11,2,3],id_key=bank,app_cache=history,inquiry=iq)
    mock=dict(state=cp,arm="D",periods={})
    for t in range(5,17):
        cut=(t-1)//4*4;lo=5+int(t>9);hi=5+int(t>=9);n=hi+9
        page=dict(period=t,cut=cut,turns=[],decisions=[],offers=[],cost=dict(choice_positions=0),
                  rows_before=lo,addresses=[],address_remaining=[])
        if t==cut+1:
            p=dict(cut=cut,through=lo,candidates=[],options=[])
            page["address_book"]=dict(pre=p,seal=checksum(p))
        if t==9:page.update(turns=[[1,2,0]],decisions=[event],cost=dict(choice_positions=3))
        if t%4==0:
            if t>8:models,effort=learn(records.roles,models,form)
            if t>8:tables=edits.learn(records.roles,tables,form,bounded)
            page["edit_fit"]=dict(period=t,through=hi,bank=n,previous=None if t==8 else t-4,
                            tables={str(k):v for k,v in tables.items()})
            page.update(review=dict(period=t,through=hi,previous_cut=cut,procedures={},effort={}),
                        transfer_fit=dict(period=t,through=hi,bank=n,previous=None if t==8 else t-4,
                            models={str(k):v for k,v in models.items()},effort=effort),formation={})
        mock["periods"][str(t)]=[lo,hi,lo+9,n]
        iq["pages"].append(page)
    frozen=json.loads(canonical(mock))
    restored=as_tables(json.loads(canonical(iq["pages"][3]["transfer_fit"])))
    assert restored[2]["joint"]["learner"]["code"]==models[2]["joint"]["learner"]["code"]
    results=survey(frozen,plan)
    c=results["counts"];assert c["transfer"]==0 and c["eligible"]==c["eligible_acquired"]==1 and not c["acquired"]
    assert not c["new_head"]and not c["increment"] and not c["extension"]
    assert len(results["contacts"])==1 and results["contacts"][0]["new_id"]
    assert not c["advantage"] and results["readouts"]["family_early"]["score"]==1
    endpoint=json.loads(Path(__file__).with_name("registry").joinpath("ENDPOINTS.json").read_text())
    assert len(endpoint)==8 and set(endpoint)==set(ballots({}))
    print("Inert binding/depth checks, selection, cross-producer edits, ordered joins, null first contact, forecast and endpoint arithmetic OK")
if __name__=="__main__":check()
