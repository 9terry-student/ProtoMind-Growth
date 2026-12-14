"""Independent integration qualification only; initial fixture and its logged failure remain unchanged."""
from .fixtures import Counter, deepcopy, canonical, json, digest, observe, compare, rates, HORIZON_RATES
import resource

def bridge(mode):
    from types import SimpleNamespace as NS
    from .operational.genesis import Genesis,digest as sig,commitments,admit_joint
    from .operational import reentry
    def lottery():
        for s in range(11,99999):
            def first(t,ep,pair):
                return min((digest(["operand144",s,t,ep,k]),k) for k in pair)[1]
            if first(21,1,[4,5])!=4 or first(21,2,[4,5])!=5 or first(25,1,[6,7])!=6:continue
            if int(digest(["lot144",s,25,1,6,4,8]),16)%2!=int(mode==1):continue
            if min((digest(["head144",s,25,1,6,h]),h) for h in (2,3))[1]!=(3 if mode==3 else 2):continue
            return s
        raise AssertionError("synthetic lottery fixture")
    seed=lottery();menu=[0,1,2,3];names=[sig((j,))for j in range(12)]
    pages=[dict(period=t,cut=4*((t-1)//4),actions=menu,cost=Counter(),turns=[],returns=[],probes=[],seconds=[],decisions=[],
                debits=[],rows_before=0,bank_before=4) for t in range(1,33)]
    p=dict(n=3,code=["mock",3],guard=None,support=list(range(8)))
    p2=dict(p,code=["mock",2]); case2=dict(learner=p2,status="MAINTAIN")
    case=dict(learner=p,status="MAINTAIN")
    def proc(b):return {2:case2,3:case}
    cuts={b:dict(procedures={str(h):v for h,v in proc(b).items()}) for b in (16,20,24,28,32)}
    records={};tr={};samples=[];ops=[];cache=[]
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
    fresh(17,1,2,2,1,4)
    fresh(17,2,2,2 if mode==2 else 3,0,5)
    def fake(prog,word,bounded,cost,prefix):
        assert prefix=="return_L"
        cost[prefix+"_calls"]+=1;cost[prefix+"_weight"]+=prog["n"]
        u=word[0];three=prog["code"][-1]==3
        if u==4:value=1 if three else 6
        elif u==5:value=7 if three else 1
        elif u==6:value=8 if mode==4 or three==(mode==1) else 10
        elif u==8:value=9 if three else 1
        else:raise AssertionError("unscheduled fake call")
        return "available",(value,)
    saved=reentry.project
    reentry.project=fake
    try:
        for j in range(3):
            b=20+4*j;t=b+1
            q=pages[b]
            q["cost"]["return_history"]=sum(len(a["decisions"])for a in pages[b-4:b])
            short=(mode==5 and j==2) or (mode==6 and j==1)
            targets=[[(4,2,6),(5,3,7)],[(6,3 if mode==1 else 2,8)],[(8,3,9)]][j]
            if j==2 and mode==6:targets=[]
            for entry in pages[b:b+4]:
                entry["rows_before"]=len(cache)+(len(targets) if entry is not q and not short else 0)
                entry["bank_before"]=entry["rows_before"]+4
            sources={6,7} if b==24 else {y for y,h,bank in targets}
            paths=reentry.build(menu,{(u,v):w for u,v,w in cache},sources,q["cost"])
            assert set(paths)==sources
            if j<2:q["cost"]["return_origin"]=len(sources)
            cues={}
            if b==24:
                origins={4:2,5:2 if mode==2 else 3}
                total=Counter();joint=Counter()
                for prior in pages[20:24]:
                    pool=commitments(prior,q["cost"])
                    for event in prior["decisions"]:
                        admit_joint(pool,event,origins,total,joint)
                assert total=={2:1,3:1} and joint=={(2,2):1,(origins[5],3):1}
                cues=dict(producer={6:2,7:3},total=dict(total),joint=dict(joint))
                assert q["cost"]["return_indexed"]==2
                bad=deepcopy(pages[20]);bad["returns"][0]["seal"]="!"
                try:commitments(bad,Counter())
                except (AssertionError,ValueError,RuntimeError):pass
                else:raise AssertionError("stale early seal accepted")
            for ep,(y,h,bank) in enumerate(targets,1):
                c=NS(cfg=NS(seed=seed),actions=menu,id_key=range(bank),app_cache={(u,v):w for u,v,w in cache})
                obj=NS(active=q,current=proc(b),
                       previous=proc(b-4),challenged=set(),through=0,known={(i,) for i in range(bank)},form=lambda c,i:(i,),rows=range(len(cache)),
                       choice_bytes=sum(len(canonical(r))for r in q["returns"]+q["debits"]),
                       review=b,open_event=None,predict_cpu=0.,path_menu=menu,route=None,episode=ep)
                obj._charge_ticket=lambda x:Genesis._charge_ticket(obj,x)
                obj.paths=paths;obj.cues=cues
                turn=[];q["turns"].append(turn);stack=[]
                ops.append((t,ep,len(cache),bank))
                n=3+j*2
                assert len(obj.paths[y][0])==n
                for step in range(1 if short else n+2):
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
                assert (short or obj.route is None) and obj.choice_bytes==sum(len(canonical(r))for r in q["returns"]+q["debits"])

    finally:reentry.project=saved
    def calc():
        return observe(seed,samples,records,tr,cuts,pages,cache,list(range(12)),names,
                       lambda m:bool(m and m["kind"]=="DIRECT"),lambda x,y:False,ops)
    z=calc()
    p=z["prospect"];c=p["counts"]
    assert c["different"]==c["alternative"]==int(mode!=2) and c["prior"]==2 and c["recalled"]==1 and not c["assessed"]
    assert p["spending"]["C"]["active"]==0 and p["spending"]["L"]["attempts"]==(6 if mode==6 else 8)
    u=p["groups"]["all"]["B" if mode==1 else "R"]
    assert u["n"]==1 and u["target"]==int(mode<=4)
    assert u["chosen_joint"]==int(mode!=1) and u["credit"]==int(mode<6)
    if mode<=4:assert z["third_roots"]==[6] and z["credits"][-1]["chain"]==[6,8,9]
    if mode==5:assert u["nominated"] and not u["operand"]
    if mode==6:assert not u["planned"] and z["records"][-1]["flags"]["censored"]
    if mode==1:assert p["groups"]["distinct"]["B"]["n"]==1
    if mode==4:assert p["groups"]["different"]["R"]["n"]==1 and not p["groups"]["distinct"]["R"]["n"]
    if mode==2:assert p["groups"]["equal"]["R"]["n"]==1
    if mode:return
    tests=pages[24]["returns"][0]
    original=deepcopy(tests)
    prior=deepcopy(pages[24]["debits"])
    tests["data"]["look"][0][1]=0;tests["seal"]=digest(tests["data"])
    for z0 in pages[24]["debits"]:
        z0["data"]["ticket"]=tests["seal"];z0["seal"]=digest(z0["data"])
    try:calc()
    except (AssertionError,ValueError):pass
    else:raise AssertionError("inconsistent prior count accepted")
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


if __name__=="__main__":
    for mode in range(7):
        bridge(mode)
        print("bridge qualified",mode,flush=True)
    u=resource.getrusage(resource.RUSAGE_SELF)
    print("synthetic only; separate complete P25 mock roster",u.ru_maxrss,u.ru_utime+u.ru_stime,flush=True)
