"""Exploratory semantic audit; this reader never acts on a Core."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from resource import getrusage,RUSAGE_SELF
from time import process_time,perf_counter
from zipfile import ZipFile
import gzip,json,sys
from fkc053 import lambda_check as L
from fkc053.verify import raw
from fkc070.bank import closed_values
from fkc076.retrospective.bounded_beta import Referee,Censored

def place(t,n=0):
    """Lambda-bind the free slot in a unary term without capturing bound variables."""
    if t[0]=="B":return t
    if t[0]=="F":
        assert t[1]==0
        return "B",n
    if t[0]=="L":return "L",place(t[1],n+1)
    assert t[0]=="A"
    return "A",place(t[1],n),place(t[2],n)

def levels(t,n=0):
    if t[0]=="B":
        x=n-t[1]-1
        assert x>=0
        return x
    if t[0]=="A":return [levels(t[1],n),levels(t[2],n)]
    m=0
    while t[0]=="L":
        m+=1;t=t[1]
    assert m
    return ["L",m,levels(t,n+m)]

def label(t):
    _,arity,inside=levels(t)
    return [arity,inside]

def beta(t):
    v=Referee(5000000).run(t)
    assert L.norm(t)==v
    return v

def digest(x):
    return sha256(json.dumps(x,separators=(",",":"),sort_keys=True).encode()).hexdigest()


def earlier_join(cp,tick,key,names):
    """One lawful reduction or balanced step from either side; positive witnesses only."""
    from fkc045 import verify as V
    active=cp["joint_review"]["pages"][(tick-1)//4-1]["held"]
    lhs,rhs=V.parse_key(key)
    left={lhs:None};right={rhs:None}
    for origin,results in ((lhs,left),(rhs,right)):
        queue=[(origin,())]
        while queue:
            term,path=queue.pop()
            if V.is_app(term):
                queue.extend([(term[0],path+(0,)),(term[1],path+(1,))])
            for kind,group in enumerate(active[:2]):
                for rule in group:
                    side=V.parse_key(rule)
                    for direction in range(kind+1):
                        pattern,y=side[direction],side[1-direction]
                        env={}
                        if V.match(pattern,term,env) and V.tvars(y)<=set(env):
                            z=V.put_at(origin,path,V.subst(y,env))
                            results.setdefault(z,dict(rule=rule,held_group=kind,direction=direction,path=path))
    common=set(left).intersection(right)
    if not common:return None
    result=min(common,key=lambda z:(int(left[z]is not None)+int(right[z]is not None),V.skey(z)))
    for origin,x in ((lhs,left[result]),(rhs,right[result])):
        if not x:continue
        a,b=map(lambda z:L.lower(z,names),L.parse_eq(x["rule"]))
        assert Referee(5000000).full(a)==Referee(5000000).full(b) and L.norm(a)==L.norm(b)
        assert beta(L.lower(V.J(origin),names))==beta(L.lower(V.J(result),names))
    return {"review":(tick-1)//4*4,"left":left[result],"right":right[result],"common":V.J(result)}


def sensitivity(cp,result):
    """Add the model's held balanced laws in stored direction; no program state changes."""
    from fkc045 import verify as V
    from fkc083.reach import Closure
    from fkc053.verify import kpair
    from functools import lru_cache
    from collections import deque
    @lru_cache(None)
    def system(n):
        r,b=cp["joint_review"]["pages"][n//4-1]["held"][:2]
        return Closure(r+b,4096,80)
    @lru_cache(None)
    def paths(n,z):
        machine=system(n);work=deque([z]);routes={z:[]}
        while work:
            x=work.popleft()
            for k,p,y in machine.next(x):
                if y in routes:continue
                assert V.size(y)<=80 and len(routes)<4096
                routes[y]=routes[x]+[[k,list(p),V.J(y)]]
                work.append(y)
        return routes
    observations={(a,b):(j,r)for j,(a,b,r) in enumerate(cp["app_cache"])}
    ids=cp["online_theory"]["teids"]
    def past(x,cut):
        if type(x)is int:return ids[x],[]
        u=past(x[0],cut);v=past(x[1],cut)
        if u is None or v is None:return None
        r=observations.get((u[0],v[0]))
        if not r or r[0]>=cut or r[1] is None:return None
        return r[1],u[1]+v[1]+[r[0]]
    pages={q["period"]:q for q in cp["inquiry"]["pages"]}
    flags={};qualified={};reduced=set();counts=Counter()
    for e in result["trials"]:
        if not e.get("strict_new_test")or e["status"]!="AGREEMENT":continue
        n=(e["period"]-1)//4*4;pg=pages[e["period"]];q=pg["plans"][e["slot"]];k=e["key"]
        left,right=[paths(n,u)for u in V.parse_key(k)]
        x=next((x for x in left if x in right),None)
        join=None if x is None else [left[x],right[x],V.J(x)]
        raw=V.T(q["ground"][q["side"]])
        alt=paths(n,raw);found=None
        for y,route in alt.items():
            evidence=past(y,pg["rows_before"])
            if evidence is None:continue
            assert evidence[0]==e["forecast"]
            found=[route,evidence[1],evidence[0]];break
        i=e["row"];gap=join is None and found is None
        flags[i]={"open":join,"value":found,"residual":gap,"literal":k,"epoch":n,
                  "closure_sizes":[len(left),len(right),len(alt)]}
        if not gap:reduced.add(i)
        if not e.get("strict_contrast"):continue
        counts.update({"contrasts":1,"J":int(join is not None),"V":int(found is not None),
                       "union":int(not gap),"residual":int(gap)})
        if gap:
            qualified[i]=e
            counts["local_choice"]+=int(e.get("absent_contrast_in_F")or False)
    surviving=sorted({e["key"]for e in qualified.values()})
    pairings=[x for x in result["paired"]if x[1]not in reduced and x[2]not in reduced]
    forms=[];choice_rows=[]
    for ev in result["formations"]:
        if not ev["consequential"]:continue
        roles=ev["event"]["typed"]["threshold_roles"]
        grounds={k for _,gs in roles for k in gs}
        def eligible(r):
            if r["row"]not in qualified or not r["exact_expression"]:return False
            e=qualified[r["row"]]
            return bool(grounds.intersection({kpair(e["first_ground"]),kpair(e["first_ground"][::-1])}))
        ids_seen=sorted({i for r in ev["observations"]if eligible(r)for i in r["slots"]})
        if len(roles)-len(ids_seen)<ev["threshold"]:forms.append([ev["key"],ids_seen,ev["uptake"]])
        choice_rows.extend(r["row"]for r in ev["observations"]if eligible(r)and qualified[r["row"]].get("absent_contrast_in_F"))
    return {"counts":dict(counts),"retained":surviving,"pairings":pairings,"joint":forms,
            "exposure":sorted({e["key"]for e in qualified.values()if e.get("absent_in_T")}),
            "choice_joint_rows":choice_rows,"proofs":flags}

def examine(d,checks,result):
    cp=d["state"]
    ids=cp["online_theory"]["teids"];names=L.tool_terms(cp,ids)
    by_value={digest(k):i for i,k in enumerate(cp["id_key"])}
    assert len(by_value)==len(cp["id_key"])
    closed=closed_values(cp);actions={e:n for n,e in enumerate(ids)}
    for i,t in zip(ids,names,strict=True):assert label(t)==cp["id_key"][i]
    first_active={}
    for page in cp["joint_review"]["pages"]:
        for k in page["held"][0]:first_active.setdefault(k,page["period"])
    index={p["period"]:p for p in cp["inquiry"]["pages"]}
    groups=[];observed=Counter()
    for key in result["strict_contrasts"]:
        events=[x for x in result["trials"]if x["key"]==key and x.get("strict_contrast")]
        assert events
        paired=[x[1:] for x in result["paired"]if x[0]==key]
        cases=[]
        joins={}
        for v in events:
            p=index[v["period"]];q=p["plans"][v["slot"]]
            assert p["rows_before"]<=v["row"] and q["prediction"]<p["bank_before"] and q["proposal"]==key
            assert v["first"]["answer"]!=q["prediction"] and v["first"]["value"]!=v["operand"]
            assert cp["app_cache"][v["row"]]==q["pair"]+[q["prediction"]]
            review=(v["period"]-1)//4*4
            if review not in joins:joins[review]=earlier_join(cp,v["period"],key,names)
            if joins[review] is not None:observed["trial_earlier_short_join"]+=1
            cases.append({"review":review,"short_join":joins[review] is not None,"period":v["period"],"row":v["row"],"unknown_side":q["side"],
                          "earlier_slot":v["first"]["operand"],"earlier_result":v["first"]["answer"],
                          "binding_name":q["assignment"][0],"forecast":q["prediction"],
                          "pair":q["pair"],"absent_in_F":v.get("absent_contrast_in_F"),
                          "absent_in_T":v.get("absent_in_T"),"first_rows":v["first_rows"]})
        proof=next((x for x in result["formations"]if x["key"]==key),None)
        stamp=None if proof is None else {k:proof[k]for k in ("period","ordinal","principal","consequential",
                "threshold","redirected_roles","held","controls","uptake","next_birth")}
        sample={"literal":key,"new_contrasts":cases,"pairings":paired,"recorded_birth":stamp}
        sample["short_joins_by_review"]=joins
        sample["preexisting_short_join"]=joins[cases[0]["review"]]
        if sample["preexisting_short_join"]:observed["prior_join"]+=1
        sample["literal_counter_after_first_success"]=[{k:w[k] for k in ("period","row","pair","forecast","operand")}|
                     {"observed":cp["app_cache"][w["row"]][2],"strict":w.get("strict_new_test",False)}
                     for w in result["trials"] if w["key"]==key and w["status"]=="COUNTEREXAMPLE"
                     and w["row"]>cases[0]["row"]]
        sample["later_excluded_by_core"]=key in cp["inquiry"]["excluded"]
        if sample["literal_counter_after_first_success"]:
            assert sample["later_excluded_by_core"]
            observed["observed_later_counter"]+=1
        if proof:
            sample["ordered_children_same_review"]=proof["same_tick"]
            sample["ordered_children_later"]=[[x["period"],x["ordinal"],x["event"]["child"]]for x in proof["ordered"]]
            sample["online"]=[[x["period"],x["row"]]for x in proof["online"]]
        try:
            x,y=[beta(L.lower(t,names)) for t in L.parse_eq(key)]
            sample["beta_eta"]=[x,y]
            if x!=y:
                kind="UNEQUAL_OPEN_NORMAL_FORMS"
            else:
                assert not sample["literal_counter_after_first_success"]
                v=beta(("L",place(x)))
                assert beta(("A",v,("F",0)))==x
                old=by_value.get(digest(label(v)))
                if old is not None and old<index[events[0]["period"]]["bank_before"]:
                    assert label(v)==cp["id_key"][old] and closed(old)==v
                    sample.update(previous_function_id=old,first_materialized=cp["id_period"][old],
                                  existing_action=actions.get(old))
                    kind="ALREADY_NAMED"if old in actions else "IN_BANK_NOT_NAMED"
                else:kind="NO_PRIOR_CANONICAL_ID"
                sample.update(function_body=x,answer_is_argument=x==("F",0))
        except (Censored,RecursionError,AssertionError) as error:
            if isinstance(error,AssertionError) and "bound"not in str(error):raise
            kind="UNRESOLVED"
        sample["exploratory_class"]=kind
        observed[kind]+=1
        if paired:observed["two_answer_"+kind]+=1
        if proof and proof["consequential"]:observed["formed_"+kind]+=1
        if sample.get("answer_is_argument"):observed["identity"]+=1
        groups.append(sample)
    assert sum(len(g["new_contrasts"])for g in groups)==result["metrics"].get("successful_differences",0)
    follow=None
    if d["seed"]==92123:
        law=cp["joint_review"]["pages"][27]["receipts"][32]["child"]
        assert law in cp["joint_review"]["pages"][27]["held"][0] and first_active[law]==112
        parents=[];live=[];used=[]
        for page in cp["joint_review"]["pages"][28:]:
            if law in page["held"][0]:live.append(page["period"])
            parents += [[page["period"],j,k["child"],k["parents"]] for j,k in enumerate(page["receipts"])if law in k["parents"]]
        for t,hits in d["feedback"].items():
            snapshot=checks["snapshots"][str((int(t)-1)//4-1)]["laws"]
            for hit in hits:
                roles=[raw(snapshot[q["law_idx"]])for q in hit["trace"]]
                if law in roles:used.append([int(t),hit["orig"],hit["rewritten"],roles])
        balanced=cp["joint_review"]["pages"][12]["receipts"][29]["child"]
        assert balanced=="(v0,(22,v0))==(27,(22,v0))"
        presence=[[p["period"],i]for p in cp["joint_review"]["pages"]
                  for i,pool in enumerate(p["held"])if balanced in pool]
        follow=dict(law=law,active=live,ordered=parents,online=used,
                    previous_balanced=balanced,previous_balanced_positions=presence)
        if d["arm"]=="X":
            item=cp["joint_review"]["pages"][30]["receipts"][3]
            desc=next(x for x in result["formations"]if x["key"]==item["child"] and x["period"]==124)
            hit=next(x for x in d["feedback"]["122"] if x["fi"]==481 and x["ai"]==159)
            assert raw(checks["snapshots"]["29"]["laws"][hit["trace"][0]["law_idx"]])==law
            assert len(hit["trace"])==1 and hit["resolution_kind"]=="uncached_rewrite_exec"
            assert hit["rewritten"]==[27,[22,3]] and cp["app_cache"][26833:26835]==[[325,124,1845],[481,159,1845]]
            assert hit["rw_intermediate_evals"]==1 and hit["rw_intermediate_new_bank"]==0
            assert desc["consequential"] and desc["redirected_roles"]==[1] and not desc["held"]
            row=next(x for x in result["trials"] if x["row"]==26834)
            assert row["strict_contrast"] and not row["absent_contrast_in_F"] and row["forecast"]==1845
            joins=earlier_join(cp,122,item["child"],names)
            assert joins and {joins["left"]["rule"],joins["right"]["rule"]}=={balanced,law}
            follow["case_122"]={"observed":hit,"trial":row,"native":item,"held":desc["held"],
                                "roles":desc["observations"],"prior_derivability":joins}
    return dict(groups=groups,counts=dict(observed),prior_case=follow,sensitivity=sensitivity(cp,result))


def record(home,s):
    p=Path("fkc097/retrospective")/f"history_{s}.json"
    report=home/"confirmatory-reports"/f"{s}.json"
    t0=process_time();w0=perf_counter()
    a=json.loads(report.read_bytes())
    origin=home/"confirmatory-pack"/f"confirmatory_{s}.zip"
    proof=home/f"FKC-097_confirmatory_{s}_reproof.zip"
    assert sha256(origin.read_bytes()).hexdigest()==a["binding"]["sha256"]
    assert a["status"]==("SUPPLEMENTAL_RECONCILED" if s==92153 else "PASSED")
    hashes={"original":a["binding"]["sha256"],"proof":sha256(proof.read_bytes()).hexdigest(),
            "assessment":sha256(report.read_bytes()).hexdigest(),"source":sha256(Path(__file__).read_bytes()).hexdigest()}
    if p.exists():
        prior=json.loads(p.read_bytes());assert prior["hashes"]==hashes
        return prior
    history=[]
    with ZipFile(origin)as z,ZipFile(proof)as y:
        assert y.read(f"confirmatory-reports/{s}.json")==report.read_bytes()
        for arm,q in a["outcome"]["details"].items():
            old=z.read(f"{s}/{arm}.json.gz");rep=y.read(f"confirmatory-replay/{s}/{arm}.json")
            assert sha256(old).hexdigest()==a["binding"]["members"][f"{s}/{arm}.json.gz"]
            assert sha256(rep).hexdigest()==a["replay_binding"][arm]["summary"]
            d=json.loads(gzip.decompress(old));checks=json.loads(rep)
            assert d["seed"]==s and d["arm"]==arm and d["latest"]==checks["final"]
            hist=examine(d,checks,q)
            history.append({"seed":s,"mode":arm,**hist})
    frame={"status":"EXPLORATORY_ONLY","assessment_status":a["status"],"seed":s,"hashes":hashes,
           "history":history,"process":{"cpu_s":process_time()-t0,"wall_s":perf_counter()-w0,
                         "peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}}
    with p.open("x")as f:f.write(json.dumps(frame,sort_keys=True,separators=(",",":"))+"\n")
    return frame

if __name__=="__main__":
    for arg in sys.argv[2:]:
        hist=record(Path(sys.argv[1]),int(arg))
        print(arg,hist["process"],[(a["mode"],a["sensitivity"]["counts"])for a in hist["history"]],flush=True)
