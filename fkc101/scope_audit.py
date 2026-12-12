"""Retrospective implementation of signed history and matched restriction choices.
No imports from the candidate. Work in tuples and join recorded argument tables;
a blank entry conveys neither support nor a counterexample.
"""
from collections import Counter
from hashlib import sha256
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc072.run import Provenance

def record(page,failures):
    for observation in page["trials"]:
        if observation["status"]=="COUNTEREXAMPLE":
            proposal=page["plans"][observation["slot"]]
            failures.setdefault(proposal["proposal"],dict(t=page["period"],q=proposal,observation=observation))
def history(previous):
    bad={}
    def walk(book):
        if "prior" in book:walk(book["prior"])
        for page in book["pages"]:record(page,bad)
    walk(previous)
    need(sorted(bad)==previous["excluded"],"no real rejection on the earlier trajectory")
    return bad

def table(c):
    rows={(u,v):(i,w)for i,((u,v),w)in enumerate(c.app_cache.items()) if w is not None}
    tools=c.actions[2:];bank=len(c.id_key)
    images=[{}for _ in tools]
    for (u,v),(i,y)in rows.items():
        if u in tools:
            h=tools.index(u)
            if y not in images[h]:images[h][y]=i
    need(len(tools)==len(set(tools))==36 and tools==c.online_theory.teids,"different binding domain")
    def pairs(l,r):
        if None in l:
            for x,q in r.items():yield x,l[None],q
        elif None in r:
            for x,q in l.items():yield x,q,r[None]
        else:
            for x in l.keys()&r.keys():yield x,l[x],r[x]
    def relation(u):
        if type(u)is int:return {None:(tools[u],[])}
        if V.is_var(u):return {x:(x,[])for x in range(bank)}
        d={}
        for x,(a,l),(b,r)in pairs(relation(u[0]),relation(u[1])):
            if (a,b)in rows:
                i,y=rows[a,b]
                d[x]=y,[*l,*r,i]
        return d
    def signed(terms):
        yes=[];no=[]
        for x,(a,l),(b,r)in sorted(pairs(*map(relation,terms))):
            (yes if a==b else no).append([x,a,b,l,r])
        return yes,no
    return rows,images,relation,signed

def docket(c,when,failures,tried):
    rows,images,relation,signed=table(c)
    batch=[];work=Counter(rejected=len(failures),earlier_attempts=len(tried),visited=0,other_arity=0,
                         native_size=0,oversize=0,lookup_bindings=0,insufficient=0,no_matching_image=0,
                         heads_examined=0,heads_contrary=0,heads_constant_or_unseen=0)
    order=sorted((rec["t"],rec["observation"]["slot"],k)for k,rec in failures.items() if k not in tried)
    for age,slot,k in order:
        f=failures[k];q=f["q"];v=f["observation"]
        terms=V.parse_key(k);work["visited"]+=1
        if set.union(*map(V.tvars,terms))!={0}:
            work["other_arity"]+=1;continue
        if sum(map(V.size,terms))<6:
            work["native_size"]+=1;continue
        if any(V.size(V.subst(z,{0:(0,("V",0))}))>11 for z in terms):
            work["oversize"]+=1;continue
        env=V.T(q["assignment"][0])
        inst=[V.J(V.subst(z,{0:env}))for z in terms]
        x=relation(env)[None][0]
        i,y=rows[tuple(q["pair"])]
        need(age<when and inst==q["ground"] and v["before"]<=i<v["after"] and v["answer"]==y,
             "rejection not traceable to an assigned observation")
        yes,no=signed(terms);work["lookup_bindings"]+=len(c.id_key)
        j=q["side"]
        need(any(e[0]==x and e[j+1]==y and e[j+3][-1]==i for e in no),"witness changed sign")
        if len(yes)<2:
            work["insufficient"]+=1;continue
        menu=[];amp=0
        for h,img in enumerate(images):
            work["heads_examined"]+=1
            if len(img)<2:
                work["heads_constant_or_unseen"]+=1;continue
            if any(a[0]in img for a in no):
                work["heads_contrary"]+=1;continue
            covered=[[a[0],img[a[0]]]for a in yes if a[0]in img]
            amp=max(amp,len(covered))
            menu.append(dict(head=h,distinct_outputs=len(img),separation=sorted(img.values())[:2],joint=covered))
        if amp<2:
            work["no_matching_image"]+=1;continue
        prefix=("range/"+str(c.cfg.seed)+"/"+k+"/").encode("ascii")
        menu.sort(key=lambda e:sha256(prefix+str(e["head"]).encode("ascii")).hexdigest())
        chosen={"R":max(menu,key=lambda z:len(z["joint"]))["head"],"B":menu[0]["head"]}
        batch.append(dict(parent=k,terms=list(map(V.J,terms)),challenge=[age,slot,i,x],
                          positives=yes,contradictions=no,menu=menu,choices=chosen))
        if len(batch)>=36:break
    return dict(period=when,counts=dict(work),menu=batch)

def chain(c,t,failures,issued,previous,solved,normal):
    rows,images,relation,signed=table(c);names=c.actions[2:]
    # Re-index by outer input and use attained intermediate values.
    # The actor walks the cache in the other direction.
    inverse={}
    for g,img in enumerate(images):
        for value,l in img.items():inverse.setdefault(value,[]).append((g,l))
    pairs={}
    by_id={tool:i for i,tool in enumerate(names)}
    for (fid,y),(k,out) in rows.items():
        if fid not in by_id:continue
        f=by_id[fid]
        for g,j in inverse.get(y,[]):
            if g==f:continue
            led=pairs.setdefault((f,g),{})
            led[out]=min(led.get(out,[j,k]),[j,k])
    many={key:table for key,table in pairs.items()if len(table)>1}
    counters=Counter(earlier=len(issued),failures=len(failures),path_joins=35*sum(map(len,images)),
                     spread_pairs=len(many),visited=0,wrong_shape=0,too_long=0,
                     ordinary=0,already_served=0,bindings=0,short_positives=0,
                     not_nested=0,nested_scans=0,outer_clean=0,observed_objection=0,too_few_hits=0,no_alternative=0)
    reserved={w["parent"]for w in normal["menu"]}
    batch=[]
    order=sorted((w["t"],w["observation"]["slot"],k)for k,w in failures.items()if k not in issued)
    for a,slot,k in order:
        counters["visited"]+=1
        if k in reserved:counters["ordinary"]+=1;continue
        if k in solved:counters["already_served"]+=1;continue
        pieces=V.parse_key(k)
        if set.union(*map(V.tvars,pieces))!={0}or sum(map(V.size,pieces))<6:
            counters["wrong_shape"]+=1;continue
        if any(V.size(V.subst(w,{0:(1,(2,("V",0)))}))>11 for w in pieces):
            counters["too_long"]+=1;continue
        obs=failures[k]["observation"];q=failures[k]["q"]
        x=V.T(q["assignment"][0]);origin=relation(x)[None][0]
        row,num=rows[tuple(q["pair"])]
        yes,no=signed(pieces);counters["bindings"]+=len(c.id_key)
        index={z[0]:z for z in no};good={z[0]for z in yes}
        need(a<t and obs["before"]<=row<obs["after"]and obs["answer"]==num and
             row==index[origin][3+q["side"]][-1] and
             [V.J(V.subst(w,{0:x})) for w in pieces]==q["ground"],"changed empirical root")
        if len(yes)<2:counters["short_positives"]+=1;continue
        clean=[];bad={}
        for h,img in enumerate(images):
            objections=[[u[0],img[u[0]]] for u in no if u[0]in img]
            if objections:bad[h]=objections[0]
            if not objections and h!=previous.get(k)and len(img)>=2:
                clean.append(dict(head=h,count=len(img),distinct=sorted(img.values())[:2],
                                  hits=[[u[0],img[u[0]]]for u in yes if u[0] in img]))
        both=[]
        for (f,g),img in many.items():
            counters["nested_scans"]+=1
            if f not in bad:counters["outer_clean"]+=1;continue
            if not img.keys().isdisjoint(index):counters["observed_objection"]+=1;continue
            overlap=img.keys()&good
            if len(overlap)<2:counters["too_few_hits"]+=1;continue
            both.append(dict(outer=f,inner=g,count=len(img),hits=[[x]+img[x] for x in sorted(overlap)],
                             outer_objection=bad[f],inner_objection=bad.get(g)))
        if not both:counters["not_nested"]+=1;continue
        if not clean:counters["no_alternative"]+=1
        salt=("nest/"+str(c.cfg.seed)+"/"+k+"/").encode("ascii")
        def ranking(option):
            vector=(option["outer"],option["inner"])if "inner" in option else (option["head"],)
            return (-len(option["hits"]),sha256(salt+b"/".join(str(z).encode("ascii") for z in vector)).digest(),vector)
        batch.append(dict(parent=k,terms=list(map(V.J,pieces)),challenge=[a,slot,row,origin],
                          previous=previous.get(k),positives=yes,contradictions=no,
                          J=sorted(both,key=ranking),C=sorted(clean,key=ranking)))
        if len(batch)==36:break
    return dict(period=t,counts=dict(counters),menu=batch)

def planned(probe):
    for q in probe.round["menu"]:
        yield q,q["terms"],q["choices"]["R"],len(q["positives"])
    if probe.more is None:return
    for q in probe.more["menu"]:
        choices=q[probe.arm]
        if not choices:
            need(probe.arm=="C","missing candidate")
            continue
        entry=choices[0]
        if probe.arm=="J":
            terms=[V.J(V.subst(t,{0:(entry["outer"],("V",0))}))for t in V.parse_key(q["parent"])]
            h=entry["inner"]
        else:terms=q["terms"];h=entry["head"]
        yield q,terms,h,len(entry["hits"])

class Recorder(Provenance):
    def expand(self,red,bal,**kw):
        probe=self.core._execution_replay
        need(all(V.size(V.T(x["lhs"]))+V.size(V.T(x["rhs"]))<=5 for x in kw["refuted_cands"]),
              "ordinary refuted set size changed")
        extra=[dict(lhs=a,rhs=b,nvars=1,status="EMPIRICALLY_REJECTED",source="inquiry_contrast",
                    support=count,head=head,receipt=digest(item))for item,(a,b),head,count in planned(probe)]
        kw["refuted_cands"]=[*kw["refuted_cands"],*extra]
        return super().expand(red,bal,**kw)

def verify_attempts(self,pool,tools,limit,seen,joins,certify,gate,check):
    refs=[z for z in pool if z.get("source")=="inquiry_contrast"]
    result=[]
    need(self.t%4==0 and self.arm in ("J","C","R") and self.t==self.round["period"],"off-clock specialist")
    for (u,expressions,h,amount),x in zip(planned(self),refs,strict=True):
        k=V.key(*map(V.T,expressions));seal=digest(u)
        need(x["receipt"]==seal and x["head"]==h and x["support"]==amount and
             expressions==[x["lhs"],x["rhs"]],"spliced attempt")
        item=dict(parent=k,receipt=seal,head=h,screen=None,candidate=None);result.append(item)
        proposal=V.orient(*(V.subst(q,{0:(h,("V",0))})for q in V.parse_key(k)))
        if not proposal:
            item["status"]="NO_ORIENTATION";continue
        a,b,n=proposal
        need(n==1 and max(V.size(a),V.size(b))<=limit and not any(V.has_prim_ks(z,tools)for z in (a,b)),
             "outside the existing language")
        child=V.key(a,b);item["candidate"]=child
        if tuple(child.split("=="))in seen:
            item["status"]="SEEN";continue
        l,r=V.J(a),V.J(b)
        if joins(l,r):
            item["status"]="JOINABLE";continue
        before=[Counter(gate),Counter(check)]
        extra=dict(parent_laws=[],parent_refuted=expressions,parent_refuted_support=amount,
                   spec_tool_idx=h,empirical_receipt=seal)
        accepted=certify(l,r,n,"refutation_spec",extra)
        outcomes=[list((Counter(x)-start).elements())for start,x in zip(before,(gate,check))]
        need(len(outcomes[0])<=1 and len(outcomes[1])<=1 and accepted==("PROVED"in outcomes[1]),
             "inconsistent pending/result counters")
        if outcomes[0]:item["screen"]=outcomes[0][0]
        item["status"]=(outcomes[1] or ["SCREENED"])[0]
    need(self.doc["attempts"][str(self.t)]==result,"different chronological template decisions")
    self.round_done=True
