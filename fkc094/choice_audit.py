"""Separate search and action verification; deliberately no inquiry planner import."""
from hashlib import sha256
from collections import Counter
from struct import unpack
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need,kpair
from fkc053 import lambda_check as L
from fkc070.bank import closed_values
from fkc076.retrospective.bounded_beta import Referee
from .shadow_period import replay_period

def draw(prefix,names):
    return (v%names for v in unpack(">16H",sha256(prefix.encode("ascii")).digest()))

def flatten(t):
    code=[];visit=[t]
    while visit:
        u=visit.pop()
        if u is None:code.append(0)
        elif type(u)is int:code.append(u+3)
        else:visit.extend([None,u[1],u[0]])
    return code

def work(code,m):
    stk=[]
    for index,op in enumerate(code):
        if op:
            stk.append(m.actions[op-1])
        else:
            x,y=stk[-2:];del stk[-2:]
            if (x,y) not in m.app_cache:
                return ("new",[x,y]) if index==len(code)-1 and not stk else ("missing",None)
            result=m.app_cache[x,y]
            if result is None:return "missing",None
            stk.append(result)
    need(len(stk)==1,"not a tree")
    return "cached",stk[0]

def priorities(c,born,avoid):
    x=c._online_endo_state
    untested=set(x.cand_eq)-set(x.proved)-set(x.verified_cache)-set(x.refuted_meta)
    out=[]
    for pair in untested:
        label="==".join(pair)
        if label in avoid or label in born or "==".join(pair[::-1]) in born:continue
        method=x.cand_src[pair]
        threshold={"plotkin_lgg":x.min_lgg_support,"shared_abs":x.min_shared_support,"erase_abs":x.min_erase_support}[method]
        count=(x.lgg_pair_sup if method=="plotkin_lgg" else x.cand_sup).get(pair,0)
        if count<1 or count>=threshold:continue
        code=sha256(f"{c.cfg.seed}/{label}".encode("ascii")).hexdigest()
        out.append((threshold-count,-count,code,pair))
    return sorted(out)[:384]

def derive(c,t,born,avoid,max_count=4):
    seq=priorities(c,born,avoid);n=len(c.actions)-2
    out=[];reserved=set();tried=processed=other=0
    for i,(deficit,neg,_,pair) in enumerate(seq):
        processed+=1
        x=c._online_endo_state;label="==".join(pair);terms=V.parse_key(label)
        left,right,num=x.cand_eq[pair]
        need(kpair([left,right])==label,"pending identity")
        if max_count!=4 and num!=1:
            other+=1;continue
        if not 1<=num<=16:continue
        for k in range(12):
            tried+=1
            stream=draw(f"query/{c.cfg.seed}/{t}/{label}/{k}",n)
            sub={j:next(stream) for j in range(num)}
            ground=[V.subst(q,sub) for q in terms]
            code=list(map(flatten,ground));cases=[work(q,c)for q in code]
            if sorted(u[0] for u in cases)!=["cached","new"]:continue
            idx=int(cases[0][0]=="cached");inp=cases[idx][1]
            if len(code[idx])>9 or tuple(inp) in reserved:continue
            reserved.add(tuple(inp))
            out.append({"proposal":label,"rank":i,"draw":k,"side":idx,"pair":inp,"prediction":cases[1-idx][1],
                        "assignment":list(sub.values()),"actions":code[idx],"source":x.cand_src[pair],
                        "ground":[V.J(q)for q in ground],"first_ground":x.cand_witnesses[pair][0],
                        "support":-neg,"threshold":deficit-neg})
            break
        if len(out)==max_count:break
    stat={"visited":processed,"attempted_assignments":tried,"ranked":len(seq)}
    if max_count!=4:stat["other_arities"]=other
    return out,stat

def independent_answer(c,p,observed):
    if observed is None:return "NO_RESULT"
    closed=closed_values({"id_pair":c.id_pair})
    f,g=p["pair"]
    def apply(u,v):
        k=("A",u,v);a=Referee(5000000).run(k)
        need(a==L.norm(k),"closed evaluators disagree")
        return a
    need(apply(closed(f),closed(g))==closed(observed),"selected execution is incorrect")
    if "prediction" not in p:return "BLIND_OBSERVATION"
    def tree(term):
        if type(term)is int:return closed(c.actions[term+2])
        return apply(tree(term[0]),tree(term[1]))
    values=[tree(z)for z in p["ground"]]
    need(values[p["side"]]==closed(observed) and values[1-p["side"]]==closed(p["prediction"]),
         "closed assignment or prediction incorrect")
    return "AGREEMENT" if values[0]==values[1] else "COUNTEREXAMPLE"

class PriorEvidence:
    """Compares instantiated proposals against an earlier cache. No operational screen import."""
    def __init__(self,c):
        self.c=c
        self.values=closed_values({"id_pair":c.id_pair})
        self.ids=c.actions[2:]
        need(self.ids==c.online_law_snapshot["tool_eids"]==c.online_theory.teids and c.cfg.online_law_feedback,"names")
        self.rules=[(V.T(r["lhs"]),V.T(r["rhs"])) for r in c.online_law_snapshot["laws"]]
        self.norm=V.NF(self.rules,c.cfg.online_rewrite_max_steps)
        self.memo={};self.used=set();self.retrieved=0

    def cached(self,t,hidden):
        data=[]
        for x in flatten(t):
            if x:data.append(self.ids[x-3]);continue
            i,j=data[-2:];del data[-2:]
            if (i,j)==hidden or self.c.app_cache.get((i,j)) is None:return None
            y=self.c.app_cache[i,j]
            if (i,j)not in self.used:
                need(L.norm(("A",self.values(i),self.values(j)))==self.values(y),"incorrect evidence row")
                self.used.add((i,j))
            data.append(y)
        need(len(data)==1,"prior tree")
        return data[0]

    def known(self,t,hidden):
        if (t,hidden)in self.memo:return self.memo[t,hidden]
        v=self.cached(t,hidden);origin="R"
        if v is None:
            normal=self.norm.path(t)[0]
            if V.size(normal)<V.size(t):
                v=self.cached(normal,hidden);origin="A"
        self.memo[t,hidden]=v,origin if v is not None else "?"
        return self.memo[t,hidden]

    def classify(self,q,hidden=None):
        if len(q["assignment"])!=1:return ["OUTSIDE"]
        a,b=V.parse_key(q["proposal"])
        for i,(x,y)in enumerate(self.rules):
            env={}
            if V.match(x,a,env) and V.subst(y,env)==b:return ["OPEN",i]
        for j in range(len(self.ids)):
            self.retrieved+=1
            m,u=self.known(V.subst(a,{0:j}),hidden)
            n,v=self.known(V.subst(b,{0:j}),hidden)
            if m is not None and n is not None and self.values(m)!=self.values(n):
                return ["COUNTER",j,m,n,u+v]
        z,w=self.known(V.T(q["ground"][q["side"]]),hidden)
        if z is not None:return ["ANSWER",z,w]
        return ["UNSETTLED"]


def select(c,t,born,avoid,mode,store,mask=None):
    if mode=="I":
        selected,info=derive(c,t,born,avoid)
        flags=[store.classify(q)for q in selected]
        return selected,info,flags
    pool,info=derive(c,t,born,avoid,64)
    flags=[store.classify(q,mask[1] if mask and mask[0]==q["proposal"] else None) for q in pool]
    possible=[k for k,v in enumerate(flags) if v[0]=="UNSETTLED"]
    if mode=="G":chosen=possible[:4]
    else:
        need(mode=="P","bad arm")
        offset=[(sha256(("chance/%d/%d/%d"%(c.cfg.seed,t,k)).encode()).hexdigest(),k) for k in range(len(pool))]
        chosen=sorted(r[1]for r in sorted(offset)[:min(4,len(possible))])
    info.update(menu=digest(pool),items=len(pool),checks=flags,selected=chosen,available=len(possible))
    return [pool[i]for i in chosen],info,[flags[i]for i in chosen]


class Independent:
    def __init__(self,arm,origin,doc,reviews):
        self.arm=arm;self.history=origin["joint_review"]["pages"]
        self.born={y["child"]for x in self.history for y in x["receipts"]}
        self.pages={r["period"]:r for r in doc["state"]["inquiry"]["pages"]}
        self.reviews=reviews;self.avoid=set(origin["inquiry"]["excluded"])
        self.records=[];self.impacts=[];self.books=[];self.trial=None;self.doc=doc

    def step(self,c):
        t=c.completed_periods+1;self.t=t
        n=len(c.app_cache);b=len(c.id_key)
        page=self.pages[t]
        need(page["rows_before"]==n and page["bank_before"]==b and
             page["commitment"]==digest({k:v for k,v in page.items() if k not in ("commitment","trials")}),
             "untimely prediction")
        store=PriorEvidence(c)
        plans,search,self.labels=select(c,t,self.born,self.avoid,self.arm,store)
        need(page["plans"]==plans and search==page["search"],"inquiry reconstruction disagreed")
        self.books.append({"period":t,"prior_checks":len(store.used),"assignment_visits":store.retrieved,
                           "labels":self.labels,"search":search})
        self.plans=plans;self.rows=[]
        # One-at-a-time diagnostic at the very next decision. Physical feasibility never changes.
        if self.arm=="G":
            actual=[v["pair"]for v in plans]
            for e in self.records:
                if e["period"]!=t-1 or e["status"]!="COUNTEREXAMPLE":continue
                key=e["plan"]["proposal"];pair=tuple(e["plan"]["pair"])
                need(key in self.avoid and c.app_cache[pair]==e["application"][2],"wrong restoration")
                alt,_,_=select(c,t,self.born,self.avoid-{key},self.arm,store,(key,pair))
                ids=[v["pair"]for v in alt]
                returned=next((v for v in alt if v["proposal"]==key),None)
                displaced=[j for j,p in enumerate(actual) if p not in ids]
                self.impacts.append({"negative_row":e["row"],"period":t,"key":key,
                                     "restored":None if not returned else returned["pair"],
                                     "actual":actual,"alternate":ids,"displaced":displaced})
        result=replay_period(c)
        need(self.rows==page["trials"] and self.trial is None,"incorrect trial record")
        need(self.doc["periods"][str(t)]==[n,len(c.app_cache),b,len(c.id_key)],"chronological cut")
        if t%4==0:
            self.born.update(e["child"] for e in self.reviews[t]["events"])
        return result

    def begin(self,c,ep):
        if ep>len(self.plans):return
        i=ep-1;p=self.plans[i]
        r={"slot":i,"before":len(c.app_cache),"sampled":[]}
        self.rows.append(r)
        if tuple(p["pair"]) in c.app_cache:
            r["status"]="PREEMPTED";return
        self.trial=p,r

    def program(self,index,sample,legal):
        if self.trial is None:return sample
        p,r=self.trial
        if index>=len(p["actions"]):return sample
        r["sampled"].append(sample);op=p["actions"][index]
        need(op in legal and sample in legal,"illegal stack choice")
        return op

    def done(self,c):
        if self.trial is None:return
        p,r=self.trial;self.trial=None
        pair=tuple(p["pair"]);r["after"]=len(c.app_cache)
        if pair not in c.app_cache or len(r["sampled"])!=len(p["actions"]):
            r["status"]="INCOMPLETE";return
        result=c.app_cache[pair]
        r["answer"]=result
        answer=independent_answer(c,p,result)
        actual=self.pages[self.t]["trials"][r["slot"]]["status"]
        r["status"]="UNCHECKED" if actual=="UNCHECKED" and answer in ("AGREEMENT","COUNTEREXAMPLE") else answer
        if r["status"]=="COUNTEREXAMPLE":self.avoid.add(p["proposal"])
        at=list(c.app_cache)[r["before"]:r["after"]]
        need(pair in at,"input was not newly observed")
        index=at.index(pair)+r["before"]
        self.records.append({"period":self.t,"slot":r["slot"],"row":index,"application":[*pair,result],
                             "status":r["status"],"independent":answer,
                             "changed":r["sampled"]!=p["actions"],"plan":p,"prior":self.labels[r["slot"]]})

    def report(self,doc):
        need(sorted(self.avoid)==doc["state"].get("inquiry",{}).get("excluded",[]),"incorrect post-observation status")
        return {"execution":self.records,"effects":self.impacts,"menus":self.books}
