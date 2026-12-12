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

def solve(c,t,born,avoid):
    seq=priorities(c,born,avoid);n=len(c.actions)-2
    out=[];reserved=set();tried=processed=0
    for i,(deficit,neg,_,pair) in enumerate(seq):
        processed+=1
        x=c._online_endo_state;label="==".join(pair);terms=V.parse_key(label)
        left,right,num=x.cand_eq[pair]
        need(kpair([left,right])==label,"pending identity")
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
        if len(out)==4:break
    return out,{"visited":processed,"attempted_assignments":tried,"ranked":len(seq)}

def yoke(c,t,shapes):
    m=len(c.actions)-2
    out=[];attempts=0
    for i,prog in enumerate(shapes):
        need(sum(prog)*2==len(prog)+1 and len(prog)<=9 and set(prog)=={0,1},"blind shape")
        for d in range(4096):
            attempts+=1;stream=draw(f"blind/{c.cfg.seed}/{t}/{i}/{d}",m)
            code=[next(stream)+3 if x else 0 for x in prog]
            status,pair=work(code,c)
            if status=="new" and not any(r["pair"]==pair for r in out):
                out.append({"skeleton_slot":i,"draw":d,"pair":pair,"actions":code})
                break
    return out,{"skeletons":shapes,"attempted_shapes":attempts}

def independent_answer(c,p,observed):
    if observed is None:return "NO_RESULT"
    closed=closed_values({"id_pair":c.id_pair})
    f,g=p["pair"]
    def apply(u,v):
        k=("A",u,v);a=Referee(100000).run(k)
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

class Independent:
    def __init__(self,arm,origin,doc,source_shapes,reviews):
        self.arm=arm;self.history=origin["joint_review"]["pages"]
        self.born={y["child"]for x in self.history for y in x["receipts"]}
        self.pages={r["period"]:r for r in doc["state"].get("inquiry",{}).get("pages",[])}
        self.reviews=reviews;self.source_shapes=source_shapes
        self.avoid={};self.records=[];self.impacts=[];self.trace=[];self.cuts={}
        self.trial=None;self.doc=doc;self.searches=Counter()

    def step(self,c):
        t=c.completed_periods+1;self.t=t
        a,n=len(c.app_cache),len(c.id_key)
        need(self.arm!="N","N must use unaltered stock sampling")
        page=self.pages[t]
        need(page["rows_before"]==a and page["bank_before"]==n and
             page["commitment"]==digest({k:v for k,v in page.items() if k not in ("commitment","trials")}),
             "untimely prediction")
        if self.arm=="I":
            plans,search=solve(c,t,self.born,self.avoid)
            if self.avoid:alt,_=solve(c,t,self.born,{})
            else:alt=plans
            self.alternatives=alt
            self.searches.update(search)
        else:
            plans,search=yoke(c,t,self.source_shapes[str(t)]);self.alternatives=plans
            self.searches["attempted_shapes"]+=search["attempted_shapes"]
        need(page["plans"]==plans and search==page["search"],"inquiry reconstruction disagreed")
        self.plans=plans;self.rows=[];self.suspended=dict(self.avoid)
        result=replay_period(c)
        need(self.rows==page["trials"] and self.trial is None,"unreported attempt or missing prefix")
        need(self.doc["periods"][str(t)]==[a,len(c.app_cache),n,len(c.id_key)],"chronological cut")
        if self.arm=="I":
            for j,(v,w) in enumerate(zip(plans,self.alternatives)):
                if v["actions"]==w["actions"]:continue
                if w["proposal"] in self.suspended and j<len(self.rows):
                    r=self.rows[j]
                    if r["status"] in ("AGREEMENT","COUNTEREXAMPLE") and v["pair"]!=w["pair"]:
                        self.impacts.append({"period":t,"slot":j,"former":self.suspended[w["proposal"]],
                          "chosen":v["proposal"],"chosen_pair":v["pair"],"shadow":w["proposal"],
                          "shadow_pair":w["pair"],"underlying_sample_changed":r["sampled"]!=v["actions"]})
                break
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
        if r["status"]=="COUNTEREXAMPLE":self.avoid[p["proposal"]]=[self.t,r["slot"]]
        at=list(c.app_cache)[r["before"]:r["after"]]
        need(pair in at,"input was not newly observed")
        index=at.index(pair)+r["before"]
        self.records.append({"period":self.t,"slot":r["slot"],"row":index,"application":[*pair,result],
                             "status":r["status"],"independent":answer,
                             "changed":r["sampled"]!=p["actions"],"plan":p})

    def report(self,doc):
        need(sorted(self.avoid)==doc["state"].get("inquiry",{}).get("excluded",[]),"incorrect post-observation status")
        return {"execution":self.records,"effects":self.impacts,"search_counts":dict(self.searches)}
