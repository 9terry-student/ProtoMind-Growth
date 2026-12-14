"""Question selection is inside the organism. A question is never a new law."""
from hashlib import sha256
import json
from .formation import canonical, checksum, exact
from .verifier import verify_sk_dag_nodes, verify_open_equiv_db, VerifyStatus

SLOTS=4
RANK_CAP=384
SUB_CAP=12
BLIND_CAP=4096
SCHEMA="pending-inquiry.1"

def random_slots(label,width,n):
    # Hash draws do not consume or tune the ordinary action-policy RNG.
    data=sha256(label.encode("ascii")).digest()
    return [int.from_bytes(data[2*j:2*j+2],"big")%n for j in range(width)]

def close(t,values):
    if type(t)is int:return t
    if t[0]=="V":return values[t[1]]
    return [close(q,values) for q in t]

def known(t,ids,bank):
    if type(t)is int:return ids[t]
    left=known(t[0],ids,bank);right=known(t[1],ids,bank)
    if left is None or right is None:return None
    return bank.get((left,right))

def post(t):
    if type(t)is int:return [t+3]
    return post(t[0])+post(t[1])+[0]

def opening(t,ids,bank,horizon):
    if type(t)is int:return None
    actions=post(t)
    if len(actions)>horizon:return None
    a,b=known(t[0],ids,bank),known(t[1],ids,bank)
    if a is None or b is None or (a,b) in bank:return None
    return [a,b],actions

def rank(core,excluded):
    proposals=core._online_endo_state
    if proposals is None:return []
    past={e["child"] for page in core.formation.history() for e in page["receipts"]}
    old={x for k in past for x in (k,"==".join(k.split("==")[::-1]))}
    order=[]
    for k in proposals.cand_eq:
        key="==".join(k)
        if (key in old or key in excluded or k in proposals.verified_cache
                or k in proposals.proved or k in proposals.refuted_meta):continue
        mode=proposals.cand_src[k]
        sup=proposals.lgg_pair_sup[k] if mode=="plotkin_lgg" else proposals.cand_sup[k]
        bound=proposals._thr_for_src(mode)
        if not 0<sup<bound:continue
        tie=sha256((str(core.cfg.seed)+"/"+key).encode("ascii")).digest()
        order.append((bound-sup,-sup,tie,k))
    order.sort()
    return order[:RANK_CAP]

def choose(core,period,excluded):
    ext=core._online_endo_state
    names=core.online_theory.teids
    exact(names==core.actions[2:] and len(names)>0,"query action alphabet")
    rows=[];used=set();visited=0;tries=0
    ranked=rank(core,excluded)
    for _,neg,_,k in ranked:
        visited+=1
        a,b,n=ext.cand_eq[k];key="==".join(k)
        if n<1 or n>16:continue
        mode=ext.cand_src[k]
        for draw in range(SUB_CAP):
            tries+=1
            sub=random_slots(f"query/{core.cfg.seed}/{period}/{key}/{draw}",n,len(names))
            ground=[close(a,sub),close(b,sub)]
            values=[known(u,names,core.app_cache) for u in ground]
            if values.count(None)!=1:continue
            side=values.index(None)
            result=opening(ground[side],names,core.app_cache,core.cfg.horizon)
            if not result or tuple(result[0]) in used:continue
            pair,actions=result
            used.add(tuple(pair))
            rows.append({"proposal":key,"source":mode,"support":-neg,"threshold":ext._thr_for_src(mode),
                         "first_ground":ext.cand_witnesses[k][0],"rank":visited-1,
                         "draw":draw,"assignment":sub,"ground":ground,"side":side,
                         "pair":pair,"prediction":values[1-side],"actions":actions})
            break
        if len(rows)==SLOTS:break
    return rows,{"visited":visited,"attempted_assignments":tries,"ranked":len(ranked)}

def blind(core,period,shapes):
    ids=core.online_theory.teids;chosen=set();rows=[];draws=0
    exact(len(shapes)<=SLOTS and ids==core.actions[2:],"blind capacity")
    for slot,shape in enumerate(shapes):
        exact(1<len(shape)<=core.cfg.horizon and all(type(a)is int and a in (0,1) for a in shape),
              "only binary action shapes allowed")
        for j in range(BLIND_CAP):
            draws+=1
            labels=iter(random_slots(f"blind/{core.cfg.seed}/{period}/{slot}/{j}",sum(shape),len(ids)))
            stack=[]
            for a in shape:
                if a:stack.append(next(labels))
                else:
                    y=stack.pop();x=stack.pop();stack.append([x,y])
            exact(len(stack)==1,"blind shape is not a tree")
            result=opening(stack[0],ids,core.app_cache,core.cfg.horizon)
            if result and tuple(result[0]) not in chosen:
                pair,acts=result
                rows.append({"skeleton_slot":slot,"draw":j,"pair":pair,"actions":acts})
                chosen.add(tuple(pair))
                break
    return rows,{"skeletons":shapes,"attempted_shapes":draws}

def outcome(core,plan,observed):
    if observed is None:return "NO_RESULT"
    if "prediction" not in plan:return "BLIND_OBSERVATION"
    f,a=plan["pair"];expected=plan["prediction"]
    needed=[f,a,observed,expected]
    db,ref,invalid,unknown=verify_sk_dag_nodes(core.export_minimal_dag(needed))
    exact(not ref and not invalid,"unverified observation DAG")
    if unknown or not all(j in db for j in needed):return "UNCHECKED"
    answer,_=verify_open_equiv_db([0,1],2,[db[f],db[a],db[observed]])
    if answer==VerifyStatus.UNRESOLVED:return "UNCHECKED"
    exact(answer==VerifyStatus.PROVED,"invalid application answer")
    return "AGREEMENT" if db[observed]==db[expected] else "COUNTEREXAMPLE"

class Notebook:
    def __init__(self,mode,start,anchor):
        exact(mode in ("I","B") and start%4==0,"inquiry identity")
        self.header={"scheme":SCHEMA,"mode":mode,"start":start,"anchor":anchor}
        self.mode=mode;self.pages=[];self.ignore=set();self.tip=checksum(self.header)
        self.active=None;self.click=None;self.skeletons=None

    def begin(self,core,t):
        exact(self.active is None and t==self.header["start"]+len(self.pages)+1,"inquiry clock")
        if self.mode=="I":
            exact(self.skeletons is None,"outside shapes not allowed")
            plans,search=choose(core,t,self.ignore)
        else:
            plans,search=blind(core,t,self.skeletons);self.skeletons=None
        header={"period":t,"previous":self.tip,"rows_before":len(core.app_cache),
                "bank_before":len(core.id_key),"plans":plans,"search":search}
        self.active={**header,"commitment":checksum(header),"trials":[]}

    def start_episode(self,core,number):
        if number>len(self.active["plans"]):return
        index=number-1;plan=self.active["plans"][index]
        event={"slot":index,"before":len(core.app_cache),"sampled":[]}
        self.active["trials"].append(event)
        if tuple(plan["pair"]) in core.app_cache:
            event["status"]="PREEMPTED"
            return
        self.click=(plan,event)

    def choice(self,index,natural,legal):
        if self.click is None:return natural
        plan,event=self.click
        if index>=len(plan["actions"]):return natural
        event["sampled"].append(natural)
        action=plan["actions"][index]
        exact(action in legal,"illegal query action")
        return action

    def end_episode(self,core):
        if self.click is None:return
        plan,event=self.click
        self.click=None
        pair=tuple(plan["pair"])
        event["after"]=len(core.app_cache)
        if len(event["sampled"])!=len(plan["actions"]) or pair not in core.app_cache:
            event["status"]="INCOMPLETE"
            return
        r=core.app_cache[pair]
        event["answer"]=r
        event["status"]=outcome(core,plan,r)
        if event["status"]=="COUNTEREXAMPLE":
            self.ignore.add(plan["proposal"])

    def finish(self,t):
        exact(self.active is not None and self.click is None and self.active["period"]==t,"inquiry outcome")
        page=canonical(self.active)
        self.tip=sha256(page).hexdigest()
        self.pages.append(page);self.active=None

    def export(self,state):
        exact(self.active is None and self.click is None and self.skeletons is None,"unfinished inquiry")
        body={"header":self.header.copy(),"pages":[json.loads(x)for x in self.pages],
              "excluded":sorted(self.ignore),"tip":self.tip,"state":state}
        return {**body,"seal":checksum(body)}

    @classmethod
    def restore(cls,payload,state,t):
        h=payload["header"]
        n=cls(h["mode"],h["start"],h["anchor"])
        for j,p in enumerate(payload["pages"]):
            exact(p["period"]==h["start"]+j+1 and p["previous"]==n.tip and
                  p["commitment"]==checksum({k:v for k,v in p.items()if k not in ("commitment","trials")}),
                  "query history integrity")
            for row in p["trials"]:
                if row["status"]=="COUNTEREXAMPLE":n.ignore.add(p["plans"][row["slot"]]["proposal"])
            n.pages.append(canonical(p));n.tip=checksum(p)
        exact(h["start"]+len(n.pages)==t and n.export(state)==payload,"query state linkage")
        return n
