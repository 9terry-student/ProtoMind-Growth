"""The ordinary policy owns its choices. No agenda, injected item or reserved step.

A fresh result can change the survival sampler via the real projected stack.
Commit its finite response function at the decision before any such result.
The pattern index is a passive log channel only. It supplies nothing to policy.
"""
import json
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import islice
from .formation import canonical,checksum,exact

SCHEME="ordinary-development.1"
MODES=("O","N","L","F")
HIDDEN=(-1,0,0)
SIGS=tuple((i,j,k)for i in range(7)for j in range(3)for k in range(8))
NUMBER={s:i for i,s in enumerate(SIGS)}
NUMBER[HIDDEN]=-1

def lex(term):
    if type(term)is int:yield term
    elif term[0]=="V":yield "?"
    else:
        yield "+"
        yield from lex(term[0])
        yield from lex(term[1])

def scan(trie,term):
    if "?"in trie:yield trie["?"]
    if type(term)is int:
        if term in trie:yield trie[term]
    elif "+"in trie:
        for node in scan(trie["+"],term[0]):
            yield from scan(node,term[1])

def trace(term,ids,cache,rows,path):
    if type(term)is int:return ids[term]
    a=trace(term[0],ids,cache,rows,path)
    if a is None:return
    b=trace(term[1],ids,cache,rows,path)
    if b is None:return
    y=cache.get((a,b))
    if y is not None:path.append(rows[a,b])
    return y

def orient(k):return "==".join(k)
def reverse(lit):return "==".join(lit.split("==")[::-1])

def pending(c):
    ex=c._online_endo_state
    for k,(a,b,n) in ex.cand_eq.items():
        if n==0 or k in ex.verified_cache or k in ex.proved or k in ex.refuted_meta:continue
        src=ex.cand_src[k];threshold=ex._thr_for_src(src)
        count=(ex.lgg_pair_sup if src=="plotkin_lgg"else ex.cand_sup).get(k,0)
        if 0<count<threshold:
            yield k,src,count,threshold,a,b,n

class Passive:
    """Literal contacts with previously opened native conjectures, not intentions."""
    def __init__(self,c):
        self.trees={}
        ex=c._online_endo_state
        self.existing=set(ex.cand_eq)|set(ex.verified_cache)|set(ex.proved)|set(ex.refuted_meta)
        self.ever=set(ex.ever_conjectured_gks)
        self.candidates=0
        for k,src,sup,thr,a,b,n in pending(c):
            self.candidates+=1
            for side,(target,other) in enumerate(((a,b),(b,a))):
                if type(target)is int or target[0]=="V":continue
                node=self.trees
                for token in lex(target):node=node.setdefault(token,{})
                node.setdefault("!",[]).append((k,src,sup,thr,side,target,other,n))

    def contacts(self,c,nt,rows,birth):
        if nt is None:return []
        from .core import _match_pat,_subst_pat_int,_canon_sig
        matches=[]
        for node in scan(self.trees,nt):
            for k,src,sup,thr,side,p,q,n in node.get("!",()):
                env={}
                if not _match_pat(p,nt,env)or set(env)!=set(range(n)):continue
                ref=_subst_pat_int(q,env);path=[]
                y=trace(ref,c.actions[2:],c.app_cache,rows,path)
                if y is None:continue
                text=orient(k)
                matches.append([text,src,sup,thr,side,[env[i]for i in range(n)],y,path,birth.get(text),NUMBER[_canon_sig(c.id_key[y])]])
        return matches

    def review(self,c,now,rows,banned):
        ex=c._online_endo_state
        fresh=[]
        for k,s,q,d,a,b,n in pending(c):
            if k in self.existing or k[::-1]in self.existing:continue
            key=orient(k)
            if key in banned or reverse(key)in banned:continue
            fresh.append([key,s,q,d,ex.cand_witnesses[k][0]])
        # A threshold witness is linked only to a newly entered native ground
        # with an actual physical producer. Multiplicities stay explicit.
        p=c.formation.history()[-1]
        needed={tuple(g.split("=="))for r in p["receipts"]if r["lane"]=="extract"and r["source"]!="iter_lift"
                for _,forms in r["typed"]["threshold_roles"]for g in forms}
        found=defaultdict(list)
        for (a,b,y),k in ex.edge_to_gk.items():
            if k in needed and k not in self.ever:
                exact(c.app_cache[a,b]==y,"ground edge mismatch")
                found[orient(k)].append(rows[a,b])
        return dict(period=now,entered=sorted(fresh),
            grounds=[[k,sorted(q)]for k,q in sorted(found.items())],
            thresholds={s:ex._thr_for_src(s)for s in ("shared_abs","erase_abs","plotkin_lgg")},
            next_open=sum(1 for _ in pending(c)))

class OrdinaryBook:
    def __init__(self,mode,start,anchor,prior):
        exact(mode in MODES and start%4==0 and prior["header"]["mode"]=="Z","wrong ordinary origin")
        exact(prior["seal"]==checksum({k:v for k,v in prior.items()if k!="seal"}),"prior seal")
        self.mode=mode;self.start=start;self.prior=canonical(prior)
        self.header=dict(mode=mode,start=start,anchor=anchor,scheme=SCHEME,prior_seal=prior["seal"])
        self.pages=[];self.tip=checksum(self.header);self.active=None;self.waiting=None
        self.born={};self.banned=set();self.inspector=None
        block=prior
        while block:
            for record in block["pages"]:
                for entry in record.get("plans",()):
                    if isinstance(entry,dict)and isinstance(entry.get("proposal"),str):self.banned.add(entry["proposal"])
            block=block.get("prior")

    def nominee(self,t):return None
    def schedule(self,t):return []

    def begin(self,c,t):
        exact(self.active is None and self.waiting is None and t==self.start+len(self.pages)+1
            and c.cfg.policy_mode=="survival"and c.cfg.horizon==9,"not the ordinary policy")
        if self.inspector is None:
            self.inspector=Passive(c)
            for q in c.formation.history():
                for receipt in q["receipts"]:self.banned.add(receipt["child"])
                for group in q["held"]:self.banned.update(group)
        self.rows={};self.scores=defaultdict(Counter);self.latest={};self.last_seen={}
        for i,((a,b),y) in enumerate(c.app_cache.items()):self.remember(i,a,b,y)
        self.active=dict(period=t,previous=self.tip,rows_before=len(self.rows),bank_before=len(c.id_key),
                         live=self.inspector.candidates,ordered_tasks=0,decisions=[],cost=Counter())
        self.masks=[];self.open_event=None;self.deferred_rng=None

    def remember(self,i,a,b,y):
        self.rows[a,b]=i
        if y is not None:
            self.scores[a][y]+=1
            self.latest[a]=y;self.last_seen[a,y]=i

    def start_episode(self,c,number):
        exact(self.open_event is None and self.waiting is None,"unspent decision")
        self.episode=number;self.masks=[];self.preceding=[];self.actions=[]

    def view(self,ssig):
        n,top,under,r=ssig
        if self.masks and self.masks[-1] is not None:top=self.masks[-1]
        if len(self.masks)>=2 and self.masks[-2] is not None:under=self.masks[-2]
        return n,top,under,r

    def push(self):self.masks.append(None)

    def commitment(self,c,rem,stk):
        # Project precisely the inherited next policy for every possible top.
        # No answer or evaluator. One marginal tie draw, no environment queries.
        from .core import _canon_sig
        n=len(stk)+1;left=rem-1
        if n+1>left:return None
        lo=0 if n>=2 else 1
        legal=range(lo,1+len(c.actions));scale=len(legal)
        below=_canon_sig(c.id_key[stk[-1]])if stk else None
        if self.masks and self.masks[-1] is not None:below=self.masks[-1]
        self.deferred_rng=c.rng.getstate()
        coin=c.rng.random()
        stamp=dict(lower=below,length=min(n,4),rem=min(left,4),lo=lo,coin=coin.hex())
        if coin<float(c.cfg.hindsight_epsilon_explore):
            pick=legal[c.rng.randrange(scale)]
            return dict(stamp,kind="explore",default=pick,delta=[],hidden=pick)
        draw=c.rng.random()
        weight=float(c.cfg.hindsight_backoff_weights["stack_sig"])
        def select(vec):
            total=0.0;vals=[]
            for a in legal:
                w=c._pol_marg[a]
                if vec is not None:w+=weight*vec[a]
                vals.append(w);total+=w
            point=draw*total;subtotal=0.0
            for a,w in zip(legal,vals):
                subtotal+=w
                if subtotal>=point:return a
            return legal[-1]
        base=select(None)
        changes=[];seen=1;hidden=base
        for top in (*SIGS,HIDDEN):
            vec=c._pol_stk.get((min(n,4),top,below,min(left,4)))
            if vec is None:continue
            act=select(vec);seen+=1
            if top==HIDDEN:hidden=act
            elif act!=base:changes.append([NUMBER[top],act])
        self.active["cost"]["table_cells"]+=len(SIGS)+1
        self.active["cost"]["table_weights"]+=scale*seen
        return dict(stamp,kind="learned",draw=draw.hex(),default=base,delta=changes,hidden=hidden)

    def observed_choice(self,t,act):
        exact(t==len(self.actions),"unexpected decision index")
        self.actions.append(act)

    def open(self,c,t,rem,stk,fi,ai,nt):
        from .core import _canon_sig
        self.masks.pop();self.masks.pop()
        exact(len(self.masks)==len(stk) and self.open_event is None and self.waiting is None,"wrong stack")
        if (fi,ai)in c.app_cache:return
        before=len(c.app_cache)
        exact(before==len(self.rows),"unlogged intermediate")
        prior=self.scores.get(fi,{})
        last=self.latest.get(fi)
        most=max(prior,key=prior.get)if prior else None # physical insertion order breaks ties
        def number(i):return NUMBER[_canon_sig(c.id_key[i])]if i is not None else -1
        plan=self.commitment(c,rem,stk)
        # Deterministic passive measurement only. The policy is already sealed.
        pre=dict(ep=self.episode,step=t,pair=[fi,ai],before=before,bank=len(c.id_key),table=plan,
                 alternatives=[last,most,number(last),number(most)],
                 reference_rows=[self.last_seen.get((fi,last)),self.last_seen.get((fi,most)),prior.get(most,0)],
                 contacts=self.inspector.contacts(c,nt,self.rows,self.born))
        if pre["contacts"]:pre["tree"]=nt
        event=dict(pre=pre,seal=checksum(pre))
        self.active["decisions"].append(event);self.open_event=event
        self.preceding.append((t,event))

    def close(self,c,y,ok,kind):
        from .core import _canon_sig
        event=self.open_event;self.open_event=None
        if event is None:
            if ok and y is not None:self.masks.append(None)
            return
        item=event["pre"];d=len(c.app_cache)-item["before"]
        exact(checksum(item)==event["seal"]and d>=0,"uncommitted response")
        for edge in reversed(list(islice(reversed(c.app_cache),d))):
            self.remember(len(self.rows),*edge,c.app_cache[edge])
        pair=tuple(item["pair"])
        event.update(after=len(self.rows),row=self.rows.get(pair),answer=y,kind=kind,
                      status="STOP"if not ok else "NONE"if y is None else "ANSWER")
        if ok:exact(pair in c.app_cache and c.app_cache[pair]==y,"not an original observation")
        if not ok or y is None:
            # A failed application ends the episode. No future lottery from an
            # impossible step may have been subtracted from the survival RNG.
            if self.deferred_rng is not None:c.rng.setstate(self.deferred_rng)
            self.deferred_rng=None
            return
        self.deferred_rng=None
        ret=_canon_sig(c.id_key[y]);ls,fs,li,mi=item["alternatives"]
        views=[NUMBER[ret],-1,li,mi];s=views[MODES.index(self.mode)]
        self.masks.append(None if self.mode=="O"else HIDDEN if s<0 else SIGS[s])
        event.update(view=s,signature=NUMBER[ret])
        table=item["table"]
        if table is None:return
        alternative=dict(table["delta"])
        def answer(i):return table["hidden"]if i<0 else alternative.get(i,table["default"])
        acts=[answer(i)for i in views]
        event.update(menu=acts)
        self.waiting=event

    def committed(self,t,ssig,legal):
        if self.waiting is None:return
        event=self.waiting;self.waiting=None
        q=event["pre"];z=q["table"];s=event["view"]
        exact(t==q["step"]+1 and z["lo"]==legal[0] and len(legal)>1 and
              (z["length"],HIDDEN if s<0 else SIGS[s],z["lower"],z["rem"])==ssig,"stale precommitment")
        act=event["menu"][MODES.index(self.mode)]
        exact(act in legal,"not a legal move")
        event["act"]=act
        return act,len(legal)if z["kind"]=="learned"else 0

    def end_episode(self,c):
        exact(self.open_event is None and self.waiting is None and self.deferred_rng is None,"partial table")
        for t,event in self.preceding:
            event["follow"]=self.actions[t+1:t+3]
            if "act"in event:exact(event["act"]==self.actions[t+1],"missed action")

    def finish(self,c,t):
        z=self.active
        exact(z["period"]==t and len(self.rows)==len(c.app_cache),"unaccounted cache change")
        if t%4==0:
            work=self.inspector.review(c,t,self.rows,self.banned)
            self.inspector=None;z["review"]=work
            for key,*_ in work["entered"]:self.born.setdefault(key,t)
        z["cost"]=dict(z["cost"])
        data=canonical(z);self.tip=sha256(data).hexdigest();self.pages.append(data)
        self.active=None

    def export(self,state):
        exact(self.active is None and self.waiting is None,"unsealed")
        doc=dict(header=self.header.copy(),pages=[json.loads(x)for x in self.pages],
                 prior=json.loads(self.prior),tip=self.tip,state=state)
        return {**doc,"seal":checksum(doc)}

    @classmethod
    def restore(cls,payload,state,t):
        h=payload["header"];b=cls(h["mode"],h["start"],h["anchor"],payload["prior"])
        for n,p in enumerate(payload["pages"]):
            exact(p["period"]==h["start"]+n+1 and p["previous"]==b.tip,"history break")
            data=canonical(p);b.tip=sha256(data).hexdigest();b.pages.append(data)
            for key,*_ in p.get("review",{}).get("entered",()):b.born.setdefault(key,p["period"])
        exact(b.start+len(b.pages)==t and b.export(state)==payload,"restore mismatch")
        return b
