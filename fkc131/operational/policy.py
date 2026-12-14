"""D with paid prospective applications of recently acquired computations.

The physical S/K engine remains authoritative. This policy never runs an
alternative choice, solicits an extra action or commits a prediction as a fact.
"""
from collections import defaultdict
from hashlib import sha256
from itertools import islice
from time import process_time
import json
from .formation import canonical,checksum,exact
from .transduction import apply,uses,token,locate
from .working_value import Carry
from .displaced import Contrast
from .ledger_link import reference,frontier
from .construction import ConstructionBook,as_model
from .retrieval import offers,Retrieval,LOTS

from . import edits,linked,issues,intent,forward,domain,endorsement,twice
from .families import Records,FITS,READOUTS,candidate,learn,emit,as_tables

SCHEME="pure-sk/twice/1"
ARMS=("D","H","E","N") # Original decision readout labels; only D ever acts here.
METHODS=("learner","early")
LIMIT=1206

def digest(tree):
    # Prefix-free pre-order bytes: one marker per constructor, decimal leaf
    # terminated by a semicolon. No call to a normalizer or interpreter.
    if tree is None:return None
    stream=bytearray();stack=[tree]
    while stack:
        z=stack.pop()
        if type(z)is int:stream.extend((str(z)+";").encode("ascii"))
        else:
            stream.append(76 if len(z)==1 else 65)
            stack.extend(reversed(z))
    return sha256(stream).hexdigest()

def bounded(tree):
    if tree is None:return False
    n=0;items=[(tree,0)]
    while items:
        u,depth=items.pop();n+=1
        if n>LIMIT:return False
        if type(u)is int:
            if u<0 or u>=depth:return False
        elif len(u)==1:items.append((u[0],depth+1))
        elif len(u)==2:items.extend(((u[1],depth),(u[0],depth)))
        else:return False
    return True

def mix(actions,w,base,tokens,extra,u):
    # Keep full support. Each active bonus has the mass of the entire
    # ordinary distribution. No priority means exactly the original draw.
    t=sum(tokens.values())if tokens else 0
    point=u*(base*(1+bool(t)+bool(extra)))
    cumulative=0.0
    for j,a in enumerate(actions):
        q=w[j]
        if t:q+=base*(tokens.get(a,0)/t)
        if extra and a==0:q+=base
        cumulative+=q
        if cumulative>=point:return a
    return actions[-1]

def shift(ids,d,k):
    # All legitimate push opportunities are included, including zeros. APPLY
    # cannot trade priority with a push. A hash permutation may be the identity.
    h={0:d[0]}if d.get(0)else {}
    for i,a in enumerate(ids):
        q=d.get(a,0)
        if q:h[ids[(i+k)%len(ids)]]=q
    return h

def mask(tokens):
    return [sum(1<<a for a in tokens if tokens[a]>=v)for v in (1,2)]

def addresses(stk,actions,a):
    if a:return stk[-1],actions[a-1],stk[-2]if len(stk)>1 else None
    return stk[-2],stk[-1],stk[-3]if len(stk)>2 else None

def freeze(pair):
    if not pair:return [None,None]
    return [digest(t)for t in pair]

class ChoiceBook(ConstructionBook):
    def __init__(self,mode,start,anchor,prior):
        exact(mode=="D" and start%4==0 and prior["header"]["mode"]=="D","wrong historical origin")
        exact(checksum({k:v for k,v in prior.items()if k!="seal"})==prior["seal"],"altered history")
        self.mode=mode;self.start=start;self.prior=canonical(reference(prior))
        self.carry_cpu=0.;self.carry=None;self.carry_target=None
        self.header=dict(frontier=frontier(prior),working_lots=["A","C","N","U"],first_slot_only=True,bottom_lots=["U","N"],carry_limit=8192,register_cost=1,working_code=-1,
                         mode=mode,start=start,anchor=anchor,scheme=SCHEME,
                         prior_seal=prior["seal"],methods=list(METHODS),views=list(ARMS),limit=LIMIT,
                         measured=["previous","initial","local"],acting="D",
                         response="On exact first hit of committed two: extra mass on optional immediate APPLY; else none.")
        self.pages=[];self.tip=checksum(self.header);self.active=None
        self.bridge_cpu=0.;self.header.update(bridge_views=list(linked.VIEWS),acting_bridge=False)
        self.question_cpu=0.;self.question_cache={}
        self.intent_cpu=0.;self.intention=None;self.probe=None
        mark=process_time()
        self.acquisitions=forward.Acquisitions.from_native(prior)
        self.contrast=Contrast.from_native(prior)
        self.forward_cpu=process_time()-mark;self.prospects=None;self.target=None
        self.header.update(forward_lots=list(forward.LOTS),forward_limit=forward.MAX_PAIRS,
                           first_forward_cut=start,reference=prior["header"]["start"])
        self.header.update(intent_lots=list(intent.LOTS),intent_limit=intent.MAX_PAIRS,first_plan_cut=start)
        self.header.update(local_assignments=list(issues.LOTS),first_rival_cut=start+4,
                           branches=issues.BRANCHES)
        prior_cuts=[z["review"]for z in prior["pages"]if "review"in z]
        exact([q["period"]for q in prior_cuts[-2:]]==[start-4,start],"missing acquired programs")
        # The direct imported model is the original terminal version. Previous
        # pages are immutable JSON. Conversion only, no fit on the boundary.
        self.current=as_model(json.loads(canonical(prior_cuts[-1]["procedures"])))
        self.previous=as_model(json.loads(canonical(prior_cuts[-2]["procedures"])))
        self.initial=self.current;self.shadow_cpu=0.
        self.review=start;self.open_event=None;self.forms={};self.known=set();self.through=0
        self.fit_cpu=0.;self.predict_cpu=0.;self.policy_cpu=0.
        self.memo={};self.further={};self.response=None;self.plan=None
        self.slot=ARMS.index(mode)
        self.access=None;self.access_cpu=0.
        self.header.update(access=list(LOTS),witness_max=7,episode_horizon=9,
                           family_inputs=["parameter","argument"],family_readouts=list(READOUTS),
                           family_first_cut=start,acting_transfer=False)
        self.domain_bytes=0;self.domain_block=None
        self.twice_bytes=0
        self.header.update(acting_twice=False,twice_volume_limit=4000000,
                           twice_labels=["G1","E1","P1","X1","G2","E2","P2","X2","SKIP","HEAD"])
        self.endorse_bytes=0;self.endorsed=None
        self.header.update(endorsement_lots=["scope","novelty","ordinary"],endorsement_volume_limit=4000000,earned_mass=1,acting_domain=True)
        self.header.update(domain_comparisons=["G","E","B","U","P","X"],domain_volume_limit=4000000)
        self.header.update(edit_views=list(edits.READINGS),bucket_count=2,edit_window=edits.WINDOW,
                           edit_max_codes=edits.MAX_CODES,edit_path=edits.PATH,acting_edit=False)
        self.families={};self.past={};self.call_index=None
        self.edit_fit_cpu=0.;self.edit_emit_cpu=0.
        self.edit_table={};self.edit_old={}
        # Restore incoming simultaneous readouts, including terminal P460
        # (pilot P380), not a fit on the previous trajectory.
        for page in prior["pages"]:
            if page["period"] in (start-4,start):
                self.past,self.families=self.families,as_tables(json.loads(canonical(page["transfer_fit"])))
                self.edit_old,self.edit_table=self.edit_table,edits.restore(json.loads(canonical(page["edit_fit"])))
        exact(set(self.edit_table)=={0,1}and set(self.edit_old)=={0,1},"no imported tables")
        self.family_fit_cpu=0.;self.family_emit_cpu=0.;self.family_index_cpu=0.
        self.tip=checksum(self.header)

    def synchronize(self,c):
        while self.through<len(c.id_key):
            self.known.add(self.form(c,self.through));self.through+=1

    def remember(self,r,f,x,y):
        super().remember(r,f,x,y)
        self.call_index.add(r,f,x,y)

    @classmethod
    def restore(cls,payload,state,t,*,parent_inquiry=None):
        obj=super().restore(payload,state,t,parent_inquiry=parent_inquiry)
        for raw in obj.pages:
            page=json.loads(raw)
            obj.acquisitions.observe(page)
            obj.contrast.observe(page)
            obj.endorse_bytes+=sum(len(canonical(z))for z in page["endorsements"])
            exact(obj.endorse_bytes<=4000000,"overpriced restored endorsement evidence")
            if "domain" in page:obj.domain_bytes+=len(canonical(page["domain"]))
            for m in page["decisions"]:
                if "domain" in m["pre"]:obj.domain_bytes+=len(canonical(m["pre"]["domain"]))
                if "twice" in m["pre"]:obj.twice_bytes+=len(canonical(m["pre"]["twice"]))
            exact(obj.twice_bytes<=4000000,"overpriced restored chained evidence")
            exact(obj.domain_bytes<=4000000,"overpriced restored domain evidence")
            if page["period"]%4==0:
                spec=page["transfer_fit"]
                exact(spec["period"]==page["period"] and spec["through"]==page["review"]["through"],
                      "missing production history")
                obj.past,obj.families=obj.families,as_tables(spec)
                item=page["edit_fit"]
                exact((item["period"],item["through"])==(spec["period"],spec["through"]),"edit cut drift")
                obj.edit_old,obj.edit_table=obj.edit_table,edits.restore(item)
        return obj

    def begin(self,c,t):
        mark=process_time()
        self.call_index=Records()
        super().begin(c,t)
        self.family_index_cpu+=process_time()-mark
        a=self.active
        a.update(endorsements=[],offers=[],turns=[],cut=self.review,addresses=[],intents=[],expired=[],prospects=[],forward_expired=[])
        if t%4==1:
            born=process_time()
            self.domain_block=domain.fit(c.cfg.seed,self.review,c.app_cache,lambda i:self.form(c,i),bounded,digest)
            self.domain_bytes+=len(canonical(self.domain_block))
            exact(self.domain_bytes<=4000000,"excess domain evidence")
            a["domain"]=self.domain_block
            self.fit_cpu+=process_time()-born
            born=process_time()
            block,cost=offers(c.actions,c.app_cache,self.current,self.review)
            self.access=Retrieval(block);a["address_book"]=block;a["cost"].update(cost)
            self.access_cpu+=process_time()-born
        exact(self.access and self.access.pending is None,"unready address book")
        before=process_time();self.synchronize(c)
        self.policy_cpu+=process_time()-before
        if t%4==1:
            born=process_time()
            block,cost=intent.inventory(c.cfg.seed,self.review,c.actions,c.app_cache,
                    len(c.id_key),self.current,lambda i:self.form(c,i),bounded,digest)
            self.intention=intent.Intent(block);a["intent_book"]=block;a["cost"].update(cost)
            self.intent_cpu+=process_time()-born
            born=process_time()
            exact(self.through==len(c.id_key),"unscanned bank")
            block,cost=forward.inventory(c.cfg.seed,self.review,c.actions,c.app_cache,
                len(c.id_key),self.current,lambda i:self.form(c,i),self.known,
                self.acquisitions,bounded,digest)
            self.prospects=forward.Prospects(block);a["forward_book"]=block;a["cost"].update(cost)
            self.forward_cpu+=process_time()-born
        exact(self.prospects and self.prospects.pending is None,"unready forecast routes")
        exact(self.intention and self.intention.pending is None,"unready plan ledger")
        exact(self.review+1<=t<=self.review+4,"off-cycle procedures")
        # The address book is from the original period boundary only.
        born=process_time()
        self.carry=Carry(c,self,bounded,digest)
        self.carry_cpu+=process_time()-born
        if t%4==1:self.prior_ground=set(c._online_endo_state.ever_conjectured_gks)

    def start_episode(self,c,number):
        super().start_episode(c,number)
        exact(self.endorsed is None,"unsettled endorsement")
        self.questioned=False;self.pending_test=None
        self.response=None;self.route=[];self.plan=None
        self.active["turns"].append(self.route)
        exact(len(self.active["turns"])==number,"bad episode counter")

    def project(self,kind,f,x):
        n=self.active["cost"];n[kind+"_lookups"]+=1
        exact(kind in ("learner","early","previous","initial"),"unknown readout")
        model=(self.current.get(f,{}).get(kind) if kind in METHODS else
               (self.initial if kind=="initial" else self.previous).get(f,{}).get("learner"))
        if not model:return None
        code=model["code"]
        if not uses(code,"a")or not uses(code,"s"):return None
        g=model.get("guard")
        if g and token(locate(x,g[0]))!=g[1]:
            n[kind+"_scope_out"]+=1
            return None
        n[kind+"_calls"]+=1;n[kind+"_weight"]+=model["n"]
        pred=apply(code,x)
        if pred is None:n[kind+"_missing"]+=1;return None
        if not bounded(pred):n[kind+"_undefined"]+=1;return None
        return pred

    def offer(self,c,kind,f,x,g,gm=None):
        gm=gm or kind
        # Computation memo is cut-local. The test against the current bank is
        # live, even for a repeated, still unrealized pair within the cut.
        k=(kind,f,x)
        if k not in self.memo:
            self.memo[k]=self.project(kind,f,self.form(c,x))
        y=self.memo[k]
        if y is None or y in self.known:return None
        if g is None or g<2:return y,None
        h=(kind,gm,g,f,x)
        if h not in self.further:self.further[h]=self.project(gm,g,y)
        z=self.further[h]
        return y,z if z is not None and z!=y and z not in self.known else None

    def shadow(self,c,stack,legal,weights,total,u,live,pick):
        # Nonacting, same draw. No RNG, no Core calls, no use of measured y.
        # A state contains at most one PUSH head. Its previous version can
        # also occur as the follow-on, or the APPLY head, so restore all uses.
        if not stack or not legal[-1]:return None
        cost=self.active["cost"]
        top=stack[-1];alts=[{}, {}, {}];proj=[None,None,None]
        for a in legal:
            f,x,g=addresses(stack,c.actions,a)
            if f<2 or f==x or (f,x)in c.app_cache:continue
            cost["shadow_options"]+=1
            for k,slot in enumerate(("previous","initial","local")):
                fm=slot if k<2 else ("previous" if f==top else "learner")
                gm=slot if k<2 else ("previous" if g==top else "learner")
                z=self.offer(c,fm,f,x,g,gm)
                if z:alts[k][a]=1+int(z[1]is not None)
                if a==pick:proj[k]=z
        if not live and not any(alts):return None
        local=alts[2]
        options=[mix(legal,weights,total,group,False,u)for group in alts]
        focal=None
        if pick:
            x=c.actions[pick-1]
            alone=live.copy()
            for a in legal:
                if a and c.actions[a-1]==x:
                    if a in local:alone[a]=local[a]
                    else:alone.pop(a,None)
            focal=mix(legal,weights,total,alone,False,u)
        cost["shadow_mixtures"]+=3+int(pick>0)
        return dict(head=top,views=options,focal=focal,scores=[mask(x)for x in alts],
                    projections=[freeze(z)for z in proj])

    def decide(self,c,t,ssig,legal,stack):
        started=process_time()
        exact(t==self.step+1 and t<9 and self.open_event is None and not self.plan,"illegal decision")
        self.synchronize(c)
        cost=self.active["cost"];cost["choice_positions"]+=1
        forced=len(legal)==1
        if not forced:cost["optional_positions"]+=1
        if self.access.pending is not None:
            exact(t>0 and self.response is None,"bad address continuation")
            key=self.access.step(c,self,t,legal,stack)
            if key is not None:
                self.policy_cpu+=process_time()-started
                return key,1
        arrived=None
        if self.intention.pending:
            exact(t>0 and not self.access.pending and self.response is None,"concurrent routes")
            arrived=self.intention.pending[0]
            key=self.intention.step(c,self,t,legal,stack)
            if key is not None:
                self.policy_cpu+=process_time()-started
                return key,1
        scheduled=None
        if self.prospects.pending:
            exact(t>0 and not self.access.pending and not self.intention.pending and not arrived and
                  self.response is None,"concurrent prospective route")
            scheduled=self.prospects.pending[0]
            key=self.prospects.step(c,self,t,legal,stack)
            if key is not None:
                self.policy_cpu+=process_time()-started
                return key,1
        recalled=None
        if self.carry.pending is not None:
            exact(t>0 and not self.access.pending and not self.intention.pending and
                  not self.prospects.pending and not arrived and not scheduled and
                  self.response is None,"overlapping working register")
            mark=process_time()
            recalled=self.active["carry"][-1]
            key=self.carry.step(c,self,t,legal,stack)
            self.carry_cpu+=process_time()-mark
            if key is not None:
                self.policy_cpu+=process_time()-started
                return key,1
            exact("arrival"in recalled and self.carry.pending is None,"no commitment")
        choices={};pushes=[];d={};e={}
        if stack:
            for a in legal:
                f,x,g=addresses(stack,c.actions,a)
                if f<2 or f==x or (f,x)in c.app_cache:continue
                # rem >= n+1 for legal pushes and >= n-1 otherwise.
                if a:pushes.append(a)
                cost["unmeasured_options"]+=1
                lo=self.offer(c,"learner",f,x,g)
                eo=self.offer(c,"early",f,x,g)
                if lo:d[a]=1+int(lo[1]is not None)
                if eo:e[a]=1+int(eo[1]is not None)
                if lo or eo:choices[a]=(lo,eo)
        for key,group in (("learned",d),("early",e)):
            cost[key+"_positions"]+=int(bool(group))
            cost[key+"_proposals"]+=len(group)
            cost[key+"_compositions"]+=sum(q==2 for q in group.values())
        k=0
        if d and len(pushes)>1:
            tag=f"blind:{c.cfg.seed}:{self.active['period']}:{self.episode}:{t}"
            k=int.from_bytes(sha256(tag.encode("ascii")).digest()[:8],"big")%len(pushes)
        h=shift(pushes,d,k)
        origin=self.response;self.response=None
        # Selector must not use the measured answer before it is actually
        # returned. The expectation and conditional instruction were both
        # committed at the previous choice. Here we use only the resulting bit.
        gates=[False,False]
        if origin is not None:
            first,flags=origin
            exact(legal[0]==0 and len(stack)>=2 and stack[-1]==first["answer"] and
                  stack[-2]==first["pre"]["g"] and first["pre"]["step"]+1==t,"bad response")
            gates=list(flags);cost["responses"]+=1
        question=None
        coin=c.rng.random()
        explore=coin<float(c.cfg.hindsight_epsilon_explore)
        if forced or explore:
            pick=legal[c.rng.randrange(len(legal))]
            acts=off=on=[pick]*4;u=None;ops=0
        else:
            sk=c._pol_stk.get(ssig);w_stk=float(c.cfg.hindsight_backoff_weights["stack_sig"])
            w=[];base=0.
            for a in legal:
                z=c._pol_marg[a]
                if sk is not None:z+=w_stk*sk[a]
                w.append(z);base+=z
            if origin is None and stack and not self.questioned and self.review>self.start:
                mark=process_time()
                question=issues.ask(self,c,stack,legal,t,addresses,bounded,digest)
                self.question_cpu+=process_time()-mark
            u=c.rng.random()
            groups=(d,h,e,None);off=[mix(legal,w,base,v,False,u)for v in groups]
            on=off.copy()
            if origin is not None:
                for i in range(3):on[i]=mix(legal,w,base,groups[i],True,u)
            bits=(gates[0],gates[0],gates[1],False)
            acts=[on[i]if b else off[i]for i,b in enumerate(bits)]
            ops=len(w);cost["weight_vectors"]+=4+3*int(origin is not None)
        pick=acts[self.slot]
        if question:
            mark=process_time()
            self.questioned=True
            pick=issues.choose(question,c.cfg.seed,legal,w,base,d,u,pick,shift)
            cost["weight_vectors"]+=2
            idx=question["selected"]
            if idx is not None:
                option=question["pre"]["options"][idx]
                self.pending_test=(t+int(pick>0),question["seal"],idx,option)
            self.question_cpu+=process_time()-mark
        # The hash lot is consulted only after the underlying D draw, G's
        # forecast and a known-bank check. Offer at most once, even on a veto.
        endstamp=None
        if (t>0 and self.endorsed is None and u is not None and legal[0]==0 and pick>0
                and origin is None and not self.questioned and not self.pending_test
                and not any(self.active[k] and self.active[k][-1]["pre"]["episode"]==self.episode
                            for k in ("addresses","intents","prospects","carry"))):
            exact(self.mode=="D"and pick==off[0]and len(stack)>=2,"not ordinary")
            f,x=stack[-2:]
            if f>=2 and f!=x and (f,x)not in c.app_cache:
                cost["endorse_mixtures"]+=1;cost["weight_vectors"]+=1
                if mix(legal,w,base,d,True,u)==0:
                    cost["endorse_contests"]+=1
                    pos=[self.active["period"],self.episode,t]
                    prep=endorsement.decide(self.domain_block,pos,f,x,lambda i:self.form(c,i),
                          bounded,digest,self.known,w,base,u,pick,len(c.app_cache),
                          self.through,intent.paid(c),cost)
                    if prep is not None:
                        endstamp=checksum(prep)
                        self.endorsed=dict(pre=prep,seal=endstamp)
                        self.active["endorsements"].append(self.endorsed)
                        cost["endorse_offers"]+=1
                        pick=prep["views"][self.header["endorsement_lots"].index(prep["lot"])]
                        exact(pick==0 or pick==off[0],"unoffered action")
        if self.pending_test and self.pending_test[0]==t and pick:
            self.pending_test=None
        if t==0 and u is not None:
            exact(not stack and origin is None and not choices and not h,"bad option origin")
            starts=len(self.active["addresses"])
            retrieved=self.access.compete(c,self,legal,pick,u)
            if retrieved is None and starts==len(self.active["addresses"]):
                old=len(self.active["intents"])
                retrieved=self.intention.compete(c,self,legal,pick)
                if retrieved is None and old==len(self.active["intents"]):
                    earlier=len(self.active["prospects"])
                    retrieved=self.prospects.compete(c,self,legal,pick)
                    if retrieved is None and earlier==len(self.active["prospects"]):
                        mark=process_time()
                        retrieved=self.carry.compete(c,self,legal,pick)
                        self.carry_cpu+=process_time()-mark
            if retrieved is not None:
                self.policy_cpu+=process_time()-started
                return retrieved,ops+1
        if arrived:
            arrived["choice"]=[pick,"forced"if forced else "explore"if explore else "weighted",
                               question["seal"]if question else None]
            if not pick:
                pre=arrived["pre"];option=self.intention.options[pre["number"]]
                self.probe=[arrived["seal"],pre["lot"],t,option[pre["lot"]]["forecast"]]
        if scheduled:
            scheduled["choice"]=[pick,"forced"if forced else "explore"if explore else "weighted",
                                 question["seal"]if question else None]
            if not pick:
                pr=scheduled["pre"];opt=self.prospects.options[pr["number"]]
                self.target=[scheduled["seal"],pr["lot"],t,opt[pr["lot"]]["forecast"]]
        if recalled is not None:
            recalled["choice"]=[pick,"forced"if forced else "explore"if explore else "weighted",
                                question["seal"]if question else None]
            if not pick:
                pr=recalled["pre"];lot=pr["lot"]
                exact(lot in ("A","C") and not self.carry_target,"bad carry owner")
                self.carry_target=[recalled["seal"],lot,t,pr[lot]["forecast"]]
        watch=None
        if origin is None and u is not None:
            observation_start=process_time()
            watch=self.shadow(c,stack,legal,w,base,u,d,pick)
            self.shadow_cpu+=process_time()-observation_start
        if (endstamp or question or watch is not None or origin is not None or pick in choices or h.get(pick)or len(set(acts))>1):
            profile=choices.get(pick,(None,None))
            f,x,g=addresses(stack,c.actions,pick)
            # Every actual priority event, including an uncompleted push, gets
            # a prospective record. Bit j names legal action j, not an ID.
            ticket=dict(ep=self.episode,step=t,cut=self.review,before=len(c.app_cache),bank=self.through,
                   f=f,x=x,g=g,legal=[legal[0],len(legal)],views=acts,rotation=k,
                   possible=sum(1<<j for j in pushes),scores=[mask(r)for r in (d,h,e)],
                   sampled="forced"if forced else "explore"if explore else "weighted",
                   draw=None if u is None else u.hex(),d=freeze(profile[0]),e=freeze(profile[1]))
            if origin is not None:
                ticket.update(response_from=first["seal"],match=gates,off=off,on=on)
            if endstamp:ticket["endorsement"]=endstamp
            if question:ticket["issue"]=question
            if watch is not None:ticket["shadow"]=watch
            sig=checksum(ticket)
            self.active["offers"].append(dict(pre=ticket,seal=sig))
            if not pick:self.plan=(sig,profile)
        # Passive receipt of the first actual decision to consume the bottom.
        # Never consult the result or change the selected move.
        if not pick and len(stack)==2 and self.active["carry"]:
            latest=self.active["carry"][-1]
            pr=latest["pre"]
            if pr["episode"]==self.episode and pr["lot"] in ("U","N") and latest["bottom"] is None:
                actual=dict(at=[self.active["period"],self.episode,t],pair=list(stack),
                    before=len(c.app_cache),bank=len(c.id_key),paid=intent.paid(c),
                    draw="forced"if forced else "explore"if explore else "weighted",legal=len(legal))
                latest["bottom"]=dict(pre=actual,seal=checksum(actual))
        self.policy_cpu+=process_time()-started
        return pick,ops

    def observed_choice(self,t,act):
        super().observed_choice(t,act)
        self.route.append(act)

    def open(self,c,t,rem,stk,fi,ai,nt):
        exact(self.step==t and self.choice==0 and self.open_event is None,"not chosen")
        ticket,profile=self.plan if self.plan else (None,(None,None))
        self.plan=None
        test=self.pending_test;self.pending_test=None
        if test:
            j,issue_signature,idx,entry=test
            exact(j==t and entry[1:3]==[fi,ai]and (fi,ai)not in c.app_cache,
                  "lost contested root")
        if (fi,ai) in c.app_cache:
            exact(not any(profile),"a priority score used a cached pair")
            return
        t0=process_time()
        exact(self.through==len(c.id_key) and len(self.rows)==len(c.app_cache),"unindexed root")
        pre=dict(ep=self.episode,step=t,pair=[fi,ai],g=stk[-1]if stk else None,
            before=len(self.rows),bank=self.through,review=self.review,ticket=ticket,
            d=freeze(profile[0]),e=freeze(profile[1]))
        mark=process_time()
        pre["assembly"]=forward.observed_forecast(self.current.get(fi,{}),self.form(c,ai),
                      bounded,digest,self.known,self.active["cost"])
        # Passive echo is only for the selected, uncached pair. Never expose
        # a shadow to the actor, training set, selection queue or interpreter.
        forecast=pre["assembly"]
        if forecast and forecast[0]=="available"and forecast[2]:
            echo={};value=self.form(c,ai);count=self.active["cost"]
            for name in ("before","early","single","rival"):
                model=(self.previous.get(fi,{}).get("learner")if name=="before"
                       else self.current.get(fi,{}).get(name))
                state,word=forward.project(model,value,bounded,count,"echo_"+name)
                sig=checksum([model["code"],model.get("guard")])if model else None
                echo[name]=[state,digest(word),sig]
            pre["echo"]=echo
        shadow=self.contrast.commit(fi,self.form(c,ai),self.current,bounded,digest,self.active["cost"])
        if shadow is not None:pre["contrast"]=shadow
        note=domain.commit(self.domain_block,fi,ai,self.current,lambda i:self.form(c,i),bounded,digest,self.active["cost"])
        if note is not None:
            self.domain_bytes+=len(canonical(note))
            exact(self.domain_bytes<=4000000,"excess response commitments")
            pre["domain"]=note
        chain=twice.commit(self.domain_block,fi,ai,pre["g"],self.current,
                           lambda i:self.form(c,i),bounded,digest,self.known,self.active["cost"])
        if chain is not None:
            self.twice_bytes+=len(canonical(chain))
            exact(self.twice_bytes<=4000000,"excess chained commitments")
            pre["twice"]=chain
        if test:pre["issue"]=[issue_signature,idx,*entry[3:]]
        if self.carry_target:
            exact(not self.probe and not self.target and self.carry_target[2]==t,
                  "displaced working contact")
            pre["carry"]=self.carry_target;self.carry_target=None
        if self.target:
            exact(not self.probe and self.target[2]==t,"displaced prospective contact")
            pre["prospect"]=self.target;self.target=None
        if self.probe:
            exact(self.probe[2]==t,"displaced planned contact")
            pre["intent"]=self.probe;self.probe=None
        # Retain the full previous version's ordinary first projection even
        # where this is a forced APPLY; no bonus or alternative execution.
        if profile[0]:
            pre["prior_d"]=freeze(self.offer(c,"previous",fi,ai,None))[0]
        self.shadow_cpu+=process_time()-mark
        mark=process_time()
        history=self.call_index
        exact(history.size==len(self.rows),"missing family record")
        if fi not in history.heads:
            birth=history.born.get(fi)
            if candidate(fi,ai,birth):
                j,a,u=birth
                pre["transfer"]=dict(birth=list(birth),cut=self.review)
                action=emit(a,self.form(c,u),self.form(c,ai),self.families,self.past,
                                lambda i:self.form(c,i),bounded,digest,self.active["cost"])
                pre["transfer"].update(action)
        self.family_emit_cpu+=process_time()-mark
        if pre.get("transfer",{}).get("cut")is not None:
            start=process_time()
            # Inputs are live canonical records for the named readouts ONLY.
            pre["edit"]=edits.commit(a,(self.form(c,fi),self.form(c,u),self.form(c,ai)),
              self.edit_table,self.edit_old,bounded,digest,self.active["cost"])
            self.edit_emit_cpu+=process_time()-start
        event=dict(pre=pre,seal=checksum(pre))
        self.active["decisions"].append(event)
        self.open_event=event,profile
        self.predict_cpu+=process_time()-t0

    def bridge(self,c,nt,rw,trace,index,tools,equations):
        mark=process_time()
        exact(self.open_event is not None and trace,"route outside original action")
        event,_=self.open_event
        v=event["pre"];cost=self.active["cost"]
        exact("bridge"not in event and checksum(v)==event["seal"] and
              self.through==v["bank"]==len(c.id_key)and
              v["before"]==len(c.app_cache)==len(self.rows),"late route")
        snap=c.online_law_snapshot
        exact(snap["period"]==self.review and list(tools)==list(c.actions[2:]),"different snapshot")
        references=[]
        for part in trace:
            ix=part["law_idx"];law=snap["laws"][ix]
            exact(part["direction"]=="fwd" and 0<=ix<len(equations),"law index")
            references.append([ix,equations[ix],str(law.get("source","unknown")),bool(law.get("revised",False))])
        state,pair,trail=linked.address(rw,tools,c.app_cache,self.rows,v["pair"],cost)
        pre=dict(parent=event["seal"],rows=v["before"],bank=v["bank"],cut=self.review,
                 snapshot_index=index,trace=trace,refs=references,orig=nt,rewritten=rw,
                 class_name=state,pair=pair,trail=trail)
        cost["bridge_"+state]+=1
        if state=="OPEN":
            for side,target in (("direct",v["pair"]),("via",pair)):
                pre[side]=linked.predict(target,lambda i:self.form(c,i),self.current,self.previous,
                                         self.initial,bounded,digest,cost)
        event["bridge"]=dict(pre=pre,seal=checksum(pre))
        self.bridge_cpu+=process_time()-mark

    def close(self,c,y,ok,kind):
        if self.open_event is None:return
        started=process_time();event,profile=self.open_event;self.open_event=None
        if "bridge"in event:
            exact(checksum(event["bridge"]["pre"])==event["bridge"]["seal"],"bridge commitment changed")
        pre=event["pre"];delta=len(c.app_cache)-pre["before"]
        exact(delta>=0 and checksum(pre)==event["seal"],"broken precommitment")
        for pair in reversed(list(islice(reversed(c.app_cache),delta))):
            self.remember(len(self.rows),*pair,c.app_cache[pair])
        pair=tuple(pre["pair"])
        if ok:exact(pair in c.app_cache and c.app_cache[pair]==y,"missing selected root")
        status="STOP"if not ok else "NONE"if y is None else "ANSWER"
        measured=self.form(c,y)if status=="ANSWER"else None
        hits=[bool(a and measured is not None and a[0]==measured)for a in profile]
        if "issue" in pre:
            _,_,first,second=pre["issue"];actual=digest(measured)
            branch=("UNANSWERED" if actual is None else "FIRST" if first==actual else
                    "SECOND" if second==actual else "OTHER")
            event["observation"]=[branch,issues.BRANCHES[branch]]
        if "intent" in pre and pre["intent"][3]:
            a,b=pre["intent"][3];outcome=digest(measured)
            branch=("UNANSWERED"if outcome is None else "FIRST"if outcome==a else
                    "SECOND"if outcome==b else "OTHER")
            event["planned"]=[branch,issues.BRANCHES[branch]]
        event.update(status=status,after=len(self.rows),row=self.rows.get(pair),
                     answer=y,kind=kind,returned=digest(measured),hits=hits)
        if status=="ANSWER"and any(a and a[1]is not None for a in profile):
            self.response=(event,[bool(v and a and a[1]is not None)for v,a in zip(hits,profile)])
        self.predict_cpu+=process_time()-started

    def end_episode(self,c):
        super().end_episode(c)
        exact(self.access.pending is None and not self.access.expected,"partial address")
        exact(not self.intention.pending and not self.intention.expected and not self.probe,"partial plan")
        exact(self.prospects.pending is None and not self.prospects.expected and not self.target,
              "unfinished forecast route")
        exact(self.carry.pending is None and self.carry_target is None,"incomplete carry record")
        if self.endorsed is not None:
            item=self.endorsed
            exact(item["seal"]==checksum(item["pre"]) and item["pre"]["at"][:2]==[self.active["period"],self.episode],"altered endorsement")
            item["end_paid"]=intent.paid(c)
            size=len(canonical(item));self.endorse_bytes+=size
            self.active["cost"]["endorse_cost_bytes"]+=size
            exact(self.endorse_bytes<=4000000,"excess endorsement ledger")
            self.endorsed=None
        working=self.active["carry"]
        if working and working[-1]["pre"]["episode"]==self.episode:
            working[-1]["end_paid"]=intent.paid(c)
        prospects=self.active["prospects"]
        if prospects and prospects[-1]["pre"]["episode"]==self.episode:
            prospects[-1]["end_paid"]=intent.paid(c)
        offers=self.active["intents"]
        if offers and offers[-1]["pre"]["episode"]==self.episode:
            offers[-1]["end_paid"]=intent.paid(c)
        assigned=self.active["addresses"]
        if assigned and assigned[-1]["pre"]["episode"]==self.episode:
            assigned[-1]["end_paid"]=[c.exec_allocs,c.theory_allocs,c.cache_hits,c.total_steps]
        exact(self.plan is None and self.response is None,"incomplete response inside episode")

    def finish(self,c,t):
        if t%4==0:
            ex=c._online_endo_state
            page=json.loads(c.formation._pages[-1])
            exact(page["period"]==t,"missing native review")
            needed={tuple(g.split("=="))for r in page["receipts"]if r["lane"]=="extract"and r["source"]!="iter_lift"
                    for _,forms in r["typed"]["threshold_roles"]for g in forms}
            grounds=defaultdict(list)
            for (f,x,y),key in ex.edge_to_gk.items():
                if key in needed and key not in self.prior_ground:
                    exact(self.rows.get((f,x))is not None and c.app_cache[f,x]==y,"unreceipted ground")
                    grounds["==".join(key)].append(self.rows[f,x])
            self.active["formation"]=dict(grounds=[[a,sorted(g)]for a,g in sorted(grounds.items())],
                   thresholds={s:ex._thr_for_src(s)for s in ("shared_abs","erase_abs","plotkin_lgg")})
            self.memo.clear();self.further.clear();self.question_cache.clear()
            mark=process_time()
            exact(self.call_index.size==len(c.app_cache),"uncommitted family change")
            self.past=self.families
            self.families,effort=learn(self.call_index.roles,self.past,lambda i:self.form(c,i))
            self.active["transfer_fit"]=dict(period=t,bank=len(c.id_key),through=len(c.app_cache),
                previous=self.review,
                models={str(a):group for a,group in self.families.items()},effort=effort)
            self.family_fit_cpu+=process_time()-mark
            mark=process_time()
            self.edit_old=self.edit_table
            self.edit_table=edits.learn(self.call_index.roles,self.edit_old,lambda i:self.form(c,i),bounded)
            self.active["edit_fit"]=dict(period=t,bank=len(c.id_key),through=len(c.app_cache),
                previous=self.review,
                tables={str(i):z for i,z in self.edit_table.items()})
            self.edit_fit_cpu+=process_time()-mark
        self.active["intent_remaining"]=list(self.intention.left)
        self.active["address_remaining"]=list(self.access.remaining)
        page=self.active;page["forward_remaining"]=list(self.prospects.left)
        super().finish(c,t)
        mark=process_time();self.acquisitions.observe(page)
        self.contrast.observe(page)
        self.forward_cpu+=process_time()-mark
