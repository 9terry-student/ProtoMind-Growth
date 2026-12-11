"""Sealed archive assessor. Independent expansion algebra/referee, native extractor replay,
independently reconstructed hypergraph closure, queue, outcome and mathematical witnesses."""
import argparse,json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import process_time,perf_counter
from types import SimpleNamespace
from fkc045 import verify as V
from fkc046 import verify as H
from fkc046.run import blob
from fkc047.provenance import replay
from fkc047.observe import digest
from fkc047.verify import AC,finite_key
from fkc047.run import load
from fkc049.verify import state_ok,exposure_ok,audit_groups,groups,validate_revision
from protomind_core.core import PersistentEndoState,check_equational_entailment
from .run import plan_for
from . import lambda_check as L

def need(b,reason):
    if not b: raise ValueError(reason)

def kpair(q):return V.key(*map(V.T,q))
def raw(l):return kpair([l["lhs"],l["rhs"]])
def seq(xs):return list(dict.fromkeys(xs))
def equation(k):return [V.J(t) for t in V.parse_key(k)]
def add(rows,z):
    if z["parents"] or z["typed"]:
        fields=[z["lane"],z["source"],z["child"],z["parents"],z["typed"]]
        rows[digest(fields)]={**z,"live_parents":seq(z["parents"])}
def reach(rows,roots,domain,live):
    # Independent hyperedge fixed-point closure, not production incidence BFS.
    sides=[{x for x in e["live_parents"] if x in domain}|{e["child"]} for e in rows.values()
           if e["child"] in domain and any(x in domain for x in e["live_parents"])]
    hit=set(roots); included=set()
    while True:
        old=len(hit)
        for edge in sides:
            if edge & hit:hit.update(edge);included.update(edge)
        if len(hit)==old:break
    return sorted(included&live)

class Extract:
    def __init__(self,cp,prefix):
        self.ext=(PersistentEndoState.from_dict(prefix["final_checkpoint"]["online_endo_state"]) if prefix
                  else PersistentEndoState(**cp["online_endo_state"]["params"]))
        self.inputs=deepcopy(prefix["side_checkpoint"]["inputs"]) if prefix else {}
        self.cp=cp;ext=self.ext;register=ext._reg_cand
        def capture(fl,fr,nv,src,wit,tools,is_lgg=False,gk=None,gk_partner=None):
            out=register(fl,fr,nv,src,wit,tools,is_lgg,gk,gk_partner)
            if out is not None and out not in ext.verified_cache:
                participants=([gk_partner] if gk_partner else [])+[gk]
                self.inputs.setdefault("==".join(out),[]).append([src,["==".join(x) for x in participants]])
            return out
        ext._reg_cand=capture
    def step(self,n,tools,events):
        ext=self.ext;old=set(ext.proved)
        view=SimpleNamespace(promoted_tool_eids=tools,exec_allocs=0,theory_allocs=0,unique_eval_calls=0,
            cfg=SimpleNamespace(charge_theory_to_budget=self.cp["config"]["charge_theory_to_budget"]),
            app_cache={(a,b):o for a,b,o in self.cp["app_cache"][:n]},
            export_minimal_dag=lambda ids:H.make_dag(self.cp,ids))
        extraction=ext.update(view,verify_direct_mult_all=False,verify_ground_sample_count=0,classify_weak=False,accumulate_ledger=False)
        self.ordinary=[[raw(x) for x in extraction[field]] for field in ("tier2a_reducing_min","tier2b_balanced_min")]
        born=set(ext.proved)-old
        need(len(events)==len(born) and {z["child"] for z in events}=={"==".join(k) for k in born},"wrong extractor birth set")
        possible={"==".join(k) for k in old}
        for z in events:
            name=z["child"]; l,r,nv,src,sup,sample=ext.proved[tuple(name.split("=="))]
            need(src==z["source"] and name not in possible,"extractor role/order mismatch")
            if src=="iter_lift":
                need(len(z["parents"])==1 and z["parents"][0] in possible and not z["typed"],"unavailable iterative source")
                base=V.parse_key(z["parents"][0]);target=H.canonical(V.T(l),V.T(r))
                leaves=set()
                def scan(t):
                    if not V.tvars(t): leaves.add(t)
                    if V.is_app(t):scan(t[0]);scan(t[1])
                for t in base:scan(t)
                def sub(t,atom,var):
                    if t==atom:return var
                    if V.is_app(t):return sub(t[0],atom,var),sub(t[1],atom,var)
                    return t
                var=("V",1+max(V.tvars(base[0])|V.tvars(base[1]),default=-1))
                need(any(H.canonical(*(sub(t,x,var) for t in base))==target for x in leaves),"invalid iterative mathematical source")
            else:
                roles=self.inputs[name]; subset=[a for a in roles if (a[0]=="plotkin_lgg")==(src=="plotkin_lgg")]
                need(not z["parents"] and len(subset)==sup and z["typed"]=={"generator":roles[0],"threshold_roles":subset,
                                      "witness_sample":sample,"support":sup},"wrong live ground registration roles")
            possible.add(name)
        self.inputs={k:v for k,v in self.inputs.items() if tuple(k.split("==")) in ext.cand_eq and tuple(k.split("==")) not in ext.verified_cache}

def native_events(call,rev):
    out=[]
    for e in call["events"]:
        ev=e["evidence"]
        out.append(dict(lane="expand",source=e["source"],child=e["key"],parents=[kpair(z) for z in ev.get("parent_laws",[])],
             typed={k:ev[k] for k in ("parent_ground","parent_refuted","spec_tool_idx","parent_cond") if k in ev}))
    changes=[]
    for x in rev["decision_log"]:
        a=x["action"];old=kpair([x["orig_lhs"],x["orig_rhs"]])
        if a.startswith("DELETE_") or a=="DORMANT_DELETE_NOW_SHORT":changes.append([a,old,None])
        if "new_lhs" in x and a.startswith("MODIFY_"):
            new=kpair([x["new_lhs"],x["new_rhs"]]);changes.append([a,old,new])
            out.append(dict(lane="revision",source=a,child=new,parents=list(map(kpair,x["revision_parents"])),typed={}))
    return out,changes

def context_evidence(holder,cy,scope):
    e=holder["evidence"]
    need(e["tool_eids"]==cy["tool_eids"] and {"==".join(p) for p in e["base_keys"]}==set(cy["base_keys"])
         and e["experience"]==cy["experience"] and e["hit_counts"]==scope["law_hits"] and e["observed_terms"]==scope["observed_terms"]
         and e["max_rw_steps"]==AC["rw_steps"] and e["phase2_max_nodes"]==AC["max_nodes"]
         and e["phase2_max_term_size"]==AC["max_term_size"] and e["short_entail_steps"]==AC["short_steps"]
         and not e["phase2_exclude_base"] and not e["phase2_enable_cm"],"supplement used wrong operational evidence")

def prove_decision(k,a,w,pk,e,db):
    i=next(i for i,g in enumerate(pk) if k in g)
    pair=V.parse_key(k);r=[V.parse_key(x) for x in pk[0] if x!=k];b=[V.parse_key(x) for x in pk[1] if x!=k]
    red={V.key(*z):z for z in r};bal={V.key(*z):z for z in b}
    nf=V.NF(r,e["max_rw_steps"]);xnf=nf.path(pair[0])[0];ynf=nf.path(pair[1])[0]
    if (xnf,ynf)!=pair:
        if xnf==ynf: need(a=="DELETE_JOIN","ignored normalization redundancy")
        else:
            f=V.orient(xnf,ynf)
            if f and not any(V.has_prim_ks(q,e["tool_eids"]) for q in f[:2]):
                alt=V.key(*f[:2])
                if alt!=k and alt in (set(pk[0])|set(pk[1])):need(a=="DELETE_EQUIVALENT","ignored existing equivalent")
                elif alt!=k and alt not in set().union(*pk):
                    from protomind_core.verifier import verify_open_equiv_db,VerifyStatus
                    sv,_=verify_open_equiv_db(V.J(f[0]),V.J(f[1]),db,max_steps=e["verify_max_steps"],max_depth=e["verify_max_depth"],max_ops=e["verify_max_ops"])
                    if sv is VerifyStatus.PROVED:need(a=="MODIFY","eligible verified modification suppressed")
    if a=="UNRESOLVED":
        ne=check_equational_entailment(*equation(k),[[V.J(q) for q in z] for z in r],[[V.J(q) for q in z] for z in b],
                lemma_db=db,max_nodes=e["phase2_max_nodes"],max_term_size=e["phase2_max_term_size"],fwd_rewrite_steps=e["max_rw_steps"],
                allow_expanding_steps=False,enable_countermodel=False)
        need(w=={"status":ne["status"]} and ne["status"]=="UNESTABLISHED_WITHIN_BUDGET","unresolved mislabeled");return None
    x,wx=V.replay(pair[0],w["left"],red,bal,forbid=k);y,wy=V.replay(pair[1],w["right"],red,bal,forbid=k)
    need(x is not None and y is not None,"invalid proof trace")
    if a in ("MODIFY","DELETE_EQUIVALENT"):
        f=V.orient(x,y);need(f is not None,"invalid rewritten orientation");new=V.key(*f[:2])
        if a=="MODIFY":
            ps=[k]+seq(V.key(V.T(d["rule_lhs"]),V.T(d["rule_rhs"])) for d in w["left"]+w["right"])
            need(w["verification"]=="PROVED" and new==kpair(w["new"]) and new not in set().union(*pk)
                 and list(map(kpair,w["parents"]))==seq(ps),"incorrect certified revision parents");return new
        need(new in (set(pk[0])|set(pk[1])) and w["other"]==new,"invalid equivalent witness");return None
    need(x==y,"invalid joinability/entailment witness")
    if a=="DELETE_JOIN":return None
    need(x==V.T(w["meeting"]) and len(w["left"])+len(w["right"])==w["steps"],"bad proof length")
    hits=e["hit_counts"].get(k,0)
    if a=="MAINTAIN_SHORTCUT":need(hits==w["hits"] and hits>0,"maintenance hit unearned");return None
    need(not hits,"ignored observed shortcut")
    exper=[tuple(map(V.T,q)) for q in e["experience"]];gset=set(exper)
    base={"==".join(p) for p in e["base_keys"]}
    def order(q):return V.size(q[0])+V.size(q[1]),V.size(q[0]),V.size(q[1]),int(V.key(*q) not in base),V.skey(q[0]),V.skey(q[1])
    if V.size(pair[0])>V.size(pair[1]):
        ordered=sorted(r+[pair],key=order);index=ordered.index(pair)
        if a=="MAINTAIN_EXPERIENCE":
            need(V.check_remove_witness(V.Coverage(ordered,exper,e["max_rw_steps"]),index,w["experience"],gset)=="ok","experience claim failed");return None
        need(not (V.naive_executable(ordered,exper,e["max_rw_steps"])-V.naive_executable([t for t in ordered if t!=pair],exper,e["max_rw_steps"])),"lost executable experience")
    need((a=="DELETE_SHORT" and w["steps"]<=e["short_entail_steps"]) or
         ((a=="DEACTIVATE" if i<2 else a=="MAINTAIN_DORMANT") and w["steps"]>e["short_entail_steps"]),"unearned substantive decision")
    return None

def review(t,prior,prior_hold,call,rev,cy,scope,tool_values,db,extractor,budget,enabled):
    context_evidence(t,cy,scope)
    need(t["enabled"] is enabled and t["visit_budget"]==budget and t["incoming_pending"]==prior["pending"],"wrong schedule or outstanding work")
    ex=[z for z in t["events"] if z["lane"]=="extract"];native,changes=native_events(call,rev)
    n=len(ex)+len(native);need(t["events"][:n]==ex+native and t["native_changes"]==changes,"joint event stream differs from native sources")
    extractor.step(scope["application_count"],cy["tool_eids"],ex)
    for z in ex+native:
        need(L.opens(equation(z["child"]),tool_values),"independent lambda proof failed")
    rows=deepcopy(prior["rows"])
    for z in ex+native:add(rows,z)
    need(rows==t["entry_rows"],"new or missing joint edge")
    pk=[[raw(l) for l in g] for g in t["first_output"]]; live=set().union(*pk)
    need([sorted(g) for g in pk]==audit_groups(rev,False),"post-native pool mismatch")
    roots=seq(k for _,x,y in changes for k in (x,y) if k is not None)
    held=prior_hold|set().union(*audit_groups(rev,True))
    need(set(t["held_pre"])==held and roots==t["roots"],"unwitnessed review trigger")
    domain=held|live|set(roots); reached=reach(rows,roots,domain,live) if enabled else []
    need(t["reached"]==reached,"unwitnessed or omitted component")
    queue=seq([k for k in prior["pending"] if k in live]+reached) if enabled else []
    need(t["first_queue"]==queue,"debt/entry queue mismatch")
    flags=Counter();examples=[];dirs=Counter();prior_hits=[]
    for trigger in roots:
        for ed in prior["rows"].values():
            if ed["child"] not in domain:continue
            members=set(ed["live_parents"])&domain
            if not members:continue
            if trigger==ed["child"]:pairs=[(p,"child_to_parent") for p in members]
            elif trigger in members:pairs=[(ed["child"],"parent_to_child")]+[(p,"co_parent") for p in members if p!=trigger]
            else:continue
            for target,d in pairs:
                if target!=trigger and target in reached and target not in prior["pending"]:
                    prior_hits.append([trigger,target,d,ed["child"],ed["parents"]])
    pending_un=set();stamps=deepcopy(prior["stamps"]);seen=set();epoch=0;pos=wp=0;hold=[];new_events=[];visited=set()
    while queue and pos<budget:
        k=queue.pop(0)
        if k not in live or (epoch,k) in seen:continue
        fingerprint=digest([pk,t["evidence"]]);seen.add((epoch,k))
        if stamps.get(k)==fingerprint:
            hold.append(k);pending_un.add(k);continue
        need(pos<len(t["visits"]),"queued live target not assessed")
        u=t["visits"][pos];pos+=1
        need(u["target"]==k and u["epoch"]==epoch and u["pool"] in range(4) and k in pk[u["pool"]] and u["context"]==fingerprint,"out-of-order/dead/wrong-context visit")
        a=u["action"];flags[a]+=1;visited.add(k)
        new=prove_decision(k,a,u["witness"],pk,t["evidence"],db)
        if a=="UNRESOLVED":pending_un.add(k);stamps[k]=fingerprint;continue
        pending_un.discard(k);stamps.pop(k,None)
        if not (a.startswith("DELETE") or a in ("MODIFY","DEACTIVATE")):continue
        i=u["pool"];pk[i].remove(k);targets=[k]
        if a=="MODIFY":
            need(L.opens(equation(new),tool_values),"modified law lambda proof failed")
            j=(2 if i>=2 else 0)+int(V.size(V.parse_key(new)[0])==V.size(V.parse_key(new)[1]));pk[j].append(new)
            z={"lane":"revision","source":"FOCUSED_MODIFY","child":new,"parents":[kpair(q) for q in u["witness"]["parents"]],"typed":{}}
            add(rows,z);new_events.append(z);targets.append(new)
        elif a=="DEACTIVATE":pk[i+2].append(k)
        bset={"==".join(x) for x in t["evidence"]["base_keys"]}
        def order(v):
            x,y=V.parse_key(v);return V.size(x)+V.size(y),V.size(x),V.size(y),int(v not in bset),V.skey(x),V.skey(y)
        for g in pk:g.sort(key=order)
        epoch+=1;live=set().union(*pk);domain.update(targets)
        wave=reach(rows,targets,domain,live)
        need(t["waves"][wp]=={"after":pos,"changed":targets,"eligible":wave},"invalid recursive reconsideration wave");wp+=1
        queue=seq(queue+wave)
    need(pos==len(t["visits"]) and wp==len(t["waves"]) and new_events==t["events"][n:] and hold==t["cached_unresolved"],"fabricated extra assessment or relationship")
    deferred=seq(x for x in queue if x in live and (epoch,x) not in seen)
    unresolved=sorted(pending_un&live) if enabled else []
    pending=seq(deferred+unresolved)
    need(sorted(deferred)==t["budget_deferred"] and unresolved==t["unresolved"] and pk==t["end_pool_keys"] and set(t["scope_domain"])==domain,"bad final state or hidden incomplete work")
    rows={i:{**e,"live_parents":[x for x in e["live_parents"] if x in live]} for i,e in rows.items()
          if e["child"] in live and (e["typed"] or set(e["live_parents"])&live)}
    terminal={"rows":rows,"pending":pending,"stamps":{k:stamps[k] for k in pending if k in stamps},"inputs":extractor.inputs}
    need(terminal==t["terminal"] and len(blob(terminal))==t["operational_bytes"],"retired/dangling references or sidecar corruption")
    direct=[q for q in prior_hits if q[1] in visited];dirs.update(d[2] for d in direct)
    return {"births":dict(Counter(z["lane"]+":"+z["source"] for z in t["events"])),"expand":len(call["events"]),"joint_expand":sum(len(set(z["parents"]))>=2 for z in native if z["lane"]=="expand"),
            "native_changes":len(changes),"actions":dict(flags),"eligible_from_changes":len(reached),"direct_prior_fresh":len(direct),"directions":dict(dirs),"examples":direct[:1],
            "waves":wp,"deferred":len(deferred),"unresolved":len(unresolved),"cached":len(hold),"operational_bytes":len(blob(terminal)),"row_bytes":len(blob(rows)),
            "pending_input_bytes":len(blob(extractor.inputs)),"edges":len(rows),"pending_candidates":len(extractor.inputs)},terminal,live

def arm_record(r,pr,plan,seed,name):
    start=plan["boundary"]+4 if pr else 4;end=plan["periods"] if pr else plan["boundary"]
    state_ok(r,plan,seed,name,start,end);exposure_ok(r,pr,None)
    ticks=set(str(k) for k in range(start,end+1,4))
    need(set(r["relations"])==ticks,"off-schedule/lost review")
    prior=pr["side_checkpoint"] if pr else {"rows":{},"pending":[],"stamps":{},"inputs":{}}
    need(r["setup"]["side_pre"]==digest(prior),"unmatched sidecar")
    if pr: need(r["begin"]==pr["state_digest"] and r["setup"]["pre"]==digest(pr["final_checkpoint"]),"unmatched fork")
    cp=r["final_checkpoint"];ext=Extract(cp,pr)
    prior_hold=set()
    pkeys=("active_red","active_bal","dormant_red","dormant_bal")
    if pr:prior_hold={raw(l) for k in pkeys for l in pr["final_checkpoint"]["online_theory"][k]}
    prev_groups=([[raw(l) for l in pr["final_checkpoint"]["online_theory"][k]] for k in pkeys] if pr else [[],[],[],[]])
    out={};mts={}
    for p in sorted(ticks,key=int):
        cy=r["audit"][p]["cycle"]; rev=r["audit"][p]["revision"];call=r["calls"][p]
        need(cy["period"]==int(p) and call["context"]["tools"]==cy["tool_eids"] and set(cy["carried_in_keys"]+cy["dormant_in_keys"])==prior_hold,"wrong chronological core scope")
        db=H.ledger_for(H.make_dag(cp,cy["tool_eids"]),cy["tool_eids"]);vs=L.tool_terms(cp,cy["tool_eids"])
        replay(call,f"{seed}/{name}/{p}/return",db)
        need(all(L.opens(equation(k),vs) for k in {kpair(q) for q in call["context"]["red"]+call["context"]["bal"]}),"unproved constructor premise")
        validate_revision(rev,cy,r["scopes"][p],db,AC["max_cands"])
        out[p],prior,prior_hold=review(r["relations"][p],prior,prior_hold,call,rev,cy,r["scopes"][p],vs,db,ext,plan["visits"],name=="relational")
        # Independent source-scope and ordered native gate transfer. No fresh proposal interface.
        ordinary=ext.ordinary;oldactive=set(prev_groups[0]+prev_groups[1]);dorm=set(prev_groups[2]+prev_groups[3]);base=set(ordinary[0]+ordinary[1])
        need(base==set(cy["base_keys"]) and dorm==set(cy["dormant_in_keys"]),"base/dormant scope changed")
        g={kpair([x["lhs"],x["rhs"]]):x for x in cy["base_gate"]}
        need(set(g)==base-oldactive and len(g)==len(cy["base_gate"]),"base gate omitted a candidate")
        red,bal=[[V.parse_key(k) for k in group] for group in prev_groups[:2]]
        experience=[tuple(map(V.T,p)) for p in cy["experience"]]; pool=V.Pool(red,bal,base,AC["rw_steps"])
        for k,x in g.items():
            ok,why=V.replay_gate_witness(*V.parse_key(k),x["class"],x["witness"],pool,dorm,AC,{"list":experience,"set":set(experience)})
            need(ok,"invalid native gate witness: "+str(why))
        accept=oldactive|{k for k,x in g.items() if x["class"] not in {"MEMBER","DORMANT_MEMBER","J","EQ","S"}}
        ordered=[[k for k in group if k in accept] for group in ordinary];heldset=set(ordered[0]+ordered[1])
        for i in range(2):
            for k in prev_groups[i]:
                if k not in heldset:ordered[i].append(k);heldset.add(k)
        need(ordered==[[kpair(q) for q in call["context"][n]] for n in ("red","bal")] and accept==set(cy["expansion_input_keys"]),"wrong actual ordered constructor transfer")
        prev_groups=r["relations"][p]["end_pool_keys"]
        need(set(cy["active_out_keys"]+cy["dormant_out_keys"])==prior_hold,"cycle inventory does not follow review")
        keys=[cp["id_key"][i] for i in cy["tool_eids"]]
        mts[p]=[{finite_key(equation(k),keys) for k in g} for g in (call["raw"],cy["active_out_keys"],cy["dormant_out_keys"])]
    need(prior==r["side_checkpoint"] and {raw(l) for k in pkeys for l in cp["online_theory"][k]}==prior_hold,"terminal sidecar/core mismatch")
    return out,mts

def assess(folder,cohort):
    plan=plan_for(cohort);result=[]
    for s in plan["seeds"]:
        pr,n,r=(load(folder/str(s)/(n+".json.gz")) for n in ("prefix","native","relational"))
        base,_=arm_record(pr,None,plan,s,"prefix")
        native,m=arm_record(n,pr,plan,s,"native");rel,h=arm_record(r,pr,plan,s,"relational")
        dif={p:[len(a^b) for a,b in zip(m[p],h[p])] for p in m}
        result.append({"seed":s,"prefix":base,"native":native,"relational":rel,"math_symmetric_diffs":dif,
             "matched_first_constructor":n["calls"][str(plan["boundary"]+4)]["context"]==r["calls"][str(plan["boundary"]+4)]["context"],
             "subsequent_native_children":[{"period":int(p),"child":z["child"],"parents":z["parents"]}
                  for p,t in r["relations"].items() for z in t["events"] if z["lane"]=="expand" and
                  set(z["parents"]) & {u["target"] for q,v in r["relations"].items() if int(q)<int(p) for u in v["visits"] if u["action"].startswith("MAINTAIN")}][:3]})
    need(all(v["matched_first_constructor"] for v in result),"unmatched first constructor")
    h1=[v["seed"] for v in result if any(k["direct_prior_fresh"] for k in v["relational"].values())]
    h2=[v["seed"] for v in result if any(any(x) for x in v["math_symmetric_diffs"].values())]
    return {"integrity":"PASSED","cohort":cohort,"lineages":result,"H1_seeds":h1,"H2_seeds":h2,
            "H1":"SUPPORTED" if len(h1)>=2 else "NOT_SUPPORTED","H2":"SUPPORTED" if len(h2)>=2 else "NOT_SUPPORTED"}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("cohort");p.add_argument("folder",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();c,w=process_time(),perf_counter();z=assess(a.folder,a.cohort)
    z["assessor"]={"cpu_s":process_time()-c,"wall_s":perf_counter()-w}
    with a.out.open("xb") as stream:stream.write(blob(z)+b"\n")
    print(z["integrity"],z["H1"],z["H1_seeds"],z["H2"],z["H2_seeds"],flush=True)

