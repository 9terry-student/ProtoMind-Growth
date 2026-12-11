"""A fixed-schedule supplement to native ERE. Relation type never selects an action."""
from collections import deque
from time import process_time_ns
from fkc046.run import elapsed,blob
from fkc049.intervention import state_pools
from protomind_core import core as C
from protomind_core.verifier import VerifyStatus,verify_open_equiv_db,verify_sk_dag_nodes
from .live import key,pkey,digest,component,uniq,operational_view

def pop(pools): return {key(r):(i,r) for i,g in enumerate(pools) for r in g}
def pair(r): return [r["lhs"],r["rhs"]]
def classify(k,pools,kw,db,costs=None):
    """Only the target is mutable. All current active laws except self are evidence.
    Dormancy and hyperedge position do not remove any of the three choices."""
    def timed(name,f):
        value,cost=elapsed(f)
        if costs is not None: costs[name]=cost
        return value
    m=pop(pools); i,r=m[k]; old=pair(r)
    sr=[pair(v) for v in pools[0] if key(v)!=k]; bal=[pair(v) for v in pools[1] if key(v)!=k]
    a,b=old; n=kw["max_rw_steps"]
    # Same bounded native normalisation and certification as the existing decision procedure.
    (an,at),(bn,bt)=timed("normalize",lambda:(C.rewrite_with_trace(a,sr,max_steps=n),C.rewrite_with_trace(b,sr,max_steps=n)))
    left=C._embed_rewrite_steps(a,at,sr);right=C._embed_rewrite_steps(b,bt,sr)
    proof={"left":left,"right":right}
    if at or bt:
        if an==bn: return "DELETE_JOIN",None,proof
        o=C._orient_law(an,bn)
        if o and not any(C.pat_has_primitive_ks(q,kw["tool_eids"]) for q in o[:2]) and pkey(o[:2])!=k:
            if pkey(o[:2]) in m and m[pkey(o[:2])][0]<2: return "DELETE_EQUIVALENT",None,{**proof,"other":pkey(o[:2])}
            st,reason=timed("modified_proof",lambda:verify_open_equiv_db(*o[:2],db,max_steps=kw["verify_max_steps"],
                    max_depth=kw["verify_max_depth"],max_ops=kw["verify_max_ops"]))
            if st is VerifyStatus.PROVED and pkey(o[:2]) not in m:
                l,h,nv=o; parents=[old]; named={k}
                for step in left+right:
                    p=[step["rule_lhs"],step["rule_rhs"]]
                    if pkey(p) not in named: named.add(pkey(p));parents.append(p)
                ls,rs=C._psize(l),C._psize(h)
                nr={**r,"lhs":l,"rhs":h,"nvars":nv,"lhs_size":ls,"rhs_size":rs,"revised":True,
                    "tier":"unified_reducing" if ls>rs else "unified_balanced","status":st.value,
                    "revision_parents":parents,"parent_laws":parents,"all_vars_retained":C.pat_vars(l)==C.pat_vars(h),
                    "is_nonlinear":C._is_nonlinear(l),"var_headed_lhs":C._leftmost_head(l) is None}
                return "MODIFY",nr,{**proof,"new":pair(nr),"parents":parents,"verification":st.value}
    en=timed("entailment",lambda:C.check_equational_entailment(a,b,sr,bal,lemma_db=db,max_nodes=kw["phase2_max_nodes"],
             max_term_size=kw["phase2_max_term_size"],fwd_rewrite_steps=n,allow_expanding_steps=False,
             enable_countermodel=False))
    if en["status"]!="ENTAILED_VERIFIED": return "UNRESOLVED",None,{"status":en["status"]}
    left=C._embed_entail_steps(en["left_steps"],sr+bal);right=C._embed_entail_steps(en["right_steps"],sr+bal)
    w={"left":left,"right":right,"meeting":en["meeting_term"],"steps":len(left)+len(right)}
    hits=kw["hit_counts"].get(k,0)
    if hits: return "MAINTAIN_SHORTCUT",None,{**w,"hits":hits}
    if r["lhs_size"]>r["rhs_size"]:
        others=[v for v in pools[0] if key(v)!=k]
        ordered=sorted(others+[r],key=lambda d:C._revision_law_sort_key(d,kw["base_keys"]))
        slot=next(j for j,e in enumerate(ordered) if key(e)==k)
        wit=timed("coverage",lambda:C._ExperienceCoverage([pair(d) for d in ordered],kw["experience"],n).contributes_remove(slot))
        if wit is not None: return "MAINTAIN_EXPERIENCE",None,{**w,"experience":wit}
    if w["steps"]<=kw["short_entail_steps"]: return "DELETE_SHORT",None,w
    # Preserve native long-proof dormancy; for active holders, operational access is a change.
    return ("DEACTIVATE" if i<2 else "MAINTAIN_DORMANT"),None,w

class Scheduled:
    def __init__(self,core,original,side,enabled,plan,sink):
        self.core,self.rev,self.side,self.enabled,self.plan,self.sink=core,original,side,enabled,plan,sink
    def __call__(self,sr,bal,**kw):
        from fkc047.observe import serial
        p=self.core.completed_periods+1
        if p%self.plan["review_stride"]: raise RuntimeError("off-schedule revision")
        side=self.side
        before=side.checkpoint()
        (state,audit,ledger),native=elapsed(lambda:self.rev(sr,bal,**kw))
        pools=state_pools(state); starting=[g.copy() for g in pools]
        m=pop(pools); orig=set(m); norm_changes=side.changes.copy()
        # Changes are local native MODIFY/DELETE actions, not admissions, age, or relation direction.
        roots=uniq(y for (_,x,z) in norm_changes for y in [x,z] if y is not None)
        started=process_time_ns()
        held_pre={key(r) for g in (self.core.online_theory.active_red,self.core.online_theory.active_bal,sr,bal,kw["dormant_sr"],kw["dormant_bal"]) for r in g}
        domain=held_pre|set(m)|set(roots)
        view=operational_view(side.rows,domain)
        reached=component(view,roots,m) if self.enabled and roots else []
        traversal_ns=process_time_ns()-started
        q=deque(uniq([k for k in side.pending if k in m]+reached)) if self.enabled else deque()
        queued=set(q); first_queue=list(q); waves=[]; visits=[]; spent=0; ctx=0; seen=set(); db=None; unresolved=set()
        start_rows=side.rows.copy(); prep_time=None
        cached=[];stamp=None; stamp_ns=0
        evidence={n:serial(v) for n,v in kw.items() if n not in {"examined_keys","phase2_max_cands","dormant_sr","dormant_bal"}}
        def stamp_now():
            return digest([[[key(l) for l in g] for g in pools],evidence])
        while q and spent<self.plan["visits"]:
            k=q.popleft();queued.discard(k)
            if k not in m or (ctx,k) in seen: continue
            if stamp is None:
                t0=process_time_ns();stamp=stamp_now();stamp_ns+=process_time_ns()-t0
            if side.stamps.get(k)==stamp:
                cached.append(k);unresolved.add(k);seen.add((ctx,k));continue
            if db is None:
                def make_db():
                    tools=kw["tool_eids"]
                    all_db,ref,bad,unknown=verify_sk_dag_nodes(self.core.export_minimal_dag(tools))
                    if ref or bad or unknown or any(x not in all_db for x in tools): raise RuntimeError("unverified tools")
                    return [all_db[x] for x in tools]
                db,prep_time=elapsed(make_db)
            seen.add((ctx,k));spent+=1
            work={}
            (a,new,w),t=elapsed(lambda:classify(k,pools,kw,db,work))
            i,r=m[k]; rec={"target":k,"pool":i,"epoch":ctx,"action":a,"witness":w,"cost":t,"operations":work,"context":stamp}
            visits.append(rec)
            if a=="UNRESOLVED": unresolved.add(k);side.stamps[k]=stamp;continue
            unresolved.discard(k);side.stamps.pop(k,None)
            if not (a.startswith("DELETE") or a in ("MODIFY","DEACTIVATE")): continue
            pools[i].remove(r)
            targets=[k]
            if a=="MODIFY":
                j=(2 if i>=2 else 0)+int(new["lhs_size"]==new["rhs_size"])
                pools[j].append(new);targets.append(key(new));side.birth("revision","FOCUSED_MODIFY",pair(new),new["revision_parents"],{})
            elif a=="DEACTIVATE": pools[i+2].append(r)
            for g in pools: g.sort(key=lambda l:C._revision_law_sort_key(l,kw["base_keys"]))
            ctx+=1;stamp=None;m=pop(pools);domain.update(targets)
            # Old links remain inspectable for this review; newly verified replacements add their own joint receipt.
            t0=process_time_ns(); found=component(operational_view(side.rows,domain),targets,m);traversal_ns+=process_time_ns()-t0
            waves.append({"after":spent,"changed":targets,"eligible":found})
            for y in found:
                if y not in queued: q.append(y);queued.add(y)
        side.pending=uniq(x for x in q if x in m and (ctx,x) not in seen)
        # Unresolved is retained separately from budget debt. Retry it with the next native review's
        # evidence; do not repeatedly revisit an unchanged context within a review.
        unresolved=sorted(unresolved&m.keys()) if self.enabled else []
        side.pending=uniq(side.pending+unresolved)
        if self.enabled:
            state["examined_keys"]=sorted(set(state["examined_keys"])&m.keys()-set(first_queue)-set(side.pending))
        t0=process_time_ns();side.compact(set(m));maintenance_ns=process_time_ns()-t0
        end=side.checkpoint()
        self.sink(p,{"first_queue":first_queue,"scope_domain":sorted(domain),"held_pre":sorted(held_pre),"cached_unresolved":cached,"stamp_cpu_ns":stamp_ns,"evidence":evidence,"incoming_pending":before["pending"],"entry_rows":start_rows,
                     "first_output":starting,"native_changes":norm_changes,"roots":roots,"reached":reached,
                     "events":side.raw.copy(),"visits":visits,"waves":waves,"terminal":end,
                     "budget_deferred":sorted(x for x in q if x in m and (ctx,x) not in seen),
                     "unresolved":unresolved,"enabled":self.enabled,"formation_cpu_ns":side.ns,"registration_capture_cpu_ns":side.reg_ns,
                     "traversal_cpu_ns":traversal_ns,"maintenance_cpu_ns":maintenance_ns,"tool_proof":prep_time,
                     "native_revision":native,"operational_bytes":len(blob(end)),
                     "peak_transient_row_bytes":len(blob(start_rows)),"original_pool_count":len(orig),
                     "visit_budget":self.plan["visits"],"end_pool_keys":[[key(r) for r in g] for g in pools]})
        side.changes.clear();side.raw.clear();side.ns=0;side.reg_ns=0
        return state,audit,ledger

