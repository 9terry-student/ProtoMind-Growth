"""One-way taps at native construction success. No matching, synthesis or archived inputs."""
from contextlib import contextmanager
from time import process_time_ns
import sys
from protomind_core.core import ProtoMindCore, PersistentEndoState, eq_key_str
from fkc046.run import blob
from hashlib import sha256

def key(law): return eq_key_str(law["lhs"],law["rhs"])
def digest(x): return sha256(blob(x)).hexdigest()
def pkey(p): return eq_key_str(*p)
def uniq(xs): return list(dict.fromkeys(xs))

class BirthMap(dict):
    """Observe only the first successful insertion; native cache updates are not new births."""
    def __init__(self, data, sink):
        super().__init__(data); self.sink=sink
    def __setitem__(self,k,row):
        new=k not in self
        super().__setitem__(k,row)
        if not new: return
        f=sys._getframe(1)
        if f.f_code is not PersistentEndoState.update.__code__:
            raise RuntimeError("unexpected endogenous success channel")
        l,r,_,src,_,w=row
        if src=="iter_lift":
            self.sink.__self__.inputs.pop(pkey([l,r]),None)
            pk=f.f_locals["pk"]
            if pk not in self: raise RuntimeError("iterative lift parent absent at construction")
            par=list(self[pk][:2])
            self.sink("extract",src,[l,r],[par],{})
        else:
            # These are native, capped evidence samples, not a claim of complete ground parentage.
            side=self.sink.__self__
            name=pkey([l,r]); roles=side.inputs.pop(name,None)
            if not roles: raise RuntimeError("missing live generator at successful proof")
            family=[r for r in roles if (r[0]=="plotkin_lgg")==(src=="plotkin_lgg")]
            if len(family)!=row[4] or roles[0][0]!=src: raise RuntimeError("threshold provenance differs from native counter")
            self.sink("extract",src,[l,r],[],{"generator":roles[0],"threshold_roles":family,
                          "witness_sample":list(w),"support":row[4]})

@contextmanager
def native_taps(sink, revise_sink):
    mon=sys.monitoring
    tag=3
    constructor,=(c for c in ProtoMindCore.expand_equational_knowledge.__code__.co_consts
                  if getattr(c,"co_name",None)=="_test_cand")
    revise=ProtoMindCore.revise_knowledge_state.__code__
    def receive(code,offset,result):
        if code is constructor and result:
            q=sys._getframe(1).f_locals
            if q["st"].value!="PROVED" or q["k"] not in q["raw_proved"]:
                raise RuntimeError("unproved expansion callback")
            extra=q["extra"]
            typed={k:extra[k] for k in ("parent_ground","parent_refuted","spec_tool_idx","parent_cond") if k in extra}
            sink("expand",q["src"],[q["ol"],q["or_"]],extra.get("parent_laws",[]),typed)
        elif code is reg and result is not None:
            started=process_time_ns()
            q=sys._getframe(1).f_locals
            if result not in q["self"].verified_cache:
                other=q["gk_partner"];g=q["gk"]
                if g is None: raise RuntimeError("missing native ground input")
                inputs=([other] if other is not None else [])+[g]
                sink.__self__.inputs.setdefault("==".join(result),[]).append([q["src"],["==".join(x) for x in inputs]])
            sink.__self__.reg_ns+=process_time_ns()-started
        elif code is discard:
            q=sys._getframe(1).f_locals
            sink.__self__.inputs.pop("==".join(q["k"]),None)
        elif code is revise:
            # Direct decision projection from this call, never parse scientific audit bytes.
            q=sys._getframe(1).f_locals
            for d in q["decision_log"]:
                a=d["action"]
                if a.startswith("DELETE_") or a=="DORMANT_DELETE_NOW_SHORT" or ("new_lhs" in d and a.startswith("MODIFY_")):
                    revise_sink(a,[d["orig_lhs"],d["orig_rhs"]],
                                [d["new_lhs"],d["new_rhs"]] if "new_lhs" in d else None,
                                d.get("revision_parents",[]))
    reg=PersistentEndoState._reg_cand.__code__
    discard=PersistentEndoState._drop_cand_payload.__code__
    update=PersistentEndoState.update.__code__
    def begin(code,offset):
        obj=sys._getframe(1).f_locals["self"]
        if not isinstance(obj.proved,BirthMap): obj.proved=BirthMap(obj.proved,sink)
    mon.use_tool_id(tag,"FKC053 endogenous success and change")
    try:
        mon.register_callback(tag,mon.events.PY_START,begin)
        mon.set_local_events(tag,update,mon.events.PY_START)
        mon.register_callback(tag,mon.events.PY_RETURN,receive)
        for c in (constructor,revise,reg,discard): mon.set_local_events(tag,c,mon.events.PY_RETURN)
        yield
    finally:
        for c in (constructor,revise,reg,discard): mon.set_local_events(tag,c,0)
        mon.set_local_events(tag,update,0);mon.register_callback(tag,mon.events.PY_START,None)
        mon.register_callback(tag,mon.events.PY_RETURN,None); mon.free_tool_id(tag)

class Live:
    def __init__(self,core,prior=None):
        self.core=core
        self.rows=dict((prior or {}).get("rows",{}))
        self.inputs={k:[r for r in v] for k,v in (prior or {}).get("inputs",{}).items()}
        self.pending=list((prior or {}).get("pending",[]))
        self.stamps=dict((prior or {}).get("stamps",{}))
        self.raw=[]; self.changes=[]; self.ns=0;self.reg_ns=0
        self.sink_s=0
    def checkpoint(self):
        return {"rows":self.rows.copy(),"pending":list(self.pending),"stamps":dict(self.stamps),"inputs":{k:list(v) for k,v in self.inputs.items()}}
    def birth(self,lane,source,child,parents,typed):
        start=process_time_ns()
        child=pkey(child)
        ordered=[pkey(x) for x in parents]
        # A source pattern can participate twice; preserve role and order in the identity.
        identity=digest([lane,source,child,ordered,typed])
        if ordered or typed:
            self.rows[identity]={"child":child,"parents":ordered,"source":source,
                                 "live_parents":uniq(ordered),"typed":typed,"lane":lane}
        self.ns+=process_time_ns()-start
        self.raw.append({"lane":lane,"source":source,"child":child,"parents":ordered,"typed":typed})
    def change(self,a,old,new,parents):
        self.changes.append([a,pkey(old),pkey(new) if new else None])
        if new is not None: self.birth("revision",a,new,parents,{})
    def compact(self,live):
        # No unbounded archive or dangling operational links. Absent identifiers remain facts,
        # not dereferenceable premises. Do not silently restore a lost executable link.
        prior=self.rows
        ext=self.core._online_endo_state
        self.inputs={k:v for k,v in self.inputs.items() if tuple(k.split("==")) in ext.cand_eq and tuple(k.split("==")) not in ext.verified_cache}
        self.rows={k:{**e,"live_parents":[p for p in e["live_parents"] if p in live]}
                   for k,e in prior.items() if e["child"] in live and (e["typed"] or any(p in live for p in e["live_parents"]))}
        self.pending=[x for x in self.pending if x in live]
        self.stamps={k:v for k,v in self.stamps.items() if k in self.pending}

def component(rows,triggers,live):
    """Incidence traversal, not pairwise implication; allow indirect and co-premise paths."""
    from collections import defaultdict,deque
    rev=defaultdict(list)
    for i,e in rows.items():
        for x in set([e["child"]]+e["live_parents"]): rev[x].append(i)
    found=set(triggers); seen=set(); q=deque(sorted(found))
    while q:
        x=q.popleft()
        for i in rev[x]:
            if i in seen: continue
            seen.add(i); e=rows[i]
            for y in [e["child"]]+e["live_parents"]:
                if y not in found: found.add(y);q.append(y)
    # A modified representation may itself be live. Other changed items may also be
    # one another's peers; exclude only isolated triggers, not jointly touched peers.
    return sorted(y for y in found if y in live and any(i in seen for i in rev[y]))


def operational_view(rows,domain):
    """Only a known explicit construction/revision-boundary representation can be a traversal interior."""
    return {i:{**e,"live_parents":[x for x in e["live_parents"] if x in domain]}
            for i,e in rows.items() if e["child"] in domain and any(x in domain for x in e["live_parents"])}
