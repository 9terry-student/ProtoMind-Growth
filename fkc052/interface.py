"""Use existing relationship synthesis as a source of native base proposals."""
import json

from fkc046.run import blob, elapsed
from fkc047.observe import digest
from fkc051.derive import direct, json_terms, matches_proof, reconcile, synthesize
from fkc051.run import entries, pack
from protomind_core.core import (_is_nonlinear, _leftmost_head, _orient_law, _psize, _strip_wall_clock,
                                pat_has_primitive_ks, pat_vars)
from protomind_core.verifier import VerifyStatus, verify_open_equiv_db, verify_sk_dag_nodes

TIERS=("tier2a_reducing_min","tier2b_balanced_min")
SOURCE="relation_lift"


def as_law(record,bank,tools):
    eq=record["pair"]
    proof=record["trace"]
    source=bank[record["source"]]
    if not matches_proof(source,eq,proof):
        raise ValueError("Candidate lacks an available relation witness")
    orientation=_orient_law(*json_terms(eq))
    if orientation is None or any(pat_has_primitive_ks(t,tools) for t in orientation[:2]):
        return None
    l,r,n=orientation
    a,b=_psize(l),_psize(r)
    if a<b:
        return None
    return {
        "lhs":l,"rhs":r,"nvars":n,"lhs_size":a,"rhs_size":b,
        "tier":"tier2a_reducing" if a>b else "tier2b_balanced",
        "source":SOURCE,"epistemic_class":"deductive_from_laws","status":VerifyStatus.PROVED.value,
        "weak_class":"weak_unresolved","all_vars_retained":pat_vars(l)==pat_vars(r),
        "is_nonlinear":_is_nonlinear(l),"var_headed_lhs":_leftmost_head(l) is None,
        "parent_laws":[json_terms(source)],
    }


def propose(core,period,budget):
    (bank,origins),exposure=elapsed(lambda:entries(core))
    tools=list(core.promoted_tool_eids)
    dag=core.export_minimal_dag(tools)
    (db,ref,inv,unr),proof_time=elapsed(lambda:verify_sk_dag_nodes(dag))
    if ref or inv or unr or any(e not in db for e in tools):
        raise ValueError("The available tool meanings are unverified")
    db=[db[e] for e in tools]
    (fresh,matching),direct_time=elapsed(lambda:direct(bank))
    relations,_=reconcile({},bank,fresh,period)
    def check(eq):
        status,_=verify_open_equiv_db(*json_terms(eq),db,max_steps=6000,max_depth=512,max_ops=500000)
        return status==VerifyStatus.PROVED
    (new,work),synthesis_time=elapsed(lambda:synthesize(bank,relations,budget,check))
    candidates={}
    for k,proposal in sorted(new.items()):
        law=as_law(proposal,bank,tools)
        if law is not None:
            candidates[k]=law
    return {"period":period,"tools":tools,"bank":bank,"origins":{k:sorted(v) for k,v in origins.items()},
            "relations":pack(relations),"acquired":new,"candidates":candidates,"match_work":matching,
            "work":work,"timing":{"bank":exposure,"tool_proof":proof_time,"direct":direct_time,
                                 "synthesis":synthesis_time}}


class Interface:
    def __init__(self,refresh,integrate,budget,sink):
        self.refresh=refresh
        self.integrate=integrate
        self.budget=budget
        self.sink=sink

    def __call__(self,core,endo,eres,period,audit_sink=None):
        if endo is not core._online_endo_state or eres["tool_eids"]!=list(core.promoted_tool_eids):
            raise ValueError("The proposal scope is not the live native refresh")
        checkpoint,snapshot_cost=elapsed(lambda:json.loads(blob(core.checkpoint())))
        pre=digest(_strip_wall_clock(checkpoint))
        proposals,build=elapsed(lambda:propose(core,period,self.budget))
        if pre!=core.state_digest():
            raise ValueError("Proposal construction mutated the native Core")
        out={**eres,**{k:list(eres[k]) for k in TIERS}}
        if self.integrate:
            for law in proposals["candidates"].values():
                out["tier2a_reducing_min" if law["rhs_size"]<law["lhs_size"] else "tier2b_balanced_min"].append(law)
        evidence=endo.to_dict()
        self.sink(period,{"pre_digest":pre,"pre_checkpoint":checkpoint,"snapshot_cost":snapshot_cost,
                          "integrated":self.integrate,"proposal":proposals,"build":build,
                          "ordinary":[[[l["lhs"],l["rhs"]] for l in eres[key]] for key in TIERS],
                          "submitted":sorted(proposals["candidates"]) if self.integrate else [],
                          "pre_theory":core.online_theory.operational_dict(),
                          "proved":evidence["proved"]})
        return self.refresh(core,endo,out,period,audit_sink=audit_sink)
