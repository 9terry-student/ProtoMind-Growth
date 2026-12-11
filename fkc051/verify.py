"""Independent proof, source, history and matched-arm verification."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter, process_time

from fkc045 import verify as V
from fkc046 import verify as H
from fkc046.run import blob
from fkc047.observe import digest
from fkc047.provenance import replay
from fkc047.run import load
from fkc047.verify import AC, merge_proof_stats
from fkc048.assess import verify_equation
from fkc049.verify import audit_groups, exposure_ok, groups, state_ok, validate_revision
from .run import plan_for


def need(b,why):
    H.require(b,why)


def parse(p):
    return tuple(map(V.T,p))


def canon(p):
    return H.canonical(*parse(p))


def checked_step(source,t,step):
    path,direction,values=step
    need(type(direction) is int and direction in (0,1) and all(type(i) is int and i in (0,1) for i in path),
         "invalid proof orientation or path")
    variables=[i for i,v in values]
    a,b=(source,source[::-1])[direction]
    need(all(type(i) is int for i in variables) and len(variables)==len(set(variables))
         and set(variables)==V.tvars(a)|V.tvars(b),"unbound or duplicate substitution")
    e={i:V.T(v) for i,v in values}
    s=V.get_at(t,path)
    need(s is not None and s==V.subst(a,e),"proof step does not match its named sole axiom")
    return V.put_at(t,path,V.subst(b,e))


def replay_unary(source,target,tape):
    src=parse(source)
    left,right=parse(target)
    start=left
    for step in tape:
        start=checked_step(src,start,step)
    need(start==right and left!=right,"unary implication does not reach target")


def instantiate(pattern,target,assignment):
    a,b=parse(pattern),parse(target)
    flip,values=assignment
    keys=[i for i,t in values]
    need(type(flip) is int and flip in (0,1) and len(keys)==len(set(keys)) and
         set(keys)==V.tvars(a[0])|V.tvars(a[1]),"invalid generalization instance")
    subst={i:V.T(t) for i,t in values}
    need(tuple(V.subst(t,subst) for t in a)==(b,b[::-1])[flip],"inconsistent shared generalization substitution")


def can_instance(a,b):
    left,right=parse(a),parse(b)
    for sides in (right,right[::-1]):
        e={}
        if V.match(left[0],sides[0],e) and V.match(left[1],sides[1],e):
            return True
    return False


def head(term):
    n=0
    while V.is_app(term):
        n+=1
        term=term[0]
    return (n,term) if type(term) is int else None


def paths(t,p=()):
    yield p,t
    if V.is_app(t):
        yield from paths(t[0],p+(0,))
        yield from paths(t[1],p+(1,))


def direct_pairs(bank):
    """Independent complete enumeration of endpoint pairs, not proof tie choices."""
    categories=defaultdict(list)
    for k,eq in bank.items():
        l,r=parse(eq)
        for a,b in ((l,r),(r,l)):
            if V.tvars(b)<=V.tvars(a):
                categories[head(a)].append((k,a,b))
    cache={}
    def rewritten(term):
        if term not in cache:
            yields=set()
            for path,sub in paths(term):
                k=head(sub)
                for source,left,right in categories[k]+(categories[None] if k is not None else []):
                    e={}
                    if V.match(left,sub,e):
                        final=V.put_at(term,path,V.subst(right,e))
                        if final!=term:
                            yields.add((source,final))
            cache[term]=yields
        return cache[term]
    out=set()
    for target,pair in bank.items():
        l,r=parse(pair)
        left,right=rewritten(l),rewritten(r)
        out.update((k,target) for k,t in left&right if k!=target)
        out.update((k,target) for k,t in left if t==r and k!=target)
        out.update((k,target) for k,t in right if t==l and k!=target)
    return out


def tape_map(rows):
    results={(a,b):r for a,b,r in rows}
    need(len(rows)==len(results),"duplicate implication certificate")
    return results


def kernel(tape):
    return tuple((tuple(path),direction,tuple(i for i,v in values)) for path,direction,values in tape)


def prior_map(cp,previous):
    origins=defaultdict(set)
    theory=cp["online_theory"]
    groups_=[("active",theory["active_red"]+theory["active_bal"]),
             ("dormant",theory["dormant_red"]+theory["dormant_bal"])]
    for tag,rr in groups_:
        for law in rr:
            origins[canon((law["lhs"],law["rhs"]))].add(tag)
    for l,r,*_ in cp["online_endo_state"]["proved"]:
        origins[canon((l,r))].add("endogenous")
    learned={}
    for k,r in sorted(previous.items(),key=lambda e:(e[1]["birth"],e[0])):
        if r["source"] in origins and k not in origins:
            origins[k].add("constructed")
            learned[k]=r
    return {k:sorted(v) for k,v in origins.items()},learned


def projects(trace, parent, assignment):
    flip,values=assignment
    env={i:V.T(t) for i,t in values}
    if flip:
        trace=[(path,1-d,e) for path,d,e in trace[::-1]]
    if kernel(trace)!=kernel(parent):
        return False
    for (_,_,general),(_,_,specific) in zip(trace,parent,strict=True):
        for (_,g),(_,v) in zip(general,specific,strict=True):
            if not V.match(V.T(g),V.T(v),env):
                return False
    return True


def audit_acquired(entries,bank,relations,period,db):
    for key,e in entries.items():
        target=e["pair"]
        source=e["source"]
        need(key==canon(target) and key not in bank and source in bank and source!=key,
             "acquired form was already supplied or lacks an operational source")
        a,b=e["parents"]
        need(a[0]!=b[0] and (source,a[0]) in relations and (source,b[0]) in relations,
             "acquisition parents not present in this arm")
        tapes=[relations[(source,c[0])] for c in (a,b)]
        need(all(ref["period"]==c[1]<=period for ref,c in zip(tapes,(a,b),strict=True))
             and e["parent_proofs"]==[digest(ref["trace"]) for ref in tapes],
             "stale or cross-arm acquisition witness")
        basis=kernel(tapes[0]["trace"])
        flipped=tuple((p,1-d,v) for p,d,v in basis[::-1])
        need(basis==kernel(tapes[1]["trace"]) and kernel(e["trace"]) in (basis,flipped),
             "disconnected proof structure")
        for c,witness,t in zip((a,b),e["instances"],tapes,strict=True):
            instantiate(target,bank[c[0]],witness)
            need(not can_instance(bank[c[0]],target),"non-strict generalization")
            need(projects(e["trace"],t["trace"],witness),"generalized proof does not project to parent proof")
        replay_unary(bank[source],target,e["trace"])
        verify_equation(target,db)


def pair_work(tapes):
    kinds=Counter((a,kernel(r["trace"])) for (a,b),r in tapes.items())
    return sum(n*(n-1)//2 for n in kinds.values())


def ancestry_add(edges,call,rev):
    for x in call["raw"].values():
        child=canon((x["lhs"],x["rhs"]))
        for p in x["parent_laws"]:
            edges[canon(p)].add(child)
    for e in rev["decision_log"]:
        if e["action"].startswith("MODIFY_"):
            target=canon((e["new_lhs"],e["new_rhs"]))
            for pair in e["revision_parents"]:
                edges[canon(pair)].add(target)


def outside_ancestry(pairs,edges):
    reach={}
    def descendants(k):
        if k not in reach:
            seen={k}
            stack=[k]
            while stack:
                unknown=edges.get(stack.pop(),set())-seen
                seen.update(unknown)
                stack.extend(unknown)
            reach[k]=seen
            return seen
        return reach[k]
    return {(a,b) for a,b in pairs if b not in descendants(a) and a not in descendants(b)}


def native_period(n,p,cp,prior_native,seed):
    k=str(p)
    call,cy,rev=n["calls"][k],n["audit"][k]["cycle"],n["audit"][k]["revision"]
    scope=n["scopes"][k]
    tools=cy["tool_eids"]
    need(call["context"]["tools"]==tools==cp["online_theory"]["teids"],"tool source is stale")
    db=H.ledger_for(H.make_dag(cp,tools),tools)
    kwargs=call["context"]["kwargs"]
    direct=[r for r in cy["experience"] if isinstance(r[0],list) and all(type(v) is int for v in [*r[0],r[1]])]
    previous=prior_native["final_checkpoint"]["online_theory"] if prior_native else None
    processed=set(previous["processed_keys"]) if previous else set()
    need(kwargs["ground_eqs"]==direct and kwargs["admission_gate_cfg"]["experience"]==cy["experience"]
         and sorted("==".join(x) for x in kwargs["admission_gate_cfg"]["base_keys"])==cy["base_keys"]
         and {H.raw_key(*x) for x in call["context"]["red"]+call["context"]["bal"]}==set(cy["expansion_input_keys"])
         and {"==".join(x) for x in kwargs["delta_processed_keys"]}==processed,
         "native premise context differs")
    reports=replay(call,f"{seed}/native/{p}/return",db)
    dormant=groups([previous["dormant_red"],previous["dormant_bal"]]) if previous else [[],[]]
    need(audit_groups(rev,True)[2:]==dormant and
         sorted(audit_groups(rev,True)[0]+audit_groups(rev,True)[1])==cy["revision_input_keys"] and
         sorted(H.raw_key(r["lhs"],r["rhs"]) for r in cy["expansion"]["new_min"])==sorted(call["minimal"]),
         "invalid native revision inputs")
    validate_revision(rev,cy,scope,db,AC["max_cands"])
    state=cp["online_theory"]
    need(audit_groups(rev,False)==groups([state[a] for a in ("active_red","active_bal","dormant_red","dormant_bal")])
         and set(state["examined_keys"])==set(cy["examined_keys_out"])
         and set(state["processed_keys"])==set(cy["processed_keys_out"]),
         "failed native final adoption")
    return db,reports,call,rev


def lineage(raw,plan,seed):
    before,before_native={},None
    used,known=set(),set()
    edges=defaultdict(set)
    proof, readouts=Counter(),{}
    for p in range(4,plan["periods"]+1,4):
        record=load(raw/str(seed)/f"P{p:02}.json.gz")
        n,rel=record["native"],record["relationship"]
        cp=n["final_checkpoint"]
        state_ok(n,plan,seed,"native",4,p)
        exposure_ok(n,None,None)
        if before_native:
            prior_cp=before_native["final_checkpoint"]
            want=prior_cp["online_theory"]["teids"]
            need(cp["online_theory"]["teids"][:len(want)]==want and
                 cp["id_key"][:len(prior_cp["id_key"])]==prior_cp["id_key"],"changed atom meaning")
            for name in ("calls","audit","scopes"):
                need(all(v==n[name][k] for k,v in before_native[name].items()),"native prefix evidence changed")
        need(rel["period"]==p and rel["tools"]==cp["online_theory"]["teids"],"mixed relation period or tools")
        db,work,call,rev=native_period(n,p,cp,before_native,seed)
        merge_proof_stats(proof,work)
        ancestry_add(edges,call,rev)
        origins, learned=prior_map(cp,before.get("end_learned",{}))
        bank=rel["bank"]
        need(origins==rel["origins"] and set(origins)==set(bank),"unavailable antecedent or target equation")
        for k,eq in bank.items():
            need(canon(eq)==k and eq==[V.J(t) for t in V.parse_key(k)],"noncanonical equation binding")
            if k not in used:
                verify_equation(eq,db)
                used.add(k)
        cold=tape_map(rel["direct"])
        live=tape_map(rel["retained_in"])
        prior=tape_map(before.get("end_relations",[]))
        need(set(cold)==direct_pairs(bank),"incorrect complete direct endpoint set")
        expected={q:r for q,r in prior.items() if set(q)<=bank.keys()}
        retired=len(prior)-len(expected)
        reused_direct=0
        for q,t in cold.items():
            need(t["period"]==p and 1<=len(t["trace"])<=2,"invalid cold proof generation")
            replay_unary(bank[q[0]],bank[q[1]],t["trace"])
            if q not in expected or len(t["trace"])<len(expected[q]["trace"]):
                expected[q]=t
            else:
                reused_direct+=1
        need(rel["maintenance"]=={"retired":retired,"reused_direct":reused_direct,
                                 "retained":sum(t["period"]<p for t in expected.values())},
             "incorrect proof retention account")
        need(live==expected,"retention used missing or stale proof")
        live_new,cold_new=rel["acquired"],rel["cold_acquired"]
        audit_acquired(live_new,bank,live,p,db)
        audit_acquired(cold_new,bank,cold,p,db)
        for label,R in (("retained",live),("cold",cold)):
            w=rel["work"][label]
            possible=pair_work(R)
            need(w["possible"]==possible and w["attempts"]==min(possible,plan["pair_budget"])
                 and w["deferred"]==possible-w["attempts"],"incorrect or omitted work ledger")
        learned.update({k:{"source":e["source"],"birth":p,"pair":e["pair"]} for k,e in live_new.items()})
        live.update({(e["source"],k):{"trace":e["trace"],"period":p} for k,e in live_new.items()})
        need(live==tape_map(rel["end_relations"]) and learned==rel["end_learned"],"operational store differs")
        need(rel["relation_bytes"]==len(blob([rel["end_relations"],learned])) and
             rel["ended_laws"]==sorted(set(before.get("end_learned",{}))-learned.keys()),
             "state bytes or retired-law account differs")
        outside=outside_ancestry(cold.keys(),edges)
        native_now={canon((d["lhs"],d["rhs"])) for d in call["raw"].values()}
        native_now.update(canon(row) for name in ("red","bal") for row in call["context"][name])
        native_now.update(canon(row) for name in ("input_sr","input_bal","input_dorm_sr","input_dorm_bal")
                          for row in rev[name])
        native_now.update(canon((e["new_lhs"],e["new_rhs"])) for e in rev["decision_log"]
                          if e["action"].startswith("MODIFY_"))
        newkey=[k for k in live_new if k not in known and k not in native_now]
        prior_parent=[k for k in newkey if any(t<p for _,t in live_new[k]["parents"])]
        earlier=before.get("end_learned",{})
        endogenous_child=[k for k in newkey if any(q in earlier for q,_ in live_new[k]["parents"])]
        readouts[str(p)]={"bank":len(bank),"direct":len(cold),"outside_ancestry":len(outside),
                         "outside_example":sorted(outside)[:2],"new":sorted(newkey),"past_relation_parent":sorted(prior_parent),
                         "constructed_law_parent":sorted(endogenous_child),
                         "beyond_source_instance":sorted(k for k in newkey if
                             not can_instance(bank[live_new[k]["source"]],live_new[k]["pair"])),
                         "exclusive":[sorted(live_new.keys()-cold_new.keys()),sorted(cold_new.keys()-live_new.keys())],
                         "live_only_relation":len(expected.keys()-cold.keys()),
                         "different_proof":sum(expected[k]["trace"]!=r["trace"] for k,r in cold.items()),
                         "proof_bytes":rel["relation_bytes"],"retired":rel["maintenance"]["retired"],
                         "ended_laws":len(rel["ended_laws"]),"native_state_bytes":n["sizes"][str(p)]["bytes"],
                         "work":rel["work"],"direct_work":rel["direct_work"],"cost":rel["cost"]}
        known.update(bank, native_now)
        known.update(live_new)
        before,before_native=rel,n
    return {"seed":seed,"native_replay":dict(proof),"unique_bank_reproofs":len(used),"refreshes":readouts}


def verdicts(rows,plan):
    link=sorted(r["seed"] for r in rows if any(v["outside_ancestry"] for v in r["refreshes"].values()))
    later=sorted(r["seed"] for r in rows if any(v["past_relation_parent"] for v in r["refreshes"].values()))
    return {name:{"seeds":ids,"verdict":"SUPPORTED" if len(ids)>=plan["minimum_lineages"] else "NOT_SUPPORTED"}
            for name,ids in (("H1_cross_history_implication",link),("H2_prior_relationship_construction",later))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort",choices=("pilot","confirmatory"))
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plan=plan_for(a.cohort)
    results=[]
    cpu,wall=process_time(),perf_counter()
    for seed in plan["seeds"]:
        row=lineage(a.raw,plan,seed)
        results.append(row)
        print(seed,[(p,r["outside_ancestry"],len(r["new"]),len(r["past_relation_parent"]),list(map(len,r["exclusive"])))
                    for p,r in row["refreshes"].items()],flush=True)
    payload={"integrity":"PASSED","cohort":a.cohort,"lineages":results,
             "registered":verdicts(results,plan) if a.cohort=="confirmatory" else {},
             "timing":{"cpu_s":process_time()-cpu,"wall_s":perf_counter()-wall}}
    with a.out.open("xb") as stream:
        stream.write(blob(payload)+b"\n")


if __name__=="__main__":
    main()
