"""Independent reconstruction of live action, historical roles and callback-free conformance."""
from collections import Counter,defaultdict
from hashlib import sha256
from fkc046.run import config, blob
from fkc047.observe import digest
from fkc053.verify import need,raw
from fkc054 import verify as V
from fkc055.coverage import rebind
from protomind_core.core import _strip_wall_clock
from .operational import ProtoMindCore as Isolated


def stable(state):
    return _strip_wall_clock({**{k:v for k,v in state.items() if k!="joint_review"},"core_version":"1.9.0"})


def replay(p,s,mode,doc,expected):
    cp,tape=doc["cp"],doc["trace"]
    arm="native" if mode=="observed" else "relational"
    identity={"cohort":p["cohort"],"seed":s,"plan_digest":digest(p)}
    fin=cp["final_checkpoint"]
    need(doc["mode"]==tape["engine"]==mode and cp["identity"]==identity and fin["config"]==config(p,s,"ERE").to_dict()
         and cp["arm"]==arm and cp["start_period"]==0 and cp["end_period"]==p["periods"]
         and digest(cp["side_checkpoint"])==cp["side_digest"] and cp["state_digest"]==tape["state_digest"] and
         cp["state_digest"]==doc["snapshots"][str(p["periods"])] and doc["quotas"]==expected,"identity or boundary")
    check=V.check
    if mode=="Q":
        visited=[]
        def custom(t,prior,hold,exam,call,rev,cy,scope,db,values,extractor,name,budget):
            time=cy["period"]
            def rank(edges,roots,domain,live):
                if not roots:return []
                rows=[]
                for k in live:
                    prefix=(str(s)+"/"+str(time)+"/"+k).encode("utf8")
                    rows.append((sha256(prefix).hexdigest(),k))
                return [k for _,k in sorted(rows)]
            bound=expected[str(time)]
            need(0<=bound<=budget and len(t["visits"])<=bound,"unmatched spending cap")
            visited.append(time)
            return rebind(V.replay_policy,vertex_closure=rank)(t,prior,hold,exam,call,rev,cy,
                                                            scope,db,values,extractor,name,bound)
        check=rebind(V.check,replay_policy=custom)
    results,_,_=check(cp,tape,p,identity,arm,None,None)
    if mode=="Q":need(visited==list(range(4,p["periods"]+1,4)),"missing blind control")
    for j,t in tape["relations"].items():
        c=t["coverage_index"]
        working=[u for u in t["visits"] if "coverage" in u["operations"]]
        need(c["queries"]==c["builds"]+c["shared"]==len(working)
             and c["active"]==sum(u["pool"]==0 for u in working)
             and c["dormant"]==sum(u["pool"]==2 for u in working),"coverage cache")
    return results


def memberships(rows):
    return set(k for g in rows for k in g)


def before_relations(complete,roots,live):
    # Historical co-participation only. No new semantic relationships are inferred.
    return {k for c,ps in complete if set(roots).intersection((c,*ps))
            for k in (c,*ps) if k in live and k not in roots}


def historical(tape,history,ref):
    total=Counter()
    missing=[];formation_examples=[];triggers=[]
    complete=set();retired=set()
    follow=defaultdict(list)
    seen_by_law=defaultdict(list)
    for page in history:
        pn=page["period"];k=str(pn)
        t=tape["relations"][k];receipts=t["events"];r=ref[k]
        actions=t["visits"]
        old=tape["audit"][k]["revision"]["decision_log"]
        required=[{k:d[k] for k in ("action","orig_lhs","orig_rhs","new_lhs","new_rhs","revision_parents") if k in d}
                  for d in old]
        expected=[{k:w[k] for k in ("target","pool","epoch","action","witness")} for w in actions]
        need(page["receipts"]==receipts and page["native"]==required and page["changes"]==t["native_changes"]
             and page["assessment"]==expected and page["reached"]==t["reached"] and
             page["waves"]==t["waves"] and page["held"]==t["held_out"],"lost chronology or roles")
        live=memberships(page["held"]);routing={(c,tuple(ps)) for c,ps in t["terminal"]["edges"]}
        entry={raw(law) for group in t["first_output"] for law in group}
        roots=t["roots"]
        omitted=before_relations(complete,roots,entry)-set(t["reached"])
        already=set(t["incoming_debt"]+t["incoming_uncertain"])
        missing.append({"period":pn,"outside_root_closure":sorted(omitted),"outside_initial_queue":sorted(omitted-already)})
        total["historic_neighbors_outside_root_closure"]+=len(omitted)
        total["historic_neighbors_outside_queue"]+=len(omitted-already)
        # Use only an actually earlier complete receipt with both roles. A compact singleton is never the proof.
        for trigger,target,role,c,ps in r["fresh_prior_direct"]:
            if target in roots:continue
            q=[a for a in seen_by_law[c] if trigger in {c,*a[2]} and target in {c,*a[2]}
               and all(j in a[2] for j in ps)]
            need(q,"routing link has no complete earlier receipt")
            w=next(x for x in actions if x["target"]==target)
            need(trigger in roots and target!=trigger and target not in already and target in t["reached"],
                 "not a fresh adjacent referral")
            source=min(q,key=lambda x:(len(set(x[2]))<2,x))
            triggers.append({"review":pn,"trigger":trigger,"target":target,"action":w["action"],
                             "role":role,"child":c,"prior_receipt":source})
            total["fresh_prior_links"]+=1
            total["fresh_accepted_or_unresolved"]+=int(w["action"]=="UNRESOLVED" or w["action"].startswith("MAINTAIN"))
            if len(set(source[2]))<2:continue
            total["fresh_joint_trigger_links"]+=1
            total["fresh_nondelete"]+=int(not w["action"].startswith("DELETE"))
            total["fresh_nondestructive"]+=int(w["action"]=="UNRESOLVED" or w["action"].startswith("MAINTAIN"))
        total["receipts"]+=len(receipts)
        for j,e in enumerate(receipts):
            a=e["child"];ps=tuple(e["parents"])
            total["typed_extractions"]+=int(e["lane"]=="extract" and bool(e["typed"]))
            if not ps:continue
            f=(a,ps);complete.add(f)
            seen_by_law[a].append((pn,j,ps))
            if len(set(ps))<2:continue
            total["joint_receipts"]+=1
            if f not in routing:
                total["projected_joint_at_formation"]+=1
                total["projected_while_child_held"]+=int(a in live)
                if not formation_examples or len(formation_examples)<3:
                    formation_examples.append({"period":pn,"ordinal":j,"child":a,"parents":ps,
                        "remaining":tuple(x for x in ps if x in live) if a in live else ()})
        total["native_trigger_changes"]+=len(t["native_changes"])
        total["assessment_waves"]+=len(t["waves"])
        total["maintained_despite_trigger"]+=sum(v["action"].startswith("MAINTAIN") for v in actions
                                                 if v["target"] in t["reached"])
        total["typed_roles"]+=sum(len(e["typed"].get("threshold_roles",[])) for e in receipts)
        retired|={a for a in seen_by_law if a not in live}
        for w in actions:follow[w["target"]].append(pn)
    total["children_absent_during_any_review"]=len(retired)
    total["complete_joint_absent_at_end"]=sum(len(set(ps))>=2 and (a,ps) not in routing for a,ps in complete)
    total["restored_while_dormant"]=sum(len(set(ps))>=2 and a in memberships(page["held"][2:]) for a,ps in complete)
    total["earlier_joint_absent_at_end"]=sum(len(set(ps))>=2 and (a,ps) not in routing and
              any(m<page["period"] and x==ps for m,j,x in seen_by_law[a]) for a,ps in complete)
    return {"counts":dict(total),"trigger_examples":triggers,"projection_examples":formation_examples,
            "historical_referral_gaps":missing}


def compare(p,s,all_runs):
    cand=all_runs["C"];second=all_runs["resume"];plain=all_runs["N"]
    r=all_runs["R"];base=all_runs["observed"];q=all_runs["Q"]
    ticks=[str(t) for t in range(4,p["periods"]+1,4)]
    need({x["initial"] for x in (cand,second,plain)}=={x["trace"]["begin"] for x in (r,base,q)}
         and len({x["initial"] for x in (cand,second,plain)})==1,"unmatched origins")
    need(base["snapshots"]==plain["snapshots"] and plain["last"]==base["cp"]["state_digest"],
         "passive control changed the stock trajectory")
    need(cand["snapshots"]==second["snapshots"]==r["snapshots"] and
         set(cand["snapshots"])==set(ticks) and cand["feedback"]==second["feedback"]==r["trace"]["law_provenance"]["feedback"]
         and cand["last"]==second["last"] and second["restored"]==list(range(2,p["periods"]+1,2))
         and not cand["restored"] and not plain["restored"],"candidate execution changed")
    state=cand["state"];book=state["joint_review"];tape=r["trace"]
    need(state["core_version"]==cand["package_version"]==second["package_version"]==Isolated.VERSION
         and plain["package_version"]=="1.9.0" and stable(state)==_strip_wall_clock(r["cp"]["final_checkpoint"])
         and digest(_strip_wall_clock(state))==cand["last"] and book["routing"]==r["cp"]["side_checkpoint"]
         and [str(z["period"]) for z in book["pages"]]==ticks and set(cand["reviews"])==set(ticks),
         "active theory or standalone timeline differs")
    restored=Isolated.from_checkpoint(state)
    need(restored.checkpoint()==state and book["origin"]=={"kind":"FRESH","period":0,"seed":s,"prior_projection":[]},
         "invalid independent checkpoint")
    anchor=digest([book["schema"],book["origin"]])
    fields=("roots","native_changes","events","entry_edges","held_pre","first_output","reached","start_q",
            "initial_examined","reset_mask","action_pruned","examined_after_policy","domain","incoming_debt",
            "incoming_uncertain","cached_full","waves","last_debt","uncertain_keys","terminal","held_out","coverage_index")
    visit_keys=("target","pool","epoch","action","witness","scope","reused_proof_failure","context")
    for tick,page in zip(ticks,book["pages"],strict=True):
        a=cand["reviews"][tick];b=tape["relations"][tick]
        need(page["previous"]==anchor,"history reordered")
        anchor=digest(page)
        need(all(a[n]==b[n] for n in fields) and
             [[v[j] for j in visit_keys] for v in a["visits"]]==[[v[j] for j in visit_keys] for v in b["visits"]],
             "live assessment or complete witness differs at "+tick)
        need(cand["ticks"][tick]["tip"]==anchor and
             all(cand["ticks"][tick][n]==second["ticks"][tick][n] for n in ("tip","digest","route","pages")),
             "nonrepeatable memory or historical mutation")
    need(book["tip"]==anchor,"joint history head")
    return book["pages"]
