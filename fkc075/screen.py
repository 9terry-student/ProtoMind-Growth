"""Select one response per lineage before any intervention; never pass it to acquisition."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json,os,sys
from pathlib import Path
from time import process_time
from fkc045 import verify as V
from fkc046.verify import canonical
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import equation,kpair,need,raw
from fkc054.run import checksum
from fkc056.counterfactual import show
from fkc058.run import write
from fkc065.ground import Ledger
from fkc070.bank import closed_values
from fkc074.assay import joined
from fkc074.legacy_alias import quotient,Absent
from . import atlas
from .audit import checked
from .constraints import Network,Tables
from .run import plan_for
from .solver import Reverse,Ground,FOUNDATION


class OpenForm:
    """Operational names and the stronger identical-closed-islands comparison."""
    def __init__(self,cp,ids):
        self.values=L.tool_terms(cp,ids)
        self.parse=lru_cache(maxsize=None)(V.parse_key)
        self.closed=lru_cache(maxsize=180000)(lambda t:L.norm(L.lower(t,self.values)))
        self.shape=lru_cache(maxsize=None)(lambda k:self.form(k,False))
        self.signature=lru_cache(maxsize=None)(lambda k:self.form(k,True))

    def form(self,k,semantic):
        def one(a,b):
            names={}
            def code(t):
                if not V.tvars(t):return ("C",self.closed(t)) if semantic else ("C",)
                if V.is_var(t):return "V",names.setdefault(t[1],len(names))
                return "A",code(t[0]),code(t[1])
            return code(a),code(b)
        a,b=self.parse(k)
        return min(one(a,b),one(b,a))

    def equivalents(self,k,others):
        shape=self.shape(k);target=self.signature(k);matches=[];lost=[]
        for h in others:
            if self.shape(h)!=shape:continue
            try:
                if self.signature(h)==target:matches.append(h)
            except (RecursionError,AssertionError):lost.append(h)
        return sorted(matches),sorted(lost)

    def independently_true(self,k):
        try:ok=L.opens(equation(k),self.values)
        except (RecursionError,AssertionError):return None
        need(ok,"false native claim "+k)
        return True


def profile(k):
    a,b=V.parse_key(k)
    return [V.size(a),V.size(b),len(V.tvars(a)|V.tvars(b))]


def choose_controls(inputs,carried,processed,birth,roles,t,normal):
    """Exact group/exposure classes, then shape, age distance and lexical tie break."""
    chosen=[];skip=set(roles)
    for g in roles:
        terms=profile(g);d=birth[g][0]
        domain=[]
        for k in inputs:
            if (k in skip or inputs[k][0]!=inputs[g][0] or (k in carried)!=(g in carried)
               or (k in processed)!=(g in processed) or (birth[k][0]<t)!=(d<t)):continue
            delta=tuple(abs(a-b) for a,b in zip(terms,profile(k)))
            domain.append((sum(delta),delta,abs(birth[k][0]-d),k))
        for _,delta,age,k in sorted(domain):
            if any(normal.signature(k)==normal.signature(o) for o in skip):continue
            chosen.append({"participant":g,"key":k,"group":inputs[k][0],"position":inputs[k][1],
                         "carried":k in carried,"processed":k in processed,"proof":birth[k],
                         "profile":profile(k),"shape_gap":list(delta),"birth_distance":age,
                         "candidate_pool_before_semantic_exclusions":len(domain)})
            skip.add(k);break
        else:return None
    return chosen


def signed(t):
    if type(t) is int:return t
    if V.is_var(t):return -1-t[1]
    return signed(t[0]),signed(t[1])


def cross_screen(rev,net,bank,alt,target,other):
    need(tuple(map(signed,target))==other,"two target normalizations disagree")
    x=rev.search(bank,target);y=net.search(alt,other)
    if "CENSORED" in (x["status"],y["status"]):return x,y,"CENSORED_SOLVER"
    need(x["status"]==y["status"],"one-step exclusion mismatch: "+str((x,y)))
    if x["status"]=="NO_HIT":
        need(x["contexts"]==y["contexts"] and x["laws_tried"]==y["laws_tried"]==len(bank)*x["contexts"],
             "single-rule exclusion did not exhaust every predecessor")
        return x,y,"CLEAR"
    return x,y,"AVAILABLE_SINGLE_STEP"


def choose(p,s,source,end,day,history):
    b=p["boundary"];t=p["periods"];j=str(t);cp=end["final_checkpoint"]
    ld=Ledger({b:source["final_checkpoint"],t:cp},[b,t]);closed=closed_values(cp)
    obs=day["constructor_inputs_exact"][j];call=day["calls"][j];cy=day["audit"][j]["cycle"];show(obs,call)
    ids=obs["tools"];limit=day["law_provenance"]["ground_support"][j]["cache_prefix_at_constructor_entry"]
    need(tuple(ids)==ld.tools and limit==len(ld.rows)==day["scopes"][j]["application_count"]
         and set(day["relations"])=={j},"unknown actual evidence cut")
    entries={raw(x):[group,i] for group in ("red","bal") for i,x in enumerate(obs[group])}
    carried=set(cy["carried_in_keys"]);processed={"==".join(parts) for parts in obs["kw"]["delta_processed_keys"]}
    need(entries.keys()==set(cy["expansion_input_keys"]) and len(entries)==len(obs["red"])+len(obs["bal"])
         and carried<=entries.keys() and call["status"]["proved"]==len(call["events"])==len(call["raw"])
         and obs["kw"]["max_rounds"]==1,"wrong input or proof scope")
    stages={"extract":0,"expand":1,"revision":2};events=day["relations"][j]["events"]
    order=[stages[z["lane"]] for z in events]
    need(order==sorted(order),"wrong native proof chronology")
    proofs=dict(history["proofs"]);observed=set(proofs)|set(history["extra_observations"])
    for e in events:
        if e["lane"]!="extract":continue
        proofs.setdefault(e["child"],[t,e["lane"],e["source"]]);observed.add(e["child"])
    need(entries.keys()<=proofs.keys(),"admitted law not accounted for")
    observed.update(entries)
    normal=OpenForm(cp,ids);G=Ground(ids,ld.rows);T=Tables(ids,ld.rows)
    rev,net=Reverse(G,p["proof_bound_per_solver"]),Network(T,p["proof_bound_per_solver"])
    names=[*FOUNDATION,*sorted(observed)]
    forward=[(k,G.formula(k)) for k in names]
    network=[(k,T.pair(k)) for k in names]
    need(all(h==k and (None in q or tuple(map(signed,r))==q)
             for (h,r),(k,q) in zip(forward,network,strict=True)),"initial law decoding disagreement")
    known={canonical(*normal.parse(k)) for k in observed}
    firsts={};pairs=[];m=0;c=Counter()
    for serial,e in enumerate(events,1):
        if e["lane"]!="expand":continue
        m+=1;ev=call["events"][m-1];roles=joined(e,ev,m,entries)
        k=ev["key"];tag=canonical(*normal.parse(k));first=tag not in known;known.add(tag)
        users=[a["key"] for a in roles]
        need(k in call["raw"] and list(map(kpair,call["raw"][k].get("parent_laws",[])))==users,
             "actual raw ordered slots differ")
        c["all_expansions"]+=1;c["first_spelling"]+=int(first)
        exact=len(set(users))==len(users)==2 and set(users)<=entries.keys()
        earlier=exact and any(u in carried and proofs[u][0]<t for u in users)
        if exact:c["two_distinct_ordered_inputs"]+=1
        if earlier:c["two_with_at_least_one_earlier_carried"]+=1
        opened=any(V.tvars(z) for z in normal.parse(k))
        if first and earlier and opened:
            c["first_open_two_inputs_with_carried"]+=1
            firsts[m]={"relation_ordinal":serial,"constructor_ordinal":m,"child":k,"source":e["source"],"roles":roles}
        pairs.append(k)
    need(m==len(call["events"]) and len(set(pairs))==m,"native expansion coverage")
    seen=set();reviewed=[];chosen=None
    c["prior_distinct_proof_keys"]=len(history["proofs"])
    c["pre_expansion_comparison_keys_including_SK"]=len(names)
    c["initial_inputs"]=len(entries);c["carried"]=len(carried)
    c["supplemental_reassessments"]=len(day["relations"][j]["visits"])
    for visit in day["relations"][j]["visits"]:c["supplemental_"+visit["action"]]+=1
    for n,k in enumerate(pairs,1):
        if n in firsts and len(reviewed)<p["class_budget"] and chosen is None:
            row=firsts[n];roles=[a["key"] for a in row["roles"]]
            try:
                x,rows=quotient(normal.parse(k),ids,limit,ld,closed)
                need(G.formula(k)==x,"ground receipt conflict")
                key=canonical(*x)
                if x[0]==x[1]:c["known_closed_tautology"]+=1
                elif key in seen:c["duplicate_known_closed_class"]+=1
                else:
                    seen.add(key);reviewed.append(row)
                    row.update(image=x,closed_receipts=rows,bank_size=len(forward),status="PENDING",
                               participants=[{"key":h,"proof":proofs[h],"carried":h in carried,
                                             "processed":h in processed,"profile":profile(h)} for h in roles])
                    if not all(normal.independently_true(h) for h in [k,*roles]):row["status"]="CENSORED_NORMALIZATION"
                    elif normal.signature(roles[0])==normal.signature(roles[1]):row["status"]="EQUIVALENT_PARTICIPANTS"
                    elif normal.signature(k)[0]==normal.signature(k)[1]:row["status"]="CLOSED_ALIAS_TAUTOLOGY"
                    else:
                        a1,a2,st=cross_screen(rev,net,forward,network,x,T.pair(k))
                        row.update(reverse=a1,network=a2,status=st)
                        if st=="CLEAR":
                            aliases,unknown=normal.equivalents(k,observed)
                            row["prior_closed_aliases"]=aliases;row["alias_unknown"]=unknown
                            if aliases:row["status"]="PRIOR_SEMANTIC_SPELLING"
                            elif unknown:row["status"]="CENSORED_NORMALIZATION"
                            else:
                                match=choose_controls(entries,carried,processed,proofs,roles,t,normal)
                                if match is None:row["status"]="NO_CONTROL"
                                else:
                                    row["controls"]=match;row["status"]="SELECTED"
                                    row["child_signature_sha256"]=digest(normal.signature(k))
                                    row["observed_child_active_at_birth"]=k in cy["active_out_keys"]
                                    chosen=n
            except Absent:
                c["missing_earlier_closed_component"]+=1
            except (AssertionError,RecursionError) as e:
                if not reviewed or reviewed[-1] is not row:raise
                row["status"]="CENSORED_NORMALIZATION";row["reason"]=type(e).__name__
        if chosen is not None or len(reviewed)>=p["class_budget"]:break
        if k not in observed:
            forward.append((k,G.formula(k)));network.append((k,T.pair(k)));observed.add(k)
    for row in reviewed:
        need(row["status"] not in ("PENDING","CLEAR"),"incomplete screen disposition")
        c["screen_"+row["status"]]+=1
    c["classes_screened"]=len(reviewed);c["preselected"]=int(chosen is not None)
    return {"counts":dict(c),"eligible_raw_ordinals":list(firsts),"reviewed":reviewed,"chosen_ordinal":chosen,
            "input_sha256":digest(obs),"raw_return_sha256":digest(call["raw"]),"closed_receipt_cut":limit,
            "source_bound":digest(history),"methods":["inverse_plus_forward","minimum_domain_constraints"]}


def execute(cohort,dest,out,s):
    p=plan_for(cohort);need(s in p["seeds"] and not out.exists(),"wrong or repeated screen")
    origin,h,cp,day,proof=checked(dest,p,s)
    started=process_time();history=atlas.read(p,s)
    selection=choose(p,s,origin,cp,day,history)
    record={"cohort":cohort,"seed":s,"status":"SCREEN_SEALED","initial_checkpoint_sha256":h,"end_state_digest":cp["state_digest"],
            "period":p["periods"],"plan_digest":digest(p),"selection":selection,"scope_cpu_s":process_time()-started,
            "verified_replays":[proof],"acquisition":day["acquisition"],"maxrss_process_kib":day["maxrss_process_kib"]}
    write(out,record);print(s,"selected",selection["chosen_ordinal"],selection["counts"],checksum(out),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("source",type=Path);a.add_argument("out",type=Path);a.add_argument("seed",type=int)
    x=a.parse_args()
    if sys.version_info[:2]!=(3,13) or os.getenv("PYTHONHASHSEED")!="0" or not __debug__:a.error("require Python 3.13, hash seed 0 and assertions")
    execute(x.cohort,x.source,x.out,x.seed)
