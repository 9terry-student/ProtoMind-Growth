"""Functional behavior of actual actor interactions, not just rule counts."""
from collections import Counter,defaultdict
from functools import lru_cache
import gc
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need,raw,kpair
from fkc065.ground import Ledger
from fkc070.bank import closed_values,closed_receipt
from fkc072.assay import replay_rewrite,replay_tree,counters
from fkc076.retrospective.bounded_beta import Referee
from fkc083.reach import Closure,decide,full_check


def validate_execution(data):
    cp=data["cp"]["final_checkpoint"]
    tape=data["trace"];e=tape["law_provenance"];timeline=e["periods"]
    total=cp["completed_periods"];ticks=range(4,total+1,4)
    ledger=Ledger({total:cp},[total]);closed=closed_values(cp)
    need(set(map(int,timeline))==set(range(1,total+1)) and set(e["feedback"])<=set(timeline) and
         e["start_feedback_counters"]==[0,0,0] and e["end_feedback_counters"]==counters(cp)
         and list(sorted(map(int,e["snapshots"])))==list(range(len(ticks))) and
         cp["online_law_snapshot_count"]==len(ticks) and cp["online_law_snapshot"]==e["snapshots"][str(len(ticks)-1)],
         "feedback or snapshots incomplete")
    shots={};earlier=[]
    for epoch in ticks:
        key=str(epoch);m=e["snapshots"][str(epoch//4-1)]
        ids=m["tool_eids"];cy=tape["audit"][key]["cycle"]
        need(m["period"]==epoch and ids==cy["tool_eids"]==cp["online_theory"]["teids"][:len(ids)]
             and m["source"]=="endogenous_unified" and list(ids[:len(earlier)])==earlier and
             all(cp["id_period"][j]<=epoch for j in ids),"changed active alphabet")
        values=L.tool_terms(cp,ids)
        need(values==tuple(closed(t) for t in ids),"name expansion disagreement")
        eligible=[raw(i) for i in m["laws"]]
        expected=set(tape["relations"][key]["held_out"][0])
        need(set(eligible)==expected and len(eligible)==len(expected),"online reducing pool mismatch")
        shots[epoch]=(m,values,eligible);earlier=ids
    rows=[];stats=[0,0,0];pos=0;bank=2;last=-1
    checked=lru_cache(maxsize=None)(lambda j:closed_receipt(ledger,j,closed))
    for t in range(1,total+1):
        k=str(t);window=timeline[k];records=e["feedback"].get(k,[])
        u,v=window["app"];lo,hi=window["bank"];n=cp["period_logs"][t-1]
        kind=Counter(z["resolution_kind"] for z in records)
        counts=window["counter_delta"]
        need(u==pos<=v<=len(ledger.rows) and lo==bank<=hi==n["bank_size_cum"]
             and n["period"]==t and counts[0]==kind["cached_shortcut"]==n["online_law_evals_saved_delta"]
             and counts[1]==kind["uncached_rewrite_exec"] and len(records)==sum(counts[:2])<=counts[2]
             and counts[2]==n["online_law_hits_delta"],"incomplete feedback counts")
        stats=[a+b for a,b in zip(stats,counts,strict=True)]
        pos=v;bank=hi
        for z in records:
            epoch=((t-1)//4)*4
            snap,terms,active=shots[epoch]
            ids=snap["tool_eids"]
            a,g,h=(z[q] for q in ("fi","ai","resolved_eid"))
            j,out=ledger.pairs[a,g]
            need(0<=min(a,g,h)<=max(a,g,h)<hi and u<=j<v and j>last and out==h and
                 z["snapshot_idx"]==epoch//4-1 and z["period"]==t,"invalid physical application")
            last=j;chosen=replay_rewrite(z,snap)
            x=V.T(z["orig"]);y=V.T(z["rewritten"]);left=set();right=set()
            need([replay_tree(z0,ids,ledger,j,left) for z0 in x]==[a,g] and
                 replay_tree(y,ids,ledger,v if z["resolution_kind"]=="uncached_rewrite_exec" else j,right)==h
                 and (j in right or all(q<j for q in right)),"wrong feedback endpoint chronology")
            for q in set(chosen):
                rule=snap["laws"][q]
                need(L.opens([rule["lhs"],rule["rhs"]],terms),"feedback premise not independently true")
            for q in left|right|{j}:
                _,f,r,w=checked(q)
                need(Referee(100000).run(("A",closed(f),closed(r)))==closed(w),"independent closed receipt mismatch")
            rows.append({"epoch":epoch,"t":t,"row":j,"application":[a,g,h],"kind":z["resolution_kind"],
                         "key":V.key(x,y),"laws":[active[q] for q in chosen],"trace":digest(z)})
    need(stats==counters(cp) and pos==len(ledger.rows) and bank==len(cp["id_key"]),"missing physical history")
    return shots,rows


def behavior(p,docs):
    # C is independently run, not the original callback. Its exact period traces,
    # snapshot hashes and every stable operational field have already been paired.
    arms={"C":"R","N":"observed","Q":"Q"}
    source={k:validate_execution(docs[a]) for k,a in arms.items()}
    outcomes={k:z[1] for k,z in source.items()}
    tally=Counter();matched=True
    application=[];repertoire=[];affordance=[];mismatches=[]
    for epoch in range(4,p["periods"]+1,4):
        rc=docs["R"]["trace"]["relations"][str(epoch)]
        qc=docs["Q"]["trace"]["relations"][str(epoch)]
        matched &= len(rc["visits"])==len(qc["visits"])
        affordance.append([epoch,len(rc["visits"]),len(qc["visits"])])
        codes={a:source[a][0][epoch][1] for a in arms}
        if codes["C"]!=codes["N"] or codes["C"]!=codes["Q"]:
            mismatches.append({"period":epoch,"meaning_digests":{a:digest(x) for a,x in codes.items()}})
            continue
        vocab={a:source[a][0][epoch][2] for a in arms}
        machines={a:Closure(keys,p["states"],p["term_limit"]) for a,keys in vocab.items()}
        def lookup(a,k):
            machine=machines[a];w=decide(machine,k)
            full_check(w,k,machine.other)
            return w
        for a in arms:
            for row in outcomes[a]:
                if row["epoch"]!=epoch:continue
                if a=="C":compare=["N","Q"]
                else:compare=["C"]
                tests={b:lookup(b,row["key"]) for b in compare}
                hits={b:w["status"] for b,w in tests.items()}
                for b,w in hits.items():tally["actual_"+a+"_to_"+b+"_"+w]+=1
                exclusive=all(x=="NO" for x in hits.values())
                if exclusive:
                    tally["exclusive_"+a]+=1
                    tally["exclusive_matched_"+a]+=int(matched)
                application.append({"actor":a,**row,"checks":tests,"matched_through_snapshot":matched,
                                    "other_excluded":exclusive})
            for b in arms:
                if a==b:continue
                reserved=set(vocab[b])
                delta={k:lookup(b,k) for k in vocab[a] if k not in reserved}
                counts=Counter(v["status"] for v in delta.values());counts["KEPT"]=len(vocab[a])-len(delta)
                for st,n in counts.items():tally["open_"+a+"_to_"+b+"_"+st]+=n
                repertoire.append({"epoch":epoch,"src":a,"dst":b,"counts":dict(counts),"differences":delta})
        for machine in machines.values():
            machine.ref.cache_clear();machine.next.cache_clear()
            machine.other.reductions.cache_clear();machine.interpreter.roots.cache_clear()
        gc.collect()
    return {"tally":dict(tally),"applications":application,"witnessed_feedback":outcomes,
            "repertoire":repertoire,"comparable_reviews":p["periods"]//4-len(mismatches),
            "incomparable":mismatches,"review_spending":affordance,
            "local_C_only":bool(tally["exclusive_C"]),"local_C_only_same_visits":bool(tally["exclusive_matched_C"]),
            "reciprocal_loss":bool(tally["exclusive_N"] or tally["exclusive_Q"])}
