"""One new natural review; later products use only actual old and new active equations."""
from fkc047.observe import digest
from fkc053.verify import need,raw
from fkc065.ground import Ledger
from fkc070.bank import closed_values
from fkc072.assay import verify_feedback
from fkc077.assay import active
from fkc077.space import Algebra
from fkc081.observation import receipts
from .network import network
from .program import assess
from .checks import validate,score


def follow(p,s,before,after,log,history,r):
    b=p["boundary"];t=p["periods"];old=history["proofs"];extra=history["extra_observations"];prior=old.keys()|extra.keys()
    start=active(before);end=active(after);snap=after["online_law_snapshot"]
    terminal={"online":list(map(raw,snap["laws"])),"active_red":list(map(raw,after["online_theory"]["active_red"])),
              "balanced":list(map(raw,after["online_theory"]["active_bal"]))}
    need(r["period"]==b and r["seed"]==s and digest([old,extra])==r["known_digest"] and
         set(r["active_red"]+r["balanced"])==start and r["online"]==list(map(raw,before["online_law_snapshot"]["laws"]))
         and r["tool_eids"]==snap["tool_eids"][:len(r["tool_eids"])] and
         set(terminal["active_red"]+terminal["balanced"])==end and
         set(terminal["online"])<=set(terminal["active_red"]),"changed inputs")
    proof={k:dict(period=v[0],lane=v[1],source=v[2]) for k,v in old.items()}
    events,_,counts,_=receipts(log,prior,t,start,end,{})
    ld=Ledger({b:before,t:after},[b,t]);verified=verify_feedback(ld,log,before,after,proof,closed_values(after),counts)
    need(counts.get("native_successful_feedback_rows",0)==len(verified),"missing feedback proof")
    alg=Algebra(p,before,after)
    need(alg.order==r["input_order"],"different vocabulary")
    sub=network(alg,end,p)
    previous={**r["report"],"active":start}
    report=assess(alg,sub,p,prior,previous)
    check=validate(sub,report,p,[(i,alg.values[i]) for i in alg.order],end,prior,previous)
    origins={}
    for i,j,k,*_ in sub["edges"]:
        if k not in prior:
            need(k not in prior and k in events and events[k],"missing first occurrence")
            origins[k]=events[k][0]
    trial={"terminal":terminal,"network":sub,"network_counts":sub["counts"],"report":report,"assessment":check,"fresh_links":origins}
    scores=score(r,trial)
    counts.update(terminal_online=len(terminal["online"]),first_terminal_online=len(set(terminal["online"])-prior),
                  first_return_keys=len(events.keys()-prior),newly_active=len(end-start))
    return {"seed":s,"counts":dict(counts),"trial":trial,"scores":scores,"checks":dict(alg.stats),
            "trial_digest":digest(trial),"terminal_snapshot_digest":digest(terminal)}
