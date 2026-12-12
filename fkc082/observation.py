"""Link a sealed fork census to genuinely new returns in one untouched continuation."""
from collections import Counter
from fkc047.observe import digest
from fkc053.verify import need,raw
from fkc065.ground import Ledger
from fkc070.bank import closed_values
from fkc072.assay import verify_feedback
from fkc077.assay import active
from fkc077.space import Algebra
from fkc081.observation import receipts
from .evidence import Comparison
from .checks import score


def follow(p,s,before,after,log,history,r):
    b=p["boundary"];t=p["periods"];old=history["proofs"];extra=history["extra_observations"];prior=old.keys()|extra.keys()
    start=active(before);end=active(after);snap=after["online_law_snapshot"]
    online=list(map(raw,snap["laws"]));balance=list(map(raw,after["online_theory"]["active_bal"]))
    need(r["period"]==b and r["seed"]==s and digest([old,extra])==r["known_digest"] and
         set(r["active_red"]+r["balanced"])==start and r["online"]==list(map(raw,before["online_law_snapshot"]["laws"]))
         and r["tool_eids"]==snap["tool_eids"][:len(r["tool_eids"])] and
         len(online)==len(set(online)) and set(online)<={raw(u) for u in after["online_theory"]["active_red"]},"changed inputs")
    proof={k:dict(period=v[0],lane=v[1],source=v[2]) for k,v in old.items()}
    events,_,counts,_=receipts(log,prior,t,start,end,{})
    ld=Ledger({b:before,t:after},[b,t]);verified=verify_feedback(ld,log,before,after,proof,closed_values(after),counts)
    fresh=sorted(set(online)-prior);known=sorted(set(online)&prior)
    need(all(k in events for k in fresh) and counts.get("native_successful_feedback_rows",0)==len(verified),"missing returns")
    alg=Algebra(p,before,after);need(alg.order==r["input_order"],"changed input order")
    cmp=Comparison(p,r,after,alg,online,balance,prior,events)
    cases=[cmp.examine(i,w) for i,w in enumerate(r["inventory"]["forks"])]
    scores=score(r,cases,online,balance,fresh,known)
    counts.update(terminal_online=len(online),first_terminal_online=len(fresh),first_return_keys=len(events.keys()-prior),
                  newly_active=len(end-start))
    for kind in ("open","historical"):
        if scores[kind]:
            witness=r["inventory"]["forks"][scores[kind][0]]
            from fkc045 import verify as V
            need(all(cmp.old_ind.bare(V.T(t)) for t in witness["sinks"]),"full-scan old move")
    return {"seed":s,"counts":dict(counts),"cases":cases,"scores":scores,"checks":dict(cmp.ax.stats),
            "terminal":online,"balance":balance,"fresh":fresh,"prior_terminal":known,"terminal_snapshot_digest":digest(online)}
