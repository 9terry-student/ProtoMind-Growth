"""One new natural review; record actual expansion proofs whether retained or not."""
from fkc047.observe import digest
from fkc053.verify import need,raw
from fkc065.ground import Ledger
from fkc087.feedback import account
from fkc077.assay import active
from fkc077.space import Algebra
from fkc081.observation import receipts
from .sampling import collect
from .checks import score


def follow(p,s,before,after,log,history,r):
    b=p["boundary"];t=p["periods"];old=history["proofs"];extra=history["extra_observations"];prior=old.keys()|extra.keys()
    start=active(before);end=active(after);snap=after["online_law_snapshot"]
    terminal={"online":list(map(raw,snap["laws"])),"active_red":list(map(raw,after["online_theory"]["active_red"])),
              "balanced":list(map(raw,after["online_theory"]["active_bal"]))}
    need(r["period"]==b and r["seed"]==s and digest([old,extra])==r["known_digest"] and
         set(r["active_red"]+r["balanced"])==start and r["online"]==list(map(raw,before["online_law_snapshot"]["laws"]))
         and r["tool_eids"]==snap["tool_eids"] and
         set(terminal["active_red"]+terminal["balanced"])==end and
         set(terminal["online"])<=set(terminal["active_red"]),"changed inputs")
    proof={k:dict(period=v[0],lane=v[1],source=v[2]) for k,v in old.items()}
    events,_,counts,_=receipts(log,prior,t,start,end,{})
    ld=Ledger({b:before,t:after},[b,t]);supplement=account(p,ld,log,before,after,proof,counts)
    alg=Algebra(p,before,after)
    need(alg.order==r["input_order"],"different ground names")
    trial=collect(p,r,alg,log,old,prior,start,end,events)
    trial["terminal"]=terminal
    scores=score(r,trial)
    counts.update(terminal_online=len(terminal["online"]),first_terminal_online=len(set(terminal["online"])-prior),
                  first_return_keys=len(events.keys()-prior),newly_active=len(end-start))
    return {"seed":s,"counts":dict(counts),"trial":trial,"supplemental_checks":supplement,"scores":scores,"checks":dict(alg.stats),
            "trial_digest":digest(trial),"terminal_snapshot_digest":digest(terminal)}
