"""One unchanged review. All replacement and removal comparisons are post hoc mathematical queries."""
from fkc047.observe import digest
from fkc053.verify import need,raw
from fkc065.ground import Ledger
from fkc070.bank import closed_values
from fkc072.assay import verify_feedback
from fkc077.assay import active
from fkc077.space import Algebra,only_named
from fkc081.access import Assay
from fkc081.observation import receipts
from fkc045 import verify as V
from .reach import Closure,decide,YES,full_check
from .checks import score


def compare(p,r,online,prior,events,ax):
    options=(p["max_states"],p["max_term"]);old=set(r["online"]);new=set(online)
    before=Closure(r["online"],*options);after=Closure(online,*options)
    need(old<=prior and len(online)==len(new),"unknown prior")
    dropped={};entered={};novel=set()
    for k in sorted(old-new):
        dropped[k]={"transfer":decide(after,k),"validity":"DUAL" if ax.valid(k) else "UNKNOWN"}
    for k in sorted(new-old):
        q=decide(before,k);a,b=V.parse_key(k)
        n=len(r["tool_eids"]);familiar=only_named(a,n) and only_named(b,n)
        fresh=k not in prior
        if fresh:need(k in events and events[k],"unrecorded fresh addition")
        known=ax.valid(k)
        if fresh and familiar and q["status"]=="NO" and known:novel.add(k)
        entered[k]={"transfer":q,"validity":"DUAL" if known else "UNKNOWN","old_vocabulary":familiar,
                    "first_receipt":events[k][0] if fresh else None}
    reduced=[k for k in online if k not in novel]
    no_n=Closure(reduced,*options) if novel else after
    solutions={}
    for k,z in dropped.items():
        if z["transfer"]["status"] not in YES:continue
        if all(q[0] not in novel for q in z["transfer"]["trace"]):
            # The same path without a removed key is already a constructive witness.
            from .reach import check
            solutions[k]=check(z["transfer"],k,no_n.other)
        else:solutions[k]=decide(no_n,k)
    record={"online":online,"earlier_terminal":sorted(new&prior),"first":sorted(new-prior),"N":sorted(novel),
            "dropped":dropped,"entered":entered,"without_N":solutions}
    result=score(r,record)
    for k,item in dropped.items():full_check(item["transfer"],k,after.other)
    for k,item in entered.items():full_check(item["transfer"],k,before.other)
    for k,item in solutions.items():full_check(item,k,no_n.other)
    return record,result


def follow(p,s,before,after,log,history,r):
    b=p["boundary"];t=p["periods"];old=history["proofs"];extra=history["extra_observations"];prior=old.keys()|extra.keys()
    start=active(before);end=active(after);snap=after["online_law_snapshot"]
    online=list(map(raw,snap["laws"]))
    need(r["period"]==b and r["seed"]==s and digest([old,extra])==r["known_digest"] and
         set(r["active_red"]+r["balanced"])==start and r["online"]==list(map(raw,before["online_law_snapshot"]["laws"]))
         and r["tool_eids"]==snap["tool_eids"][:len(r["tool_eids"])] and
         len(online)==len(set(online)) and set(online)<={raw(u) for u in after["online_theory"]["active_red"]},"changed inputs")
    proof={k:dict(period=v[0],lane=v[1],source=v[2]) for k,v in old.items()}
    events,_,counts,_=receipts(log,prior,t,start,end,{})
    ld=Ledger({b:before,t:after},[b,t]);verified=verify_feedback(ld,log,before,after,proof,closed_values(after),counts)
    need(counts.get("native_successful_feedback_rows",0)==len(verified),"missing feedback proof")
    alg=Algebra(p,before,after);ax=Assay(r,after,alg)
    trial,scores=compare(p,r,online,prior,events,ax)
    counts.update(terminal_online=len(online),first_terminal_online=len(trial["first"]),first_return_keys=len(events.keys()-prior),
                  newly_active=len(end-start))
    return {"seed":s,"counts":dict(counts),"trial":trial,"scores":scores,"checks":dict(ax.stats),
            "terminal_snapshot_digest":digest(online)}
