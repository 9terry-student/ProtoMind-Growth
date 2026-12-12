"""Compare two observed sets of learned equations without changing the learner."""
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
from fkc083.reach import Closure,decide,full_check
from .finite import terms,solve
from .checks import score


def compare(p,r,terminal,prior,events,ax):
    old=set(r["active_red"]+r["balanced"]);new=set(terminal["active_red"]+terminal["balanced"])
    U=terms(old|new);n=len(r["tool_eids"])
    need(old<=prior and len(U)<=p["subterm_limit"],"unknown prior or resource bound")
    data={"terminal":terminal,"first":sorted(new-prior),"domain_size":len(U)}
    for name,base,opposite,queries in [("lost",terminal,r,old-new),("gained",r,terminal,new-old)]:
        groups={"red":base["active_red"],"bal":base["balanced"],"all":base["active_red"]+base["balanced"]}
        models={};certificates={};answers={}
        for tag,keys in groups.items():
            cert,labels=solve(U,keys);models[tag]=labels;certificates[tag]=cert
        direct=Closure(base["online"],p["max_states"],p["max_term"]);arrows=set(opposite["online"])
        for k in sorted(queries):
            a,b=V.parse_key(k);fresh=(k not in prior)
            rec={g:v[a]==v[b] for g,v in models.items()}
            ok=ax.valid(k);familiar=only_named(a,n) and only_named(b,n)
            if fresh:need(k in events and events[k],"missing first proof")
            operation=None
            if k in arrows:
                operation=decide(direct,k)
                full_check(operation,k,direct.other)
            answers[k]={"derivations":rec,"directed":operation,"validity":"DUAL" if ok else "UNKNOWN",
                        "old_vocabulary":familiar,"first_receipt":events[k][0] if fresh else None}
        data[name]={"certificates":certificates,"claims":answers}
    return data,score(r,data)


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
    alg=Algebra(p,before,after);ax=Assay(r,after,alg)
    trial,scores=compare(p,r,terminal,prior,events,ax)
    counts.update(terminal_online=len(terminal["online"]),first_terminal_online=len(set(terminal["online"])-prior),
                  first_return_keys=len(events.keys()-prior),newly_active=len(end-start))
    return {"seed":s,"counts":dict(counts),"trial":trial,"scores":scores,"checks":dict(ax.stats),
            "trial_digest":digest(trial),"terminal_snapshot_digest":digest(terminal)}
