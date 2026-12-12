"""Nonvoting: what happens to the new values identified by the registered H2 test?"""
from collections import Counter
from hashlib import sha256
import json
from zipfile import ZipFile
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc058.run import write
from fkc070.bank import closed_values
from fkc089.source import ROOT,member
from fkc089.cross import spelling
from fkc089.judge import meaning

D=ROOT/"results"


def single(verified,table,record):
    s=verified["seed"];period=verified["verified_end"];f=verified["future"];t=f["trial"]
    need(s==table["seed"] and f["trial_digest"]==digest(t) and verified["forecast_digest"]==digest(table)
         and record["seeds"]==[s] and record["cohort"]=="confirmatory","wrong inputs")
    path=D/record["name"]
    need(sha256(path.read_bytes()).hexdigest()==record["sha256"],"archive drift")
    with ZipFile(path) as z:
        read=lambda kind:member(z,record,f"{s}/shared-P{period:02d}.{kind}.json.gz")[0]
        x=read("checkpoint");log=read("trace")
    need(x["state_digest"]==verified["end_state_digest"]==log["state_digest"] and log["seed"]==s,"wrong state")
    cp=x["final_checkpoint"];app=cp["app_cache"];early=t["prefix"];closed=closed_values(cp)
    need(early<len(app)==t["total"],"missing receipt")
    timeline=log["law_provenance"]
    times={j:int(p) for p,r in timeline["periods"].items() for j in range(*r["app"])}
    need(sorted(times)==list(range(early,len(app))),"date gap")
    feedback={(z["fi"],z["ai"]):z for rows in timeline["feedback"].values() for z in rows}
    need(len(feedback)==sum(map(len,timeline["feedback"].values())),"repeated feedback")
    def detail(j):
        a,b,v=app[j];z=feedback.get((a,b))
        if z:need(z["resolved_eid"]==v and z["period"]==times[j],"feedback mismatch")
        need(v is not None and L.norm(("A",closed(a),closed(b)))==closed(v)==meaning(cp["id_key"][v]),"unconfirmed result")
        return {"index":j,"period":times[j],"receipt":app[j],"value":spelling(closed(v)),
                "registered_feedback":None if z is None else [z["resolution_kind"],digest(z)]}
    matched={};c=Counter();cross=Counter()
    for r in t["observed"]:
        j=r["row"];a,b,v=app[j];u,w,answer,_=table["matrix"]["forecasts"][r["forecast"]]
        need(r["receipt"]==app[j] and (u,w)==(a,b),"wrong match")
        cross[("null" if answer is None else "supplied")+"_"+r["status"]]+=1
        if j in f["scores"]["hits"]:
            y=detail(j)
            need(y["value"]==r["answer"]==answer and v>=t["earlier_ids"],"not the same value")
            matched.setdefault(v,[]).append(y)
            c["hit_rows"]+=1;c["hit_feedback"]+=int(bool(y["registered_feedback"]))
    need(c["hit_rows"]==len(f["scores"]["hits"]),"omitted hit")
    out=[]
    for v,hits in matched.items():
        start=hits[0]["index"]
        later=[k for k in range(start+1,len(app)) if v in app[k][:2]]
        good=[k for k in later if app[k][2] is not None]
        formation=[k for k in good if app[k][2]>=t["earlier_ids"] and
                   list(cp["id_pair"][app[k][2]] or [])==app[k][:2] and
                   all(b!=app[k][2] for a,g,b in app[early:k])]
        c["values"]+=1;c["tried_later"]+=bool(later);c["successful_later"]+=bool(good)
        c["successful_in_later_period"]+=any(times[k]>times[start] for k in good)
        c["led_to_first_formation"]+=bool(formation)
        c["later_recorded_feedback"]+=any(tuple(app[k][:2]) in feedback for k in good)
        out.append({"eid":v,"hits":hits,"remaining":len(app)-start-1,"occurrences":later,"successes":good,
                    "first_success":detail(good[0]) if good else None,
                    "first_formation":detail(formation[0]) if formation else None})
    return {"seed":s,"counts":dict(c),"cross":dict(cross),"rows":out}


if __name__=="__main__":
    load=lambda stem:json.loads((D/(stem+".json")).read_bytes())
    r=load("confirmatory_verification");tables=load("prospective_access")["results"]
    need(r["complete"] and len(r["lineages"])==6,"premature")
    out=[single(*a) for a in zip(r["lineages"],tables,load("confirmatory_archive_receipts"),strict=True)]
    for row in out:print(row["seed"],row["counts"],row["cross"],flush=True)
    write(D/"posthoc_receipts.json",out)
