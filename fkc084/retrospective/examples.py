"""Post hoc comparison of one proof forest with actual parent records. No vote here."""
from collections import Counter
import json
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc084.source import ROOT
from fkc084.finite import terms,trace


def run():
    root=ROOT/"results";z=json.loads((root/"confirmatory_verification.json").read_bytes())
    old=json.loads((root/"prospective_access.json").read_bytes())["results"]
    out=[];counts=Counter()
    for r,x in zip(old,z["lineages"],strict=True):
        f=x["future"];s=x["seed"];w=f["trial"];t=w["terminal"];c=w["gained"]["certificates"]["all"]
        U=terms(r["active_red"]+r["balanced"]+t["active_red"]+t["balanced"])
        need(s==r["seed"] and digest(w)==f["trial_digest"] and digest(list(map(V.J,U)))==c["domain"],"history changed")
        for k in f["scores"]["mixture"]:
            d=w["gained"]["claims"][k];proof=trace(U,c,k);event=d["first_receipt"]
            actual=set(event["parents"]);prev=event.get("applied_to")
            wider=actual|(set(prev["parents"]) if prev else set())
            required={h for a,b,h in proof if h is not None}
            need(required&set(r["active_red"]) and required&set(r["balanced"]),"not mixed")
            kinds={h:["red" if h in r["active_red"] else "bal",r["origins"][h]] for h in sorted(required)}
            out.append({"seed":s,"key":k,"steps":proof,"premises":kinds,"actual":event,
                        "immediate":sorted(required&actual),"including_earlier_expansion":sorted(required&wider)})
            counts["cases"]+=1;counts["same_immediate_set"]+=int(required==actual)
            counts["all_immediate"]+=int(required<=actual);counts["any_immediate"]+=int(bool(required&actual))
            counts["all_one_link"]+=int(required<=wider);counts["any_one_link"]+=int(bool(required&wider))
    need(len(out)==z["counts"]["mixture"],"omitted case")
    write(ROOT/"retrospective/examples.json",{"counts":dict(counts),"examples":out})
    print(dict(counts))


if __name__=="__main__":run()
