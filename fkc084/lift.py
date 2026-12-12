"""Descriptive substitution of already proved changed equations. Not an H1/H2 rescue."""
import argparse,json
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc080.schema import instance
from .finite import terms,trace
from .future import sealed_bank
from .run import plan_for
from .source import ROOT


def routes(query,supported):
    u,v=V.parse_key(query);out=[]
    for key in sorted(supported):
        a,b=V.parse_key(key)
        for reverse,t in [(False,(u,v)),(True,(v,u))]:
            # A pair is matched as one binary term: use one substitution across both sides.
            env=instance((a,b),t)
            if env is None:continue
            need((V.subst(a,env),V.subst(b,env))==t,"wrong result of simultaneous instantiation")
            out.append({"lemma":key,"reversed":reverse,"substitution":[[i,V.J(env[i])] for i in sorted(env)]})
    return out


def lift(r,f):
    z=f["trial"];t=z["terminal"]
    need(digest(z)==f["trial_digest"] and r["seed"]==f["seed"],"changed history")
    U=terms(r["active_red"]+r["balanced"]+t["active_red"]+t["balanced"])
    result={"seed":r["seed"]}
    for name in ("lost","gained"):
        w=z[name]["claims"];cert=z[name]["certificates"]["all"]
        need(digest(list(map(V.J,U)))==cert["domain"],"changed universe")
        supported={k for k,b in w.items() if b["derivations"]["all"]}
        extra={};unresolved=[];selected={}
        for q in sorted(w.keys()-supported):
            paths=routes(q,supported)
            if not paths:unresolved.append(q);continue
            extra[q]=paths
            for d in paths:
                k=d["lemma"]
                if k not in selected:selected[k]=trace(U,cert,k)
        need(len(supported)+len(extra)+len(unresolved)==len(w),"coverage")
        result[name]={"initial":len(supported),"proved_by_substitution":extra,"support_forests":selected,
                      "unresolved":unresolved,"certified_inclusion":not unresolved}
    return result


def run(cohort):
    p=plan_for(cohort);root=ROOT/"results";bank=sealed_bank(p)["results"]
    reports=json.loads((root/f"{cohort}_verification.json").read_bytes())["lineages"]
    rows=[]
    for r,x in zip(bank,reports,strict=True):
        u=lift(r,x["future"]);rows.append(u)
        print(r["seed"],[[u[k]["initial"],len(u[k]["proved_by_substitution"]),len(u[k]["unresolved"])] for k in ("lost","gained")],flush=True)
    write(root/f"{cohort}_lifting.json",rows)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort",choices=["pilot","confirmatory"])
    run(a.parse_args().cohort)
