"""Supplementary lemma checks, isolated from both registered votes.

Pick old identity and left-projection witnesses by earliest recorded proof, then
literal key. Never run an old or new learner here. Distinguish an available
order-free step from the priority result. The general argument is mathematical,
not inferred inductively from these small instances.
"""
from fkc045 import verify as V
from fkc053 import lambda_check as L
from fkc053.verify import need,raw
from fkc058.run import write
from fkc077.space import Algebra,X
from fkc081.access import Assay,exact
from fkc081.checks import Search
from fkc083.source import ROOT,operational,member
from fkc083.future import sealed_bank
from fkc083.run import plan_for
from zipfile import ZipFile
import json

Y=("V",1)


def examples(p,r,x,ar):
    s=r["seed"];t=p["periods"];c=p["cohort"];f=x["future"]
    earlier,h=operational(p,s)
    with ZipFile(ROOT/"results"/ar["name"]) as z:cp,_=member(z,ar,f"{s}/shared-P{t}.checkpoint.json.gz")
    need(cp["state_digest"]==x["end_state_digest"] and h==x["initial_checkpoint_sha256"],"different comparison")
    initial=earlier["final_checkpoint"];final=cp["final_checkpoint"];now=f["trial"]["online"]
    need(list(map(raw,final["online_law_snapshot"]["laws"]))==now,"different terminal list")
    roles={"identity":[],"project":[]}
    for k in r["online"]:
        a,b=V.parse_key(k)
        if b!=X or not V.is_app(a):continue
        if a[1]==X and not V.tvars(a[0]):roles["identity"].append(k)
        if a[1]==Y and V.is_app(a[0]) and a[0][1]==X and not V.tvars(a[0][0]):roles["project"].append(k)
    out={"seed":s,"old_candidates":{name:len(z) for name,z in roles.items()}}
    if not all(roles.values()):return out
    order=lambda k:(r["origins"][k][0],k)
    i,k=min(roles["identity"],key=order),min(roles["project"],key=order)
    e=V.parse_key(i)[0][0];u=V.parse_key(k)[0][0][0]
    ax=Assay(r,final,Algebra(p,initial,final));old=Search(r["online"]);post=Search(now)
    need(ax.valid(i) and ax.valid(k) and ax.form(e)==("L",("B",0)) and ax.form(u)==L.K,"not the selected role")
    status={l:("LITERAL" if l in now else f["trial"]["dropped"][l]["transfer"]["status"]) for l in [i,k]}
    cases=[];z=e;prev=e
    for n in range(9):
        rule=i if not n else k;src=(z,e);dst=prev
        step=(rule,0,(),dst);initial_moves=old.reductions(src);new_moves=post.reductions(src)
        need(step in initial_moves and step in set(ax.old.moves(src)) and ((step in new_moves)==(rule in now)),"lost symbolic step")
        need(ax.form(z) is not None and ax.form(src)==ax.form(dst) is not None,"unknown numeral witness")
        before=ax.old.step(src);after=ax.present.step(src)
        cases.append({"index":n,"term":V.J(z),"target":V.J(dst),"same_rule_available":step in new_moves,
                      "old_selected":exact(before,rule,dst),"new_selected":exact(after,rule,dst),
                      "old_priority":before,"new_priority":after})
        prev,z=z,(u,z)
    out.update(e=V.J(e),u=V.J(u),identity=i,project=k,first={z:r["origins"][z] for z in [i,k]},
               terminal_transfer=status,cases=cases)
    return out


if __name__=="__main__":
    p=plan_for("confirmatory");base=ROOT/"results";rows=[]
    doc=json.loads((base/"confirmatory_verification.json").read_bytes())
    ars=json.loads((base/"confirmatory_archive_receipts.json").read_bytes())
    for r,x,ar in zip(sealed_bank(p)["results"],doc["lineages"],ars,strict=True):
        need(r["seed"]==x["seed"]==ar["seeds"][0],"cohort mismatch")
        b=examples(p,r,x,ar);rows.append(b)
        print(b["seed"],b["old_candidates"],b.get("terminal_transfer"),[sum(q[t] for q in b.get("cases",[])) for t in ("old_selected","new_selected")],flush=True)
    write(ROOT/"retrospective/orbits.json",rows)
