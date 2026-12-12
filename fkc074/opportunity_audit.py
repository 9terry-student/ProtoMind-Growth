"""Post-lock explanation of the already registered open overlap counts.

This enumerator reads only the verified FKC-074 tape and receipt. No learner calls.
"""
from collections import Counter
import argparse,json
from pathlib import Path
from zipfile import ZipFile

from fkc045 import verify as V
from fkc047.provenance import node_pairs,replace,transform,unify
from fkc053.verify import kpair,need
from fkc054.run import checksum
from fkc058.run import write
from .bank import checked_frame
from .run import plan_for
from .source import member


def explain(o,s,pack,reports):
    report=json.loads((reports/f"{s}.json").read_bytes());receipt=json.loads((pack/f"{s}.json").read_bytes())
    need(report["status"]=="PASSED" and report["cohort"]==o["cohort"] and len(report["lineages"])==1,"wrong verified scope")
    x=report["lineages"][0];frame=checked_frame(o,s)
    need(x["seed"]==frame["seed"]==s and x["verified_end"]==o["periods"] and x["initial_checkpoint_sha256"]==
         frame["entry_checkpoint_sha256"] and checksum(pack/receipt["name"])==receipt["sha256"],"wrong verified source")
    h,=(v["child"] for v in frame["anchors"] if v["terminal_pool"]=="active")
    out=[];totals=Counter()
    with ZipFile(pack/receipt["name"]) as z:
        for observed in x["detached"]["anchor_paths"][h]:
            t=observed["review"];item=observed["critical_pair_geometry"]
            tr,_=member(z,receipt,f"{s}/shared-P{t}.trace.json.gz")
            ctx=tr["calls"][str(t)]["context"]
            ctx_keys=[kpair(y) for g in ("red","bal") for y in ctx[g]]
            used={"==".join(v) for v in ctx["kwargs"]["delta_processed_keys"]}
            need(h in ctx_keys and h in used and observed["continuous_active_input"],"not the continuously carried processed case")
            candidates=[k for k in ctx_keys if k not in used and V.size(V.parse_key(k)[0])<=7]
            overlaps=[]
            for k in candidates:
                for inner,outer in ((h,k),(k,h)):
                    left,right=V.parse_key(inner)
                    offset=1+max(V.tvars(left)|V.tvars(right),default=-1)
                    l,r=[transform(a,lambda v:("V",v[1]+offset)) for a in V.parse_key(outer)]
                    for path,part in node_pairs(l):
                        subst=unify(left,part)
                        if subst is None:continue
                        x1,y1=subst(r),subst(replace(l,path,right))
                        oriented=V.orient(x1,y1);size=[V.size(x1),V.size(y1)]
                        causes=[]
                        if x1==y1:causes.append("identical")
                        if max(size)>10:causes.append("over_size")
                        if not V.tvars(x1)|V.tvars(y1):causes.append("closed")
                        if oriented is None:causes.append("not_orientable")
                        if any(V.has_prim_ks(u,ctx["tools"]) for u in (x1,y1)):causes.append("literal_primitives")
                        need(causes,"unexpected open candidate in this explanation")
                        totals.update(causes)
                        overlaps.append({"partner":k,"anchor_position":"inner" if inner==h else "outer",
                                         "path":path,"pair":[V.J(x1),V.J(y1)],"sizes":size,"failed_conditions":causes})
            need(len(candidates)==item["size_and_delta_partner_keys"] and len(overlaps)==item["ordered_unifying_paths"]
                 and not item["distinct_open_pre_filter_images"],"explanation and registered observation disagree")
            out.append({"review":t,"partner_count":len(candidates),"overlaps":overlaps})
    return {"scope":"POSTLOCK_EXPLANATION_ONLY","cohort":o["cohort"],"seed":s,"anchor":h,
            "rows":out,"condition_counts_may_overlap":dict(totals)}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    for name in ("pack","reports","out"):a.add_argument(name,type=Path)
    w=a.parse_args();p=plan_for("confirmatory")
    s,=(s for s in p["seeds"] if any(v["terminal_pool"]=="active" for v in checked_frame(p,s)["anchors"]))
    q=explain(p,s,w.pack,w.reports);write(w.out,q)
    print(s,q["condition_counts_may_overlap"],flush=True)
