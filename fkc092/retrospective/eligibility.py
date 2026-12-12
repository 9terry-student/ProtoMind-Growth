"""Post hoc diagnostic on historical referral gaps; never a new registered vote."""
import argparse,gzip,json
from hashlib import sha256
from collections import Counter,defaultdict
from zipfile import ZipFile
from fkc046.run import blob
from fkc053.verify import need,raw,kpair
from fkc054.run import checksum
from ..archive import put_atomic
from ..source import ROOT

def analyze(z):
    s=z["seed"];signature=z["binding"];pack=ROOT/"results"/signature["name"]
    need(checksum(pack)==signature["sha256"],"changed capsule")
    with ZipFile(pack) as f:
        n=f"{s}/R.json.gz";doc=f.read(n)
        need(sha256(doc).hexdigest()==signature["members"][n],"changed pairing")
        trace=json.loads(gzip.decompress(doc))["trace"]
    pages=trace["relations"]
    earlier=[];rows=[];counts=Counter()
    held={int(t):{k for h in page["held_out"] for k in h} for t,page in pages.items()}
    for gap in z["timeline"]["historical_referral_gaps"]:
        p=gap["period"];page=pages[str(p)]
        roots=set(page["roots"]);removed={r for _,r,_ in page["native_changes"]}
        eligible={raw(r) for group in page["first_output"] for r in group}
        before=set(page["start_q"])
        by_child=defaultdict(list)
        for t,j,c,ps in earlier:
            names={c,*ps}
            for u in sorted(roots&names):
                for v in sorted((eligible&names)-roots-before):
                    boundary=[i for i in range(t,p,4) if not {u,v}<=held[i]]
                    by_child[v].append({"former":u in removed,"co":u in ps and v in ps,"trigger":u,
                         "previous":t,"slot":j,"child":c,"parents":ps,"boundary_absences":boundary,
                         "missing_child":[i for i in range(t,p,4) if c not in held[i]]})
        need(sorted(by_child)==gap["outside_initial_queue"],"inconsistent cohort or gap count")
        tested={kpair([d["orig_lhs"],d["orig_rhs"]]) for d in trace["audit"][str(p)]["revision"]["decision_log"]}
        for target,records in sorted(by_child.items()):
            counts["not_queued"]+=1
            cont=[r for r in records if r["former"] and not r["boundary_absences"]]
            alt=[r for r in cont if r["co"] and r["missing_child"]]
            late=[v for v in page["visits"] if v["target"]==target]
            if cont:counts["joint_or_direct_surviving_boundary_pair"]+=1
            if alt:counts["co_survivors_with_retired_child"]+=1
            if target in tested:counts["not_queued_but_native_decision"]+=1
            if late:counts["later_assessed"]+=1
            if alt and target not in tested and not late:
                counts["co_survivors_without_logged_assessment_at_tick"]+=1
            rows.append({"period":p,"target":target,"native_decision":target in tested,
                         "later_charged":[v["action"] for v in late],"records":records})
        earlier.extend((p,i,e["child"],e["parents"]) for i,e in enumerate(page["events"]) if e["parents"])
    return {"seed":s,"summary":dict(counts),"gaps":rows}

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("cohort",choices=("pilot","confirmatory"))
    c=a.parse_args().cohort
    result=json.loads((ROOT/"results"/(c+"_verification.json")).read_bytes())
    need(result["complete"] and result["status"]=="PASSED","pending registered decisions")
    rows=[analyze(z) for z in result["lineages"]]
    out={"cohort":c,"scope":"Exploratory. Count distinct (seed, review, target). Boundary presence means held at every recorded intervening review end including formation; it cannot exclude within-review gaps. Trigger must be an old key of actual native deletion or modification. A missing logged decision need not mean there was no computation, or that intervention would be beneficial.","lineages":rows}
    put_atomic(ROOT/"retrospective"/(c+"_eligibility.json"),blob(out)+b"\n")
    print(c,[(r["seed"],r["summary"]) for r in rows])
