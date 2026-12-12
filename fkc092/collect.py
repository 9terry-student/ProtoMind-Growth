"""Apply the registered A/B decisions. Zero effects, losses and limited searches are retained."""
import argparse,json
from collections import Counter
from pathlib import Path
from fkc046.run import blob
from fkc054.run import checksum
from fkc053.verify import need
from .source import ROOT,ARMS,plan_for
from .archive import put_atomic


def decision(p,rows):
    pilot=p["cohort"]=="pilot";seeds=p["seeds"];m=p["minimum"]
    need([z["seed"] for z in rows]==seeds and all(z["status"]=="PASSED" and z["period"]==p["periods"]
         and z["cohort"]==p["cohort"] for z in rows),"missing trajectory")
    def which(layer,k):
        return [z["seed"] for z in rows if z[layer][k]]
    A={k:which("A",k) for k in rows[0]["A"]}
    B={k:which("B",k) for k in ("local_C_only","local_C_only_same_visits","reciprocal_loss")}
    diagnostics=Counter();traces=Counter();calls={a:Counter() for a in ("R","Q","observed")}
    for z in rows:
        diagnostics.update(z["timeline"]["counts"]);traces.update(z["B"]["tally"])
        for a in calls:calls[a].update(z["resource"]["memory"][a]["decisions"])
    tech=all(z["A"]["conformance"] for z in rows)
    natural=all(len(A[k])>=m for k in ("preserved_earlier_joint","prior_referral","prior_nondestructive"))
    joint=all(len(A[k])>=m for k in ("prior_joint_referral","prior_joint_nondestructive"))
    actual=len(B["local_C_only"])>=m
    matched=len(B["local_C_only_same_visits"])>=m
    def verdict(ok):
        return "CALIBRATION_ONLY" if pilot else "SUPPORTED" if ok else "NOT_ESTABLISHED"
    return {"A":A,"B":B,"A_technical":verdict(tech),"A_natural_nonvacuity":verdict(natural),
            "A_registered":verdict(tech and natural),"A_joint_subset":verdict(joint),
            "B_local":verdict(actual),"B_equal_visits":verdict(matched),
            "observed_reciprocal_loss":bool(B["reciprocal_loss"]),"historical_counts":dict(diagnostics),
            "functional_counts":dict(traces),"assessment_counts":{k:dict(v) for k,v in calls.items()},
            "unmatched_review_histories":[z["seed"] for z in rows if any(u!=v for _,u,v in z["B"]["review_spending"])],
            "unmatched_vocabulary_histories":[z["seed"] for z in rows if z["B"]["incomparable"]],
            "automatic_promotion":False}


def collect(p,d):
    c=p["cohort"];target=ROOT/"results"
    controls=json.loads((d/"test-control.json").read_bytes())
    seam=json.loads((d/f"test-{c}.json").read_bytes())
    need(len(controls["reader_corruptions_rejected"])==12 and controls["rejected_schedule"]==2 and
         seam["source_equivalent"] and seam["learning_steps"]==0 and not seam["attributed_historical_events"]
         and seam["seed"]==(54001 if c=="pilot" else 54101),"control or migration failure")
    rows=[];seals=[]
    for s in p["seeds"]:
        report=d/(c+"-reports")/f"{s}.json";row=json.loads(report.read_bytes())
        receipt=json.loads((d/(c+"-pack")/f"{s}.json").read_bytes())
        z=d/(c+"-pack")/receipt["name"]
        need(row["binding"]==receipt and receipt["sha256"]==checksum(z),"changed raw evidence")
        put_atomic(target/z.name,z.read_bytes())
        rows.append(row);seals.append(receipt)
    mark=decision(p,rows)
    resources={"native_verified_boundaries":[{"period":z["period"],"seed":z["seed"],
        "state_digest":z["end_state"],"formation_head":z["formation_head"]} for z in rows],
        "raw_archives_bytes":sum(x["bytes"] for x in seals),
        "seam":seam["resources"],"workers":{m:{k:sum(z["resource"]["workers"][m][k] for z in rows)
                       for k in ("cpu_s","wall_s","period_cpu_s")} for m in ARMS},
        "max_worker_peak_kib":max(z["resource"]["workers"][m]["peak_kib"] for m in ARMS for z in rows),
        "verifier_cpu_s":sum(z["resource"]["verifier"]["cpu_s"] for z in rows),
        "scope":"Independent fresh histories, four-period decisions. CPU sums are worker costs, not elapsed wall time. Raw per-worker ledgers contain memory and period costs."}
    for name,body in (("verification",{"cohort":c,"status":"PASSED","complete":True,**mark,"lineages":rows}),
                      ("archive_receipts",seals),("resource_and_scope",resources),("boundary",seam)):
        put_atomic(target/f"{c}_{name}.json",blob(body)+b"\n")
    if c=="pilot":put_atomic(target/"controls.json",blob(controls)+b"\n")
    print(c,mark["A"],mark["B"],flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("cohort");a.add_argument("home",type=Path)
    q=a.parse_args();collect(plan_for(q.cohort),q.home)
