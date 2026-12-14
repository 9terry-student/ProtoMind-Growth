"""Observed interval resource and stopping ledger (post-run only)."""
from hashlib import sha256
from pathlib import Path
import json,sys
from .source import ROOT
from .archive import put_atomic
from .retention import results

def detail(p):
    lines=p.read_text().splitlines()
    def selected(s):
        rs=[json.loads(q.split(' ',1)[1]) for q in lines if q.startswith(s+' ')]
        assert len(rs)<=1
        return rs[0] if rs else None
    start=selected("OPEN");stop=selected("CLOSE");tree=selected("TELEMETRY")
    assert start and start["limits"]==[3200*1024**2,1500]
    start["args"]=["<WORK>" if x.startswith("../") else x for x in start["args"]]
    out={"unit":p.name,"open":start,"close":stop,"tree":tree,
         "log_sha256":sha256(p.read_bytes()).hexdigest(),"log_bytes":p.stat().st_size}
    if stop and not stop["sampled_tree_kib"]:
        out["sample_note"]="original tree sample unavailable, not zero usage"
    if stop and tree:
        assert tree["unit"]==start["module"] and tree["exit"]==int(bool(stop["exit"]))
        out["conservative_peak_kib"]=max(stop["peak_kib"],tree["sampled_tree_kib"]+tree["observer_peak_kib"])
    return out

def aggregate(rows):
    mature=[r for r in rows if "-confirmatory-"in r["unit"] or r["unit"].startswith("collect-confirmatory.")]
    complete=[r for r in rows if r["close"]]
    proper=[r for r in complete if r["tree"]]
    def sum_cpu(which):
        return sum(x["close"]["cpu_s"]for x in which if x["close"])
    return dict(total_units=len(rows),complete=len(complete),successes=sum(x["close"]["exit"]==0 for x in complete),
                fault_or_incomplete=[r["unit"]for r in rows if not r["close"] or r["close"]["exit"]],
                metered_cpu_s=sum_cpu(rows),metered_mature_cpu_s=sum_cpu(mature),
                observer_cpu_s=sum(r["tree"]["observer_cpu_s"]for r in proper),
                external_peak_component_kib=max(r["close"]["peak_kib"]for r in complete),
                external_peak_observed_tree_with_observer_kib=max((r["conservative_peak_kib"]for r in proper),default=None),
                unavailable_tree=[r["unit"] for r in rows if not r["tree"]or not r["tree"]["coverage"]],
                min_sampled_availability_kib=min(r["close"]["minimum_available_kib"]for r in complete),
                kill_counts=sorted(set([r["open"]["system"]["oom_kill"]for r in rows]+[r["close"]["system"]["oom_kill"]for r in complete])),
                by_module={m:sum_cpu([r for r in rows if r["open"]["module"]==m]) for m in ("run","report","collect")})

def main(home,cohort):
    logs=home/"logs"
    rows=[detail(p)for p in sorted(logs.glob("*.log"))if p.is_file()and (("-"+cohort+"-")in p.name or p.name.startswith("collect-"+cohort+".")or(cohort=="pilot"and p.name.startswith("control")))]
    out={"scope":"Measured new interval only. Child process totals overlap reported individual actor/log-analysis clocks; within-job totals must not be summed with them. Includes failed/timed exploratory jobs when measured. Counts shared host pressure with no PID-level attribution. The observer's 0.1 s (collector 0.02 s) samples are a lower bound on the actual peak, not a certificate of no other load; original tree zeros are not usage measurements.",
         "cohort":cohort,"measurements":rows,"summary":aggregate(rows)}
    if cohort=="confirmatory":
        out["external_pair_checks"]={p.name:json.loads(p.read_bytes())for p in sorted((home/"admission").glob("pair-*.json"))}
    data=(json.dumps(out,sort_keys=True,separators=(",",":"),ensure_ascii=True)+"\n").encode()
    put_atomic(results(cohort)/(cohort+"_observed_cost.json"),data)
    print(cohort,len(data),sha256(data).hexdigest(),out["summary"])

if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2])
