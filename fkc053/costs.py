"""Descriptive post-lock resource accounting. Inclusive times overlap the subcomponents."""
import argparse,json
from pathlib import Path
from collections import defaultdict,Counter
from fkc047.run import load
from fkc046.run import blob
def costs(raw,plan):
    out={}
    for arm in ("prefix","native","relational"):
        c=Counter(); examples=[];timeline=[]
        for s in plan["seeds"]:
            f=raw/str(s)/(arm+".json.gz");r=load(f);c["raw_gzip_bytes"]+=f.stat().st_size
            c["step_cpu_s"]+=sum(x["cpu_s"] for x in r["step_times"].values())
            c["step_wall_s"]+=sum(x["wall_s"] for x in r["step_times"].values())
            c["total_cpu_s"]+=r["total"]["cpu_s"]
            c["checkpoint_cpu_s"]+=sum(x["snapshot"]["cpu_s"]+x["measurement"]["cpu_s"] for x in r["sizes"].values())+r["terminal_snapshot"]["cpu_s"]
            c["maxrss_process_kib_max"]=max(c["maxrss_process_kib_max"],r["maxrss_process_kib"])
            for p,t in r["relations"].items():
                cy=r["audit"][p]["cycle"];call=r["calls"][p];last=int(p)==r["final_checkpoint"]["completed_periods"]
                c["native_constructor_cpu_s"]+=call["timing"]["cpu_s"];c["native_revision_cpu_s"]+=t["native_revision"]["cpu_s"]
                c["native_constructor_verifier_calls"]+=call["cost"]["verifier_calls_total"]
                c["native_revision_verifier_calls"]+=cy["revision_ledger"]["verifier_calls_total"]
                c["native_scientific_ordered_monitor_wall_s"]+=call["monitor_callback_wall_ns"]/1e9
                for tag in ("formation_cpu_ns","registration_capture_cpu_ns","traversal_cpu_ns","maintenance_cpu_ns","stamp_cpu_ns"):
                    c[tag.replace("_ns","_s")]+=t.get(tag,0)/1e9
                c["tool_reconstruction_cpu_s"]+=(t["tool_proof"] or {}).get("cpu_s",0)
                c["target_review_cpu_s"]+=sum(x["cost"]["cpu_s"] for x in t["visits"])
                for x in t["visits"]:
                    for n,j in x["operations"].items():c[n+"_target_cpu_s"]+=j["cpu_s"]
                c["peak_serialized_entry_rows_bytes"]=max(c["peak_serialized_entry_rows_bytes"],t["peak_transient_row_bytes"])
                if last:
                    timeline.append({"seed":s,"core_bytes":len(blob(r["final_checkpoint"])),"side_bytes":t["operational_bytes"],
                        "live_edges":len(t["terminal"]["rows"]),"live_row_bytes":len(blob(t["terminal"]["rows"])),
                        "prequalifying_candidates":len(t["terminal"]["inputs"]),"prequalification_bytes":len(blob(t["terminal"]["inputs"])),
                        "unresolved_or_deferred":len(t["terminal"]["pending"])})
        out[arm]={"aggregate":dict(c),"terminal_sizes":timeline}
    return out
if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("raw",type=Path);q.add_argument("registry",type=Path);q.add_argument("out",type=Path);a=q.parse_args()
    with a.out.open("xb") as f:f.write(blob(costs(a.raw,json.loads(a.registry.read_bytes())))+b"\n")

