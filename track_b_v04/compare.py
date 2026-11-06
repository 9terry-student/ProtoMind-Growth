"""Compare independently trained structural lineages and optionally transplant weights."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from track_b_origin.persistence import write_json

from .interventions import transplant


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lineage(path):
    identities = {}
    for row in read(path)["residual"]:
        cell = row["cell"]
        tag = [cell["action"], cell["fit_experiences"],
               [identities[tuple(parent)] for parent in row["parents"]]]
        identities[cell["cell_id"],cell["revision"]] = hashlib.sha256(json.dumps(tag).encode()).hexdigest()
    return identities


def read_frame(path):
    return torch.load(path, map_location="cpu", weights_only=False)["state"]


def actual_decisions(folder):
    decisions = [r for r in read(folder/"decisions.json") if r["mode"]=="residual"]
    lineages = lineage(folder/"lineage.json")
    applied = [r for r in decisions if r["decision"]==r["attempted"]]
    return decisions, {r["cycle"]:[r["decision"],r["candidate_id"],
                                     [lineages[tuple(c)] for c in r["applied_revisions"]]]
                       for r in applied}


def compare(cpu_root, cuda_root, device=None):
    records = []
    torch.set_num_threads(1)
    for a in sorted(cpu_root.glob("*/result.json")):
        b = cuda_root/a.parent.name/"result.json"
        if not b.exists():
            continue
        cpu, gpu = read(a), read(b)
        ca, c_decisions = actual_decisions(a.parent)
        ga, g_decisions = actual_decisions(b.parent)
        changes = [i for i in sorted(set(c_decisions)|set(g_decisions))
                   if c_decisions.get(i)!=g_decisions.get(i)]
        map_cpu, map_gpu = ({(row["cycle"],row["candidate_id"]):row for row in rows}
                            for rows in (ca,ga))
        common = map_cpu.keys() & map_gpu.keys()
        eligible = sum(map_cpu[key]["eligibility"]==map_gpu[key]["eligibility"] for key in common)
        first = changes[0] if changes else None
        row = dict(run=a.parent.name, experience_equal=cpu["online_hashes"]==gpu["online_hashes"],
                   operation_counts_equal=Counter(e[0] for e in c_decisions.values())==
                                          Counter(e[0] for e in g_decisions.values()),
                   applied_events_equal=c_decisions==g_decisions, first_divergent_cycle=first,
                   common_eligible_equal=[eligible,len(common)],
                   matched_applied=sum(c_decisions[k]==g_decisions[k] for k in c_decisions.keys()&g_decisions.keys()),
                   applied_union=len(set(c_decisions)|set(g_decisions)),
                   numeric_id_independent_lineage_match=[
                       len(set(lineage(a.parent/"lineage.json").values()) &
                           set(lineage(b.parent/"lineage.json").values())),
                       len(set(lineage(a.parent/"lineage.json").values()) |
                           set(lineage(b.parent/"lineage.json").values()))],
                   final_mse=[cpu["final"]["return"]["residual"]["mse"],gpu["final"]["return"]["residual"]["mse"]])
        row["lineage_equal"] = row["numeric_id_independent_lineage_match"][0]==row["numeric_id_independent_lineage_match"][1]
        if first:
            row["at_first_divergence"] = [[r for r in rows if r["cycle"]==first] for rows in (ca,ga)]
            c, g = ({r["candidate_id"]:r for r in rows if r["cycle"]==first} for rows in (ca,ga))
            row["first_decision_mechanism"] = (
                "candidate_set" if c.keys()!=g.keys() else
                "admission_loss_or_support" if any(c[k]["eligibility"]!=g[k]["eligibility"] for k in c)
                else "priority_or_lineage")
        if device:
            cstate = read_frame(a.parent/"checkpoint.pt")
            gstate = read_frame(b.parent/"checkpoint.pt")
            report = transplant(gstate["frames"], cstate["frames"], cstate["config"].gate, device)
            file = b.parent/"crossed_weights_device.json"
            write_json(file,report)
            row["transplant_path"] = file.relative_to(cuda_root.parent).as_posix()
            row["max_weight_delta"] = max(max(frame["weight_delta"].values()) for frame in report)
        records.append(row)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cpu",type=Path)
    parser.add_argument("cuda",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--transplant")
    args = parser.parse_args()
    write_json(args.output, compare(args.cpu,args.cuda,args.transplant))


if __name__=="__main__":
    main()
