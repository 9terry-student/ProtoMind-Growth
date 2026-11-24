
"""Bounded evidence retrieval assay with identical frozen documents in both views."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

from wdg01a.common import check, digest, encode
from wdg_c6.run import HERE, ROOT, read, stamp

TEMPLATES = {
    "wm-interference": ["revisit_old_and_new_with_same_observations", "cross_no_route_and_overwrite"],
    "planning": ["prefer_matched_related_slot_ablation", "require_downstream_forecast_and_real_goal"],
    "fixed-capacity": ["compare_same_state_node_removal_and_fixed_capacity", "match_experience"],
    "selective-reuse": ["factor_source_mute_vs_local_structure_block", "separate_generalization_from_relearning"],
}


def links(rows):
    by_id = {r["id"]: r for r in rows}
    distances = {r["id"]: set(r["links"]) & by_id.keys() for r in rows}
    for k, others in list(distances.items()):
        for other in list(others):
            distances[other].add(k)
    return distances


def order_linked(rows, graph, topic):
    ent = {r["id"]: r for r in rows}
    direct = {r["id"] for r in rows if r["topic"] == topic}
    front = direct
    corridor = dict.fromkeys(direct, 0)
    while front:
        step = min(corridor[k] for k in front)+1
        front = set.union(*(graph[k] for k in front)) - corridor.keys()
        corridor.update(dict.fromkeys(front, step))
    ranked = sorted(ent, key=lambda k: (corridor.get(k, 999), k))
    success = next((k for k in ranked if ent[k]["kind"] == "partial-success"), None)
    counterexample = next((k for k in ranked if ent[k]["kind"] == "counterexample"), None)
    summary_ids = {success, counterexample} - {None}
    return [ent[k] for k in [*sorted(summary_ids),*(k for k in ranked if k not in summary_ids)]]


def decide(parsed, graph, topic):
    direct = {r["id"] for r in parsed if r["topic"] == topic}
    ids = {r["id"] for r in parsed}
    neighbors = {v for k in direct for v in graph[k]} & ids
    reaches = direct | neighbors
    reaches |= {v for k in reaches for v in graph[k]} & ids
    useful = [r for r in parsed if r["id"] in reaches]
    failures = sorted(r["id"] for r in useful if r["kind"] == "counterexample")
    positives = sorted(r["id"] for r in useful if r["kind"] == "partial-success")
    trials = TEMPLATES[topic] if failures and positives else None
    return {"paired_evidence": bool(trials), "template": trials,
            "positive": positives, "counterexample": failures, "access": [r["id"] for r in parsed],
            "hypothesis_origin": "EXTERNAL_RESEARCH_AGENT_FIXED_TEMPLATE"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    check(stamp() == read(HERE/"frozen.json"), "method freeze mismatch")
    source = (HERE/"knowledge.json").read_bytes()
    original = json.loads(source)
    graph = links(original)
    setup = read(HERE/"design.json")["method"]
    raw = []
    began = process_time()
    for trial in range(setup["trials"]):
        facts = original.copy()
        Random(771920+trial).shuffle(facts)
        for topic in setup["queries"]:
            indexed = order_linked(facts,graph,topic)
            for quota in setup["budget"]:
                a = decide(facts[:quota],graph,topic)
                b = decide(indexed[:quota],graph,topic)
                raw.append({"trial": trial, "topic": topic, "budget": quota, "flat": a, "indexed": b})
    cpu = process_time()-began
    counts = {}
    for n in setup["budget"]:
        eligible = [r for r in raw if r["budget"] == n]
        counts[n] = {k: Counter(r[k]["paired_evidence"] for r in eligible)[True] for k in ("flat","indexed")}
    decisions = {k: {r["topic"]: r[k]["template"] for r in raw if r["trial"] == 0 and r["budget"] == 8}
                 for k in ("flat","indexed")}
    check(decisions["flat"] == decisions["indexed"], "view changed the full evidence decision")
    pick = counts[4]
    n = setup["trials"]*len(setup["queries"])
    result = {"source_bytes": len(source), "source_sha256": sha256(source).hexdigest(), "identical_input_bytes": True,
              "index_policy": "full metadata preprocessing allowed; indexed limit is evidence-body inspection",
              "preprocessed_records": len(original), "index_edges": sum(len(v) for v in graph.values())//2,
              "fixed_templates": TEMPLATES, "trials_by_budget": n, "counts": counts, "decisions_full_budget": decisions,
              "status": "SUPPORTED_RETRIEVAL_FIXTURE_DEV" if (pick["indexed"]-pick["flat"])/n >= .20
                  and counts[8]["indexed"] >= counts[8]["flat"] else "FALSIFIED_RETRIEVAL_FIXTURE_DEV",
              "laboratory_comparison": "same deterministic policy and input, no model-agent generation",
              "llm_tokens": 0, "policy_loop_cpu_seconds": cpu, "selection_trace": raw}
    with args.output.open("xb") as h:
        h.write(encode(result)+b"\n")


if __name__ == "__main__":
    main()
