"""Stable, context-specific and changed-state utility verdicts."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import json
from pathlib import Path

from fkc004.lineage import dump

from .source import CONTEXTS, STAGES


METHODS = ("SINGLE", "REPEAT", "MIX", "SUPPORT", "MDL")


def metrics(rows, method, label):
    scored = [(r[method], r[label]) for r in rows if r[method] is not None]
    pos = [s for s, y in scored if y]
    neg = sorted(s for s, y in scored if not y)
    ranking = None
    if pos and neg:
        ranking = sum(bisect_left(neg, s) + 0.5 * (bisect_right(neg, s) - bisect_left(neg, s))
                      for s in pos) / (len(pos) * len(neg))
    out = {"scored": len(scored), "positives": len(pos), "negative": len(neg), "auc": ranking}
    if method in ("SINGLE", "REPEAT", "MIX"):
        tp = sum(s > 0 for s in pos)
        fp = sum(s > 0 for s in neg)
        out.update(true_positive=tp, false_positive=fp, false_negative=len(pos)-tp,
                   precision=tp / (tp + fp) if tp + fp else None,
                   recall=tp / len(pos) if pos else None)
    return out


def support(trial):
    return {c for c, scores in trial["neutral"].items() if all(s > 0 for s in scores)}


def analyze_stage(stage):
    rows = []
    role = Counter()
    supported_cases = 0
    refactor_only_cases = 0
    for t in stage["trials"]:
        if "rejection" in t:
            role[t["rejection"]] += 1
            continue
        role[f"stable_in_{len(support(t))}_contexts"] += 1
        for per_prefix in t["prefix_scores"].values():
            for c, scores in per_prefix["contexts"].items():
                future = (scores["F0"] > 0, scores["F1"] > 0)
                factored = all(z["net"] > 0 for z in t["refactor"][c])
                supported_cases += any(future)
                refactor_only_cases += factored and not all(future)
                rows.append({**scores, **per_prefix["prior_scores"], "context": c,
                             "short": all(future), "factored": factored})
    metrics_for = lambda group: {endpoint: {m: metrics(group, m, endpoint) for m in METHODS}
                                 for endpoint in ("short", "factored")}
    return {"cases": len(rows), "future_positive_once_or_more": supported_cases,
            "persistent_refactoring_without_persistent_short_gain": refactor_only_cases,
            "unique_proposals_by_role": dict(role), "pooled": metrics_for(rows),
            "by_context": {c: metrics_for([r for r in rows if r["context"] == c]) for c in CONTEXTS}}


def transport(early, late):
    source = {json.dumps(r["body"]): r for r in early["trials"] if "rejection" not in r}
    counts = Counter()
    examples = []
    for t in late["trials"]:
        if not t["transported"]:
            continue
        prior = source.pop(json.dumps(t["body"]))
        if "rejection" in t:
            counts[t["rejection"]] += 1
            continue
        beg, end = support(prior), support(t)
        counts["nonredundant"] += 1
        if not beg and end:
            counts["late_only"] += 1
            examples.append({"body": t["body"], "early": prior["neutral"], "late": t["neutral"]})
        if beg and not end:
            counts["early_only"] += 1
        if beg and end:
            counts["persistent_across_states"] += 1
        if not beg and not end:
            counts["neither"] += 1
    if source:
        raise ValueError("An earlier candidate is missing from the transport test")
    return {"counts": dict(counts), "late_only_witness_bodies": examples}


def summarize(scored):
    results = {}
    comparison = {name: {"qualified_lineages": 0, "wins": 0} for name in ("REPEAT", "MIX")}
    for r in scored["rows"]:
        stage_summaries = {s: analyze_stage(r["stages"][s]) for s in STAGES}
        stage_summaries["transport"] = transport(r["stages"]["EARLY"], r["stages"]["LATE"])
        results[str(r["seed_id"])] = stage_summaries
        mature = stage_summaries["LATE"]["pooled"]["short"]
        for name, report in comparison.items():
            a, b = mature[name], mature["SINGLE"]
            if b["positives"] >= 10 and b["negative"] >= 10:
                report["qualified_lineages"] += 1
                report["wins"] += a["auc"] - b["auc"] >= 0.05
    for m in comparison.values():
        m["signal"] = m["wins"] >= 2
    return {"seeds": results, "comparative_late_signal": comparison}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scored", type=Path)
    p.add_argument("out", type=Path)
    x = p.parse_args()
    dump(x.out, summarize(json.loads(x.scored.read_bytes())))
