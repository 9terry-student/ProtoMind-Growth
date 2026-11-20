"""Evaluator-only routing interventions on archived exploratory checkpoints."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from .audit import load, recompute, require_close


def score_routes(checkpoint, queries):
    post = checkpoint["post"]
    models = {
        "deployed": post,
        "active_everywhere": {"scope": None, "state": post["state"]},
    }
    fallback = post["fallback"]
    if fallback is not None:
        models["fallback_everywhere"] = {"scope": None, "state": fallback}
    scores = {}
    for group, rows in queries.items():
        routes = {name: recompute(rows, model) for name, model in models.items()}
        if fallback is not None:
            # This schedule is evaluator-held and never becomes a Core input.
            reference = "fallback_everywhere" if group == "prior" else "active_everywhere"
            routes["evaluator_regime_route"] = routes[reference]
        scores[group] = routes
    return scores


def run(archive):
    pins = load(Path("evidence/c15_causal/FROZEN_INPUTS.json"))
    anchor = pins["prior_authenticated_archive_sha256"]
    if sha256(archive.read_bytes()).hexdigest() != anchor:
        raise ValueError("formative archive bytes do not match their previously retained pin")
    with ZipFile(archive) as source:
        def member(relative):
            raw = source.read("source/evidence/c15_followup_b/" + relative)
            if sha256(raw).hexdigest() != pins["files"][relative]["prior_authenticated_sha256"]:
                raise ValueError(f"unexpected formative member: {relative}")
            return json.loads(raw)

        worlds = {}
        records = member("development/RESULTS.json")["worlds"]
        for world, record in records.items():
            root = "development/" + world.replace("/", "_")
            queries = member(root + "/queries.json")
            arms = {}
            for arm in ("scope", "joint"):
                checkpoint = member(f"{root}/{arm}.json")
                if (checkpoint["world"], checkpoint["arm"]) != (world, arm):
                    raise ValueError("misbound formative checkpoint")
                scores = score_routes(checkpoint, queries)
                for group, routes in scores.items():
                    require_close(routes["deployed"], record["arms"][arm][group]["post"])
                arms[arm] = scores
            worlds[world] = {"family": world.split("/")[1], "arms": arms}

    summaries = {}
    for family in sorted({row["family"] for row in worlds.values()}):
        summaries[family] = {}
        for arm in ("scope", "joint"):
            records = [row["arms"][arm] for row in worlds.values() if row["family"] == family]
            scoped = [row for row in records if "evaluator_regime_route" in row["prior"]]
            summaries[family][arm] = {
                "worlds": len(records),
                "scope_deployed_worlds": len(scoped),
                "scoped_world_mean_R2": {
                    group: {route: {key: mean(row[group][route][key] for row in scoped)
                                    for key in scoped[0][group][route]}
                            for route in scoped[0][group]}
                    for group in ("prior", "current")
                } if scoped else {},
            }
    return {
        "scope": "EVALUATOR_ONLY_FORMATIVE_ROUTING_COUNTERFACTUAL",
        "archive_sha256": anchor,
        "worlds": worlds,
        "summaries": summaries,
        "verified_deployed_r2_values": len(worlds) * 2 * 2 * 4,
        "new_fit_calls": 0,
        "independent_confirmation_worlds": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.archive)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, allow_nan=False, indent=2)
        output.write("\n")
