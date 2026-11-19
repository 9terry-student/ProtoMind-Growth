"""Independent arithmetic from stored checkpoints and observations; no model/fixture imports."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from zipfile import ZipFile


KEYS = ("A", "B_composed", "C", "B_direct")


def outputs(weights, parent, row):
    _, (x0, x1, x2, x3), observed = row
    (a0, a1, a2), (b0, b1, b2), (c0, c1, c2) = weights
    a, c = a0 + a1*x0 + a2*x3, c0 + c1*x2 + c2*x3
    offset = b0 + b1*x1
    return a, offset + b2*{0: a, 2: c, -1: 0}[parent], c, offset + b2*(observed[parent] if parent >= 0 else 0)


def prediction(state, row):
    scope = state["scope"]
    outside = scope is not None and (row[1][2] > scope["boundary"]) != scope["upper"]
    state = state["fallback"] if outside else state["state"]
    return outputs(state["weights"], state["parent"], row)


def recompute(rows, model):
    data = list(zip(*(prediction(model, r) for r in rows), strict=True))
    scores = {}
    for i, prediction_vector in enumerate(data):
        truth = [r[2][1 if i == 3 else i] for r in rows]
        center = sum(truth) / len(truth)
        scores[KEYS[i]] = 1 - sum((a-b)**2 for a, b in zip(truth, prediction_vector, strict=True)) / sum(
            (y-center)**2 for y in truth)
    return scores


def require_close(actual, reported):
    if actual.keys() != reported.keys() or any(
            not math.isclose(actual[key], reported[key], abs_tol=1e-12, rel_tol=1e-11) for key in actual):
        raise ValueError(f"independent arithmetic disagreement: {actual} != {reported}")


def load(path):
    return json.loads(path.read_bytes())


def development(path):
    claimed = load(path / "RESULTS.json")
    summaries, pairs = {}, {}
    comparisons = (("compose", "full"), ("scope", "full"), ("joint", "full"), ("joint", "scope"),
                   ("joint", "compose"), ("joint", "retirement"), ("joint", "purge"))
    checks = 0
    for world, result in claimed["worlds"].items():
        folder = path / world.replace("/", "_")
        queries = load(folder / "queries.json")
        scores = {}
        for arm, comparison in result["arms"].items():
            checkpoint = load(folder / f"{arm}.json")
            if (checkpoint["world"], checkpoint["arm"]) != (world, arm):
                raise ValueError("misbound development checkpoint")
            pre, post = checkpoint["pre"], checkpoint["post"]
            flat = {}
            for group, rows in queries.items():
                stages = {moment: recompute(rows, checkpoint[moment]) for moment in ("pre", "post")}
                stages["delta"] = {k: stages["post"][k]-stages["pre"][k] for k in KEYS}
                for moment, computed in stages.items():
                    require_close(computed, comparison[group][moment])
                    checks += len(KEYS)
                flat.update({f"{group}_{k}": v for k, v in stages["post"].items()})
                gap = stages["post"]["B_direct"] - stages["post"]["B_composed"]
                require_close({"gap": gap}, {"gap": comparison[group]["post_direct_minus_composed"]})
                flat[f"{group}_direct_minus_composed"] = gap
                flat.update({f"{group}_delta_{k}": v for k, v in stages["delta"].items()})
                checks += 1
            scope = post["scope"]
            scope_error = sum(((scope is None or (row[1][2] > scope["boundary"]) == scope["upper"])
                               != (group == "current")) for group, rows in queries.items() for row in rows)
            scope_error /= sum(len(rows) for rows in queries.values())
            c_before = pre["state"]["weights"][2]
            c_preserved = all(
                state is None or state["weights"][2] == c_before for state in (post["state"], post["fallback"]))
            require_close({"scope_error": scope_error}, {"scope_error": comparison["scope_error"]})
            if c_preserved != comparison["C_preserved"]:
                raise ValueError("C coefficient mismatch")
            flat.update(scope_error=scope_error, C_preserved=int(c_preserved))
            checks += 2
            scores[arm] = flat
        summaries[world] = scores
        pairs[world] = {f"{a}-{b}": {k: scores[a][k]-scores[b][k] for k in scores[a]} for a, b in comparisons}
        pairs[world]["interaction"] = {k: scores["joint"][k]-scores["scope"][k]-scores["compose"][k]+scores["full"][k]
                                       for k in scores["full"]}
    means = {}
    for family in ("all", *dict.fromkeys(item["family"] for item in claimed["worlds"].values())):
        worlds = [key for key, item in claimed["worlds"].items() if family in ("all", item["family"])]
        means[family] = {
            arm: {key: math.fsum(summaries[world][arm][key] for world in worlds)/len(worlds)
                  for key in stats}
            for arm, stats in next(iter(summaries.values())).items()}
    return {"scope": claimed["scope"], "worlds": len(summaries), "arms_per_world": len(comparisons)-1,
            "verified_values": checks, "means": means, "paired_world_deltas": pairs,
            "independence": "separate arithmetic implementation; same team and synthetic data"}


def historical(archive, expected_sha):
    if sha256(archive.read_bytes()).hexdigest() != expected_sha:
        raise ValueError("historical archive does not match its prior readback receipt")
    with ZipFile(archive) as z:
        index = json.loads(z.read("SHA256SUMS.json"))
        if sorted(z.namelist()) != sorted(["SHA256SUMS.json", *index]):
            raise ValueError("unexpected archive member roster")
        for path, expected in index.items():
            data = z.read(path)
            if len(data) != expected["size"] or sha256(data).hexdigest() != expected["sha256"]:
                raise ValueError(f"archive member mismatch: {path}")
        root = "synthetic-fresh/"
        units = [n for n in z.namelist() if n.startswith(root) and n.endswith("/UNIT.json")]
        if len(units) != 5:
            raise ValueError("changed historical world roster")
        results = {}
        checks = 0
        for name in units:
            unit = json.loads(z.read(name))
            folder = name.rsplit("/", 1)[0]
            two = unit["two"]
            checkpoints = {}
            arm_scores = {}
            for arm in ("11", "01", "retirement", "purge"):
                arm_scores[arm] = {}
                for phase in ("pre", "post"):
                    key = f"two-{arm}-{phase}.json"
                    data = z.read(f"{folder}/{key}")
                    checkpoint = json.loads(data)
                    if (checkpoint["world"], checkpoint["arm"], checkpoint["phase"]) != (unit["id"], arm, phase):
                        raise ValueError("historical checkpoint identity changed")
                    if sha256(data).hexdigest() != unit["checkpoints"][key]:
                        raise ValueError("historical checkpoint digest mismatch")
                    state = checkpoint["state"]
                    model = {"state": state, "scope": None}
                    checkpoints[arm, phase] = model
                    for group, rows in (("normal", two["normal_queries"]), ("post_regime", two["post_queries"])):
                        observed = recompute(rows, model)
                        if group == "post_regime":
                            observed["C"] = recompute(two["post_C_queries"], model)["C"]
                        recorded = two["arms"][arm][group][phase].copy()
                        recorded["B_composed"] = recorded.pop("B")
                        require_close(observed, recorded)
                        checks += len(KEYS)
                        arm_scores[arm].setdefault(group, {})[phase] = observed

            pre = checkpoints["11", "pre"]["state"]
            post = checkpoints["11", "post"]["state"]
            q = two["post_queries"]
            if pre["parent"] != 0 or post["parent"] != 0:
                raise ValueError("A parent path was not preserved")
            a_only = {"state": {"parent": 0, "weights": [post["weights"][0], *pre["weights"][1:]]}, "scope": None}
            b_only = {"state": {"parent": 0, "weights": [
                pre["weights"][0], post["weights"][1], pre["weights"][2]]}, "scope": None}
            pieces = {"direct_sse": 0.0, "upstream_sse": 0.0, "cross_sse": 0.0, "composed_sse": 0.0}
            for row in q:
                a, b, _, direct = prediction(checkpoints["11", "post"], row)
                e_direct = direct - row[2][1]
                e_upstream = post["weights"][1][2] * (a - row[2][0])
                pieces["direct_sse"] += e_direct**2
                pieces["upstream_sse"] += e_upstream**2
                pieces["cross_sse"] += 2 * e_direct * e_upstream
                pieces["composed_sse"] += (b - row[2][1])**2
            require_close({"sse": pieces["composed_sse"]},
                          {"sse": pieces["direct_sse"] + pieces["upstream_sse"] + pieces["cross_sse"]})
            trace = two["arms"]["11"]["trace"]
            results[unit["id"]] = {
                "observed": {"events": trace["events"], "selected": trace["selected"], "fit_ids": trace["fit_ids"],
                             "replay_ids": trace["replay"], "direct_gate_decisions": trace["decisions"],
                             "parents": [pre["parent"], post["parent"]],
                             "scores": arm_scores, "C_weights_preserved": pre["weights"][2] == post["weights"][2],
                             "composed_B_sse_components": pieces},
                "evaluator_counterfactual_B_R2": {"post_A_pre_B": recompute(q, a_only)["B_composed"],
                                                   "pre_A_post_B": recompute(q, b_only)["B_composed"]},
            }
        return {"scope": "HISTORICAL_DEVELOPMENT_EVIDENCE_ONLY", "archive_sha256": expected_sha,
                "archive_members_verified": len(index), "verified_score_values": checks, "worlds": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("historical", "development"))
    parser.add_argument("path", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    result = historical(args.path, args.sha256) if args.mode == "historical" else development(args.path)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
