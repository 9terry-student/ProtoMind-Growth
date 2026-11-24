
"""Preserve completed and failed tenures, verify receipts, and score frozen gates."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from wdg01a.common import check, digest, encode
from wdg_c3.analyze import failed_journals, normalize_journal
from wdg_c6.run import HERE, read

DST = HERE/"evidence"
SOURCE = Path.home()/".local/state"


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as fd:
        fd.write(payload)


def normalized(value):
    return {**{k:v for k,v in value.items() if k not in {"cost","isolation","journal","restore"}},
            "isolation": {k:v for k,v in value["isolation"].items() if k!="mount"},
            "restore": {k:v for k,v in value["restore"].items() if k!="resources"} if value["restore"] else None,
            "journal": normalize_journal(value["journal"])}


def score(row, gate):
    scores = row["scores"]
    final = scores["72"]["metrics"]
    ma = lambda arm: mean(final[arm]["mse_by_regime"])
    rr = lambda arm: mean(final[arm]["regret_by_regime"])
    branch = final["branch"]
    retention = branch["mse_by_regime"][0] - scores["24"]["metrics"]["branch"]["mse_by_regime"][0]
    gain = rr("overwrite") - rr("branch")
    mse_ratio = 1-ma("branch")/ma("route_block") if ma("route_block") else 0.0
    strong = rr("branch")-rr("rff_replay")
    passed = gain >= gate["regret_improvement_against_overwrite"] and mse_ratio >= gate[
        "mse_relative_against_route_block"] and retention <= gate["max_legacy_mse_increase"] and strong <= gate[
        "max_regret_excess_vs_rff"]
    return {"condition": row["condition"], "family": row["family"],"promotions": row["state"]["events"],
            "branch_sizes": row["state"]["branch_sizes"], "holdout": scores, "gain_vs_overwrite": gain,
            "mse_relative_gain_vs_route_block": mse_ratio, "legacy_mse_change": retention,
            "regret_excess_vs_rff": strong, "separable_joint_gate": passed if row["condition"]=="separable" else None}


def main():
    sets = {}
    custody = {}
    cfg = read(HERE/"design.json")
    costs = {}
    matches = {}
    for variant in ("primary","replay"):
        path = SOURCE/f"wdg-c6-{variant}-v1"
        rows = {}
        for spec in cfg["roots"]:
            key = str(spec["root"])
            folder = path/key
            row = read(folder/"result.json")
            rows[key] = row
            check({k: row.get(k) for k in spec} == spec, "root identity drift")
            if row["status"] != "COMPLETED":
                row["prefix"] = failed_journals(folder)
                continue
            raw = (folder/"state.json").read_bytes()
            hashed = sha256(raw).hexdigest()
            check(hashed == row["state"]["sha256"] and len(raw) == row["state"]["bytes"], "state bytes differ")
            saved = json.loads(raw)
            check(digest(saved["history"]) == row["revisions"][-1]["history_sha"], "observation branch differs")
            file_name = f"states/{variant}/{key}.json.gz"
            write(DST/file_name, gzip.compress(raw,mtime=0))
            custody[f"{variant}/{key}"] = {**row["state"],"path":file_name}
        sets[variant] = rows
        write(DST/f"{variant}_raw.json.gz", gzip.compress(encode(rows)+b"\n",mtime=0))
        done = [r for r in rows.values() if r["status"]=="COMPLETED"]
        costs[variant] = {"learner_cpu_seconds": sum(r["cost"]["cpu"] for r in done),
                          "evaluator_cpu_seconds": sum(r["cost"]["evaluator_cpu"] for r in done),
                          "max_learner_peak_rss_kib": max((r["cost"]["rss"] for r in done), default=None),
                          "train_actions": len(done)*cfg["training_rows"],"cue_observations": len(done)*cfg["training_rows"],
                          "holdout_actions_all_arms": sum(len(r["scores"])*40*len(r["scores"]["72"]["metrics"]) for r in done),
                          "wallet_paid_units": 0, "max_root_wall":max((r["cost"]["wall_seconds"] for r in done),default=None)}
    assessed = {}
    for key,row in sets["primary"].items():
        rep = sets["replay"][key]
        valid = row["status"]==rep["status"]=="COMPLETED"
        matches[key] = normalized(row)==normalized(rep) if valid else "TECHNICAL_HOLD"
        if row["status"]=="COMPLETED":
            assessed[key] = score(row, cfg["science_gate"])
        else:
            assessed[key] = row
    positive = sum(r.get("separable_joint_gate") is True for r in assessed.values())
    null = sum(bool(r.get("promotions")) for r in assessed.values() if r["condition"]=="null")
    gate = cfg["science_gate"]
    status = "INCONCLUSIVE"
    if all(x is True for x in matches.values()):
        passed = positive >= gate["minimum_pass_separable_roots"] and null <= gate["max_null_false_promotions"]
        status = "SUPPORTED_DEV" if passed else "FALSIFIED_DEV"
    summary = {"status": status, "separable_count_passed": positive,"null_promotions":null,"gate":gate,"root_scores":assessed,
               "matches":matches,"costs":costs,
               "restore_primary":sets["primary"][str(cfg["restore_root"])]["restore"],
               "archive_hmac": "authenticated inside run; archive verified digest chain without archived signing key"}
    method = read(SOURCE/"wdg-c6-method-v1.json")
    write(DST/"method_raw.json.gz", gzip.compress(encode(method)+b"\n",mtime=0))
    write(DST/"state_custody.json", (json.dumps(custody, indent=2)+"\n").encode())
    write(DST/"summary.json",(json.dumps(summary, indent=2)+"\n").encode())
    print(json.dumps({k:v for k,v in summary.items() if k!="root_scores"},indent=2))
    print(json.dumps({k:v for k,v in method.items() if k in {"source_bytes","status","counts","policy_loop_cpu_seconds","llm_tokens"}},indent=2))


if __name__ == "__main__":
    main()
