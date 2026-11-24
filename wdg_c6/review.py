
"""Read-only follow-up diagnostics on frozen 01c6 evidence."""
import gzip
import json
from pathlib import Path
from random import Random
from statistics import mean

from wdg01a.common import check
from wdg_c6.run import HERE, read, worker

EVIDENCE = HERE/"evidence"


def main():
    raw = json.loads(gzip.decompress((EVIDENCE/"primary_raw.json.gz").read_bytes()))
    runs = Path.home()/".local/state/wdg-c6-primary-v1"
    result = {"origin": "EXTERNAL_RESEARCH_AGENT_POSTHOC_DIAGNOSTIC",
              "null_candidates":{},"alias_order_invariance":{}}
    for root, record in raw.items():
        train = record["revisions"]
        decisions = [e["payload"]["lock"]["prediction"]["predictions"]
                     for e in record["journal"] if e["kind"]=="LOCK"]
        if record["condition"] == "null":
            y = read(runs/root/"state.json")["history"]
            d = [v for v in decisions if "observation" in v]
            check(len(d)==len(train), "unexpected training length")
            event = record["state"]["events"][0]
            terminal = event["row_indices"][-4:]
            errors = [y[i][2]-d[i]["forecasts"]["values"]["branch"][0][y[i][1]] for i in terminal]
            result["null_candidates"][root] = {"steps":terminal, "signed_residuals":errors,
                "mean_signed_residual":mean(errors),"mean_absolute_residual":mean(map(abs,errors)),
                "candidate_approval_revision":event["revision"]}
        if record["condition"] == "alias":
            # Primary retained alternating holdout order. Reorder exactly those public inputs.
            # No outcome is sent. The diagnostic tests actual model invariance, not general blindness.
            lock = [v for v in decisions if v.get("scope")=="holdout"][-1]
            indices = list(range(len(lock["observations"])))
            Random(772113).shuffle(indices)
            with worker(runs/root/"state.json") as (rpc, cost):
                rpc("restore",sha256=record["state"]["sha256"])
                pred=rpc("predict",observations=[lock["observations"][j] for j in indices])
            for arm, p in pred["values"].items():
                check(p==[lock["forecast"]["values"][arm][j] for j in indices],"row order changed predictions")
            check(pred["route"]==[lock["forecast"]["route"][j] for j in indices],"row order changed routing")
            check(pred["abstention_flags"]==[lock["forecast"]["abstention_flags"][j] for j in indices],"row order changed abstention flag")
            result["alias_order_invariance"][root] = {
                "fixed_model_predicts_equivariantly":True,"same_root_not_new_science_sample":True,"indices":indices,
                "cost":cost}
    with (EVIDENCE/"posthoc_diagnostics.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(result,f,indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
