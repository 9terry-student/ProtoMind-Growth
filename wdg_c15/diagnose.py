"""Descriptive audit of retained results, without any additional environment actions."""
import gzip
import json
from statistics import mean

from wdg01a.common import encode
from wdg_c3.analyze import normalize_journal
from wdg_c15.analyze import OUT
from wdg_c15.world import PATHS, World, design


def load(family):
    raw = gzip.decompress((OUT/f"{family}_primary.json.gz").read_bytes())
    for row in json.loads(raw):
        state_path = OUT/(family+"_states")/f"primary_{row['root']}.json.gz"
        yield row,json.loads(gzip.decompress(state_path.read_bytes()))


def main():
    hidden = []
    selection = {}
    for family in ("local_contact","primitive_change","hidden_contact"):
        truth_matches = 0
        for row,state in load(family):
            e = state["edits"]
            w = World(design(row["index"]))
            t = e.get("target",[])[:2]
            correct = [w.action,w.channel] if family=="primitive_change" else [PATHS.index(w.path),w.channel]
            truth_matches += t==correct
            if family=="hidden_contact":
                receipt = normalize_journal(row["journal"])[4][1]
                cases = [r for r in receipt["outcome"] if r["eta"]==-1]
                hidden.append({"root":row["root"],"train":e["training_support"],"validation":e["validation_support"],
                               "validation_gain":e["pair_gain"],"delta":e["delta"],"selected_scope_count":len(e["candidate_order"])-13,
                               "risky_path_chosen":{k:sum(c["in_scope"][c["actual"][k]["choice"]] for c in cases)
                                                    for k in ("held","selective","wrong")},"count":len(cases),
                               "holdout_mse_change":row["scores"]["selective"]["mse"]-row["scores"]["held"]["mse"]})
        selection[family] = truth_matches
    result = {"literal_path_or_action_and_sensor_match":selection,"hidden_roots":len(hidden),
              "hidden_holdout_starts":sum(x["count"] for x in hidden),
              "hidden_risky_path_counts":{k:sum(x["risky_path_chosen"][k] for x in hidden) for k in ("held","selective","wrong")},
              "median_or_mean_support":{"mean_fit":mean(x["train"] for x in hidden),"mean_validation":mean(x["validation"] for x in hidden)},
              "hidden_holdout_mse_worsened":sum(x["holdout_mse_change"]>0 for x in hidden),
              "hidden_cases":hidden}
    with (OUT/"descriptive_failure_audit.json").open("xb") as f:
        f.write(encode(result)+b"\n")
    print(encode({k:v for k,v in result.items() if k!="hidden_cases"}).decode())


if __name__=="__main__":
    main()
