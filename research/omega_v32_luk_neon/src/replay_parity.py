"""Replay a v3.1 LateRank / RSL lifetime in NumPy and compare natural events with the torch receipt."""
import json, sys, time
from functools import lru_cache
from core_luk import Core, RankCore
from nn_np import scores
from world_luk import EPISODES, LIFE, make

def life(fam, root, core, blocks=LIFE):
    rows = []
    for b in range(blocks):
        @lru_cache(maxsize=None)
        def item(s):
            return make(fam, root, s, b, EPISODES["certification" if s == "validation" else s])
        tr, ho = item("train"), item("heldout")
        pre = scores(core.predict(ho), ho[0])
        row, born, _ = core.step(tr, lambda: item("selection"), lambda: item("validation"))
        row["heldout"] = pre
        rows.append(row)
    return rows

def compare(run, fam, root, arm):
    d = json.load(open(f"/home/claude/v31data/runs/{run}/{fam}__{root}.json"))
    core = RankCore(root, arm == "LateRank") if run == "rslRank004" else Core(root, arm)
    t = time.process_time()
    rows = life(fam, root, core)
    cpu = time.process_time() - t
    ref = d["arms"][arm]
    ev_np = [(e["event"], e["block"], e.get("accepted"), e.get("depth")) for e in core.events]
    ev_t = [(e["event"], e["block"], e.get("accepted"), e.get("depth")) for e in ref["events"]]
    first_div = next((k for k, (a, b) in enumerate(zip(ev_np, ev_t)) if a != b), None)
    nll_np = sum(r["heldout"]["nll"] for r in rows) / len(rows)
    nll_t = sum(r["heldout"]["nll"] for r in ref["curve"]) / len(ref["curve"])
    maxdiff = max(abs(a["online_prequential"] - b["online_prequential"]) for a, b in zip(rows, ref["curve"]))
    return {"run": run, "family": fam, "root": root, "arm": arm, "numpy_cpu": cpu, "torch_cpu": ref["resources"]["cpu"],
            "events_equal": ev_np == ev_t, "first_divergence_index": first_div, "n_np": len(ev_np), "n_t": len(ev_t),
            "certify_np": [e[1:] for e in ev_np if e[0] == "certify"], "certify_t": [e[1:] for e in ev_t if e[0] == "certify"],
            "mean_nll_np": nll_np, "mean_nll_t": nll_t, "max_online_prequential_diff": maxdiff}

if __name__ == "__main__":
    run, fam, root, arm = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    r = compare(run, fam, root, arm)
    print(json.dumps(r))
