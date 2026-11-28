"""Deterministic re-run of LateRank / ProbeChoose / LearnUse lives with checkpoint export (npz) and
lineage receipts; verifies training hashes, events and mean NLL against the recorded run."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import run_life_luk as R
from nn_np import scores
from world_luk import EPISODES, LIFE, byte_hash, make

def job(a):
    fam, root, arm, ref_path, outdir = a
    ref = next(x for x in json.load(open(ref_path))["results"] if x["family"] == fam and x["root"] == root and x["arm"] == arm)
    core = R.build(arm, root)
    nll = []
    for b in range(LIFE):
        @lru_cache(maxsize=None)
        def item(s):
            return make(fam, root, s, b, EPISODES["certification" if s == "validation" else s])
        tr, ho = item("train"), item("heldout")
        assert byte_hash(tr[:2]) == ref["training_hashes"][b]
        nll.append(scores(core.predict(ho), ho[0])["nll"])
        core.step(tr, lambda: item("selection"), lambda: item("validation"))
    ev = [(e.get("event"), e.get("block"), e.get("accepted"), e.get("depth"), e.get("adopt")) for e in core.events]
    evr = [(e.get("event"), e.get("block"), e.get("accepted"), e.get("depth"), e.get("adopt")) for e in ref["events"]]
    arrays = {f"backbone/{k}": v for k, v in core.base.p.items()}
    lineage = []
    for i, (k, rv) in enumerate(core.bank.items()):
        for kk, v in rv.model.p.items():
            arrays[f"rev{i}/model/{kk}"] = v
        anc = rv.anchor.child if hasattr(rv.anchor, "child") else rv.anchor
        for kk, v in anc.p.items():
            arrays[f"rev{i}/anchor/{kk}"] = v
        lineage.append({"slot": i, "key": k, "parent": rv.parent, "depth": rv.depth, "birth": rv.birth, "certified": rv.certified,
                        "kind": rv.model.kind, "initial_seed": rv.model.initial_seed, "witness_sha256": rv.witness_hash,
                        "anchor_bus_key": getattr(rv.anchor, "key", None)})
    f = f"{outdir}/{fam}__{root}__{arm}.npz"
    np.savez_compressed(f, **arrays)
    return {"family": fam, "root": root, "arm": arm, "events_equal": ev == evr, "nll_equal": bool(abs(np.mean(nll) - ref["mean_nll"]) < 1e-12),
            "checkpoint": f.split("/")[-1], "lineage": lineage, "learn_key": getattr(core, "learn_key", None), "route": core.route}

if __name__ == "__main__":
    out = sys.argv[1]
    jobs = []
    for ref, lo, hi in (("runs/lifeE001/life.json", 105201, 105212), ("runs/repE002/rep.json", 105301, 105316)):
        for fam in ("SFK_delay_dev", "SFK_integrator_dev", "RSL_hybrid_dev"):
            for r in range(lo, hi + 1):
                for arm in ("LateRank", "ProbeChoose", "LearnUse"):
                    jobs.append((fam, r, arm, ref, out))
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(job, jobs))
    json.dump(res, open(f"{out}/checkpoint_receipts.json", "w"), indent=1)
    print(sum(x["events_equal"] for x in res), sum(x["nll_equal"] for x in res), len(res))
