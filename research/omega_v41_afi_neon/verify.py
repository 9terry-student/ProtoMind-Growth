"""Readback of archived roots, loaded checkpoints and affine coordinate equivalence."""
import argparse
import json
from pathlib import Path

from runner import HERE, CONTRACT, canon, date, digest, hash_bytes, put, read, semantic
from core import A, LAG, Encoder, Rollout
import numpy as np


def coordinate_witness(row):
    arm = row["arms"]["functional"]
    before = Rollout.restore(arm["snapshot"]["restore_36"])
    c = before.delta.shape[-1]
    rng = np.random.default_rng(741)
    p = np.linalg.qr(rng.normal(size=(c,c)))[0] @ np.diag(np.linspace(.8, 1.25, c))
    inv = np.linalg.inv(p)
    q = np.eye(c+1)
    q[:-1, :-1] = p
    qi = np.linalg.inv(q)
    enc = before.enc
    decoder = qi @ enc.decode
    projected = Encoder(enc.mean, enc.scale, enc.projection @ p, decoder, enc.mode)
    centers = np.array([qi @ op.matrix @ p for op in before.ops])
    after = Rollout(projected, centers, q.T @ before.g @ q)
    after.b, after.delta = q.T @ before.b @ p, qi @ before.delta @ p
    obs, acts = np.array(row["rows"]["target_obs"]), np.array(row["rows"]["target_actions"])
    for tick in range(36, 48):
        x = obs[tick-LAG+1:tick+1]
        y = obs[tick-LAG+2:tick+2]
        before.feed(x, acts[tick], y)
        after.feed(x, acts[tick], y)
    before.adapt()
    after.adapt()
    h, a, _ = map(np.asarray, row["test"]["long"])
    difference = np.max(np.abs(before.forecast(h,a)-after.forecast(h,a)))
    assert difference < 1e-8
    return float(difference)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    study = json.loads(CONTRACT.read_bytes())
    stage = {"afiCal001":"cal", "afiExp001":"exp", "afiRep001":"rep", "afiWitness001":"rep"}
    ext_study = {"afiLife001":"LIFETIME_DEV_CONTRACT.json", "afiMechanism001":"MECHANISM_DEV_CONTRACT.json"}
    found, raw_hash, identity, max_diff = {}, {}, {}, 0.
    for name in (*stage, *ext_study):
        path = a.runs/name
        prv = json.loads((path/"PROVENANCE.json").read_bytes())
        com = json.loads((path/"COMPLETE.json").read_bytes())
        assert all(digest(HERE/f)==sha for f,sha in prv["freeze"].items())
        if name in stage:
            lo, hi = study["roots"][stage[name]]
            roots = [lo,hi] if name=="afiWitness001" else list(range(lo,hi+1))
            assert roots==prv["roots"] and len(roots)==com["root_count"]
        else:
            lo,hi = json.loads((HERE/ext_study[name]).read_bytes())["roots"]
            roots = list(range(lo,hi+1))
            assert [lo,hi]==prv["roots"] and len(roots)==com["n"]
        found[name] = roots
        identity[name] = {}
        assert set(com["witnesses"])==set(map(str,roots))
        for root in roots:
            ext = ".json.gz" if name in stage else ".json"
            file = path/f"root-{root}{ext}"
            actual = digest(file)
            expected = com["witnesses"][str(root)]
            assert actual==(expected["raw"] if name in stage else expected)
            raw_hash[file.relative_to(a.runs.parent).as_posix()] = actual
            if name in stage:
                raw = read(file)
                assert raw["root"] == root
                assert hash_bytes(canon(semantic(raw))) == expected["semantic"]
                identity[name][root] = expected["semantic"]
                if name=="afiRep001":
                    for w in raw["dynamics"].values():
                        assert w["restoration_exact"]
                        max_diff = max(max_diff, coordinate_witness(w))
                    for w in raw["formation"].values():
                        for i, row in enumerate(w["arms"]["counter"]):
                            for c in ("permuted","unsupervised","unconditional","flat"):
                                assert all(row[k]==w["arms"][c][i][k] for k in
                                           ("fit_times","validation_times","params","trigger"))
    sets = [set(roots) for key,roots in found.items() if key!="afiWitness001"]
    assert len(set.union(*sets)) == sum(map(len,sets))
    assert not any(x<=root<=y for x,y in [*study["protected"],study["roots"]["sealed"]] for root in set.union(*sets))
    assert all(identity["afiRep001"][root]==sha for root,sha in identity["afiWitness001"].items())
    put(a.output, {"id":"afiReadback001", "checked_kst":date(), "runs":{k:len(s) for k,s in found.items()},
                   "independent_dev_roots":sum(map(len,sets)), "protected_roots_executed":0,
                   "exact_reexecution":len(identity["afiWitness001"]), "exact_restored_trajectories_rep":64*5,
                   "coordinate_witnesses_rep":64*5, "max_coordinate_forecast_delta":max_diff,
                   "equal_experience_structure_schedules_rep":64*5*6,
                   "failures":[p.relative_to(a.runs.parent).as_posix() for p in a.runs.rglob("FAILURE-*")],
                   "raw_files_sha256":raw_hash})


if __name__=="__main__":
    main()
