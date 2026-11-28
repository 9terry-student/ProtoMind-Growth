"""End-to-end parity of torch-identical init + Adam/clip training against v3.1 edge checkpoints."""
import glob, json
import numpy as np
import ptload
from core_luk import BatchGraph, load_core_from_checkpoint
from nn_np import Adam, Child, F32, seed, train, predict

def check(fam, root):
    pt = ptload.load(f"/home/claude/v31data/runs/rslRank004/{fam}__{root}.pt")
    if "LateRank" not in pt["edges"]:
        return None
    e = pt["edges"]["LateRank"]
    core = load_core_from_checkpoint(pt["arms"]["LateRank"], root)
    ini = e["initial"]; i = e["birth"]; parent = e["parent"]
    from world_luk import make
    tr = make(fam, root, "train", i, 8); prev = make(fam, root, "train", i - 1, 8)
    anchor = Child("state", 0, dict(ini["anchor"]))
    m = Child("state", ini["initial_seed"])
    assert ini["initial_seed"] == seed("rsl-candidate", root, i)
    opt = Adam(m, 0.009)
    bus = BatchGraph(core.bank, tr).bus(parent); pbus = BatchGraph(core.bank, prev).bus(parent)
    train(m, opt, tr, predict(anchor, tr), bus, 4)
    train(m, opt, prev, predict(anchor, prev), pbus, 4)
    train(m, opt, tr, predict(anchor, tr), bus, 4)
    rel = max(float(np.abs(m.p[k] - ini["model"][k]).max() / (np.abs(ini["model"][k]).max() + 1e-12)) for k in m.p)
    st = ini["adam"]["state"]
    keys = list(m.p)
    arel = max(float(np.abs(opt.m[k] - st[j]["exp_avg"]).max() / (np.abs(st[j]["exp_avg"]).max() + 1e-12)) for j, k in enumerate(keys))
    return rel, arel, int(np.asarray(st[0]["step"]))

if __name__ == "__main__":
    for f in sorted(glob.glob("/home/claude/v31data/runs/rslRank004/*.pt")):
        fam, root = f.split("/")[-1][:-3].split("__")
        r = check(fam, int(root))
        if r: print(fam, root, "max rel weight err %.2e adam m err %.2e steps %d" % r)
