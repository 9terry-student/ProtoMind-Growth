"""dev diagnostic (dev roots only): candidate table of one target in one life."""
import sys
import numpy as np
sys.path.insert(0, "scripts_r013"); sys.path.insert(0, ".")
from worlds13 import Universe13, Life, hidden_tree
from rkl3.core3 import RKL3, Config3, Library3
from rkl2.core2 import Ev
from rkl3.core3 import consolidate
root, g, tgt = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
lib = Library3()
for g0 in range(g):
    r = np.random.default_rng([root, 20, g0]); tk = [hidden_tree(r) for _ in range(4)]
    L0 = Life(Universe13(root), tk, root * 100 + g0); O0, A0, _ = L0.collect(2, 0)
    c0 = RKL3(7, 3, Config3(targets=[3, 4, 5, 6]), lib.carried(0.5) if g0 else Library3()); c0.form(Ev(O0, A0, 3, c0.lib), born=g0)
    lib = c0.lib.carried(1.0); consolidate(lib, g0, c0.proposed, c0.cfg)
r = np.random.default_rng([root, 20, g]); tasks = [hidden_tree(r) for _ in range(4)]
uni = Universe13(root); L = Life(uni, tasks, root * 100 + g); O, A, Z = L.collect(2, 0)
print("truth", uni.true_factors(), "task", tasks[tgt - 3])
core = RKL3(7, 3, Config3(targets=[tgt]), (lib.carried(0.5) if g else Library3()) if sys.argv[4:] != ["fresh"] else Library3())
print("schema top", [(u, round(lp, 2)) for u, lp in core.schema().top(6)] if core.K.c else None)
orig = core._choose
def ch(ev, cands, y, *a, **k):
    b = orig(ev, cands, y, *a, **k)
    for c in sorted([c for c in cands if c["kind"] == "lti_latent"], key=lambda c: -c["score"])[:3]:
        print("   LAT", repr(c["src"]), "gain", round(c["gain"], 1), "store", round(c["store"], 1), "score", round(c["score"], 1), "deff", round(c["fit"]["deff"], 1), "gen", c["fit"]["gen"], "ntau", int((c["fit"]["tau"] > 0).sum()))
    al = sorted([x for c in cands[:2] for x in c.get("_alts", [])], key=lambda x: -x["score"])[:8]
    print("best", b["kind"], round(b["score"], 1), "| latent", cands[0]["kind"], repr(cands[0]["src"]), round(cands[0]["score"], 1))
    for x in al:
        M = core.lib.mods.get(x["expr"][1], {})
        print("   ", x["kind"], repr(x["src"]), "gain", round(x["gain"], 1), "desc", round(x["desc"], 1), "score", round(x["score"], 1), M.get("pending", {}).get("factors") if M else None)
    return b
core._choose = ch
core.form(Ev(O, A, 3, core.lib), born=0)
