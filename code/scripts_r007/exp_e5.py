"""R7-E5 — abstraction of formed knowledge across lives. Lifelines 957901-957908.

Lifeline: 4 ChainWorld v3 lives (new parameters every life; observation slots PERMUTED in lives 1-3, i.e. the
variable that drives the chain moves to another slot) + 1 probe life (Lin4World: no nonlinear structure).
48 episodes per life, grammar rounds every 4 (4..44), knowledge generator, budget 30, max depth 4.
Variants (each a separate job; one experience stream shared by all variants of a lifeline):
  fresh             nothing reused
  template          the previous life's admitted trees re-proposed verbatim (same slots) as SHADOW items (R006 style)
  abstract          the previous life's admitted trees ABSTRACTED over variable roles (schemas); their
                    instantiations under every injective slot binding take up to half of every round's screening
                    budget (the binding is found by the Core's own screen and ledger)
  abstract_lineage  as abstract, but a schema is instantiated only after an instantiation of each of its parent
                    schemas was admitted in the current life (formation order reused: knowledge about how knowledge
                    was built)
Metrics per life: prequential H-step loss, EVALUATOR_ONLY NMSE at 16/32/48, time to the generating structures
(permutation-aware signatures), admissions by provenance (reused schema vs newly generated), probe-life negative
transfer (prequential loss vs fresh)."""
import time
import numpy as np
from hcd.worlds import make_eval, rngs
from loom0.envs import collect_episode
from kcloom.ledger import Item
from kcd.kcore import TKnowledgeCore
from kcd import trees as T
from kcd.worlds7 import ChainWorld, Lin4World
from exp_e4 import life

N_EP = 48
ROUNDS = tuple(range(4, 45, 4))
CK = (16, 32, 48)
VARIANTS = ("fresh", "template", "abstract", "abstract_lineage")


def jobs():
    return [dict(id=f"E5_{r}_{v}", root=r, variant=v, cost=8) for r in range(957901, 957909) for v in VARIANTS]


def p1_jobs():
    return [dict(id=f"P1E5_957171_{v}", root=957171, variant=v, cost=8) for v in ("fresh", "abstract_lineage")]


def run(job):
    ss = np.random.SeedSequence(job["root"]).spawn(6)
    R = lambda i: np.random.default_rng(ss[i])
    rw, rx, re_ = R(0), R(1), R(2)
    perms = [np.arange(4)] + [rw.permutation(4) for _ in range(3)]
    worlds = [ChainWorld(rw, perm=p) for p in perms] + [Lin4World(rw)]
    cseeds = [int(s.generate_state(1)[0]) for s in ss[3].spawn(8)]
    lives = [dict(eps=[collect_episode(w, rx) for _ in range(N_EP)], ev=make_eval(w, re_)) for w in worlds]
    v = job["variant"]; prev = None; out = []; t0 = time.time()
    for li, (w, L) in enumerate(zip(worlds, lives)):
        kw = {}
        if prev is not None and v in ("abstract", "abstract_lineage"):
            kw = dict(schemas=prev["schemas"], schema_mode="lineage" if v == "abstract_lineage" else "flat")
        kc = TKnowledgeCore(w.d_o, w.m, cseeds[li], strategy="knowledge", budget=30, max_depth=4, **kw)

        def hook(kc, n, prev=prev):
            if n == 2 and prev is not None and v == "template":
                for c in prev["trees"]:
                    cc = T.tree_coord(c, n, ()); kc.ledger.add(Item("grammar", cc.sig, cc, n, provenance="CORE_GENERATED_REUSED",
                                                                      meta=dict(from_life=li - 1, gen=0, depth=T.depth(c), parents=[])), n)
        perm = tuple(int(x) for x in (perms[li] if li < 4 else range(4)))
        res = life(w, L["eps"], L["ev"], cseeds[li], "knowledge", 4, perm=perm, rounds=ROUNDS, ck=CK, kc=kc, on_episode=hook)
        kc = res.pop("_kc")
        res["world"] = w.name; res["perm"] = list(perm)
        res["reused_admitted"] = [x["sig"] for x in res["lineage"] if x["live_since"] is not None and
                                  (x["sig"] in kc.inst_of or x["provenance"] == "CORE_GENERATED_REUSED")]
        res["schemas_in"] = [dict(schema=repr(s["schema"]), parents=s["parents"], gen=s["gen"]) for s in (prev or {}).get("schemas", [])]
        res["schema_hit"] = sorted(kc.schema_hit)
        res.pop("knowledge", None)
        prev = dict(schemas=kc.export_schemas(), trees=[T.expr_of(c) for c in kc.lift.coords if c.kind == "tree"])
        out.append(res)
    return dict(lives=out, variant=v, wall=time.time() - t0)
