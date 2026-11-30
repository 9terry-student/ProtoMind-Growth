"""R8-E6 - abstract knowledge across changing lives: what is common, what must be modified. Lifelines 961001-961008.
Lifeline: 4 ChainLife lives (48 episodes each, new coefficients every life) + 1 probe life (Lin4, no nonlinear
structure). Changes:  life 0 base | life 1 observation permutation + action renaming | life 2 permutation + renaming +
TIMESCALE change (h1 pole 0.7 instead of 0.9) | life 3 permutation + renaming + PARTIAL sharing (y driven by h1 * z
instead of h1 * x: gen1 shared, gen2 one leaf different).
Base Core in every variant: GCore kfunc_gkc, budget 30, max depth 4, rounds every 4 episodes (4..44).
Variants (reuse effects separated):
  fresh        nothing reused
  schema       R7-E5 abstract schemas (role abstraction + new binding found by the Core's own screen and ledger)
  schema_mod   + MODIFY variants of every instantiation (pole / leaf / gate slot): partial modification of old knowledge
  schema_gkc   + schemas ordered by their previous-life generative credit, which also seeds the GKC proposer prior of
               the re-admitted knowledge (generative strategy carried across lives)
Metrics per life: NMSE at 16/32/48 (EVALUATOR_ONLY), prequential loss, first admission of gen1 / gen2 (structure skeleton,
poles ignored), admissions from reused schemas vs new, probe-life negative transfer."""
import time
import numpy as np
from loom0.envs import collect_episode
from kcloom.worlds import make_eval
from kcd import trees as T
from kcd.worlds7 import Lin4World
from kcg.worlds8 import ChainLife
from kcg.gcore import GCore
from kcg.life import life

VARIANTS = ("fresh", "schema", "schema_mod", "schema_gkc")


def jobs():
    return [dict(id=f"E6_{r}_{v}", root=r, variant=v, cost=8) for r in range(961001, 961009) for v in VARIANTS]


def p1_jobs():
    return [dict(id=f"P1E6_960161_{v}", root=960161, variant=v, cost=8) for v in ("fresh", "schema_mod")]


def run(job):
    ss = np.random.SeedSequence(job["root"]).spawn(6)
    R = lambda i: np.random.default_rng(ss[i])
    rw, rx, re_ = R(0), R(1), R(2)
    perms = [np.arange(4)] + [rw.permutation(4) for _ in range(3)]
    aperms = [np.arange(3)] + [rw.permutation(3) for _ in range(3)]
    spec = [dict(), dict(), dict(pole=0.7), dict(ylead="z")]
    worlds = [ChainLife(rw, perm=perms[i], aperm=aperms[i], **spec[i]) for i in range(4)] + [Lin4World(rw)]
    cseeds = [int(s.generate_state(1)[0]) for s in ss[3].spawn(8)]
    lives = [dict(eps=[collect_episode(w, rx) for _ in range(48)], ev=make_eval(w, re_)) for w in worlds]
    v = job["variant"]; prev = None; out = []; t0 = time.process_time()
    for li, (w, L) in enumerate(zip(worlds, lives)):
        kc = GCore(w.d_o, w.m, cseeds[li], gen="kfunc_gkc", budget=30, max_depth=4)
        if prev is not None and v != "fresh":
            kc.schemas = [dict(s) for s in prev]
            if v != "schema_gkc":
                for s in kc.schemas:
                    s.pop("rate", None)
            kc.schema_modify = v == "schema_mod"
        tg = w.true_structures() if hasattr(w, "true_structures") else {}
        res = life(kc, L["eps"], L["ev"], tg, rounds=tuple(range(4, 45, 4)), ck=(16, 32, 48))
        res["world"] = w.name; res["change"] = ["base", "perm+rename", "perm+rename+timescale", "perm+rename+partial", "probe"][li]
        res["reused_admitted"] = [x["sig"] for x in res["lineage"] if x["live_since"] is not None and x["sig"] in kc.inst_of]
        res["n_schemas_in"] = len(kc.schemas)
        res["knowledge"]["log"] = res["knowledge"]["log"][-10:]
        prev = kc.export_schemas_gkc() if li < 3 or True else prev
        out.append(res)
    return dict(lives=out, variant=v, cpu=time.process_time() - t0)
