"""R11-AB: knowledge-generated basis (lw) and selective state (sw) in RKL-1, against RKL-0 and controls.
Worlds: LongWorld11 lw (roots 978201-978208), SelWorld11 sw (roots 978211-978218). Per root: 32 training episodes are drawn,
then 32 test episodes; arms use the first ne in {16, 32} (same test set).
Arms:
  rkl0    R010 RKL-0 unchanged (code/rkl)                                                   reference architecture
  rkl1    RKL-1 full: knowledge-generated lift, SEL blocks with knowledge gates, sequential code, learned prior
  fixed   RKL-1 with the base lift (BANK0) and base gates only: knowledge never enters the representation basis      (B)
  rand    RKL-1 whose library kernels are replaced IN THE LIFT by random twins of the same class (content control)   (B)
  nosel   RKL-1 without SEL blocks (selective state)                                                                 (A)
  mix     RKL-1 with the RKL-0 criterion mixture (in-sample BIC grammar / distillation, 2-fold latent) + uniform prior (D)
  direct  ridge on a large human lift: lags 0-23 + exp poles on channels / actions, all SEL columns for (channel | one) x
          (action | start), CV lambda (strong direct learner, closed form)
lw runs rkl0 rkl1 fixed rand mix direct; sw runs rkl0 rkl1 fixed nosel mix direct.
Metrics: test NMSE (y channels geo-mean), functional formation (EVALUATOR_ONLY), knowledge with provenance and lineage, CPU."""
import time
import numpy as np
import budget11 as B
from common11 import code_hash, geo, direct_big
from worlds11 import make_world, collect_with_state, functional_formation
from rkl1.core1 import RKL1, Config1
from rkl1.expr1 import Library, episode_ev

NTR, NTEST = 32, 32
WORLDS = {"lw": (978201, ("rkl0", "rkl1", "fixed", "rand", "mix", "direct")), "sw": (978211, ("rkl0", "rkl1", "fixed", "nosel", "mix", "direct"))}
Y = (3, 4, 5, 6)
CFG = {"rkl1": {}, "fixed": dict(lift="fixed", gates="fixed"), "rand": dict(lift="rand"), "nosel": dict(sel=False),
       "mix": dict(crit="mix", prior="uniform")}
CODE_FILES = ["rkl1/core1.py", "rkl1/expr1.py", "rkl1/preq.py", "rkl1/distill1.py", "scripts_r011/exp_ab.py", "scripts_r011/worlds11.py", "scripts_r011/common11.py"]


def lineage_stats(ex):
    ops = list(ex["operators"].values()) + list(ex["selective_operators"].values())
    return dict(n_ops=len(ex["operators"]), n_sel_ops=len(ex["selective_operators"]), n_latents=len(ex["latents"]),
                max_gen=max([o.get("gen") or 0 for o in ops] or [0]),
                n_with_parents=sum(1 for o in ops if isinstance(o.get("origin"), dict) and o["origin"].get("parents")),
                n_beyond_base=sum(1 for e in ex["events"] if (e.get("beyond_base") or 0) > 0.1 and e.get("outcome") == "distilled"),
                n_restructure=sum(1 for e in ex["events"] if e.get("mode") == "restructure" and e.get("outcome") != "no_representation_needed"),
                mean_share_knowledge=float(np.mean([e["lineage"]["share_knowledge"] for e in ex["events"] if e.get("lineage")] or [0.0])))


def run(job):
    world, root, ne, arm = job["world"], job["root"], job["ne"], job["arm"]
    rng = np.random.default_rng(root); W = make_world(world, rng)
    O, A, S = collect_with_state(W, rng, NTR); Ot, At, St = collect_with_state(W, rng, NTEST)
    O, A, S = O[:ne], A[:ne], S[:ne]
    d, m = W.d_o, W.m; hid = W.hidden(St, Ot)
    t0 = time.process_time(); out = dict(id=job["id"], world=world, root=root, ne=ne, arm=arm)
    if arm == "direct":
        nm, info = direct_big(O, A, Ot, At, m, range(d)); out.update(direct=info); form = None
    elif arm == "rkl0":
        from rkl.core import RKL, Config
        from rkl.expr import Evaluator, Registry
        reg = Registry(); core = RKL(d, m, Config(seed=root, check=B.check), reg)
        B.STATE["phase"] = "form"; core.form(Evaluator(O, A, m, reg), born=ne)
        evte = Evaluator(Ot, At, m, reg)
        nm = core.predict_nmse(Evaluator(O, A, m, reg), evte, range(d))
        form = functional_formation(evte, core.all_structures(), hid)
        ex = core.export(); out.update(knowledge=dict(structures=ex["structures"], created_operators=list(ex["created_operators"]),
                                                      latents=list(ex["latents"])), n_cand_evals=int(core.n_cand_evals))
    else:
        lib = Library(); core = RKL1(d, m, Config1(seed=root, check=B.check, **CFG[arm]), lib)
        B.STATE["phase"] = "form"; core.form(episode_ev(O, A, m, lib), born=0)
        evte = episode_ev(Ot, At, m, lib)
        nm = core.predict_nmse(episode_ev(O, A, m, lib), evte, range(d))
        form = functional_formation(evte, core.all_structures(), hid)
        ex = core.export()
        out.update(knowledge=ex, lineage=lineage_stats(ex), n_cand_evals=int(core.n_cand_evals), n_latent_evals=int(core.n_latent_evals),
                   log=core.log[-60:])
    out.update(nmse={str(j): nm[j] for j in range(d)}, nmse_y_geo=geo(nm[j] for j in Y), nmse_all_geo=geo(nm.values()),
               formation=form, core_cpu_s=time.process_time() - t0, code_sha=code_hash(CODE_FILES),
               provenance=dict(world="EVALUATOR (worlds11)", formation="EVALUATOR_ONLY functional corr",
                               knowledge="CORE_GENERATED (rkl0 / rkl1 arms); direct = human lift, fitted weights only",
                               experience="episodes are reproducible from (world, root) with collect_with_state"))
    return out


def jobs():
    out = []
    for i in range(8):                                   # root-major: an early stop leaves complete designs
        for ne in (16, 32):
            for world, (base, arms) in WORLDS.items():
                for arm in arms:
                    out.append(dict(id=f"{world}_{arm}_ne{ne}_{base + i}", world=world, root=base + i, ne=ne, arm=arm))
    return out
