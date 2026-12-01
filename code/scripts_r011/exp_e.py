"""R11-E: multi-life learning — when does earlier knowledge pay, and does it change later learning?
Chain c: lives l = 0..2 in NEW world instances (3 lives: per-chain CPU ~650 s under the 20-min job cap); few episodes per life (NE = 6), 32 test episodes per life.
  same    LongWorld11 every life (new delay 10-20, window, oscillator, roles): earlier operators are partly reusable
  changed lives alternate SelWorld11 / LongWorld11 (sw, lw, sw): earlier knowledge is mostly irrelevant
Arms (all RKL-1):
  fresh     new library every life
  carry     library carried: admitted operators (kern, sel) with usage counts x 0.5 per life (learned prior); they enter
            the grammar, the knowledge-generated lift and the prior. Latent channels are not carried.
  carry_uni carried operators, uniform description prior (R010-like 'operators added to the grammar')
  rand      the carried library replaced by random twins of the same classes and counts (content control)
'changed' chains run fresh and carry only. One job = one chain x arm (lives run sequentially, parent lives included).
Metrics per life: NMSE_y, formation (EVALUATOR_ONLY), operator use, CPU; cumulative CPU."""
import time, copy
import numpy as np
import budget11 as B
from common11 import code_hash, geo
from worlds11 import make_world, collect_with_state, functional_formation
from rkl1.core1 import RKL1, Config1
from rkl1.expr1 import Library, episode_ev, ops_in, SEL_GRID

NE, NTEST, LIVES, DECAY = 6, 32, 3, 0.5
Y = (3, 4, 5, 6)


def carry_library(lib, mode, rng):
    """new Library holding the admitted operators of lib (status admitted, origin kept, counts decayed)."""
    new = Library()
    keep_k = {k: v for k, v in lib.kern.items() if v.get("status") == "admitted"}
    keep_s = {k: v for k, v in lib.sel.items() if v.get("status") == "admitted"}
    if mode == "rand":
        for k, v in keep_k.items():
            taps = sorted(rng.choice(np.arange(1, 24), size=len(v["b"]), replace=False))
            b = {int(t): float(rng.uniform(0.5, 1.0) * rng.choice([-1, 1])) for t in taps}
            q = len(v["a"]); a = () if q == 0 else ((float(rng.uniform(0.3, 0.95)),) if q == 1 else
                                                     (lambda r, th: (2 * r * np.cos(th), -r ** 2))(rng.uniform(0.6, 0.95), rng.uniform(0.2, 1.2)))
            kid = new.add_kern(b, a, origin="RANDOM_CONTROL"); new.kern[kid].update(status="admitted", born=-1, gen=0)
            new.counts["op:" + kid] = DECAY * lib.counts.get("op:" + k, 1.0)
        for k, v in keep_s.items():
            po, pn = SEL_GRID[int(rng.integers(len(SEL_GRID)))]
            sid = new.add_sel(po, pn, v["w"], origin="RANDOM_CONTROL"); new.sel[sid].update(status="admitted", born=-1, gen=0)
            new.counts["op:" + sid] = DECAY * lib.counts.get("op:" + k, 1.0)
        return new
    for k, v in keep_k.items():
        new.kern[k] = dict(copy.deepcopy({x: y for x, y in v.items() if x != "origin"}), origin=dict(carried=True, prior_origin=str(v.get("origin"))[:200]))
        new.kern[k]["born"] = -1
    for k, v in keep_s.items():
        new.sel[k] = dict(copy.deepcopy({x: y for x, y in v.items() if x != "origin"}), origin=dict(carried=True, prior_origin=str(v.get("origin"))[:200]))
        new.sel[k]["born"] = -1
    new.counts = {k: DECAY * v for k, v in lib.counts.items()}
    return new


def run(job):
    chain, arm, kind = job["chain"], job["arm"], job["kind"]
    worlds = ["lw"] * LIVES if kind == "same" else ["sw", "lw", "sw"][:LIVES]
    lib = None; lives = []; cum = 0.0; rng_c = np.random.default_rng([chain, 77])
    for l in range(LIVES):
        B.check()
        root = chain * 10 + l
        rng = np.random.default_rng(root); W = make_world(worlds[l], rng)
        O, A, S = collect_with_state(W, rng, NE); Ot, At, St = collect_with_state(W, rng, NTEST)
        t0 = time.process_time()
        if lib is None or arm == "fresh":
            lib_l = Library()
        else:
            lib_l = carry_library(lib, "rand" if arm == "rand" else "carry", rng_c)
        carried = sorted(lib_l.admitted("kern") + lib_l.admitted("sel"))
        cfg = Config1(seed=root, check=B.check, prior="uniform" if arm == "carry_uni" else "learned")
        core = RKL1(W.d_o, W.m, cfg, lib_l)
        core.form(episode_ev(O, A, W.m, lib_l), born=l)
        evte = episode_ev(Ot, At, W.m, lib_l)
        nm = core.predict_nmse(episode_ev(O, A, W.m, lib_l), evte, range(W.d_o))
        form = functional_formation(evte, core.all_structures(), W.hidden(St, Ot))
        used = sorted({o for e in core.all_structures() for o in ops_in(e)})
        cpu = time.process_time() - t0; cum += cpu
        ex = core.export()
        lives.append(dict(life=l, world=worlds[l], root=root, nmse={str(j): nm[j] for j in range(W.d_o)}, nmse_y_geo=geo(nm[j] for j in Y),
                          formation=form, carried=carried, used=used, used_carried=[o for o in used if o in carried],
                          structures=ex["structures"], operators=list(ex["operators"]), selective_operators=list(ex["selective_operators"]),
                          n_latents=len(ex["latents"]), cpu=cpu, cum_cpu=cum,
                          world_params=dict(delta=getattr(W, "delta", None), w=getattr(W, "w", None))))
        lib = lib_l
    return dict(id=job["id"], chain=chain, arm=arm, kind=kind, lives=lives, ne=NE,
                code_sha=code_hash(["rkl1/core1.py", "rkl1/expr1.py", "rkl1/preq.py", "rkl1/distill1.py", "scripts_r011/exp_e.py", "scripts_r011/worlds11.py"]),
                provenance=dict(knowledge="CORE_GENERATED (carried operators were created by the Core in earlier lives; rand = RANDOM_CONTROL)",
                                world="EVALUATOR (worlds11)"))


def jobs():
    out = []
    for c in range(6):
        for arm in ("fresh", "carry", "carry_uni", "rand"):
            out.append(dict(id=f"same_{arm}_{97831 + c}", chain=97831 + c, arm=arm, kind="same"))
    for c in range(5):
        for arm in ("fresh", "carry"):
            out.append(dict(id=f"changed_{arm}_{97841 + c}", chain=97841 + c, arm=arm, kind="changed"))
    return out
