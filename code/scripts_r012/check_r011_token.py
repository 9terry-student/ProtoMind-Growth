"""R012 sec. 9: limited check of the R011 evaluator-token defect on the ACTUAL AB code snapshot (pre-fix, id(evaluator)).
Replays the AB code path (form on a temporary training evaluator, then build the test evaluator) for chosen jobs and
records: was the training evaluator freed when form() returned, did the test evaluator get the same id(), would the test
evaluator have read the training cross-fitted latent values, and the test NMSE with and without that contamination.
python scripts_r012/check_r011_token.py OUT.json [full]"""
import os, sys, json, weakref, gc, time
SNAP = r"C:/Users/Home1/NOUS_R011/repo/runs_r011/_snap/ab_20261201T040720Z_19144/code"
sys.path.insert(0, os.path.join(SNAP, "scripts_r011")); sys.path.insert(0, SNAP)
import numpy as np
import budget11 as B11
from worlds11 import make_world, collect_with_state
from rkl1.core1 import RKL1, Config1
from rkl1.expr1 import Library, episode_ev
import exp_ab
full = len(sys.argv) > 2 and sys.argv[2] == "full"
jobs = [("lw", 978201, "rkl1"), ("lw", 978202, "rand"), ("sw", 978211, "rkl1"), ("sw", 978213, "fixed")] if not full else [("lw", 978202, "rkl1")]
out = []
for world, root, arm in jobs:
    t0 = time.process_time()
    rng = np.random.default_rng(root); W = make_world(world, rng)
    O, A, S = collect_with_state(W, rng, 32); Ot, At, St = collect_with_state(W, rng, 32)
    d, m = W.d_o, W.m
    extra = {} if full else dict(sweeps=1, rep_rounds=2)
    lib = Library(); core = RKL1(d, m, Config1(seed=root, check=None, **exp_ab.CFG[arm], **extra), lib)
    ev = episode_ev(O, A, m, lib); tr_id = id(ev); wr = weakref.ref(ev)
    core.form(ev, born=0); del ev                                # == AB: core.form(episode_ev(...)) on a temporary
    freed = wr() is None
    evte = episode_ev(Ot, At, m, lib)                            # == AB: evte = episode_ev(Ot, At, m, lib)
    oof_ids = [L["oof"]["ev"] for L in lib.lat.values() if "oof" in L]
    rec = dict(world=world, root=root, arm=arm, config="full" if full else "cheap(sweeps=1,rep_rounds=2)", n_latents=len(lib.lat),
               latents_in_structures=sum(1 for fs in core.S.values() for e in fs if "'lat'" in repr(e)),
               train_ev_freed_after_form=freed, test_ev_same_id=id(evte) == tr_id, test_ev_reads_train_oof=id(evte) in oof_ids)
    nm_as_run = core.predict_nmse(episode_ev(O, A, m, lib), evte, range(d))
    for L in lib.lat.values():                                    # clean reference: drop OOF tokens
        L.pop("oof", None)
    nm_clean = core.predict_nmse(episode_ev(O, A, m, lib), episode_ev(Ot, At, m, lib), range(d))
    rec["nmse_y_as_run"] = exp_ab.geo(nm_as_run[j] for j in exp_ab.Y); rec["nmse_y_clean"] = exp_ab.geo(nm_clean[j] for j in exp_ab.Y)
    rec["cpu_s"] = time.process_time() - t0; out.append(rec); print(rec, flush=True)
    del core, lib, evte; gc.collect()
json.dump(dict(snapshot=SNAP, results=out), open(sys.argv[1], "w"), indent=1)
