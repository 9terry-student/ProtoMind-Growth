"""H-L5 / H-L7 / R003 §5: does cross-life abstraction (templates, composite units, proposal learning) improve the
ability to form new knowledge in later worlds?
A sequence of FamilyWorld lives (required lift differs in index and delay) followed by a negative-transfer probe.
Conditions share worlds and data: none / concrete (exact signatures) / template (abstracted units + bandit).
Usage: python exp_library.py TAG SEQ_ROOT_START N_SEQ"""
import os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from loom0.util import new_run_dir, jdump, utc
from loom0.envs import FamilyWorld, collect_episode, make_eval_set
from loom0.core import LoomCore, Library
from loom0.evaluate import nmse_h, summarize

L_LIVES = 6
CKPTS = (2, 5, 10, 20)
CONDS = ("none", "concrete", "template")
COND_CFG = {"none": dict(lib_mode="none"), "concrete": dict(lib_mode="concrete"), "template": dict(lib_mode="template"),
            "template_open": dict(lib_mode="template", lib_first=False)}


def required_sig(w):  # EVALUATOR_ONLY
    if w.variant == "square":
        inner = f"prod(o{w.i},o{w.i})"
    else:
        a, b = sorted([f"o{w.i}", f"o{w.k}"])
        inner = f"prod({a},{b})"
    return inner if w.delay == 0 else f"mem0({inner})"


def one(arg):
    seq_root, conds = arg if isinstance(arg, tuple) else (arg, CONDS)
    worlds, data, evs = [], [], []
    for k in range(L_LIVES + 1):
        variant = "square" if k < L_LIVES else "cross"
        w = FamilyWorld(np.random.default_rng([seq_root, k, 1]), variant=variant)
        rx = np.random.default_rng([seq_root, k, 2])
        worlds.append(w); data.append([collect_episode(w, rx) for _ in range(max(CKPTS))])
        evs.append(make_eval_set(w, np.random.default_rng([seq_root, k, 3])))
    out = dict(seq_root=int(seq_root), worlds=[dict(variant=w.variant, i=w.i, j=w.j, k=w.k, delay=w.delay, required=required_sig(w)) for w in worlds], conds={})
    for cond in conds:
        lib = Library()
        lives = []
        for k, (w, eps, ev) in enumerate(zip(worlds, data, evs)):
            core = LoomCore(3, 3, int(np.random.SeedSequence([seq_root, k, 4]).generate_state(1)[0]), cfg=COND_CFG[cond], library=lib)
            req = required_sig(w)
            rec = dict(life=k, variant=w.variant, required=req, ck={})
            for n, ep in enumerate(eps, 1):
                core.observe_episode(ep)
                if n in CKPTS:
                    pred = core.checkpoint()
                    rec["ck"][n] = dict(nmse=summarize(nmse_h(core.predict(pred, ev), ev)), n_full=core.n_full, n_screen=core.n_screen,
                                        cpu=core.cpu.t, d=core.lift.d, correct=req in core.lift.sigs())
            first = [e["ep"] for e in core.log if e["ev"] == "PROMOTE" and req in e.get("sigs", [e["sig"]])]
            rec["first_correct_ep"] = first[0] if first else None
            rec["promotions"] = [(e["ep"], e["sig"], e.get("template")) for e in core.log if e["ev"] == "PROMOTE"]
            rec["rejections"] = sum(1 for e in core.log if e["ev"] == "REJECT")
            rec.update(core.end_life())
            rec["library_templates"] = {t: dict(v) for t, v in lib.templates.items()}
            lives.append(rec)
        out["conds"][cond] = lives
    return out


if __name__ == "__main__":
    tag, r0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    conds = tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else CONDS
    rid, path = new_run_dir(tag)
    jdump(dict(run_id=rid, utc=utc(), seq_roots=[r0, r0 + n - 1], lives=L_LIVES, ckpts=CKPTS, conds=conds), os.path.join(path, "RUN_META.json"))
    with ProcessPoolExecutor(2) as ex:
        for o in ex.map(one, [(r, conds) for r in range(r0, r0 + n)]):
            jdump(o, os.path.join(path, f"raw_seq__{o['seq_root']}.json"))
            line = {c: [(l["first_correct_ep"], round(l["ck"][5]["nmse"]["mean"], 3), l["ck"][20]["n_full"]) for l in o["conds"][c]] for c in conds}
            print(o["seq_root"], [w["required"] for w in o["worlds"]], line, flush=True)
    print(rid)
