"""KC-LOOM Core life: one experience stream, one knowledge core (grammar + ledger + OperatorStats), one learned
model conditioned on the LIVE knowledge (F1), selective (scope-gated) knowledge use.

kc_life(...)       passive stream (given episodes) -> checkpoints with predictions in several readout modes
The learned model is warm-continued across cycles; when the LIVE lift changes the coordinate set changes, the
closed-form readout statistics are rebuilt (replay of own episodes) and the gradient parameters carry over
(encoder / recurrence shapes do not depend on the lift).
Provenance: EXTERNAL_RESEARCH_AGENT."""
import time
import numpy as np
from .knowledge import KnowledgeCore
from .model import KCModel

ROUNDS = (6, 12, 18, 30, 45, 60, 75)

# Main KC-LOOM configuration used by E1v2/E3/E5/E6. v1 (E1) = rec 'af' + logistic scope gate ('gated').
# Set to the KC v2 choice after P1 exploration (recorded in R005_EXECUTION_STATE.json).
KC_MAIN = dict(use_lift=True, rec="gru")     # decided 2026-11-29 after P1 (runs_r005/P1, R005_P1_DECISION.json)
KC_MODE = "sel"


def make_model(d_o, m, seed, lift, cfg, prev=None):
    mdl = KCModel(d_o, m, seed, kz=cfg.get("kz", 8), kh=cfg.get("kh", 16), rec=cfg.get("rec", "af"),
                  lift=lift if cfg.get("use_lift", True) else None, beta=cfg.get("beta", 0.0),
                  lam_ind=cfg.get("lam_ind"))
    if prev is not None:
        n = mdl.load_params({k: v.detach().numpy() for k, v in prev.p.items()})
        mdl.steps_done = prev.steps_done
        mdl.mu, mdl.sd = prev.mu, prev.sd
        mdl.hist = list(prev.hist)
    return mdl


def kc_life(d_o, m, seed, eps, checkpoints, cfg, evals, steps=1500, rounds=ROUNDS, on_checkpoint=None):
    kc = KnowledgeCore(d_o, m, seed, families=cfg.get("families", ("prod", "tanh", "gate", "mem", "amem")))
    mdl = None; out = {}; cyc = []; t0 = time.time()
    for i, ep in enumerate(eps[: max(checkpoints)]):
        kc.observe(ep); n = i + 1
        if cfg.get("use_lift", True):
            if n in rounds:
                kc.grammar_round()
            if n > 4:
                kc.evaluate_open()
        if n in checkpoints:
            lift = kc.lift if cfg.get("use_lift", True) else None
            new = make_model(d_o, m, seed + 17 * len(cyc), lift, cfg, prev=mdl)
            if mdl is None or new.lift.sigs() != mdl.lift.sigs():
                # coordinate version change: L normalisation from own data, x normalisation kept
                tr = eps[: n - max(1, int(round(0.2 * n)))]
                new.set_norm(tr, keep_x=mdl is not None)
            else:
                new = mdl
            tt = time.time(); info = new.train(eps[:n], steps=steps)
            info["wall"] = time.time() - tt; info["lift"] = new.lift.sigs(); info["n"] = n
            cyc.append(info); mdl = new
            r = dict(lift=new.lift.sigs(), gate=new.gate, n_params=new.n_params(), steps_total=new.steps_done,
                     train_info=info)
            for name, ev in evals.items():
                for md in (("gated", "full", "ind") if new.lift.k else ("full",)):
                    r[f"{md}_{name}"] = ev["score"](new.predict(ev["ev"], md))
                if kc.stats is not None:
                    r[f"cf_{name}"] = ev["score"](kc.predict(ev["ev"]))
            out[n] = r
            if on_checkpoint:
                on_checkpoint(n, new, kc)
    return out, kc, mdl, cyc
