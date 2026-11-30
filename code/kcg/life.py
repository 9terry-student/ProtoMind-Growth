"""Shared life runner for R8-E1/E2/E3/E8 (scripts only; imports evaluator helpers, so it is NOT a Core module).
A life feeds a fixed or agent-chosen episode stream to a GCore: prequential H-step loss before each episode
(Core-side), grammar rounds, ledger evaluation, EVALUATOR_ONLY checkpoints, formation of the generating structures,
GKC snapshots, lineage. Provenance: EXTERNAL_RESEARCH_AGENT."""
import time
import numpy as np
from hcd.worlds import score
from hcd.experts import KCoreExpert, rollout, windows
from hcd.pool import mse_std
from kcd import trees as T
from kcd.worlds7 import structure_match

ROUNDS = tuple(range(4, 61, 4))
CK = (16, 32, 48, 64)


def preq(kc, ep):
    e = KCoreExpert("K", kc)
    return float(np.log(np.mean([mse_std(rollout(e, it["ctxO"], it["ctxA"], it["futA"]), it["futO"], kc.sd) for it in windows(ep)]) + 1e-12))


def step_episode(kc, ep, n, rounds=ROUNDS, on_round=None):
    kc.observe(ep)
    if n in rounds:
        t0 = time.process_time(); kc.grammar_round(); kc.round_cost.append((n, time.process_time() - t0)) if hasattr(kc, "round_cost") else None
        if on_round is not None:
            on_round(kc, n)
    if n > 4:
        kc.evaluate_open()


def formation(kc, targets):
    lin = kc.lineage(); out = {}
    pay = {i.sig: i.payload for i in kc.ledger.items if i.kind == "grammar"}
    for name, tgt in targets.items():
        hit = [x for x in lin if x["live_since"] is not None and structure_match(T.expr_of(pay[x["sig"]]), tgt)]
        born = [x for x in lin if structure_match(T.expr_of(pay[x["sig"]]), tgt)]
        out[name] = dict(formed=bool(hit), first_live=min([x["live_since"] for x in hit]) if hit else None,
                         first_born=min([x["born"] for x in born]) if born else None,
                         sigs=[x["sig"] for x in hit], gens=[x["gen"] for x in hit])
    return out


def functional(kc, targets, thr=0.9):
    """EVALUATOR_ONLY functional formation: an admitted tree whose values on the Core's own episodes correlate
    |r| >= thr with the true structure's values counts as formed (shortcuts through observed variables included)."""
    pay = {i.sig: i for i in kc.ledger.items if i.kind == "grammar" and i.live_since is not None}
    if not pay or not targets:
        return {k: dict(formed=False, best_r=0.0) for k in targets}
    Xs, As = kc._stack(kc.eps); X = kc.X(Xs); Tn = As.shape[1]
    VT = T.TreeLift([T.tree_coord(e) for e in targets.values()]).episodes(X, As)[:, :Tn].reshape(-1, len(targets))
    sigs = list(pay); VA = T.TreeLift([pay[s].payload for s in sigs]).episodes(X, As)[:, :Tn].reshape(-1, len(sigs))
    def z(M):
        return (M - M.mean(0)) / (M.std(0) + 1e-9)
    Rm = np.abs(z(VT).T @ z(VA)) / len(VT); out = {}
    for i, name in enumerate(targets):
        ok = [j for j in range(len(sigs)) if Rm[i, j] >= thr]
        out[name] = dict(formed=bool(ok), best_r=float(Rm[i].max()), best_sig=sigs[int(Rm[i].argmax())],
                         first_live=min([pay[sigs[j]].live_since for j in ok]) if ok else None)
    return out


def summarize(kc, targets, ck, pq, t0, extra=None):
    lin = kc.lineage(); admitted = [x for x in lin if x["live_since"] is not None]
    res = dict(prequential=pq, checkpoints=ck, lineage=lin, formed_EVALUATOR_ONLY=formation(kc, targets),
               functional_EVALUATOR_ONLY=functional(kc, targets),
               n_admitted=len(admitted), max_depth_admitted=max([x["depth"] for x in admitted] or [0]),
               max_gen_admitted=max([x["gen"] for x in admitted] or [0]), n_screened=kc.n_screen,
               depth_hist_screened=None, gkc_final=kc.gkc_snapshot() if hasattr(kc, "gkc_snapshot") else None,
               round_cost=getattr(kc, "round_cost", None), knowledge=dict(lift=kc.lift.sigs(), log=kc.log), cpu=time.process_time() - t0)
    if extra:
        res.update(extra)
    return res


def life(kc, eps, ev, targets, rounds=ROUNDS, ck=CK, on_round=None, snap_at=()):
    t0 = time.process_time(); pq, out, snaps = [], {}, {}
    for i, ep in enumerate(eps):
        n = i + 1
        if kc.stats is not None:
            pq.append((n, preq(kc, ep)))
        step_episode(kc, ep, n, rounds, on_round)
        if n in ck:
            out[n] = dict(score(kc.predict(ev), ev), lift=kc.lift.sigs())
        if n in snap_at:
            snaps[n] = kc.gkc_snapshot()
    return summarize(kc, targets, out, pq, t0, dict(gkc_snapshots=snaps))
