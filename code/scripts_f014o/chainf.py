"""F014 Track O S1 runner-side helpers (NOT Core): multi-life chains of LCN-0 arms on R013 worlds (DEV data replay),
content controls (random twin, corruption, injection) as EXTERNAL interventions, EVALUATOR_ONLY audits.

Arms
  lcn            LCN-0, library carried across lives
  lcn_fresh      empty library every life (same learner, same span)
  lcn_rand       carried library replaced at every life start by a random twin (values randomised with the R013 rule
                 chain13.perturb 'rand', internal geometry, statistics, units and schema kept)          (content control)
  lcn_nojoint    no joint estimation across functions (private per-function estimates, no ties)    (joint explanation)
  lcn_nolineage  borrowed beliefs and posteriors committed as evidence                             (lineage)
  lcn_noctx      one value per cell (no scope branches / context hierarchy)                        (context hierarchy)
  lcn_nocredit   every formed cell is live (no independent verification)                           (verification)
  *_inj          3 corrupted cells (CORRUPTED_CONTROL, borrowed belief, confident) injected at the start of INJ_LIFE,
                 each with the schema weight and unit membership of the cell it imitates (R013 inject_kal analogue)"""
import time, copy
import numpy as np
import budgetf as B
from worlds_f014o import Universe13, Life, lcn_audit, canon
from chain13 import perturb
from lcn0.learner import LCN0, Config
from lcn0.cells import Library

Y = (3, 4, 5, 6)


def geo(v):
    v = np.asarray(list(v), float); return float(np.exp(np.mean(np.log(np.maximum(v, 1e-12)))))


def cfg_for(arm):
    ab = []
    for a in ("nojoint", "nolineage", "noctx", "nocredit", "notemplate"):
        if a in arm:
            ab.append(a)
    return Config(targets=Y, ablate=ab, check=B.check)


def twin_lcn(lib, rng, mode="rand"):
    """RANDOM_CONTROL / CORRUPTED_CONTROL copy: every cell's values shifted so that its reference value becomes
    perturb(type, reference) (R013 rule); evidence geometry (information, contexts) is kept."""
    L = copy.deepcopy(lib)
    reach = max([int(b["d"]) for c in L.cells.values() if c["type"] == "delay" for b in c["branches"]] + [2])
    for c in L.cells.values():
        if c["status"] == "retired":
            continue
        c["provenance"] = "RANDOM_CONTROL" if mode == "rand" else "CORRUPTED_CONTROL"
        t = c["type"]
        ref = ([c["branches"][-1]["d"]] if t == "delay" else c["branches"][-1]["mu"]) if c["branches"] else (
            c["borrowed"]["mu"] if c["borrowed"] is not None else c["fresh_value"])
        new = perturb(t if t != "zpair" else "zero", np.array(ref, float), rng, mode, reach)
        if t == "delay":
            sh = int(new[0]) - int(ref[0])
            for b in c["branches"]:
                b["d"] = max(1, int(b["d"]) + sh)
            for e in c["ledger"]:
                e["est"] = [max(1, int(e["est"][0]) + sh)]
                if e.get("ll"):
                    e["ll"] = {str(max(1, int(k) + sh)): v for k, v in e["ll"].items()}
            c["fresh_value"] = [max(1, int(c["fresh_value"][0]) + sh)]
        else:
            delta = np.array(new, float) - np.array(ref, float)
            for b in c["branches"]:
                b["mu"] = (np.array(b["mu"]) + delta).tolist()
            for e in c["ledger"]:
                e["est"] = (np.array(e["est"]) + delta).tolist()
            c["fresh_value"] = (np.array(c["fresh_value"]) + delta).tolist()
        if c["borrowed"] is not None:
            c["borrowed"]["mu"] = list(map(float, np.atleast_1d(new)))
    L.templates = {}
    return L


def inject_lcn(lib, rng, ctx, n_inj=3):
    """add corrupted cells as BORROWED beliefs (no own evidence) imitating the most used cells; returns injected cids."""
    srcs = sorted([c for c in lib.cells.values() if c["status"] in ("hold", "live") and c["branches"]], key=lambda c: -lib.schema.get(c["cid"], 0))[:n_inj]
    reach = max([int(b["d"]) for c in lib.cells.values() if c["type"] == "delay" for b in c["branches"]] + [2]); out = []
    for c in srcs:
        t = c["type"]; b = c["branches"][-1]
        ref = [b["d"]] if t == "delay" else b["mu"]
        mu = perturb(t if t != "zpair" else "zero", np.array(ref, float), rng, "corrupt", reach)
        V = None if t == "delay" else (np.atleast_2d(b["V"]) + np.diag(np.atleast_1d(b["psi"]))).tolist()
        cid = lib.new_cell(t, [int(mu[0])] if t == "delay" else list(map(float, mu)), ctx, how="injected", provenance="CORRUPTED_CONTROL",
                           borrowed=dict(mu=[float(x) for x in np.atleast_1d(mu)], V=V, source="injected"))
        lib.schema[cid] = lib.schema.get(c["cid"], 0)
        for u in list(lib.units.values()):
            if any(m == c["cid"] for m, _ in u["members"]):
                lib.add_unit([(cid if m == c["cid"] else m, k) for m, k in u["members"]], ctx, how="injected")
        out.append(cid)
    return out


def run_chain_lcn(job, lives, task_fn, uni_fn, n_ep=2, inj_life=None):
    root, arm = job["root"], job["arm"]; base = arm.replace("_inj", "")
    out = dict(id=job["id"], root=root, arm=arm, lives=[]); lib = Library(); seen = set(); injected = []
    for g in range(lives):
        B.STATE["phase"] = f"life{g}"
        tasks = task_fn(root, g); uni = uni_fn(root, g); L = Life(uni, tasks, root * 100 + g)
        O, A, Z = L.collect(n_ep, 0); Ot, At, Zt = L.collect(16, 1)
        if base == "lcn_fresh":
            start = Library()
        elif base == "lcn_rand":
            start = twin_lcn(lib, np.random.default_rng([root, 21, g]), "rand") if g else Library()
        else:
            start = lib
        if inj_life is not None and g == inj_life and arm.endswith("_inj"):
            injected = inject_lcn(start, np.random.default_rng([root, 22, g]), g)
        core = LCN0(cfg_for(base), start); t0 = time.process_time()
        rec_core = core.learn(O, A, g if base != "lcn_fresh" else 0, lineage=dict(ctx=g, life_seed=root * 100 + g, episodes=list(range(n_ep))))
        cpu = time.process_time() - t0
        nm = core.predict_nmse(O, A, Ot, At); orc = oracle_nmse(O, A, Z, Ot, At, Zt)
        used = sorted({c for fs in core.S.values() for f in fs for c, _ in f["word"]} | {f["gate"][0] for fs in core.S.values() for f in fs if f.get("gate")})
        aud = lcn_audit(core, uni, used)
        rec = dict(life=g, universe=dict(delta=uni.delta, rho=uni.rho, theta=uni.theta, p=uni.p), tasks=[repr(t) for t in tasks],
                   canon=[repr(canon(t)) for t in tasks], novel=[repr(canon(t)) not in seen for t in tasks],
                   nmse={str(j): nm[j] for j in Y}, nmse_y_geo=geo(nm.values()), oracle={str(j): orc[j] for j in Y}, oracle_geo=geo(orc.values()),
                   cpu_s=cpu, n_eval=core.n_eval,
                   structures=core.structures(), kinds={str(j): v.get("kind") for j, v in rec_core["targets"].items()},
                   events=_clean(rec_core["events"]), ties=_clean(rec_core.get("ties", [])), commits=_clean(rec_core.get("commits", {})),
                   audit=aud, used_cells=used, used_prev=[c for c in used if core.lib.cells[c]["born"] != g],
                   status_counts={s: sum(c["status"] == s for c in core.lib.cells.values()) for s in ("hold", "live", "retired")},
                   n_units=len(core.lib.units))
        if injected:
            rec["injected"] = {c: dict(status=core.lib.cells[c]["status"], merged_into=core.lib.cells[c]["merged_into"],
                                       has_own=core.lib.has_own(c), borrowed=core.lib.cells[c]["borrowed"] is not None, used=c in used,
                                       events=_clean([e for e in core.lib.cells[c]["history"]])) for c in injected}
        seen.update(repr(canon(t)) for t in tasks)
        out["lives"].append(rec); lib = core.lib
    out["provenance"] = dict(world="EVALUATOR (worlds13, R013 DEV data replay)", audit="EVALUATOR_ONLY", knowledge="CORE_GENERATED (independent prototype)",
                             controls="RANDOM_CONTROL / CORRUPTED_CONTROL interventions (experimenter)")
    return out


def oracle_nmse(O, A, Z, Ot, At, Zt):
    """EVALUATOR_ONLY floor: OLS on [1, y(t), true mechanism z(t)] (true structure and true physics)."""
    from lcn0.fitting import LifeData
    ld, lt = LifeData(O, A), LifeData(Ot, At); out = {}
    for i, j in enumerate(Y):
        D = np.c_[ld.base(j), Z[:, :, i].reshape(-1)]; Dt = np.c_[lt.base(j), Zt[:, :, i].reshape(-1)]
        b = np.linalg.lstsq(D, ld.y(j), rcond=None)[0]; yt = lt.y(j); out[j] = float(((Dt @ b - yt) ** 2).mean() / yt.var())
    return out


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x
