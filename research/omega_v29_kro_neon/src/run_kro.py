"""v2.9 KRO CPU DEV runner.

python run_kro.py calibration calib001 --workers 2
python run_kro.py main kroMain001 --workers 2
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import platform
import time
import traceback
from pathlib import Path

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

import ag
from core_kro import MAX_PARENTS, Learner, Revision, const, mean, nll_np, nll_step, ridge_r2, seed_int, state_digest, \
    trace_of
from world_kro import CONDITIONS, K1, OPEN, action_pairs, experience, guard, new_mask, trajectory_sha256

SRC = Path(__file__).resolve().parent
STUDY = SRC.parent
CONTRACT = json.loads((STUDY / "OMEGA_V29_KRO_DEV_CONTRACT.json").read_text(encoding="utf-8"))
H = CONTRACT["life"]["blocks"]
CONDS = [K1] + list(CONDITIONS)
FIXV = 0.20
LIFE_ARMS = CONTRACT["arms"]["lifetime"]
FORK_ARMS = CONTRACT["H29-ParentUtility"]["arms"]
WINDOW = 32
LATEST_BIRTH = OPEN + 36  # model.block <= 84 (data blocks 48..83)
MASK = new_mask(32)


def fixed_nll(mse):
    return 0.5 * (math.log(2 * math.pi * FIXV) + mse / FIXV)


# ------------------------------------------------------------------------------------------------ data
def make_data(root):
    pre_tr = [experience(K1, root, 101, b) for b in range(OPEN)]
    pre_va = [experience(K1, root, 151, b, episodes=3) for b in range(OPEN)]
    post, tests = {}, {}
    pre_test = experience(K1, root, 500, 36, episodes=8)
    for f in CONDS:
        post[f] = ([experience(f, root, 101, b) for b in range(OPEN, H)],
                   [experience(f, root, 151, b, episodes=3) for b in range(OPEN, H)])
        t = {"pre": pre_test, "old": experience(f, root, 502, OPEN + 12, episodes=8, context="old")}
        if f != K1:
            t["new"] = experience(f, root, 501, OPEN + 12, episodes=8, context="new")
            t["valnew"] = experience(f, root, 551, OPEN + 12, episodes=8, context="new")
            t["paired"] = action_pairs(f, root, 613, "new")
        tests[f] = t
    digest = trajectory_sha256(pre_tr + pre_va + [b for f in CONDS for part in post[f] for b in part])
    return pre_tr, pre_va, post, tests, digest


def prequential(model, batch):
    out = model.predict(batch["obs"], batch["act"])
    tgt = batch["obs"][:, 1:]
    sq = ((tgt - out["mu"].data) ** 2).mean(-1)  # (B,T)
    nll = nll_np(out["mu"].data, out["lv"].data, tgt)
    return {"new_fixed": fixed_nll(float(sq[:, MASK].mean())), "all_fixed": fixed_nll(float(sq.mean())),
            "new_nll": float(nll[:, MASK].mean()), "all_nll": float(nll.mean())}


# ------------------------------------------------------------------------------------------------ audits
def make_audit(start=36):
    def audit(model, ctx):
        if model.block < start or model.block % 2:
            return None
        cfg = model.cfg
        x, mu, lv, tgt, excess, arch = ctx["trace"], ctx["mu"], ctx["lv"], ctx["tgt"], ctx["excess"], ctx["arch"]
        outv = model.predict(ctx["obs_v"], ctx["act_v"])
        xv, muv, lvv = outv["trace"], outv["mu"].data, outv["lv"].data
        tv = ctx["obs_v"][:, 1:]
        archv = model.eval_archive(xv)
        nll_full = nll_np(muv, lvv, tv)
        rel_parents = []
        if cfg["compose"] and model.archive:
            sc = model.relevance_scores(x, ctx["resid"], arch)
            rel_parents = [k for s, k, d in sc if s >= cfg["parent_r2"]][:MAX_PARENTS]
        res = {"block": model.block, "gate": {k: model.gate_log[-1][k] for k in
                                              ("pass_ex", "pass_rel", "pass_q", "holds", "slot_free")}}
        qthr = float(np.quantile(excess.reshape(-1), 0.65))
        yctx = (excess >= max(qthr, 0.010)).astype(float)
        for name, parents in (("none", []), ("rel", rel_parents)):
            if name == "rel" and not parents:
                continue
            r = Revision(cfg["rank"], cfg["ctx_hidden"])
            r.reset(np.random.default_rng(seed_int("kro_audit", model.root, model.block)))
            r.parents, r.cid, r.rev = list(parents), -7, 1
            bus = model.bus(x, r, arch) if parents else None
            opt = ag.Adam(r.params(), cfg["lr_rev"])
            for _ in range(10):
                opt.zero_grad()
                c, _, F = r.forward(x, bus)
                loss = mean(nll_step(const(mu) + c * F, const(lv), tgt)) + ag.bce(ag.clamp(c, 1e-5, 1 - 1e-5), yctx) * 0.25
                ag.backward(loss)
                ag.clip_grad_norm(r.params(), 3.0)
                opt.step()
            busv = model.bus(xv, r, archv) if parents else None
            c, _, F = r.forward_np(xv, busv)
            cf = c[..., 0]
            gain = nll_full - nll_np(muv + c * F, lvv, tv)
            loc = float((cf * gain).sum() / max(1e-6, float(cf.sum())))
            se = float(gain.std(ddof=1) / math.sqrt(gain.size))
            from core_kro import novelty_np
            nov = novelty_np([archv[k][0] * archv[k][2] for k in parents if k in archv], c * F)
            ok = loc >= cfg["prov_gain"] and loc >= cfg["prov_se"] * se and float(cf.mean()) >= 0.05 and \
                (not parents or nov >= cfg["novelty"])
            res[name] = {"loc_gain": loc, "se": se, "cov": float(cf.mean()), "novelty": nov, "pass": bool(ok),
                         "parents": [list(p) for p in parents]}
        return res
    return audit


# ------------------------------------------------------------------------------------------------ knowledge structure
def replay_traces(model):
    if not model.replay:
        return None
    obs = np.concatenate([o for o, _ in model.replay]); act = np.concatenate([a for _, a in model.replay])
    return trace_of(obs, act)


def structure_analysis(model):
    """Redundancy among certified revisions: CV ridge R^2 of each revision output from the others vs shuffled null."""
    keys = sorted(model.archive)
    if len(keys) < 2:
        return {"n": len(keys)}
    tr = replay_traces(model)
    cache = model.eval_archive(tr)
    feats = {k: model.feat(cache[k]) for k in keys}
    outs = {k: (cache[k][0] * cache[k][2]) for k in keys}
    E = tr.shape[0]
    half = np.arange(E) < E // 2
    rng = np.random.default_rng(seed_int("kro_struct", model.root))
    perm = rng.permutation(E)
    rows = []
    for k in keys:
        X = np.concatenate([feats[j] for j in keys if j != k], -1)
        Y = outs[k]
        r2 = []
        for Xs in (X, X[perm]):
            fold = []
            for trm, tem in ((half, ~half), (~half, half)):
                Xa, Ya = Xs[trm].reshape(-1, X.shape[-1]), Y[trm].reshape(-1, 4)
                Xb, Yb = Xs[tem].reshape(-1, X.shape[-1]), Y[tem].reshape(-1, 4)
                xm, ym = Xa.mean(0), Ya.mean(0)
                W = np.linalg.solve((Xa - xm).T @ (Xa - xm) + 1e-2 * np.eye(X.shape[-1]), (Xa - xm).T @ (Ya - ym))
                ss = ((Yb - Yb.mean(0)) ** 2).sum()
                fold.append(1 - (((Yb - ((Xb - xm) @ W + ym)) ** 2).sum()) / max(ss, 1e-12))
            r2.append(float(np.mean(fold)))
        rows.append({"key": list(k), "depth": model.archive[k].depth, "r2": r2[0], "r2_null": r2[1],
                     "out_rms": float(np.sqrt((outs[k] ** 2).mean()))})
    allf = np.concatenate([feats[k] for k in keys], -1).reshape(-1, 16 * len(keys))
    ev = np.sort(np.linalg.eigvalsh(np.cov(allf.T)))[::-1]
    ev = np.maximum(ev, 0)
    return {"n": len(keys), "redundancy": rows, "pca_top16_frac": float(ev[:16].sum() / max(ev.sum(), 1e-12)),
            "pca_top4_frac": float(ev[:4].sum() / max(ev.sum(), 1e-12)),
            "pca_participation": float(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-12))}


def reorg_basis(model):
    keys = sorted(k for k, r in model.archive.items() if r.depth < model.cfg["max_depth"])
    tr = replay_traces(model)
    cache = model.eval_archive(tr)
    allf = np.concatenate([model.feat(cache[k]) for k in keys], -1).reshape(-1, 16 * len(keys))
    mu = allf.mean(0)
    C = np.cov(allf.T) if allf.shape[1] > 1 else np.atleast_2d(np.var(allf))
    w, U = np.linalg.eigh(C)
    order = np.argsort(w)[::-1][:16]
    W = U[:, order].T  # (<=16, 16K)
    if W.shape[0] < 16:
        W = np.concatenate([W, np.zeros((16 - W.shape[0], W.shape[1]))])
    return {"keys": keys, "mean": mu, "W": W, "explained": float(w[order].sum() / max(w.sum(), 1e-12))}


# ------------------------------------------------------------------------------------------------ parent criteria
def parent_criteria(model, key, batch):
    """Criteria for every eligible parent at the birth state. Costs are recorded."""
    cand = model.revision_at(key, archived=False)
    cfg = model.cfg
    out = model.predict(batch["obs"], batch["act"])
    x, mu, lv = out["trace"], out["mu"].data, out["lv"].data
    tgt = batch["obs"][:, 1:]
    resid = tgt - mu
    zb = out["zb"].data
    arch = model.eval_archive(x)
    sq = (resid ** 2).mean(-1, keepdims=True)
    excess = np.maximum(sq - 0.85 * np.exp(lv).mean(-1, keepdims=True), 0)
    base_r2 = ridge_r2(zb, resid)
    eligible = sorted(k for k, r in model.archive.items() if r.depth < cfg["max_depth"])
    rel = {tuple(k): s for s, k, d in model.relevance_scores(x, resid, arch)}
    t0 = time.process_time()
    folds = ((np.array([0, 1]), np.array([2, 3])), (np.array([2, 3]), np.array([0, 1])))

    def trial(parents):
        gains = []
        for a, b in folds:
            r = Revision(cfg["rank"], cfg["ctx_hidden"])
            r.reset(np.random.default_rng(seed_int("kro_revision", model.root, key[0], key[1])))
            r.parents, r.cid, r.rev = list(parents), key[0], key[1]
            busa = model.bus(x[a], r, {k: tuple(v[a] for v in arch[k]) for k in arch}) if parents else None
            busb = model.bus(x[b], r, {k: tuple(v[b] for v in arch[k]) for k in arch}) if parents else None
            q = float(np.quantile(excess[a].reshape(-1), 0.65))
            y = (excess[a] >= max(q, 0.010)).astype(float)
            opt = ag.Adam(r.params(), cfg["lr_rev"])
            for _ in range(5):
                opt.zero_grad()
                c, _, F = r.forward(x[a], busa)
                ag.backward(mean(nll_step(const(mu[a]) + c * F, const(lv[a]), tgt[a])) +
                            ag.bce(ag.clamp(c, 1e-5, 1 - 1e-5), y) * 0.25)
                ag.clip_grad_norm(r.params(), 3.0)
                opt.step()
            c, _, F = r.forward_np(x[b], busb)
            g = nll_np(mu[b], lv[b], tgt[b]) - nll_np(mu[b] + c * F, lv[b], tgt[b])
            gains.append(float((c[..., 0] * g).sum() / max(1e-6, float(c.sum()))))
        return float(np.mean(gains))
    none_gain = trial([])
    rows = []
    for k in eligible:
        f = model.feat(arch[k])
        rows.append({"key": list(k), "depth": model.archive[k].depth, "relevance": rel.get(k, float("nan")),
                     "conditional": ridge_r2(np.concatenate([zb, f], -1), resid) - base_r2,
                     "trial": trial([k]) - none_gain})
    cost = time.process_time() - t0
    return {"rows": rows, "none_gain": none_gain, "trial_cpu_seconds": cost,
            "trial_updates": 5 * 2 * (len(eligible) + 1), "candidate_parents": [list(p) for p in cand.parents]}


# ------------------------------------------------------------------------------------------------ forks
def focal_score(model, key, test):
    s = model.focal(key, test)
    return {"status": s["status"], "focal": s["focal"]["fixed_nll"], "background": s["background"]["fixed_nll"],
            "native": s["native"]["fixed_nll"], "focal_nll": s["focal"]["nll"]}


def install(model, key, arm, info):
    r = model.revision_at(key, archived=False)
    parents = list(r.parents)
    if arm in ("Normal",):
        return parents
    if arm in ("BusBlocked", "Restored"):
        r.edge = {"mode": "block_all"}
    elif arm == "DeepBlocked":
        depths = [model.archive[p].depth for p in parents]
        r.edge = {"mode": "blocked", "slots": [int(np.argmax(depths))], "deep_depth": int(max(depths))}
    elif arm == "Sham":
        r.edge = {"mode": "sham", "slots": "all"}
    elif arm == "Flat":
        r.edge = {"mode": "flat", "slots": "all", "flat": [min(model.root_ancestors(p)) for p in parents]}
    elif arm == "Reorg":
        r.edge = {"mode": "reorg", "reorg": info["reorg"]}
    elif arm in ("TrialSel", "Random", "NoParent") or arm.startswith("Single:"):
        new = info["parent_sets"][arm]
        model.reparent(key, [tuple(p) for p in new])
        return new
    else:
        raise ValueError(arm)
    return parents


def run_fork(base, key, arm, info, post_tr, post_va, start, test, max_updates=None):
    m = copy.deepcopy(base)
    m.audit = None
    parents = install(m, key, arm, info)
    curve = {0: focal_score(m, key, test)}
    preq, cpu = [], 0.0
    common = {}
    stop = len(post_tr) if max_updates is None else min(len(post_tr), start + max_updates)
    restore = None
    for idx in range(start, stop):
        u = idx - start + 1
        if arm == "Restored" and u == 5:
            r = m.revision_at(key, archived=False)
            restore = {"survived": r is not None and key not in m.archive, "state_before": state_digest(m)}
            if r is not None and key not in m.archive:
                r.edge = {"mode": "real"}
        if u <= 16:
            preq.append(prequential(m, post_tr[idx]))
        t0 = time.process_time()
        m.train_block(post_tr[idx]["obs"], post_tr[idx]["act"], post_va[idx]["obs"], post_va[idx]["act"])
        cpu += time.process_time() - t0
        if u <= 8 or u in (16, 32):
            curve[u] = focal_score(m, key, test)
            if arm in ("BusBlocked", "DeepBlocked", "Sham", "Flat", "Restored") and u <= 8:
                common[u] = m.focal(key, test, mode="real")["focal"]["fixed_nll"]
        if u == 4:
            curve[u]["state"] = state_digest(m)
    birth = base.block
    ev = [e for e in m.events if e["block"] > birth]
    certs = [e["block"] - birth for e in ev if e["action"] == "PROMOTE_CERTIFIED_IMMUTABLE" and (e["cid"], e["rev"]) == key]
    reuse = [e for e in ev if e["action"] == "SPAWN_REVISION" and list(key) in e["parents"]]
    res = {"arm": arm, "parents": [list(p) for p in parents], "curve": curve, "common_real": common,
           "prequential": preq, "restore": restore, "cpu": cpu,
           "certified_32": bool(certs and certs[0] <= WINDOW), "cert_time": certs[0] if certs else None,
           "retired": any(e["action"] == "RETIRE_SHADOW_HOLD" and (e["cid"], e["rev"]) == key for e in ev),
           "reuse_as_parent": len(reuse), "events_after": ev}
    if max_updates is None:
        res["end_new"] = m.evaluate(test)
        res["n_archive"] = len(m.archive)
        res["depth_certified"] = [m.archive[k].depth for k in m.archive]
    return res


def fork_suite(base, key, post_tr, post_va, start, test, root, cond):
    info = {"parent_sets": {}}
    cand = base.revision_at(key, archived=False)
    batch = post_tr[start - 1]
    crit = parent_criteria(base, key, batch)
    info["criteria"] = crit
    elig = [tuple(r["key"]) for r in crit["rows"]]
    pos = sorted((r for r in crit["rows"] if r["trial"] > 0), key=lambda r: -r["trial"])[:MAX_PARENTS]
    info["parent_sets"]["TrialSel"] = [r["key"] for r in pos]
    rng = np.random.default_rng(seed_int("kro_random_parent", root, cond))
    n = len(cand.parents)
    info["parent_sets"]["Random"] = [list(elig[i]) for i in sorted(rng.choice(len(elig), size=min(n, len(elig)), replace=False))]
    info["parent_sets"]["NoParent"] = []
    info["reorg"] = reorg_basis(base)
    out = {"criteria": crit, "reorg_explained": info["reorg"]["explained"], "reorg_keys": [list(k) for k in info["reorg"]["keys"]],
           "parent_sets": info["parent_sets"], "arms": {}}
    for arm in FORK_ARMS:
        out["arms"][arm] = run_fork(base, key, arm, info, post_tr, post_va, start, test)
    single = {}
    for k in elig:
        name = f"Single:{k[0]}_{k[1]}"
        info["parent_sets"][name] = [list(k)]
        single[name] = run_fork(base, key, name, info, post_tr, post_va, start, test, max_updates=8)
        single[name].pop("events_after")
    out["single_parent"] = single
    rb, bb = out["arms"]["Restored"].get("restore"), out["arms"]["BusBlocked"]["curve"].get(4, {}).get("state")
    out["restore_check"] = None if rb is None else (rb["state_before"] == bb)
    return out


# ------------------------------------------------------------------------------------------------ lifetimes
def run_condition(model0, cond, post_tr, post_va, tests, forks, ckpt_dir, root):
    m = copy.deepcopy(model0)
    if m.cfg["enable_rev"]:
        m.audit = make_audit()
    rec = {"prequential": [], "valnew": [], "testnew": {}, "testold": {}, "birth": None}
    test = tests.get("new", tests["old"])
    birth_base = None
    cpu = 0.0
    n0 = len(m.events)
    for idx in range(len(post_tr)):
        rec["prequential"].append(prequential(m, post_tr[idx]))
        if "valnew" in tests:
            rec["valnew"].append(m.evaluate(tests["valnew"])["fixed_nll"])
        if idx % 4 == 0 and "new" in tests:
            rec["testnew"][idx] = m.evaluate(tests["new"])
        if idx % 8 == 0:
            rec["testold"][idx] = m.evaluate(tests["old"])
        ne = len(m.events)
        t0 = time.process_time()
        m.train_block(post_tr[idx]["obs"], post_tr[idx]["act"], post_va[idx]["obs"], post_va[idx]["act"])
        cpu += time.process_time() - t0
        if birth_base is not None and m.block == rec["birth"]["block"] + 4:
            rec["birth"]["normal_main_state_u4"] = state_digest(m)
        if forks and birth_base is None and m.block <= LATEST_BIRTH:
            for e in m.events[ne:]:
                if e["action"] == "SPAWN_REVISION" and e["parents"] and e["reason"] == "FUNC_COMPOSITIONAL_CHILD":
                    key = (e["cid"], e["rev"])
                    birth_base = copy.deepcopy(m); birth_base.audit = None
                    rec["birth"] = {"block": m.block, "data_index": idx, "key": list(key), "parents": e["parents"],
                                    "parent_depths": [m.archive[tuple(p)].depth for p in e["parents"]],
                                    "state": state_digest(birth_base)}
                    if ckpt_dir is not None:
                        ckpt_dir.mkdir(parents=True, exist_ok=True)
                        f = ckpt_dir / f"{cond}__birth.pkl.gz"
                        with gzip.open(f, "wb", compresslevel=6) as fh:
                            pickle.dump(birth_base, fh, protocol=4)
                        rec["birth"]["checkpoint"] = {"file": f.name, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
                    break
    if "valnew" in tests:
        rec["valnew"].append(m.evaluate(tests["valnew"])["fixed_nll"])
        rec["testnew"][len(post_tr)] = m.evaluate(tests["new"])
        rec["intervention_mse"] = m.intervention_mse(tests["paired"])
    rec["testold"][len(post_tr)] = m.evaluate(tests["old"])
    rec["testpre_end"] = m.evaluate(tests["pre"])
    rec["events"] = m.events[n0:]
    rec["gate_log"] = [g for g in m.gate_log if g["block"] > OPEN]
    rec["audit"] = [a for a in m.audit_log if a is not None and a["block"] > OPEN]
    rec["archive"] = [{"key": list(k), "depth": r.depth, "parents": [list(p) for p in r.parents],
                       "edge": None if r.edge is None else r.edge.get("mode")} for k, r in m.archive.items()]
    rec["active_params"] = m.active_params()
    rec["cpu"] = cpu
    rec["flops"] = m.flops
    rec["hold_updates"] = m.hold_updates
    rec["state"] = state_digest(m)
    if birth_base is not None:
        b = rec["birth"]
        rec["forks"] = fork_suite(birth_base, tuple(b["key"]), post_tr, post_va, b["data_index"] + 1, test, root, cond)
    return rec


def lifetime(root, arm, stage, out_dir):
    pre_tr, pre_va, post, tests, digest = make_data(root)
    fresh = arm.endswith("_fresh")
    base_arm = arm.replace("_fresh", "")
    m = Learner(root, base_arm)
    res = {"root": root, "arm": arm, "stage": stage, "data_sha256": digest}
    cpu = 0.0
    if not fresh:
        if m.cfg["enable_rev"]:
            m.audit = make_audit()
        pre_preq = []
        for b in range(OPEN):
            if b:
                pre_preq.append(prequential(m, pre_tr[b]))
            t0 = time.process_time()
            m.train_block(pre_tr[b]["obs"], pre_tr[b]["act"], pre_va[b]["obs"], pre_va[b]["act"])
            cpu += time.process_time() - t0
        res["pre"] = {"prequential": pre_preq, "events": m.events, "gate_log": m.gate_log, "audit": [a for a in m.audit_log if a],
                      "cpu": cpu, "test_pre": m.evaluate(tests[K1]["pre"]), "state": state_digest(m),
                      "archive": [{"key": list(k), "depth": r.depth, "parents": [list(p) for p in r.parents]}
                                  for k, r in m.archive.items()],
                      "selection_log": m.selection_log}
        if m.cfg["enable_rev"]:
            res["pre"]["structure"] = structure_analysis(m)
        m.audit = None
        m.audit_log = []
    forks = (arm == "CRG" and stage == "main")
    ck = (out_dir / "checkpoints" / f"{arm}__{root}") if forks else None
    res["conditions"] = {}
    for f in CONDS:
        if fresh and f == K1:
            continue
        res["conditions"][f] = run_condition(m, f, post[f][0], post[f][1], tests[f], forks, ck, root)
    return res


def work(job):
    stage, root, arm, out_dir, prov = job
    tag = f"{arm}__{root}"
    t0 = time.perf_counter()
    try:
        guard(K1, root)
        res = lifetime(root, arm, stage, Path(out_dir))
    except Exception:
        res = {"root": root, "arm": arm, "error": traceback.format_exc()}
    res["provenance"] = prov
    res["wall_seconds"] = time.perf_counter() - t0
    p = Path(out_dir) / f"{tag}.json.gz"
    tmp = p.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(res, fh, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (bool(o) if isinstance(o, np.bool_) else float(o)))
    tmp.replace(p)
    return tag, res.get("error")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("calibration", "main"))
    ap.add_argument("run_id")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--roots", type=str, default=None)
    ap.add_argument("--arms", type=str, default=None)
    o = ap.parse_args()
    roots = CONTRACT["roots"]["calibration_dev" if o.stage == "calibration" else "main_dev"]
    if o.roots:
        roots = [r for r in roots if str(r) in o.roots.split(",")]
    arms = LIFE_ARMS + (CONTRACT["arms"]["fresh"] if o.stage == "main" else [])
    if o.arms:
        arms = o.arms.split(",")
    out = STUDY / "runs" / o.run_id
    out.mkdir(parents=True, exist_ok=True)
    prov = {"run_id": o.run_id, "stage": o.stage, "python": platform.python_version(), "numpy": np.__version__,
            "inputs": {p.name: sha(p) for p in sorted(SRC.glob("*.py"))},
            "contract_sha256": sha(STUDY / "OMEGA_V29_KRO_DEV_CONTRACT.json")}
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    weight = {"CRG": 0, "NoComposition": 1}
    jobs = sorted([(o.stage, r, a, str(out), prov) for r in roots for a in arms
                   if not (out / f"{a}__{r}.json.gz").exists()], key=lambda j: (weight.get(j[2], 2), j[1]))
    t0 = time.perf_counter()
    errors = []
    with mp.Pool(o.workers) as pool:
        for i, (tag, err) in enumerate(pool.imap_unordered(work, jobs), 1):
            print(f"{i}/{len(jobs)} {tag} {'ERROR' if err else 'OK'} {time.perf_counter() - t0:.0f}s", flush=True)
            if err:
                errors.append({"job": tag, "error": err})
    (out / f"completion_{int(time.time())}.json").write_text(json.dumps({"jobs": len(jobs), "errors": errors,
                                                                         "wall": time.perf_counter() - t0}, indent=1))


if __name__ == "__main__":
    main()
