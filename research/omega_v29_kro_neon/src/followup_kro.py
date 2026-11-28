"""v2.9 follow-ups (OMEGA_V29_KRO_FOLLOWUP_CONTRACT.json).

python followup_kro.py fu1 kroFU1001 --workers 2
python followup_kro.py fu2 kroFU2001 --workers 2
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import multiprocessing as mp
import os
import pickle
import time
import traceback
from pathlib import Path

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

import run_kro as R
from core_kro import Learner, metrics, state_digest
from world_kro import K1, OPEN

STUDY = R.STUDY
MAIN = STUDY / "runs" / "kroMain001"
FU1_ARMS = ["Normal", "BusBlocked", "NoParent", "Sham", "TrialSel", "Reorg", "Random"]


def load_main(arm, root):
    with gzip.open(MAIN / f"{arm}__{root}.json.gz", "rt", encoding="utf-8") as fh:
        return json.load(fh)


def knockout(model, test):
    out = model.predict(test["obs"], test["act"])
    tgt = test["obs"][:, 1:]
    mu = out["mu"].data
    d = sum((v.data for v in out["deltas"].values()), np.zeros_like(mu))
    full = metrics(mu, out["lv"].data, tgt)["fixed_nll"]
    wo = metrics(mu - d, out["lv"].data, tgt)["fixed_nll"]
    return {"full": full, "without_revisions": wo, "revision_share_nats": wo - full}


def fu1_root(root):
    d = load_main("CRG", root)
    pre_tr, pre_va, post, tests, digest = R.make_data(root)
    if digest != d["data_sha256"]:
        raise RuntimeError("data digest mismatch")
    res = {"root": root, "conditions": {}}
    for cond in ("K1X_related", "K1X_unrelated"):
        rc = d["conditions"][cond]
        if not rc.get("birth") or "checkpoint" not in rc["birth"]:
            continue
        b = rc["birth"]
        f = MAIN / "checkpoints" / f"CRG__{root}" / b["checkpoint"]["file"]
        with gzip.open(f, "rb") as fh:
            base = pickle.load(fh)
        if state_digest(base) != b["state"]:
            raise RuntimeError("checkpoint state mismatch")
        key = tuple(b["key"])
        start = b["data_index"] + 1
        test = tests[cond]["new"]
        info = {"parent_sets": rc["forks"]["parent_sets"], "reorg": R.reorg_basis(base)}
        out = {"birth": b["block"], "start_knockout": knockout(base, test), "free": {}, "frozen": {}}
        for mode in ("frozen", "free"):
            arms = FU1_ARMS if mode == "frozen" else ["Normal", "BusBlocked"]
            for arm in arms:
                m0 = copy.deepcopy(base)
                if mode == "frozen":
                    m0.opt.lr = 0.0
                r = R.run_fork(m0, key, arm, info, post[cond][0], post[cond][1], start, test)
                # end-of-life knowledge share needs the final model: rerun cheaply is avoided by recording in run_fork
                r.pop("events_after", None)
                out[mode][arm] = r
            # knowledge share at end for Normal
            m1 = copy.deepcopy(base)
            if mode == "frozen":
                m1.opt.lr = 0.0
            for idx in range(start, len(post[cond][0])):
                m1.train_block(post[cond][0][idx]["obs"], post[cond][0][idx]["act"], post[cond][1][idx]["obs"], post[cond][1][idx]["act"])
            out[mode]["end_knockout_normal"] = knockout(m1, test)
            out[mode]["n_archive_end"] = len(m1.archive)
            out[mode]["post_births"] = sum(1 for e in m1.events if e["action"] == "SPAWN_REVISION" and e["block"] > b["block"])
        res["conditions"][cond] = out
    return res


def fu2_root(root):
    d = load_main("CRG", root)
    pre_tr, pre_va, post, tests, digest = R.make_data(root)
    m = Learner(root, "CRG")
    m.audit = R.make_audit()
    for b in range(OPEN):
        m.train_block(pre_tr[b]["obs"], pre_tr[b]["act"], pre_va[b]["obs"], pre_va[b]["act"])
    if state_digest(m) != d["pre"]["state"]:
        raise RuntimeError("block-48 state does not reproduce main (regression failure)")
    m.audit = None
    m.audit_log = []
    res = {"root": root, "regression_block48_state_ok": True, "conditions": {}}
    for cond in (K1, "K1X_null", "K1X_related"):
        out = {}
        for gate in ("residual", "audit"):
            mm = copy.deepcopy(m)
            mm.cfg = dict(mm.cfg, gate=gate)
            t0 = time.process_time()
            for idx in range(len(post[cond][0])):
                mm.train_block(post[cond][0][idx]["obs"], post[cond][0][idx]["act"], post[cond][1][idx]["obs"], post[cond][1][idx]["act"])
            cpu = time.process_time() - t0
            ev = [e for e in mm.events if e["block"] > OPEN]
            certs = [e for e in ev if e["action"] == "PROMOTE_CERTIFIED_IMMUTABLE"]
            row = {"cpu": cpu, "probe_updates": getattr(mm, "probe_updates", 0),
                   "births": sum(1 for e in ev if e["action"] == "SPAWN_REVISION"),
                   "comp_births": sum(1 for e in ev if e["action"] == "SPAWN_REVISION" and e["parents"]),
                   "certs": len(certs), "cert_depths": [e["depth"] for e in certs],
                   "old_end": mm.evaluate(tests[cond]["old"]), "pre_end": mm.evaluate(tests[cond]["pre"]),
                   "probes": [g.get("probe") for g in mm.gate_log if g["block"] > OPEN and g.get("probe")]}
            tset = tests[cond].get("new", tests[cond]["old"])
            row["eval_end"] = mm.evaluate(tset)
            # each post-48 certified revision's own knockout gain at end on the condition test
            gains = []
            out_t = mm.predict(tset["obs"], tset["act"])
            tgt = tset["obs"][:, 1:]
            mu = out_t["mu"].data
            for i, r in enumerate(mm.revisions):
                if r.status == "CERTIFIED" and r.born > OPEN and i in out_t["deltas"]:
                    dd = out_t["deltas"][i].data
                    gains.append({"key": [r.cid, r.rev], "depth": r.depth,
                                  "gain": metrics(mu - dd, out_t["lv"].data, tgt)["fixed_nll"] - metrics(mu, out_t["lv"].data, tgt)["fixed_nll"]})
            row["post_cert_gains"] = gains
            if cond != K1:
                row["intervention_mse"] = mm.intervention_mse(tests[cond]["paired"])
            out[gate] = row
        res["conditions"][cond] = out
    return res


def fu3_root(root):
    d = load_main("CRG", root)
    pre_tr, pre_va, post, tests, digest = R.make_data(root)
    res = {"root": root, "conditions": {}}
    for cond in ("K1X_related", "K1X_unrelated"):
        rc = d["conditions"][cond]
        if not rc.get("birth") or "checkpoint" not in rc["birth"]:
            continue
        b = rc["birth"]
        with gzip.open(MAIN / "checkpoints" / f"CRG__{root}" / b["checkpoint"]["file"], "rb") as fh:
            base = pickle.load(fh)
        if state_digest(base) != b["state"]:
            raise RuntimeError("checkpoint state mismatch")
        base.opt.lr = 0.0
        base.cfg = dict(base.cfg, hold_updates=40)
        key = tuple(b["key"])
        info = {"parent_sets": rc["forks"]["parent_sets"]}
        out = {}
        for arm in ("Normal", "BusBlocked", "NoParent", "Sham"):
            r = R.run_fork(base, key, arm, info, post[cond][0], post[cond][1], b["data_index"] + 1, tests[cond]["new"], max_updates=8)
            r.pop("events_after", None)
            out[arm] = r
        res["conditions"][cond] = out
    return res


def work(job):
    kind, root, out = job
    t0 = time.perf_counter()
    try:
        res = {"fu1": fu1_root, "fu2": fu2_root, "fu3": fu3_root}[kind](root)
    except Exception:
        res = {"root": root, "error": traceback.format_exc()}
    res["wall"] = time.perf_counter() - t0
    res["inputs"] = {p.name: R.sha(p) for p in sorted(R.SRC.glob("*.py"))}
    with gzip.open(Path(out) / f"{kind}__{root}.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(res, fh, default=float)
    return root, res.get("error")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("fu1", "fu2", "fu3"))
    ap.add_argument("run_id")
    ap.add_argument("--workers", type=int, default=2)
    o = ap.parse_args()
    out = STUDY / "runs" / o.run_id
    out.mkdir(parents=True, exist_ok=True)
    roots = R.CONTRACT["roots"]["main_dev"]
    jobs = [(o.kind, r, str(out)) for r in roots if not (out / f"{o.kind}__{r}.json.gz").exists()]
    t0 = time.perf_counter()
    errs = []
    with mp.Pool(o.workers) as pool:
        for i, (root, err) in enumerate(pool.imap_unordered(work, jobs), 1):
            print(f"{i}/{len(jobs)} {root} {'ERROR' if err else 'OK'} {time.perf_counter() - t0:.0f}s", flush=True)
            if err:
                errs.append({"root": root, "error": err})
    (out / "completion.json").write_text(json.dumps({"jobs": len(jobs), "errors": errs, "wall": time.perf_counter() - t0}))


if __name__ == "__main__":
    main()
