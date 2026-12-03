"""KILL-REC harness: lifetime query recovery of the experience-built response bank (stage D).

Contract: mixdog_phase1_single_tool_004/docs/05_P1ST004_STAGE_D_KO.md (revision 2).
Numerical primitives, bank construction, CV, statistics and the CPU supervisor come unchanged from the audited
KILL-REP harness (kill_rep_response_bank.py).
Modes: selftest | validate <module> | dev | main
Internal: worker <dev|main> <result> <token> | digest <module> | burn|quick|late|crash <result> <token>
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import hashlib
import importlib
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import kill_rep_response_bank as h  # noqa: E402

# h.supervise starts its worker from its own module-level __file__; the worker must be this harness.
h.__file__ = os.path.abspath(__file__)

N_PREP, N_TASK, P_TASK, Q_FULL = 6, 16, 16, 48
N_OPS = N_PREP + N_TASK
N_S, N_N, POOL_N = 24, 16, 16
FLOOR, CAP, MARGIN = 1e-3, 2.0, 0.5
HARM_STRUCT_BITS, HARM_NULL_BITS = -2.0, -0.5
HARM_STRUCT_MAX, HARM_NULL_MAX = 57, 38

BLIND_MODULE, DEV_MODULE = "blind_tool_worlds_d", "dev_stream_worlds_d"
SEAL_SHA256 = {
    "blind_tool_worlds_d.py": "180daa068d67d786ead4dd2176b4c3b6fe9980379d71251838e050bb7ab911b4",
    "blind_tool_worlds_d_rationale.md": "e6928138cc63e6835a32bde13cf27f591f45bc700b85e5a0b2700b38633fa573",
}
JOB_USER_LIMIT = 466.0
DEV_USER_LIMIT = 500.0
MAIN_BASE, FOLLOW_BASE, DEV_BASE = 2406000, 2407000, 2408000
RUN_BASE = FOLLOW_BASE
SELFTEST_ID = 2400020
VALIDATE_IDS = tuple(range(2400560, 2400592))
OWN_REGISTRY_KEY = "d_kill_rec_assignments"


def derive_seed(identifier):
    digest = hashlib.sha256(b"P1ST004-D-lifetime|" + str(identifier).encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def panel_ids(base):
    return {"struct": [base + j for j in range(N_S)],
            "pool": [base + 24 + 16 * j + i for j in range(N_S) for i in range(POOL_N)],
            "ind": [base + 408 + 6 * j + i for j in range(N_S) for i in range(N_PREP)],
            "null": [base + 552 + 22 * m + i for m in range(N_N) for i in range(N_OPS)]}


def load(world, ident):
    life = world.make_lifetime(derive_seed(ident))
    ops = life.get("ops") if isinstance(life, dict) else None
    if (ops is None or len(ops) != N_OPS or not isinstance(life.get("family"), str)
            or not all(callable(f) for f in ops)):
        raise RuntimeError(f"lifetime interface violation at id {ident}")
    return life


class Member:
    """Immutable bank member frozen with the bank snapshot it was fitted on.

    Values are cached per point set: an appended member re-evaluates its whole snapshot, so without the cache the
    cost of a member would double with every append.
    """

    def __init__(self, model, snapshot):
        self.model, self.snapshot, self.cache = model, snapshot, {}

    def __call__(self, q, g=None):
        q = np.ascontiguousarray(q, dtype=np.float64)
        key = (q.shape, hashlib.sha256(q.tobytes()).digest())
        if key not in self.cache:
            feats = None if self.snapshot is None else h.bank_features(self.snapshot, q)
            self.cache[key] = h.predict_checked(self.model, q, feats)
        return self.cache[key]


def make_bank(members):
    resp = np.column_stack([m(h.XREF) for m in members])
    _, sig, vt = np.linalg.svd(resp - resp.mean(1, keepdims=True), full_matrices=False)
    rmax = 0 if sig[0] <= 1e-10 else int(np.sum(sig > 1e-4 * sig[0]))
    return {"models": list(members), "sigma": sig, "V": vt.T, "rmax": rmax, "cache": {}}


def prep_bank(query):
    """The audited v4 preparation (6 x 64 adaptive queries on operations 0-5 of `query`), as an appendable bank."""
    b = h.build_bank(query)
    return make_bank([Member(m, None) for m in b["models"]]), b["rho"], b["kinds"]


def donor_prep_bank(ops):
    tool = h.ExactTool(ops)
    bank = prep_bank(tool.query)[0]
    tool.require_counts([h.N_OLD_Q] * N_PREP)
    return bank


def rep_order(rmax):
    return [s[0] for s in h.rep_specs(rmax)]


def gen_fit(x, y):
    k = len(y)
    fl = h.new_folds(k)
    cvs = {s[0]: (h.cv_rmse(s, x, y, None, fl), s) for s in h.GEN_SPECS if h.eligible(s, h.min_train(k, fl), 0)}
    name = h.best(cvs, h.GEN_ORDER)
    model = h.fit(cvs[name][1], x, y, None, False) if name is not None else None
    if model is None or not np.isfinite(cvs[name][0]):
        raise RuntimeError("G-GEN has no usable candidate")
    return {"name": name, "cv": cvs[name][0], "model": model}


class AnswerView:
    """Read-only prefix view enforcing that 16-answer arms cannot access answers past `limit`."""

    def __init__(self, x, y, limit=P_TASK):
        self._x = np.ascontiguousarray(x[:limit], dtype=np.float64).copy()
        self._y = np.ascontiguousarray(y[:limit], dtype=np.float64).copy()
        self.limit = int(limit)

    def prefix(self, k=None):
        k = self.limit if k is None else int(k)
        if k < 0 or k > self.limit or k > len(self._y):
            raise RuntimeError(f"16-answer view violation: requested {k} > {self.limit}")
        return self._x[:k].copy(), self._y[:k].copy()

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            stop = self.limit if idx.stop is None else idx.stop
            if stop > self.limit or (idx.start is not None and idx.start >= self.limit):
                raise RuntimeError("16-answer view violation: slice past prefix")
            return self._x[idx].copy(), self._y[idx].copy()
        if idx < 0 or idx >= self.limit:
            raise RuntimeError(f"16-answer view violation: index {idx} outside 0..{self.limit - 1}")
        return self._x[idx].copy(), float(self._y[idx])


def bank_choose(view, bank, gen, gen_member):
    x, y = view.prefix(P_TASK)
    k = len(y)
    fl = h.new_folds(k)
    specs = h.rep_specs(bank["rmax"])
    fq = h.bank_features(bank, x)
    cvs = {s[0]: (h.cv_rmse(s, x, y, fq, fl), s) for s in specs if h.eligible(s, h.min_train(k, fl), bank["rmax"])}
    name = h.best(cvs, rep_order(bank["rmax"]))
    # docs/05 §3.1: path 0 precedes paths 1-3 on ties, so a 0-vs-0 CV tie stays on path 0.
    if name is None or gen["cv"] <= 0.0 or not cvs[name][0] <= h.GAMMA * gen["cv"]:
        return gen["name"], gen_member
    model = h.fit(cvs[name][1], x, y, fq, False)
    if model is None:
        raise RuntimeError(f"final fit failed for {name}")
    return name, Member(model, bank)


def checked_truth(op):
    truth = np.asarray(op(h.EVAL), dtype=np.float64)
    if (truth.shape != (len(h.EVAL),) or not np.all(np.isfinite(truth)) or truth.min() < 0.0 or truth.max() > 1.0
            or truth.std() < 0.05):
        raise RuntimeError("scored operation violates the tool contract")
    return truth


def expected_ledger(arms, n_task):
    out = {"G-GEN@48": n_task * Q_FULL, "G@16": n_task * P_TASK}
    out.update({arm: N_PREP * h.N_OLD_Q + n_task * P_TASK for arm in arms})
    return out


def run_policies(key, prep_ops, task_ops, donor_preps, with_fixed, n_task=N_TASK, hook=None, keep_pred=False):
    """One focal lifetime: shared physical task reads, 16-answer prefixes for every bank arm, per-arm ledgers."""
    clock = time.process_time
    tool = h.ExactTool(list(prep_ops) + list(task_ops[:n_task]))
    c = clock()
    own, rho, kinds = prep_bank(tool.query)
    cpu = {"prep:L-REC": clock() - c}
    banks = {"L-REC": own}
    if with_fixed:
        banks["L-REC-FIXED"] = own
    aux = 0
    for arm, ops in donor_preps.items():
        if ops is not None:
            c = clock()
            banks[arm] = donor_prep_bank(list(ops))
            cpu[f"prep:{arm}"] = clock() - c
            aux += N_PREP * h.N_OLD_Q
    prep_banks = dict(banks) if keep_pred else None
    pre_append_evals = [m(h.EVAL).copy() for m in banks["L-REC"]["models"]] if keep_pred else None
    ledger = {"G-GEN@48": 0, "G@16": 0, **{arm: N_PREP * h.N_OLD_Q for arm in banks}}
    for name in ["G-GEN@48", "G@16", *banks]:
        cpu.setdefault(name, 0.0)
    tasks = []
    for t in range(n_task):
        x = h.new_points(f"{key}|task{t}")
        y = tool.query(N_PREP + t, x)
        if hook is not None:
            y = hook(t, y.copy())
        truth = checked_truth(task_ops[t])
        view16 = AnswerView(x, y, P_TASK)
        x16, y16 = view16.prefix(P_TASK)
        c = clock()
        g48 = gen_fit(x, y)
        pred = {"G-GEN@48": h.predict_checked(g48["model"], h.EVAL, None)}
        cpu["G-GEN@48"] += clock() - c
        c = clock()
        g16 = gen_fit(x16, y16)
        gen_member = Member(g16["model"], None)
        pred["G@16"] = gen_member(h.EVAL)
        cpu["G@16"] += clock() - c
        ledger["G-GEN@48"] += Q_FULL
        ledger["G@16"] += P_TASK
        route = {"G-GEN@48": g48["name"], "G@16": g16["name"]}
        rmax = {}
        bank_len = {}
        for arm, bank in list(banks.items()):
            c = clock()
            name, member = bank_choose(view16, bank, g16, gen_member)
            pred[arm], route[arm], rmax[arm] = member(h.EVAL), name, bank["rmax"]
            if arm != "L-REC-FIXED":
                if keep_pred and arm == "L-REC":
                    pre_append_evals.append(pred[arm].copy())
                banks[arm] = make_bank(bank["models"] + [member])
            bank_len[arm] = len(banks[arm]["models"])
            cpu[arm] += clock() - c
            ledger[arm] += P_TASK
        rec = {"std": float(truth.std()), "err": {a: h.rmse(p, truth) for a, p in pred.items()},
               "route": route, "rmax": rmax}
        if keep_pred:
            rec["pred"] = pred
            rec["bank_len"] = bank_len
        tasks.append(rec)
    tool.require_counts([h.N_OLD_Q] * N_PREP + [Q_FULL] * n_task)
    if ledger != expected_ledger([a for a in banks], n_task):
        raise RuntimeError("policy ledger mismatch")
    standalone = {"G-GEN@48": cpu["G-GEN@48"], "G@16": cpu["G@16"]}
    for arm in banks:
        prep = cpu["prep:L-REC"] if arm in ("L-REC", "L-REC-FIXED") else cpu[f"prep:{arm}"]
        standalone[arm] = prep + cpu["G@16"] + cpu[arm]
    out = {"tasks": tasks, "ledger": ledger, "physical_focal": int(tool.used.sum()), "aux_queries": aux,
           "rho": rho, "bank_kinds": kinds, "final_rmax": {a: b["rmax"] for a, b in banks.items()},
           "standalone_cpu_s": standalone, "banks": banks if keep_pred else None}
    if keep_pred:
        out["prep_banks"] = prep_banks
        out["pre_append_evals"] = pre_append_evals
    return out


def assemble_structured(world, base, j):
    life = load(world, base + j)
    diff = same = None
    for i in range(POOL_N):
        pid = base + 24 + 16 * j + i
        pl = load(world, pid)
        if diff is None and pl["family"] != life["family"]:
            diff = (pid, pl)
        if same is None and pl["family"] == life["family"]:
            same = (pid, pl)
        if diff and same:
            break
    ind = [load(world, base + 408 + 6 * j + i) for i in range(N_PREP)]
    donor_preps = {"CTRL-DIFF": list(diff[1]["ops"][:N_PREP]) if diff else None,
                   "CTRL-SAME": list(same[1]["ops"][:N_PREP]) if same else None,
                   "CTRL-IND": [lf["ops"][0] for lf in ind]}
    meta = {"diff": [diff[0], diff[1]["family"]] if diff else None,
            "same": [same[0], same[1]["family"]] if same else None,
            "ind_families": [lf["family"] for lf in ind]}
    return life, donor_preps, meta


def run_structured(world, base, j):
    life, donor_preps, meta = assemble_structured(world, base, j)
    res = run_policies(f"S{base + j}", life["ops"][:N_PREP], life["ops"][N_PREP:], donor_preps, True)
    res.pop("banks")
    return {"kind": "structured", "id": base + j, "family": life["family"], **meta, **res}


def run_null(world, base, m):
    ids = [base + 552 + 22 * m + i for i in range(N_OPS)]
    lives = [load(world, s) for s in ids]
    ops = [lf["ops"][0] for lf in lives]
    res = run_policies(f"N{ids[0]}", ops[:N_PREP], ops[N_PREP:], {}, False)
    res.pop("banks")
    return {"kind": "null", "id": ids[0], "source_families": [lf["family"] for lf in lives], **res}


def log_err(err, std):
    return math.log2(min(max(err / std, FLOOR), CAP))


def task_delta(task, a, b):
    return log_err(task["err"][b], task["std"]) - log_err(task["err"][a], task["std"])


def life_delta(rec, a, b):
    if a not in rec["tasks"][0]["err"] or b not in rec["tasks"][0]["err"]:
        return None
    return float(np.mean([task_delta(t, a, b) for t in rec["tasks"]]))


CONTRASTS = {"NI": ("structured", "L-REC", "G-GEN@48"), "TRIV": ("structured", "G@16", "G-GEN@48"),
             "D": ("structured", "L-REC", "CTRL-DIFF"), "I": ("structured", "L-REC", "CTRL-IND"),
             "NH": ("null", "L-REC", "G@16"), "S": ("structured", "L-REC", "CTRL-SAME"),
             "NULL_vs_G48": ("null", "L-REC", "G-GEN@48"), "FIX": ("structured", "L-REC", "L-REC-FIXED"),
             "REC_vs_G16": ("structured", "L-REC", "G@16"),
             "DIFF_vs_G48": ("structured", "CTRL-DIFF", "G-GEN@48"), "IND_vs_G48": ("structured", "CTRL-IND", "G-GEN@48"),
             "SAME_vs_G48": ("structured", "CTRL-SAME", "G-GEN@48"), "DIFF_vs_G16": ("structured", "CTRL-DIFF", "G@16"),
             "IND_vs_G16": ("structured", "CTRL-IND", "G@16"), "SAME_vs_G16": ("structured", "CTRL-SAME", "G@16")}


def kill_clauses(ni, d, ind, nh):
    return {"K1": ni["ci_hi"] < -MARGIN, "K2": d["n"] >= 18 and d["ci_hi"] <= 0.10,
            "K3": ind["ci_hi"] <= 0.10, "K4": nh["ci_hi"] <= -0.25}


def verdict(ni, triv, d, ind, nh, harm_s, harm_n):
    if ni["n"] != N_S or triv["n"] != N_S or ind["n"] != N_S or nh["n"] != N_N or not 0 <= d["n"] <= N_S:
        raise RuntimeError("incomplete panel")
    d_ok = d["n"] >= 18
    for s in (ni, triv, ind, nh) + ((d,) if d_ok else ()):
        if not all(np.isfinite(s[key]) for key in ("med", "ci_lo", "ci_hi")):
            raise RuntimeError("invalid statistics")
        if not s["ci_lo"] <= s["med"] <= s["ci_hi"]:
            raise RuntimeError("invalid confidence interval")
    if not 0 <= harm_s <= N_S * N_TASK or not 0 <= harm_n <= N_N * N_TASK:
        raise RuntimeError("invalid harm count")
    if triv["ci_lo"] > -MARGIN:
        return "NOT_IDENTIFIED"
    if (ni["ci_lo"] > -MARGIN and triv["ci_hi"] < -MARGIN
            and d_ok and d["med"] >= 0.50 and d["ci_lo"] > 0
            and ind["med"] >= 0.50 and ind["ci_lo"] > 0
            and nh["med"] >= -0.10 and nh["ci_lo"] >= -0.25
            and harm_s <= HARM_STRUCT_MAX and harm_n <= HARM_NULL_MAX):
        return "PASS"
    return "KILL" if any(kill_clauses(ni, d, ind, nh).values()) else "INCONCLUSIVE"


def validate_panel(records, queries=None):
    if not isinstance(records, list) or len(records) != N_S + N_N:
        raise RuntimeError(f"incomplete panel: expected {N_S + N_N} lifetimes, got {len(records) if isinstance(records, list) else None}")
    by_kind = {"structured": [], "null": []}
    for r in records:
        kind = r.get("kind") if isinstance(r, dict) else None
        if kind not in by_kind:
            raise RuntimeError(f"invalid lifetime kind: {kind}")
        tasks = r.get("tasks")
        if not isinstance(tasks, list) or len(tasks) != N_TASK:
            raise RuntimeError(f"incomplete task panel at id={r.get('id')}: expected {N_TASK}, got {len(tasks) if isinstance(tasks, list) else None}")
        req = {"L-REC", "G-GEN@48", "G@16", "CTRL-IND", "L-REC-FIXED"} if kind == "structured" else {"L-REC", "G-GEN@48", "G@16"}
        arms0 = set(tasks[0]["err"])
        if not req <= arms0 or set(tasks[0]["route"]) != arms0:
            raise RuntimeError(f"missing required arms at id={r.get('id')}")
        for t in tasks:
            if set(t["err"]) != arms0 or set(t["route"]) != arms0:
                raise RuntimeError(f"inconsistent arm set across tasks at id={r.get('id')}")
            if not (np.isfinite(t["std"]) and t["std"] > 0.0):
                raise RuntimeError(f"invalid task std at id={r.get('id')}")
            if not all(np.isfinite(v) and v >= 0.0 for v in t["err"].values()):
                raise RuntimeError(f"invalid task err at id={r.get('id')}")
        by_kind[kind].append(r)
    if len(by_kind["structured"]) != N_S or len(by_kind["null"]) != N_N:
        raise RuntimeError(f"incomplete panel counts: structured={len(by_kind['structured'])} null={len(by_kind['null'])}")
    if queries is not None:
        exp_phys = (N_S + N_N) * (N_PREP * h.N_OLD_Q + N_TASK * Q_FULL)
        exp_aux = sum(1 for r in by_kind["structured"] for a in ("CTRL-DIFF", "CTRL-SAME", "CTRL-IND")
                      if a in r["tasks"][0]["err"]) * N_PREP * h.N_OLD_Q
        exp_led = expected_ledger(["L-REC", "L-REC-FIXED", "CTRL-DIFF", "CTRL-SAME", "CTRL-IND"], N_TASK)
        if (queries.get("physical_focal") != exp_phys or queries.get("aux") != exp_aux
                or queries.get("ledger_per_lifetime") != exp_led):
            raise RuntimeError("incomplete or inconsistent query accounting")
    return by_kind


def summarize(records):
    by_kind = validate_panel(records)
    con = {name: [v for v in (life_delta(r, a, b) for r in by_kind[kind]) if v is not None]
           for name, (kind, a, b) in CONTRASTS.items()}
    harm_s = sum(1 for r in by_kind["structured"] for t in r["tasks"]
                 if task_delta(t, "L-REC", "G-GEN@48") <= HARM_STRUCT_BITS)
    harm_n = sum(1 for r in by_kind["null"] for t in r["tasks"] if task_delta(t, "L-REC", "G@16") <= HARM_NULL_BITS)
    routes = {}
    for kind, rs in by_kind.items():
        arms = sorted({a for r in rs for a in r["tasks"][0]["route"] if a not in ("G-GEN@48", "G@16")})
        routes[kind] = {a: [sum(1 for r in rs for t in r["tasks"] if a in t["route"]
                                and (0 if t["route"][a] in h.GEN_ORDER else h.path_of(t["route"][a])) == p)
                            for p in range(4)] for a in arms}
    position = {name: [float(np.median([task_delta(r["tasks"][t], a, b) for r in by_kind[kind]]))
                       for t in range(N_TASK)]
                for name, (kind, a, b) in (("NI", CONTRASTS["NI"]), ("REC_vs_G16", CONTRASTS["REC_vs_G16"]),
                                           ("NH", CONTRASTS["NH"]))}
    family = {}
    for r in by_kind["structured"]:
        family.setdefault(r["family"], []).append(life_delta(r, "L-REC", "G-GEN@48"))
    rmax = {kind: [int(r["final_rmax"]["L-REC"]) for r in rs] for kind, rs in by_kind.items()}
    cpu = {arm: float(sum(r["standalone_cpu_s"].get(arm, 0.0) for r in records))
           for arm in sorted({a for r in records for a in r["standalone_cpu_s"]})}
    return {"stats": {k: h.statistics(v) for k, v in con.items()}, "contrasts": con, "harm_struct": harm_s,
            "harm_null": harm_n, "routes": routes, "position_median": position,
            "family_median_NI": {f: float(np.median(v)) for f, v in sorted(family.items())},
            "final_rmax_L-REC": rmax, "standalone_cpu_s": cpu}


def render(result, dev):
    validate_panel(result["records"], result.get("queries"))
    s, st = result["summary"], result["summary"]["stats"]
    lines = [f"mode={result['mode']} base={result['base']} lifetimes={len(result['records'])}"]
    for r in result["records"]:
        tag = r["family"] if r["kind"] == "structured" else "sources=" + ",".join(r["source_families"])
        deltas = " ".join(f"{name}={life_delta(r, a, b):+.3f}" for name, (kind, a, b) in CONTRASTS.items()
                          if kind == r["kind"] and life_delta(r, a, b) is not None)
        lines.append(f"{r['kind']} id={r['id']} [{tag}] final_rmax={r['final_rmax']['L-REC']} {deltas}")
    lines += [f"{name}: {h.fmt(st[name])}" for name in CONTRASTS]
    lines.append(f"harm_struct={s['harm_struct']}/{N_S * N_TASK} (<= {HARM_STRUCT_MAX}) "
                 f"harm_null={s['harm_null']}/{N_N * N_TASK} (<= {HARM_NULL_MAX})")
    for kind, arms in s["routes"].items():
        for arm, counts in arms.items():
            lines.append(f"route counts {kind} {arm} (gen,path1,path2,path3): {counts}")
    for name, med in s["position_median"].items():
        lines.append(f"position median {name} by task: " + " ".join(f"{v:+.2f}" for v in med))
    lines.append("final rmax L-REC: " + " ".join(f"{k}={v}" for k, v in s["final_rmax_L-REC"].items()))
    q = result["queries"]
    lines.append(f"queries physical_focal={q['physical_focal']} auxiliary_donor_prep={q['aux']} "
                 f"ledger per focal lifetime={q['ledger_per_lifetime']}")
    lines.append(f"worker_process_cpu_s={result['worker_process_cpu_s']:.2f} "
                 f"max_lifetime_cpu_s={result['max_lifetime_cpu_s']:.2f}")
    lines.append("standalone arm cpu_s (shared G@16 and preparation charged to each arm): "
                 + " ".join(f"{a}={v:.2f}" for a, v in s["standalone_cpu_s"].items()))
    lines.append("secondary family median NI (evaluator-only): "
                 + " ".join(f"{f}={m:+.3f}" for f, m in s["family_median_NI"].items()))
    v = verdict(st["NI"], st["TRIV"], st["D"], st["I"], st["NH"], s["harm_struct"], s["harm_null"])
    kc = kill_clauses(st["NI"], st["D"], st["I"], st["NH"])
    lines.append("kill clauses satisfied: " + (", ".join(k for k, ok in kc.items() if ok) or "none"))
    if v == "PASS":
        sm = st["S"]
        specific = sm["n"] >= 18 and sm["ci_lo"] is not None and sm["ci_lo"] > 0 and sm["med"] >= 0.25
        lines.append("claim: 640 vs 768 queries; L-REC non-inferior to G-GEN@48 within 0.5 bits on the lifetime-mean "
                     "clipped log2 error (95% lower bound on the population median, floor 1e-3, cap 2); 16 queries "
                     "decisively insufficient for G-GEN; own preparation beat DIFF and IND preparation (observed "
                     "median >= 0.5 bits, interval supports direction); no decisive equal-budget NULL harm (docs/05 §5.1)")
        lines.append("claim scope: lifetime-specific preparation content supported" if specific else
                     "claim scope: family-level vs lifetime-specific content unresolved")
    else:
        lines.append("no primary claim: verdict is not PASS; contrasts above are reported only")
    return lines, v + (" (DEV, non-binding)" if dev else "")


def check_seal(expected=None, folder=HERE):
    expected = SEAL_SHA256 if expected is None else expected
    names = {f"{BLIND_MODULE}.py", f"{BLIND_MODULE}_rationale.md"}
    if not expected or set(expected) != names:
        return False
    for name in names:
        try:
            with open(os.path.join(folder, name), "rb") as fh:
                if hashlib.sha256(fh.read()).hexdigest() != expected[name]:
                    return False
        except OSError:
            return False
    return True


def main_preflight(out, seal_ok):
    if seal_ok and JOB_USER_LIMIT is not None:
        return True
    h.publish(out, ["VERDICT: INVALID/INCOMPLETE (not preregistered: seal hashes unreadable, unset or mismatched, "
                    "or job user limit unset)"])
    return False


def worker(mode, result_path, token):
    t0 = time.process_time()
    expected = {"main": JOB_USER_LIMIT, "dev": DEV_USER_LIMIT}.get(mode)
    limit = h.own_job_user_limit()
    if expected is None or limit is None or abs(limit - expected) > 1e-6:
        raise RuntimeError("worker must run inside the supervisor job with the frozen user-CPU quota")
    if mode == "main":
        if not check_seal():
            raise RuntimeError("seal hash mismatch")
        world, base = importlib.import_module(BLIND_MODULE), RUN_BASE
    elif mode == "dev":
        world, base = importlib.import_module(DEV_MODULE), DEV_BASE
    else:
        raise RuntimeError(f"unknown worker mode {mode}")
    records = []
    for kind, n in [("structured", j) for j in range(N_S)] + [("null", m) for m in range(N_N)]:
        c = time.process_time()
        rec = run_structured(world, base, n) if kind == "structured" else run_null(world, base, n)
        rec["cpu_s"] = time.process_time() - c
        records.append(rec)
        print(f"{kind} {n} id={rec['id']} cpu_s={rec['cpu_s']:.2f} total_cpu_s={time.process_time() - t0:.2f}",
              flush=True)
    if any(r["physical_focal"] != N_PREP * h.N_OLD_Q + N_TASK * Q_FULL for r in records):
        raise RuntimeError("physical query accounting mismatch")
    h.write_result(result_path, {
        "token": token, "complete": True, "mode": mode, "base": base, "records": records,
        "summary": summarize(records),
        "queries": {"physical_focal": sum(r["physical_focal"] for r in records),
                    "aux": sum(r["aux_queries"] for r in records),
                    "ledger_per_lifetime": expected_ledger(["L-REC", "L-REC-FIXED", "CTRL-DIFF", "CTRL-SAME",
                                                            "CTRL-IND"], N_TASK)},
        "worker_process_cpu_s": time.process_time() - t0, "max_lifetime_cpu_s": max(r["cpu_s"] for r in records)})
    return 0


def official_paths(mode):
    return os.path.join(HERE, f"kill_rec_{mode}_output.txt"), os.path.join(HERE, f"kill_rec_{mode}_raw.json")


def launch(worker_args, out, raw_out, limit, render_fn, cpu_origin=0.0):
    """Publish an INVALID placeholder first; only the supervisor's own final publication replaces it."""
    h.publish(out, ["raw_artifact=not_written", "VERDICT: INVALID/INCOMPLETE (supervisor_not_completed)"])
    return h.supervise(worker_args, out, limit, h.CPU_EARLY_STOP, h.CPU_PUBLISH_CAP, render_fn,
                       cpu_origin=cpu_origin, raw_out=raw_out)


def run_supervised(mode, out=None, raw_out=None):
    default_out, default_raw = official_paths(mode)
    out = default_out if out is None else out
    raw_out = default_raw if raw_out is None else raw_out
    if mode == "main" and not main_preflight(out, check_seal()):
        return 1
    limit = JOB_USER_LIMIT if mode == "main" else DEV_USER_LIMIT
    res = launch(["worker", mode], out, raw_out, limit, lambda r: render(r, mode == "dev"))
    return 1 if res["final"].startswith("VERDICT: INVALID") else 0


def eval_snapshot(world, ids):
    snap = {}
    for ident in ids:
        life = load(world, ident)
        snap[ident] = (life["family"], [np.asarray(f(h.EVAL)) for f in life["ops"]])
    return snap


VALIDATE_CHECKS = ("interface_shape_float64", "determinism_in_process", "determinism_cross_process",
                   "finite_in_unit_interval", "std_min>=0.05", "nonaffine_ratio>=1e-3",
                   "eval_ms<=100", "distinct_families>=4")


def validate(module):
    if module not in (BLIND_MODULE, DEV_MODULE):
        raise SystemExit(f"validate accepts only {BLIND_MODULE} or {DEV_MODULE}")
    if module == BLIND_MODULE:
        return validate_sealed_subprocess(module)
    passed, lines, _ = validate_world(importlib.import_module(module), module, False)
    print("\n".join(lines))
    return passed


def validate_sealed_subprocess(module):
    """Run sealed validation in an isolated child process; discard all child stdout/stderr at the OS boundary."""
    tmp = tempfile.mkdtemp(prefix="kill_rec_val_")
    res_path = os.path.join(tmp, "status.json")
    try:
        proc = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "_validate_sealed", module, res_path],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        data = None
        if proc.returncode == 0 and os.path.exists(res_path):
            try:
                with open(res_path, encoding="utf-8") as fh:
                    data = json.load(fh)
            except (OSError, ValueError):
                data = None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if (not isinstance(data, dict) or not isinstance(data.get("passed"), bool)
            or not isinstance(data.get("checks"), dict)
            or tuple(data["checks"].keys()) != VALIDATE_CHECKS
            or not all(isinstance(v, bool) for v in data["checks"].values())):
        print("VALIDATE: FAIL (error inside the sealed module; details withheld)")
        return False
    ids = list(VALIDATE_IDS)
    lines = [f"validate module={module} ids={ids[0]}-{ids[-1]}"]
    lines += [f"{'OK' if data['checks'][k] else 'FAIL'} {k}" for k in VALIDATE_CHECKS]
    lines.append("VALIDATE: OK" if data["passed"] else "VALIDATE: FAIL")
    print("\n".join(lines))
    return data["passed"]


def _run_validate_sealed_child(module, res_path):
    if module == "__selftest_fault__":
        os.write(1, b"FD1_SECRET\n")
        os.write(2, b"FD2_SECRET\n")
        warnings.warn("WARN_SECRET")
        raise SystemExit("EXIT_SECRET")
    if module != BLIND_MODULE:
        return 2
    passed, _, checks = validate_world(importlib.import_module(module), module, True)
    with open(res_path, "w", encoding="utf-8") as fh:
        json.dump({"passed": bool(passed), "checks": {k: bool(checks[k]) for k in VALIDATE_CHECKS}}, fh)
    return 0


def validate_world(world, module, private):
    ids = list(VALIDATE_IDS)
    a, b = eval_snapshot(world, ids), eval_snapshot(world, ids[::-1])
    ys = [y for i in ids for y in a[i][1]]
    other = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "digest", module],
                           capture_output=True, text=True)
    design = np.column_stack([np.ones(len(h.EVAL)), h.EVAL])
    shapes = all(y.shape == (len(h.EVAL),) and y.dtype == np.float64 for y in ys)
    finite = shapes and all(np.all(np.isfinite(y)) and y.min() >= 0.0 and y.max() <= 1.0 for y in ys)
    std_min = min(float(y.std()) for y in ys) if finite else float("nan")
    nonaffine = min(float(np.std(y - design @ np.linalg.lstsq(design, y, rcond=None)[0]) / y.std())
                    for y in ys) if finite and std_min > 0 else float("nan")
    eval_ms = []
    for ident in ids:
        fs = list(load(world, ident)["ops"])
        best_t = math.inf
        for _ in range(5):
            t = time.perf_counter()
            for f in fs:
                f(h.EVAL)
            best_t = min(best_t, time.perf_counter() - t)
        eval_ms.append(1e3 * best_t)
    families = len({a[i][0] for i in ids})
    checks = {
        "interface_shape_float64": shapes,
        "determinism_in_process": all(a[i][0] == b[i][0] and all(np.array_equal(p, q) for p, q in zip(a[i][1], b[i][1]))
                                      for i in ids),
        "determinism_cross_process": other.returncode == 0 and other.stdout.strip() == h.snapshot_digest(a, ids),
        "finite_in_unit_interval": finite,
        "std_min>=0.05": std_min >= 0.05,
        "nonaffine_ratio>=1e-3": nonaffine >= 1e-3,
        "eval_ms<=100": max(eval_ms) <= 100.0,
        "distinct_families>=4": families >= 4,
    }
    lines = [f"validate module={module} ids={ids[0]}-{ids[-1]}"]
    lines += [f"{'OK' if ok else 'FAIL'} {name}" for name, ok in checks.items()]
    if not private:
        lines.append(f"diagnostic std_min={std_min:.4f} nonaffine_min={nonaffine:.4f} eval_ms_max={max(eval_ms):.2f} "
                     f"distinct_families={families}")
    passed = all(checks.values())
    lines.append("VALIDATE: OK" if passed else "VALIDATE: FAIL")
    return passed, lines, checks


def seed_collision_check():
    with open(h.REGISTRY, encoding="utf-8") as fh:
        reg = json.load(fh)
    prior_all = [r for key, val in reg.items() if key not in ("collision_check", OWN_REGISTRY_KEY)
                 for r in h._registry_ranges(val)]
    prior_assigned = [r for key in ("kill_probe_assignments", "development_assignments", "reviewer_probe_assignments",
                                    "v4_kill_rep_assignments", "p1st004_reserved_reporting")
                      for r in h._registry_ranges(reg.get(key, {}))]
    panels = []
    for b in (MAIN_BASE, FOLLOW_BASE, DEV_BASE):
        flat = [x for ids in panel_ids(b).values() for x in ids]
        assert len(flat) == len(set(flat)) == N_S + N_S * POOL_N + N_S * N_PREP + N_N * N_OPS, "panel layout"
        panels.append(set(flat))
    small = {SELFTEST_ID, *VALIDATE_IDS}
    sets = panels + [small]
    union = set().union(*sets)
    assert sum(len(s) for s in sets) == len(union), "seed blocks overlap"
    assert not any(lo <= x <= hi for s in panels for x in s for lo, hi in prior_all), "panel seed in prior range"
    assert not any(lo <= x <= hi for x in small for lo, hi in prior_assigned), "small seed already assigned"
    assert len({derive_seed(x) for x in union}) == len(union), "derive_seed collision"
    return len(union)


class _SelftestWorld:
    """Synthetic two-family world for assembly and isolation tests; not a generator draw."""

    def __init__(self, perturb_seed=None):
        self.perturb_seed = perturb_seed

    def make_lifetime(self, seed):
        rng = np.random.default_rng(seed)
        fam = int(rng.integers(2))
        a, b = (1.0, 0.6) if fam == 0 else (0.3, 1.2)
        ops = [h._analytic(a, b, float(c)) for c in rng.uniform(0.0, 3.0, N_OPS)]
        if seed == self.perturb_seed:
            ops[:N_PREP] = [h._analytic(0.2, 1.3, float(c)) for c in rng.uniform(0.0, 3.0, N_PREP)]
        return {"ops": ops, "family": f"f{fam}"}


def _clear_caches(members, seen=None):
    seen = set() if seen is None else seen
    for m in members:
        if id(m) in seen:
            continue
        seen.add(id(m))
        m.cache.clear()
        if m.snapshot is not None:
            m.snapshot["cache"].clear()
            _clear_caches(m.snapshot["models"], seen)


def selftest():
    t0 = time.process_time()
    log = []
    diverse = [h._analytic(a, b, c) for a, b, c in ((1.0, 0.6, 0.0), (0.3, 1.2, 0.5), (1.5, 0.2, 1.0),
                                                     (0.7, 0.9, 2.0), (0.2, 1.6, 2.5), (1.1, 1.1, 0.3))]
    task_fn = h._analytic(0.8, 0.8, 1.2)

    # 4 (rank expansion) + 1 (fold refit) on a bank grown past the v4 rank range
    bank6 = donor_prep_bank(diverse)
    assert bank6["rmax"] == 5, bank6["rmax"]
    grown = make_bank(bank6["models"] + [Member(lambda q, g: h._analytic(0.5, 1.4, 1.7)(q), None)])
    assert grown["rmax"] == 6, grown["rmax"]
    for r in range(0, 6):
        names = set(rep_order(r))
        assert rep_order(r) == [n for n in h.REP_ORDER if n in names], r
    x = h.new_points(f"selftest{SELFTEST_ID}|rank")
    y = task_fn(x)
    x16, y16 = x[:P_TASK], y[:P_TASK]
    g16 = gen_fit(x16, y16)
    name6, member6 = bank_choose(AnswerView(x16, y16, P_TASK), grown, g16, Member(g16["model"], None))
    member6(h.EVAL)
    # Zero-error cross-path tie: flat values on the 16 queried points must keep path 0 (docs/05 §3.1).
    y_flat = np.full(P_TASK, 0.5, dtype=np.float64)
    g_flat = gen_fit(x16, y_flat)
    assert g_flat["cv"] == 0.0, g_flat["cv"]
    flat_member = Member(g_flat["model"], None)
    flat_name, flat_chosen = bank_choose(AnswerView(x16, y_flat, P_TASK), grown, g_flat, flat_member)
    assert flat_name == g_flat["name"] and flat_chosen is flat_member, flat_name
    fl = h.new_folds(P_TASK)
    fq = h.bank_features(grown, x16)
    checked, ran = 0, set()
    for spec in h.GEN_SPECS + h.rep_specs(grown["rmax"]):
        if not h.eligible(spec, h.min_train(P_TASK, fl), grown["rmax"]):
            continue
        f_in = None if spec[1] in ("cheb", "lin", "tps", "gp", "gpard") else fq
        p = h.fold_predictions(spec, x16, y16, f_in, fl)
        if p is None:
            continue
        assert np.all((p >= 0.0) & (p <= 1.0))
        for te in fl:
            tr = np.setdiff1d(np.arange(P_TASK), te)
            m = h.fit(spec, x16[tr], y16[tr], h.subset(f_in, tr), True)
            brute = np.clip(m(x16[te], h.subset(f_in, te)), 0.0, 1.0)
            assert np.max(np.abs(brute - p[te])) <= 1e-11, spec[0]
        checked += 1
        ran.add(spec[0])
    assert {"aff_man_6", "lin_man_6", "rep_gp_rmax", "resid_gp_1", "gp_iso"} <= ran, sorted(ran)
    log.append(f"OK 1 fold refit equality and clipping at k=16 on a rank-6 bank ({checked} candidates incl. aff_man_6, "
               f"lin_man_6, rep_gp_rmax, resid_gp_1)")
    log.append(f"OK 4a rank expansion: 6 prep members rmax=5, append -> rmax=6; next-task selection completed "
               f"(chose {name6}); zero-error tie kept path 0 ({flat_name}); rep_order(R<=5) equals v4 REP_ORDER order")

    # 2. degenerate preparation bank and per-task member count
    deg = run_policies("selftest|degenerate", [diverse[0]] * N_PREP, [task_fn] * N_TASK, {}, False, n_task=2,
                       keep_pred=True)
    assert deg["tasks"][0]["rmax"]["L-REC"] == 0 and deg["tasks"][0]["route"]["L-REC"] in h.GEN_ORDER
    assert np.array_equal(deg["tasks"][0]["pred"]["L-REC"], deg["tasks"][0]["pred"]["G@16"])
    assert [t["bank_len"]["L-REC"] for t in deg["tasks"]] == [N_PREP + 1, N_PREP + 2]
    assert len(deg["banks"]["L-REC"]["models"]) == N_PREP + 2
    log.append("OK 2 degenerate preparation bank rmax=0 -> L-REC equals G@16 bitwise on the first task; "
               f"bank grows by 1 member/task (6->7->8); after one append rmax={deg['tasks'][1]['rmax']['L-REC']} "
               "and selection still runs")

    # 3. causality and the 16-answer prefix (banks + predictions)
    def assert_banks_equal(b1, b2):
        assert b1["rmax"] == b2["rmax"] and len(b1["models"]) == len(b2["models"])
        assert np.array_equal(b1["sigma"], b2["sigma"]) and np.array_equal(b1["V"], b2["V"])
        assert all(np.array_equal(m1(h.EVAL), m2(h.EVAL)) for m1, m2 in zip(b1["models"], b2["models"]))

    world = _SelftestWorld()
    life, dp, meta = assemble_structured(world, SELFTEST_ID, 0)
    assert meta["diff"] and meta["diff"][1] != life["family"] and meta["same"] and meta["same"][1] == life["family"]
    prep, tasks = life["ops"][:N_PREP], life["ops"][N_PREP:]
    n3 = 3
    base_run = run_policies("selftest|causal", prep, tasks, dp, True, n_task=n3, keep_pred=True)
    life_p, dp_p, meta_p = assemble_structured(_SelftestWorld(perturb_seed=derive_seed(SELFTEST_ID)), SELFTEST_ID, 0)
    assert meta_p == meta
    run_a = run_policies("selftest|causal", life_p["ops"][:N_PREP], tasks, dp_p, True, n_task=n3, keep_pred=True)
    controls = ("CTRL-DIFF", "CTRL-SAME", "CTRL-IND")
    for arm in controls:
        assert_banks_equal(base_run["prep_banks"][arm], run_a["prep_banks"][arm])
        assert_banks_equal(base_run["banks"][arm], run_a["banks"][arm])
    for t in range(n3):
        for arm in controls + ("G-GEN@48", "G@16"):
            assert np.array_equal(base_run["tasks"][t]["pred"][arm], run_a["tasks"][t]["pred"][arm]), (t, arm)
    assert any(not np.array_equal(base_run["tasks"][t]["pred"]["L-REC"], run_a["tasks"][t]["pred"]["L-REC"])
               for t in range(n3))

    def suffix_hook(t, y):
        if t == 1:
            y[P_TASK:] = np.clip(y[P_TASK:] + 0.05, 0.0, 1.0)
        return y
    run_b = run_policies("selftest|causal", prep, tasks, dp, True, n_task=n3, hook=suffix_hook, keep_pred=True)
    sixteen = ("L-REC", "L-REC-FIXED", "G@16") + controls
    for t in range(n3):
        for arm in sixteen:
            assert np.array_equal(base_run["tasks"][t]["pred"][arm], run_b["tasks"][t]["pred"][arm]), (t, arm)
    assert not np.array_equal(base_run["tasks"][1]["pred"]["G-GEN@48"], run_b["tasks"][1]["pred"]["G-GEN@48"])
    later = list(tasks)
    later[2] = h._analytic(0.4, 1.5, 0.9)
    run_c = run_policies("selftest|causal", prep, later, dp, True, n_task=n3, keep_pred=True)
    for t in range(2):
        for arm in sixteen + ("G-GEN@48",):
            assert np.array_equal(base_run["tasks"][t]["pred"][arm], run_c["tasks"][t]["pred"][arm]), (t, arm)

    def observed_hook(t, y):
        if t == 1:
            y[0] = min(1.0, y[0] + 0.05)
        return y
    run_d = run_policies("selftest|causal", prep, tasks, dp, True, n_task=n3, hook=observed_hook, keep_pred=True)
    assert not np.array_equal(base_run["tasks"][1]["pred"]["L-REC"], run_d["tasks"][1]["pred"]["L-REC"])
    log.append("OK 3 causality: (a) perturbing the focal preparation leaves DIFF/SAME/IND prep+final banks and "
               "predictions (and G@16, G-GEN@48) bitwise unchanged on every task (L-REC changes); (b) perturbing "
               "answers 17-48 leaves every 16-answer arm unchanged (G-GEN@48 changes); (c) changing a later task "
               "leaves earlier predictions unchanged; (d) changing an observed answer changes L-REC")

    # 4b. member immutability: compare against pre-append snapshots after all appends and cache clear
    members = base_run["banks"]["L-REC"]["models"]
    assert [t["bank_len"]["L-REC"] for t in base_run["tasks"]] == [N_PREP + 1, N_PREP + 2, N_PREP + 3]
    assert [t["bank_len"]["L-REC-FIXED"] for t in base_run["tasks"]] == [N_PREP] * n3
    assert len(members) == len(base_run["pre_append_evals"]) == N_PREP + n3
    _clear_caches(members)
    assert all(np.array_equal(p, m(h.EVAL)) for p, m in zip(base_run["pre_append_evals"], members))
    log.append(f"OK 4b {len(members)} members (1 new/task, L-REC-FIXED constant at {N_PREP}) match their pre-append "
               "snapshots bitwise after all appends and full cache clear")

    # 5. accounting and 16-answer view enforcement
    exp = expected_ledger(["L-REC", "L-REC-FIXED", "CTRL-DIFF", "CTRL-SAME", "CTRL-IND"], n3)
    assert base_run["ledger"] == exp and base_run["physical_focal"] == N_PREP * h.N_OLD_Q + n3 * Q_FULL
    assert base_run["aux_queries"] == 3 * N_PREP * h.N_OLD_Q
    full = expected_ledger(["L-REC"], N_TASK)
    assert full == {"G-GEN@48": 768, "G@16": 256, "L-REC": 640}
    assert N_PREP * h.N_OLD_Q + N_TASK * Q_FULL == 1152
    view16 = AnswerView(x, y, P_TASK)
    for bad in (lambda: view16[P_TASK], lambda: view16.prefix(P_TASK + 1), lambda: view16[:P_TASK + 1]):
        try:
            bad()
            raise AssertionError("AnswerView permitted access to answer 17")
        except RuntimeError:
            pass
    log.append(f"OK 5 accounting at {n3} tasks: physical {base_run['physical_focal']}, ledgers {exp}, donor prep "
               f"{base_run['aux_queries']}; full panel ledgers 640/768/256, physical 1152 per focal lifetime; "
               "AnswerView refuses answer 17 via index, slice, and prefix")

    # 6. metric
    task = {"std": 0.2, "err": {"a": 1e-5, "b": 0.02, "c": 1.0}}
    assert log_err(1e-5, 0.2) == math.log2(FLOOR) and log_err(1.0, 0.2) == math.log2(CAP)
    assert task_delta({"std": 1.0, "err": {"a": 1e-4, "b": 1e-6}}, "a", "b") == 0.0
    assert abs(task_delta(task, "a", "c") - task_delta(task, "a", "b") - task_delta(task, "b", "c")) <= 1e-12
    log.append("OK 6 floor and cap clipping, sub-floor equality, delta additivity")

    # 7. verdict branches and supervisor publication
    def st(v, n):
        return h.statistics([v] * n)
    ni, triv, d, ind, nh = st(0.0, 24), st(-2.0, 24), st(1.0, 24), st(1.0, 24), st(0.0, 16)
    assert verdict(ni, triv, d, ind, nh, 0, 0) == "PASS"
    assert verdict(ni, st(-0.4, 24), d, ind, nh, 0, 0) == "NOT_IDENTIFIED"
    assert verdict(ni, st(-0.5, 24), d, ind, nh, 0, 0) == "INCONCLUSIVE"
    assert verdict(st(-0.6, 24), triv, d, ind, nh, 0, 0) == "KILL"
    assert verdict(st(-0.5, 24), triv, d, ind, nh, 0, 0) == "INCONCLUSIVE"
    assert verdict(ni, triv, st(0.1, 24), ind, nh, 0, 0) == "KILL"
    assert verdict(ni, triv, st(1.0, 17), ind, nh, 0, 0) == "INCONCLUSIVE"
    assert verdict(ni, triv, st(1.0, 5), ind, nh, 0, 0) == "INCONCLUSIVE"
    assert verdict(ni, triv, d, st(0.1, 24), nh, 0, 0) == "KILL"
    assert verdict(ni, triv, d, ind, st(-0.25, 16), 0, 0) == "KILL"
    assert verdict(ni, triv, d, ind, nh, HARM_STRUCT_MAX + 1, 0) == "INCONCLUSIVE"
    assert verdict(ni, triv, d, ind, nh, 0, HARM_NULL_MAX + 1) == "INCONCLUSIVE"
    hidden = st(-0.6, 24)
    assert verdict(hidden, st(-0.4, 24), d, ind, nh, 0, 0) == "NOT_IDENTIFIED"
    assert kill_clauses(hidden, d, ind, nh)["K1"] is True
    try:
        h.statistics([float("nan")] * 24)
        raise AssertionError("NaN accepted")
    except RuntimeError:
        pass
    assert h._mock_supervise("quick")["final"] == "VERDICT: PASS"
    assert (h._mock_supervise("quick", render_fn=h._burn_render(2.5), publish_cap=2.0)["final"]
            == "VERDICT: INVALID/INCOMPLETE (over_budget)")
    assert h._mock_supervise("burn", early_stop=1.5)["final"] == "VERDICT: INVALID/INCOMPLETE (cpu_stop)"
    late = h._mock_supervise("late", early_stop=1.5)
    assert late["final"] == "VERDICT: INVALID/INCOMPLETE (cpu_stop)" and late["present_at_kill"] is True
    quota = h._mock_supervise("burn", user_limit=1.0, early_stop=30.0)
    assert quota["final"] == "VERDICT: INVALID/INCOMPLETE (job_user_quota)"
    assert h._mock_supervise("crash")["final"] == "VERDICT: INVALID/INCOMPLETE (worker_exit_1)"
    real_copy, real_replace, real_remove = shutil.copyfile, os.replace, os.remove

    def partial_copy(src, dst):
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write('{"partial')
        raise OSError("injected copy failure")

    def pending_replace(src, dst):
        if str(src).endswith(".pending"):
            raise OSError("injected replace failure")
        return real_replace(src, dst)

    def pending_remove(path):
        if str(path).endswith(".pending"):
            raise OSError("injected remove failure")
        return real_remove(path)

    try:
        shutil.copyfile = partial_copy
        prep_fail = h._mock_supervise("quick")
        shutil.copyfile = real_copy
        os.replace, os.remove = pending_replace, pending_remove
        promo = h._mock_supervise("quick", pending_left=True)
    finally:
        shutil.copyfile, os.replace, os.remove = real_copy, real_replace, real_remove
    os.remove(promo["raw"] + ".pending")
    assert prep_fail["final"] == "VERDICT: INVALID/INCOMPLETE (raw_prepare_failed)"
    assert promo["final"] == "VERDICT: INVALID/INCOMPLETE (raw_promotion_failed)"
    # Worker spawn failure: the pre-launch INVALID placeholder replaces a stale PASS and nothing overwrites it.
    spawn_tmp = tempfile.mkdtemp(prefix="kill_rec_spawn_")
    spawn_out = os.path.join(spawn_tmp, "kill_rec_dev_output.txt")
    spawn_raw = os.path.join(spawn_tmp, "kill_rec_dev_raw.json")
    with open(spawn_out, "w", encoding="utf-8") as fh:
        fh.write("VERDICT: PASS\n")
    real_popen = subprocess.Popen

    def failing_popen(*args, **kwargs):
        raise OSError("injected worker spawn failure")

    try:
        subprocess.Popen = failing_popen
        run_supervised("dev", out=spawn_out, raw_out=spawn_raw)
        raise AssertionError("spawn failure was swallowed")
    except OSError:
        pass
    finally:
        subprocess.Popen = real_popen
    with open(spawn_out, encoding="utf-8") as fh:
        spawn_verdicts = [ln for ln in fh.read().splitlines() if ln.startswith("VERDICT:")]
    assert spawn_verdicts == ["VERDICT: INVALID/INCOMPLETE (supervisor_not_completed)"]
    assert BLIND_MODULE not in sys.modules
    shutil.rmtree(spawn_tmp, ignore_errors=True)

    # Console echo failure after the supervisor's final publication leaves the published verdict and raw intact.
    class _EchoFail(io.TextIOBase):
        def __init__(self, exc):
            self.exc = exc

        def write(self, s):
            if "VERDICT: PASS" in s:
                raise self.exc
            return len(s)

    for exc in (BrokenPipeError("injected echo failure"),
                UnicodeEncodeError("cp949", "\u2713", 0, 1, "injected echo failure")):
        echo_tmp = tempfile.mkdtemp(prefix="kill_rec_echo_")
        echo_out = os.path.join(echo_tmp, "kill_rec_dev_output.txt")
        echo_raw = os.path.join(echo_tmp, "kill_rec_dev_raw.json")
        with open(echo_out, "w", encoding="utf-8") as fh:
            fh.write("VERDICT: PASS (stale record from an earlier run)\n")
        real_stdout = sys.stdout
        try:
            sys.stdout = _EchoFail(exc)
            launch(["quick"], echo_out, echo_raw, 60.0, lambda r: ([], r["mock_verdict"]),
                   cpu_origin=time.process_time())
            raise AssertionError("echo failure did not propagate")
        except type(exc):
            pass
        finally:
            sys.stdout = real_stdout
        with open(echo_out, encoding="utf-8") as fh:
            echo_text = fh.read()
        assert [ln for ln in echo_text.splitlines() if ln.startswith("VERDICT:")] == ["VERDICT: PASS"], echo_text
        assert "raw_artifact=promoted" in echo_text
        with open(echo_raw, encoding="utf-8") as fh:
            assert json.load(fh)["complete"] is True
        shutil.rmtree(echo_tmp, ignore_errors=True)
    direct = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "worker", "dev",
                             os.path.join(tempfile.gettempdir(), "kill_rec_direct.json"), "direct"],
                            capture_output=True, text=True)
    assert direct.returncode != 0 and "supervisor job" in direct.stderr
    # Rendered NOT_IDENTIFIED record must disclose independently satisfied K1 and emit no primary claim.
    full_arms = ["L-REC", "L-REC-FIXED", "CTRL-DIFF", "CTRL-SAME", "CTRL-IND"]
    ni_task_s = {"std": 0.2, "err": {"G-GEN@48": 0.01, "G@16": 0.01, "L-REC": 0.04, "L-REC-FIXED": 0.04,
                                     "CTRL-DIFF": 0.2, "CTRL-SAME": 0.2, "CTRL-IND": 0.2},
                 "route": {a: "cheb_2" for a in ["G-GEN@48", "G@16"] + full_arms}}
    ni_task_n = {"std": 0.2, "err": {"G-GEN@48": 0.01, "G@16": 0.01, "L-REC": 0.01},
                 "route": {"G-GEN@48": "cheb_2", "G@16": "cheb_2", "L-REC": "cheb_2"}}
    ni_recs = [{"kind": "structured", "id": j, "family": "f0", "final_rmax": {"L-REC": 1},
                "standalone_cpu_s": {"L-REC": 1.0}, "tasks": [ni_task_s] * N_TASK} for j in range(N_S)]
    ni_recs += [{"kind": "null", "id": 100 + m, "source_families": ["f0"] * N_OPS, "final_rmax": {"L-REC": 1},
                 "standalone_cpu_s": {"L-REC": 1.0}, "tasks": [ni_task_n] * N_TASK} for m in range(N_N)]
    ni_lines, ni_v = render({"mode": "selftest", "base": 0, "records": ni_recs, "summary": summarize(ni_recs),
                             "queries": {"physical_focal": (N_S + N_N) * 1152, "aux": 3 * N_S * 384,
                                         "ledger_per_lifetime": expected_ledger(full_arms, N_TASK)},
                             "worker_process_cpu_s": 0.0, "max_lifetime_cpu_s": 0.0}, False)
    assert ni_v == "NOT_IDENTIFIED"
    assert "kill clauses satisfied: K1" in ni_lines and any(ln.startswith("no primary claim:") for ln in ni_lines)
    log.append("OK 7 verdict branches (PASS, NOT_IDENTIFIED, boundary -0.5 on TRIV and NI, K1-K4, n_D=17, n_D=5 "
               "interval unavailable, harm caps, rendered NOT_IDENTIFIED discloses K1, NaN); supervisor through this "
               "harness: single record, over_budget, cpu_stop, result before kill not published, "
               f"job quota (1.0 s quota stopped at user {quota['user']:.2f} s), worker exception, spawn failure leaves "
               "the pre-launch INVALID over a stale PASS, BrokenPipeError/UnicodeEncodeError on the final console echo "
               "leave the published PASS and promoted raw intact, raw_prepare_failed, raw_promotion_failed, direct "
               "worker refused")

    # 8. seeds and guards
    n_ids = seed_collision_check()
    assert not check_seal(folder=tempfile.mkdtemp(prefix="kill_rec_noseal_"))
    assert not check_seal({f"{BLIND_MODULE}.py": "0" * 64, f"{BLIND_MODULE}_rationale.md": "0" * 64})
    try:
        validate("blind_tool_worlds_v4")
        raise AssertionError("validate accepted a foreign module")
    except SystemExit:
        pass
    empty = tempfile.mkdtemp(prefix="kill_rec_selftest_")
    pre_out = os.path.join(empty, "preflight_output.txt")
    with open(pre_out, "w", encoding="utf-8") as fh:
        fh.write("VERDICT: PASS\n")
    assert main_preflight(pre_out, False) is False
    with open(pre_out, encoding="utf-8") as fh:
        pre = [ln for ln in fh.read().splitlines() if ln.startswith("VERDICT:")]
    assert len(pre) == 1 and pre[0].startswith("VERDICT: INVALID/INCOMPLETE")
    # Sealed validation runs at the process boundary: fd-1/fd-2 writes, warnings and SystemExit("detail") cannot leak.
    # The wrapper runs in an outer process so its real OS stdout/stderr are captured.
    probe = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "_validate_fault_probe"],
                           capture_output=True, text=True)
    assert probe.returncode == 0, (probe.returncode, probe.stderr)
    assert probe.stdout.strip() == "VALIDATE: FAIL (error inside the sealed module; details withheld)", probe.stdout
    assert probe.stderr == "", probe.stderr
    for secret in ("FD1_SECRET", "FD2_SECRET", "WARN_SECRET", "EXIT_SECRET"):
        assert secret not in probe.stdout and secret not in probe.stderr
    # python -O on main must replace a stale PASS in kill_rec_main_output.txt with one INVALID record and do no blind work.
    opt_dir = tempfile.mkdtemp(prefix="kill_rec_opt_")
    opt_script = os.path.join(opt_dir, "kill_rec_query_recovery.py")
    shutil.copyfile(os.path.abspath(__file__), opt_script)
    opt_out = os.path.join(opt_dir, "kill_rec_main_output.txt")
    with open(opt_out, "w", encoding="utf-8") as fh:
        fh.write("VERDICT: PASS\n")
    opt_env = dict(os.environ, PYTHONPATH=HERE + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""))
    opt = subprocess.run([sys.executable, "-O", "-B", opt_script, "main"], capture_output=True, text=True, env=opt_env)
    with open(opt_out, encoding="utf-8") as fh:
        opt_verdicts = [ln for ln in fh.read().splitlines() if ln.startswith("VERDICT:")]
    assert opt.returncode != 0 and opt_verdicts == ["VERDICT: INVALID/INCOMPLETE (python -O is not allowed)"]
    shutil.rmtree(opt_dir, ignore_errors=True)
    shutil.rmtree(empty, ignore_errors=True)
    log.append(f"OK 8 seed blocks disjoint, outside prior ranges, derive_seed injective ({n_ids} ids); unset or "
               "mismatched seal refused; failed preflight and python -O main replace stale PASS with one INVALID "
               "record; validate allow-list; process-boundary sealed validate suppresses fd-1/fd-2 writes, warnings "
               "and SystemExit detail")

    # 9. panel completeness enforcement + full 16-task missing-match regression
    def strip(tasks, keep):
        return [dict(t, err={a: v for a, v in t["err"].items() if a in keep},
                     route={a: v for a, v in t["route"].items() if a in keep}) for t in tasks]
    all_arms = set(base_run["tasks"][0]["err"])
    short_recs = [{"kind": "structured", "id": j, "family": f"f{j % 2}", "final_rmax": base_run["final_rmax"],
                   "standalone_cpu_s": base_run["standalone_cpu_s"], "tasks": strip(base_run["tasks"], all_arms)}
                  for j in range(N_S)]
    short_recs += [{"kind": "null", "id": 100 + m, "source_families": ["f0"] * N_OPS, "final_rmax": {"L-REC": 1},
                    "standalone_cpu_s": {"L-REC": 1.0},
                    "tasks": strip(base_run["tasks"], {"L-REC", "G-GEN@48", "G@16"})} for m in range(N_N)]
    try:
        summarize(short_recs)
        raise AssertionError("summarize accepted 3-task lifetimes")
    except RuntimeError:
        pass
    tiled = [base_run["tasks"][i % n3] for i in range(N_TASK)]
    recs = [{"kind": "structured", "id": j, "family": f"f{j % 2}", "final_rmax": base_run["final_rmax"],
             "standalone_cpu_s": base_run["standalone_cpu_s"],
             "tasks": strip(tiled, all_arms - ({"CTRL-SAME"} if j < 7 else set())
                            - ({"CTRL-DIFF"} if j < 2 else set()))} for j in range(N_S)]
    recs += [{"kind": "null", "id": 100 + m, "source_families": ["f0"] * N_OPS, "final_rmax": {"L-REC": 1},
              "standalone_cpu_s": {"L-REC": 1.0}, "tasks": strip(tiled, {"L-REC", "G-GEN@48", "G@16"})}
             for m in range(N_N)]
    summary = summarize(recs)
    json.dumps(summary, default=h._jsonable, allow_nan=False)
    assert summary["stats"]["S"]["n"] == N_S - 7 and summary["stats"]["D"]["n"] == N_S - 2
    assert all(len(v) == N_TASK for v in summary["position_median"].values())
    bad_q = {"mode": "selftest", "base": 0, "records": recs, "summary": summary,
             "queries": {"physical_focal": 0, "aux": 0, "ledger_per_lifetime": {}},
             "worker_process_cpu_s": 0.0, "max_lifetime_cpu_s": 0.0}
    try:
        render(bad_q, True)
        raise AssertionError("render accepted zero query totals")
    except RuntimeError:
        pass
    assert (h._mock_supervise("quick", render_fn=lambda _: render(bad_q, True))["final"]
            == "VERDICT: INVALID/INCOMPLETE (render_error)")
    good_q = {"physical_focal": (N_S + N_N) * 1152, "aux": ((N_S - 2) + (N_S - 7) + N_S) * 384,
              "ledger_per_lifetime": expected_ledger(full_arms, N_TASK)}
    _, v9 = render({"mode": "selftest", "base": 0, "records": recs, "summary": summary, "queries": good_q,
                    "worker_process_cpu_s": 0.0, "max_lifetime_cpu_s": 0.0}, True)
    assert v9.endswith("(DEV, non-binding)")
    log.append(f"OK 9 incomplete 3-task panel and zero query totals rejected (INVALID/INCOMPLETE); full 16-task "
               f"24+16 fixture with 7 missing SAME and 2 missing DIFF matches passes (n_S={summary['stats']['S']['n']}, "
               f"n_D={summary['stats']['D']['n']}, verdict {v9}); strict JSON")

    log.append(f"SELFTEST: OK cpu_s={time.process_time() - t0:.2f}")
    with open(os.path.join(HERE, "kill_rec_selftest_output.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(log) + "\n")
    print("\n".join(log))
    return 0


def main(argv):
    if not __debug__:
        mode = argv[0] if argv else ""
        if mode in ("dev", "main"):
            out, _ = official_paths(mode)
            h.publish(out, ["VERDICT: INVALID/INCOMPLETE (python -O is not allowed)"])
        print("INVALID/INCOMPLETE: python -O is not allowed", file=sys.stderr)
        return 2
    mode = argv[0] if argv else ""
    if mode == "selftest" and len(argv) == 1:
        return selftest()
    if mode == "validate" and len(argv) == 2:
        return 0 if validate(argv[1]) else 1
    if mode == "_validate_sealed" and len(argv) == 3:
        return _run_validate_sealed_child(argv[1], argv[2])
    if mode == "_validate_fault_probe" and len(argv) == 1:
        return 0 if validate_sealed_subprocess("__selftest_fault__") is False else 1
    if mode in ("dev", "main") and len(argv) == 1:
        return run_supervised(mode)
    if mode == "worker" and len(argv) == 4:
        return worker(*argv[1:])
    if mode == "digest" and len(argv) == 2 and argv[1] in (BLIND_MODULE, DEV_MODULE):
        ids = list(VALIDATE_IDS)
        print(h.snapshot_digest(eval_snapshot(importlib.import_module(argv[1]), ids), ids))
        return 0
    if mode in ("burn", "quick", "late", "crash") and len(argv) == 3:
        return h.mock_worker(mode, *argv[1:])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
