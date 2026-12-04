"""Pre-registered verdicts H1-H9 (fkc002/registry/FKC002_PREREGISTRATION.json, commit
1efb492), written before any confirmatory result was inspected.  Where the registration
gives no rule for combining parts (H5 a/b, H6 a/b), the parts are reported as separate
verdicts.  Run: python -m fkc002.analysis.verdicts e1|e2|e3|e4|e5|all
Writes runs_fkc002/analysis/verdicts_<part>.json."""
import glob
import json
import os
import sys

import numpy as np

from fkc001.evaluator import gt
from fkc002.core.completion import prove
from fkc002.evaluator.assess import bank_world, known_basis
from fkc002.experiments import exp_e2, exp_e3, exp_e5
from fkc002.experiments.common import INSTANCES
from fkc002.experiments.runner import RUNS

RICH = ["IMP", "IMPF", "NAND", "NOR", "R3_11", "R3_12"]
COMPRESSED = ["AND", "XOR", "T3_012120201", "T3_000011012"]
SEEDS = range(3)
TIE = 1 / 64
STOPS = {None, "ALL_LEVELS_CERTIFIED", "CERTIFIED_OR_SAMPLED", "STAGNATION_RECOGNIZED"}


def load(exp):
    runs, failed = {}, []
    for p in glob.glob(os.path.join(RUNS, exp, "*.json")):
        name = os.path.basename(p)[:-5]
        if name.endswith(".FAILED"):
            failed.append(json.load(open(p, encoding="utf-8")))
            continue
        runs[name] = json.load(open(p, encoding="utf-8"))
    return runs, failed


def ev(runs, exp, w, cond, s):
    return runs[f"{exp}_{w}_{cond}_s{s}"]["evals"][-1]


def label(pro, con, need):
    if pro >= need:
        return "SUPPORT"
    if con >= need:
        return "CONTRARY"
    return "NOT_SUPPORTED"


def ledger(runs, failed):
    ok = sum(r["run_meta"]["cpu"] for r in runs.values())
    bad = sum(f["cpu"] for f in failed)
    return dict(jobs=len(runs), failed=[f["job"]["id"] for f in failed], cpu_h=round((ok + bad) / 3600, 3))


# ---------------------------------------------------------------- E1
def h1(e1):
    rows = {}
    for w in RICH:
        f2 = [ev(e1, "e1", w, "FKC2", s)["n_theory"] for s in SEEDS]
        f1 = [ev(e1, "e1", w, "FKC1", s)["n_theory"] for s in SEEDS]
        rows[w] = dict(FKC2=f2, FKC1=f1, smaller_3of3=all(a < b for a, b in zip(f2, f1)),
                       larger_3of3=all(a > b for a, b in zip(f2, f1)))
    unsound = {jid: e["soundness"] for jid, r in e1.items() for e in r["evals"]
               if e["soundness"]["false"] or e["soundness"]["concept_tables_false"]}
    pro = sum(r["smaller_3of3"] for r in rows.values())
    con = sum(r["larger_3of3"] for r in rows.values())
    if any(jid.split("_")[-2] == "FKC2" for jid in unsound):
        verdict = "REJECTED_UNSOUND"
    elif pro >= 5:
        verdict = "SUPPORT"
    elif pro >= 3:
        verdict = "PARTIAL"
    else:
        verdict = label(pro, con, 5)
    return dict(verdict=verdict, instances_smaller=pro, instances_larger=con, rows=rows, unsound_runs=unsound)


def abbott_at_first_memorizing(r):
    ts = [d[0] for d in r["summary"]["diaglog"] if d[2] == "MEMORIZING"]
    if not ts:
        return None
    t = min(ts)
    snap = r["snapshots"][-1]
    _, _, bank, w = bank_world("IMP", snap["concepts"])
    symmap = {name: sym for sym, name, _ in w.prims}
    laws = [(bank.from_nested(L["lhs"]), bank.from_nested(L["rhs"])) for L in snap["laws"] if L["t"] <= t]
    proved = [prove(bank, laws, gt.parse(l, bank, symmap), gt.parse(rr, bank, symmap), budget_s=2.0) is True
              for l, rr in known_basis("IMP")]
    return dict(t=t, laws=len(laws), proved=sum(proved), all=all(proved))


def h2(e1):
    rich = {w: [any(d[2] in ("MEMORIZING", "INFERENCE_LIMITED")
                    for d in e1[f"e1_{w}_FKC2_s{s}"]["summary"]["diaglog"]) for s in SEEDS] for w in RICH}
    alarms = {w: [sum(d[2] == "MEMORIZING" for d in e1[f"e1_{w}_FKC2_s{s}"]["summary"]["diaglog"])
                  for s in SEEDS] for w in COMPRESSED}
    validity = [abbott_at_first_memorizing(e1[f"e1_IMP_FKC2_s{s}"]) for s in SEEDS]
    parts = dict(rich_all_2of3=all(sum(v) >= 2 for v in rich.values()),
                 compressed_false_alarms=sum(sum(v) for v in alarms.values()),
                 imp_validity_2of3=sum(bool(v and v["all"]) for v in validity) >= 2)
    ok = parts["rich_all_2of3"] and parts["compressed_false_alarms"] == 0 and parts["imp_validity_2of3"]
    return dict(verdict="SUPPORT" if ok else "NOT_SUPPORTED", parts=parts, rich=rich, alarms=alarms,
                imp_validity=validity)


def h3(e1):
    status = {w: [ev(e1, "e1", w, "FKC2", s)["R_status"] for s in SEEDS] for w in COMPRESSED}
    n_complete = sum(x == "COMPLETE" for v in status.values() for x in v)
    audits = {}
    for w in INSTANCES:
        for s in SEEDS:
            e = ev(e1, "e1", w, "FKC2", s)
            if e["R_status"] == "COMPLETE":
                pcs = [c["PC"] for c in e["canon"].values() if c["PC"] is not None]
                audits[f"{w}_s{s}"] = dict(audit=e["certificate_audit"], pc_all_one=all(p == 1.0 for p in pcs),
                                           pc_min=min(pcs) if pcs else None)
    failed = [k for k, a in audits.items() if a["audit"]["unjoined"] > 0]
    if failed:
        verdict = "REJECTED_DEFECT"
    elif n_complete == 12 and all(a["pc_all_one"] for a in audits.values()):
        verdict = "SUPPORT"
    else:
        verdict = "NOT_SUPPORTED"
    return dict(verdict=verdict, compressed_complete=n_complete, status=status, audits=audits,
                audit_failures=failed)


def e1_table(e1):
    out = {}
    for w in INSTANCES:
        for cond in ("FKC2", "FKC1", "QS"):
            rs = [e1[f"e1_{w}_{cond}_s{s}"] for s in SEEDS]
            es = [r["evals"][-1] for r in rs]
            arities = sorted(es[0]["canon"], key=int)
            out[f"{w}|{cond}"] = dict(
                n_theory=[e["n_theory"] for e in es],
                PC={m: [e["canon"][m]["PC"] for e in es] for m in arities},
                agent_t=[r["summary"]["t"] for r in rs],
                stop=[r["summary"].get("stop_reason") for r in rs],
                R_status=[e.get("R_status") for e in es], M=[e.get("M") for e in es],
                M_memory=[e.get("M_memory") for e in es],
                basis=[e.get("basis") for e in es], eval_cpu=[e["eval_cpu"] for e in es],
                rediscovery=[{x: e["rediscovery"][x] for x in ("n", "sampled", "derivable", "new_certified",
                                                               "unknown", "contradictions")} for e in es])
    return out


def h9(table):
    rows = {}
    for w in INSTANCES:
        a, q = table[f"{w}|FKC2"], table[f"{w}|QS"]
        rows[w] = dict(theory=(float(np.mean(a["n_theory"])), float(np.mean(q["n_theory"]))),
                       PC_min=tuple(min(p for v in x["PC"].values() for p in v if p is not None) for x in (a, q)),
                       FKC2_stop=a["stop"], QS_R=q["R_status"])
    return dict(verdict="DESCRIPTIVE", rows=rows)


# ---------------------------------------------------------------- E2
def h5(e1, e2):
    a, b = {}, {}
    for w in ("IMP", "NAND"):
        full = [ev(e1, "e1", w, "FKC2", s)["n_theory"] for s in SEEDS]
        nc = [ev(e2, "e2", w, "NO_CONCEPT", s)["n_theory"] for s in SEEDS]
        a[w] = dict(FULL=full, NO_CONCEPT=nc, within_25=[abs(x - y) <= 0.25 * y for x, y in zip(full, nc)])
        fo = [ev(e2, "e2", w, "FOLD", s)["n_theory"] for s in SEEDS]
        un = [ev(e2, "e2", w, "UNFOLD", s)["n_theory"] for s in SEEDS]
        b[w] = dict(FOLD=fo, UNFOLD=un, fold_ge=[x >= y for x, y in zip(fo, un)])
    va = all(all(r["within_25"]) for r in a.values())
    vb = all(sum(r["fold_ge"]) >= 2 for r in b.values())
    return dict(H5a=dict(verdict="SUPPORT" if va else "NOT_SUPPORTED", rows=a),
                H5b=dict(verdict="SUPPORT" if vb else "NOT_SUPPORTED", rows=b))


def e2_table(e1, e2):
    out = {}
    for w in exp_e2.WORLDS:
        full = [ev(e1, "e1", w, "FKC2", s) for s in SEEDS]
        out[f"{w}|FULL"] = _abl_row(full, [e1[f"e1_{w}_FKC2_s{s}"] for s in SEEDS])
        for cond in exp_e2.CONDS:
            rs = [e2[f"e2_{w}_{cond}_s{s}"] for s in SEEDS]
            out[f"{w}|{cond}"] = _abl_row([r["evals"][-1] for r in rs], rs)
    return out


def _abl_row(es, rs):
    return dict(n_theory=[e["n_theory"] for e in es], R_status=[e["R_status"] for e in es],
                M=[e["M"] for e in es], stop=[r["summary"]["stop_reason"] for r in rs],
                agent_t=[r["summary"]["t"] for r in rs],
                PC_mean=[float(np.mean([c["PC"] for c in e["canon"].values() if c["PC"] is not None])) for e in es])


# ---------------------------------------------------------------- E3
def _e3_time(r):
    return r["restore_cpu"] + r["cert_t"] if r["cert_t"] is not None else exp_e3.BUDGET


def h6(e3):
    rows, earlier, later = {}, 0, 0
    pooled = {"FKC2": [0, 0], "FKC1": [0, 0]}
    for w in exp_e3.WORLDS:
        row = {}
        for agent in ("FKC2", "FKC1"):
            cold = [e3[f"e3_{w}_{agent}_cold_s{s}"] for s in SEEDS]
            warm = [e3[f"e3_{w}_{agent}_warm_s{s}"] for s in SEEDS]
            tc, tw = [_e3_time(r) for r in cold], [_e3_time(r) for r in warm]
            row[agent] = dict(cold_t=tc, warm_t=tw, restore=[r["restore_cpu"] for r in warm],
                              pc_before=[r["pc_before"] for r in warm], pc_after=[r["pc_after"] for r in warm],
                              new_axioms_cold=[r["n_new_axioms"] for r in cold],
                              new_axioms_warm=[r["n_new_axioms"] for r in warm],
                              derivable=[r["new_derivable_from_prior"] for r in warm],
                              checked=[r["new_checked"] for r in warm],
                              closure=[r["probe"]["level"]["classes"] for r in warm])
            pooled[agent][0] += sum(r["new_derivable_from_prior"] for r in warm)
            pooled[agent][1] += sum(r["new_checked"] for r in warm)
        f = row["FKC2"]
        mc, mw = float(np.mean(f["cold_t"])), float(np.mean(f["warm_t"]))
        f["warm_earlier"] = mw < mc - TIE
        f["cold_earlier"] = mc < mw - TIE
        earlier += f["warm_earlier"]
        later += f["cold_earlier"]
        per_seed = [tw < tc - TIE and tw < exp_e3.BUDGET and n >= 1
                    for tw, tc, n in zip(f["warm_t"], f["cold_t"], f["new_axioms_warm"])]
        f["interpretation"] = ("DISCOVERY_CAPABILITY" if all(per_seed) else
                               "TRANSFER" if f["warm_earlier"] else "NO_ADVANTAGE")
        rows[w] = row
    frac = {a: (d / n if n else None) for a, (d, n) in pooled.items()}
    if frac["FKC2"] is None or frac["FKC1"] is None:
        vb = "UNRESOLVED"
    else:
        vb = "SUPPORT" if frac["FKC2"] < frac["FKC1"] else "NOT_SUPPORTED"
    return dict(H6a=dict(verdict=label(earlier, later, 5), worlds_warm_earlier=earlier, worlds_cold_earlier=later),
                H6b=dict(verdict=vb, pooled=pooled, fraction=frac), rows=rows)


# ---------------------------------------------------------------- E4
def h7(e4, stops):
    def step(r, m):
        return next(x for x in r["steps"] if x["m"] == m)

    sq = [e4[f"e4_T3_021210102_s{s}"] for s in SEEDS]
    mu = [e4[f"e4_T3_000001022_s{s}"] for s in SEEDS]
    sq_ok = [step(r, 4)["new_laws"] >= 1 and step(r, 4)["certified"] for r in sq]
    mu_ok = [step(r, 4)["new_laws"] >= 1 and step(r, 5)["new_laws"] >= 1 for r in mu]
    rows = {jid: dict(restore=r["restore_cpu"], pc_before=r["pc_before"],
                      steps=[{x: st[x] for x in ("m", "certified", "cert_t", "new_laws", "R_status", "pc_after")}
                             for st in r["steps"]]) for jid, r in e4.items()}
    bad = sorted({s for s in stops if s not in STOPS}, key=str)
    return dict(SQUAG=dict(verdict="SUPPORT" if all(sq_ok) else "NOT_SUPPORTED", seeds=sq_ok),
                MURSKII_exploratory=dict(predicted_direction=sum(mu_ok) >= 2, seeds=mu_ok),
                global_saturation_claims=bad, rows=rows)


# ---------------------------------------------------------------- E5
def _e5_time(r):
    s = r["summary"]
    return s["saturated_t"] if s["stop_reason"] == "ALL_LEVELS_CERTIFIED" else exp_e5.BUDGET


def h8(e5):
    rows = {}
    for name in exp_e5.TESTS:
        t = {c: [_e5_time(e5[f"e5_{name}_{c}_s{s}"]) for s in SEEDS] for c in exp_e5.CONDS}
        rs = {c: [e5[f"e5_{name}_{c}_s{s}"] for s in SEEDS] for c in exp_e5.CONDS}
        rows[name] = dict(time=t,
                          lib_faster=[a < b for a, b in zip(t["LIB"], t["COLD"])],
                          rand_faster=[a < b for a, b in zip(t["LIB_RAND"], t["COLD"])],
                          library_size=[r["library_size"] for r in rs["LIB"]],
                          library_build_cpu={c: [r["library_build_cpu"] for r in rs[c]] for c in exp_e5.CONDS},
                          library_tests={c: [r["summary"]["stats"].get("library_tests", 0) for r in rs[c]]
                                         for c in exp_e5.CONDS},
                          library_added={c: [r["summary"]["stats"].get("library_added", 0) for r in rs[c]]
                                         for c in exp_e5.CONDS},
                          n_theory={c: [r["evals"][-1]["n_theory"] for r in rs[c]] for c in exp_e5.CONDS})
    reuse = all(all(rows[n]["lib_faster"]) for n in ("MIN3", "Z3P", "SQUAGP"))
    discovery = any(all(rows[n]["lib_faster"]) for n in ("R3_21", "MURSKII"))
    rand_ok = all(sum(rows[n]["rand_faster"]) <= 1 for n in rows)
    return dict(reuse=dict(verdict="SUPPORT" if reuse else "NOT_SUPPORTED"),
                discovery_capability_claim=discovery,
                lib_rand_not_faster=dict(verdict="SUPPORT" if rand_ok else "NOT_SUPPORTED"), rows=rows)


# ---------------------------------------------------------------- H4 (all FKC2 runs)
def h4(parts):
    rows, qs = [], []
    for runs in parts:
        for jid, r in runs.items():
            if r.get("agent") != "FKC2":
                continue
            for e in r["evals"]:
                rd = e["rediscovery"]
                row = (jid, rd["contradictions"], sum(d["agent_certified"] for d in rd.get("detail", [])),
                       rd["sampled"], rd["derivable"], rd["new_certified"], rd["unknown"])
                (qs if r["job"].get("cond") == "QS" else rows).append(row)
    total = sum(x[1] for x in rows)
    return dict(verdict="SUPPORT" if total == 0 else "NOT_SUPPORTED", contradictions=total,
                runs=len(rows), sampled=sum(x[3] for x in rows), sampled_agent_certified=sum(x[2] for x in rows),
                derivable=sum(x[4] for x in rows), new_certified=sum(x[5] for x in rows),
                unknown=sum(x[6] for x in rows), offending=[x for x in rows if x[1]],
                qs_contradictions=sum(x[1] for x in qs))


def stops_of(*parts):
    return [r["summary"].get("stop_reason") for runs in parts for r in runs.values() if "summary" in r]


def main():
    part = sys.argv[1]
    out = {}
    need = {"e1": ["e1"], "e2": ["e1", "e2"], "e3": ["e3"], "e4": ["e1", "e4"], "e5": ["e5"],
            "all": ["e1", "e2", "e3", "e4", "e5"]}[part]
    data = {x: load(x) for x in need}
    out["ledger"] = {x: ledger(*data[x]) for x in need}
    runs = {x: data[x][0] for x in need}
    if part in ("e1", "all"):
        table = e1_table(runs["e1"])
        out.update(H1=h1(runs["e1"]), H2=h2(runs["e1"]), H3=h3(runs["e1"]), H9=h9(table), E1_table=table,
                   H4_e1=h4([runs["e1"]]))
    if part in ("e2", "all"):
        out.update(h5(runs["e1"], runs["e2"]))
        out["E2_table"] = e2_table(runs["e1"], runs["e2"])
    if part in ("e3", "all"):
        out["H6"] = h6(runs["e3"])
    if part in ("e4", "all"):
        out["H7"] = h7(runs["e4"], stops_of(*[runs[x] for x in ("e1", "e2", "e5") if x in runs]))
    if part in ("e5", "all"):
        out["H8"] = h8(runs["e5"])
    if part == "all":
        out["H4"] = h4([runs["e1"], runs["e2"], runs["e5"]])
    d = os.path.join(RUNS, "analysis")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"verdicts_{part}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=str)
    for k, v in out.items():
        if not isinstance(v, dict):
            continue
        if "verdict" in v:
            print(k, v["verdict"], flush=True)
        for k2, v2 in v.items():
            if isinstance(v2, dict) and "verdict" in v2:
                print(k, k2, v2["verdict"], flush=True)
    print("ledger", json.dumps(out["ledger"]))


if __name__ == "__main__":
    main()
