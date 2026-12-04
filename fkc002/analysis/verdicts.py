"""Pre-registered verdicts H1-H9 (fkc002/registry/FKC002_PREREGISTRATION.json, registered
at commit 1efb492, amendments listed there), written before any confirmatory result was
inspected.  A verdict is SUPPORT (or PARTIAL where registered) when the registered criterion
holds, NOT_SUPPORTED when it fails, UNRESOLVED when a required run or measurement is
missing.  Counts in both directions are reported beside it; no unregistered threshold or
label is applied.  Where the registration gives no rule for combining parts (H5 a/b, H6 a/b)
the parts are separate verdicts.  Run: python -m fkc002.analysis.verdicts e1|e2|e3|e4|e5|all
Writes runs_fkc002/analysis/verdicts_<part>.json."""
import glob
import json
import os
import sys

import numpy as np

from fkc001.evaluator import gt
from fkc002.core.completion import prove
from fkc002.evaluator.assess import bank_world, known_basis
from fkc002.experiments import exp_e1, exp_e2, exp_e3, exp_e4, exp_e5
from fkc002.experiments.common import INSTANCES
from fkc002.experiments.runner import RUNS

MODS = dict(e1=exp_e1, e2=exp_e2, e3=exp_e3, e4=exp_e4, e5=exp_e5)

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


def missing(runs, ids):
    return [i for i in ids if i not in runs]


def unresolved(miss):
    return dict(verdict="UNRESOLVED", missing_runs=miss)


def ledger(exp, runs, failed):
    ok = sum(r["run_meta"]["cpu"] for r in runs.values())
    bad = sum(f["cpu"] for f in failed)
    return dict(jobs=len(runs), failed=[f["job"]["id"] for f in failed],
                absent=missing(runs, [j["id"] for j in MODS[exp].jobs()]), cpu_h=round((ok + bad) / 3600, 3))


def unsound(runs):
    return {jid: e["soundness"] for jid, r in runs.items() for e in r.get("evals", [])
            if e["soundness"]["false"] or e["soundness"]["concept_tables_false"]}


# ---------------------------------------------------------------- E1
def h1(e1):
    """Rich instances: FKC2 theory < FKC1 in 3/3 paired seeds on >= 5 of 6 (3-4 PARTIAL);
    soundness 0 false in every E1 run.  A known unsound run decides NOT_SUPPORTED; otherwise
    any missing E1 run leaves H1 UNRESOLVED."""
    out = dict(unsound_runs=unsound(e1), missing_runs=missing(e1, [j["id"] for j in exp_e1.jobs()]))
    pro = None
    if not missing(e1, [f"e1_{w}_{c}_s{s}" for w in RICH for c in ("FKC2", "FKC1") for s in SEEDS]):
        rows = {}
        for w in RICH:
            f2 = [ev(e1, "e1", w, "FKC2", s)["n_theory"] for s in SEEDS]
            f1 = [ev(e1, "e1", w, "FKC1", s)["n_theory"] for s in SEEDS]
            rows[w] = dict(FKC2=f2, FKC1=f1, smaller_3of3=all(a < b for a, b in zip(f2, f1)),
                           larger_3of3=all(a > b for a, b in zip(f2, f1)))
        pro = sum(r["smaller_3of3"] for r in rows.values())
        out.update(rows=rows, instances_smaller_3of3=pro,
                   instances_larger_3of3=sum(r["larger_3of3"] for r in rows.values()))
    if out["unsound_runs"]:
        out["verdict"] = "NOT_SUPPORTED"
    elif out["missing_runs"]:
        out["verdict"] = "UNRESOLVED"
    else:
        out["verdict"] = "SUPPORT" if pro >= 5 else "PARTIAL" if pro >= 3 else "NOT_SUPPORTED"
    return out


def axioms_at(snap, t):
    """Laws that were axioms at time t: arrived strictly before t (law and diagnosis
    times share a 1 ms grid, so a tie may be a later arrival) and not yet demoted."""
    return [L for L in snap["laws"]
            if L["t"] < t and (L["kind"] == "axiom" or L["demoted_at"] is not None and L["demoted_at"] >= t)]


def abbott_at_first_memorizing(r):
    ts = [d[0] for d in r["summary"]["diaglog"] if d[2] == "MEMORIZING"]
    if not ts:
        return None
    t = min(ts)
    snap = r["snapshots"][-1]
    _, _, bank, w = bank_world("IMP", snap["concepts"])
    symmap = {name: sym for sym, name, _ in w.prims}
    laws = [(bank.from_nested(L["lhs"]), bank.from_nested(L["rhs"])) for L in axioms_at(snap, t)]
    proved = [prove(bank, laws, gt.parse(l, bank, symmap), gt.parse(rr, bank, symmap), budget_s=2.0) is True
              for l, rr in known_basis("IMP")]
    return dict(t=t, axioms=len(laws), proved=sum(proved), all=all(proved))


def h2(e1):
    miss = missing(e1, [f"e1_{w}_FKC2_s{s}" for w in RICH + COMPRESSED for s in SEEDS])
    if miss:
        return unresolved(miss)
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


def _complete_audit(e):
    a = e["certificate_audit"]
    pcs = [c["PC"] for c in e["canon"].values()]
    return dict(audit=a, pc=pcs, failed=a["unjoined"] > 0,
                evidence=a["samples"] == 400 and None not in pcs,
                pc_all_one=None not in pcs and all(p == 1.0 for p in pcs))


def h3(e1, others=()):
    """E1 FKC2: R COMPLETE on the compressed instances in 12/12 runs; every COMPLETE run
    passes the 400-sample audit and has PC = 1 at every grid arity.  Any audit failure
    (also in other experiments' COMPLETE runs, when given) rejects H3 and is a defect.  Known
    failures decide NOT_SUPPORTED even when runs are missing."""
    miss = missing(e1, [f"e1_{w}_FKC2_s{s}" for w in INSTANCES for s in SEEDS])
    present = {f"{w}_s{s}": ev(e1, "e1", w, "FKC2", s) for w in INSTANCES for s in SEEDS
               if f"e1_{w}_FKC2_s{s}" in e1}
    status = {w: [present[f"{w}_s{s}"]["R_status"] if f"{w}_s{s}" in present else None for s in SEEDS]
              for w in COMPRESSED}
    audits = {k: _complete_audit(e) for k, e in present.items() if e["R_status"] == "COMPLETE"}
    other = {jid: _complete_audit(r["evals"][-1]) for runs in others for jid, r in runs.items()
             if r.get("evals") and r["evals"][-1].get("R_status") == "COMPLETE"}
    defects = [k for k, a in {**audits, **other}.items() if a["failed"]]
    no_evidence = [k for k, a in audits.items() if not a["evidence"]]
    known_failure = (defects or any(x not in (None, "COMPLETE") for v in status.values() for x in v)
                     or any(a["evidence"] and not a["pc_all_one"] for a in audits.values()))
    if known_failure:
        verdict = "NOT_SUPPORTED"
    else:
        verdict = "UNRESOLVED" if miss or no_evidence else "SUPPORT"
    return dict(verdict=verdict, compressed_complete=sum(x == "COMPLETE" for v in status.values() for x in v),
                status=status, audits=audits, audit_defects=defects, missing_evidence=no_evidence,
                missing_runs=miss, other_complete_runs_audited=len(other))


def run_row(r):
    """Raw per-run values of a developed lifetime (E1, E2, E5)."""
    e = r["evals"][-1]
    s = r["summary"]
    return dict(n_theory=e["n_theory"], PC={m: c["PC"] for m, c in e["canon"].items()},
                agent_t=s["t"], tstat=s["tstat"], stop=s.get("stop_reason"), R_status=e.get("R_status"),
                M=e.get("M"), M_memory=e.get("M_memory"), certified_levels=e["certified_levels"],
                level_states=e["level_states"], basis=e.get("basis"), eval_cpu=e["eval_cpu"],
                job_cpu=r["run_meta"]["cpu"],
                rediscovery={x: e["rediscovery"][x] for x in ("n", "sampled", "derivable", "new_certified",
                                                             "unknown", "contradictions")})


def table(runs, exp, worlds, conds):
    return {f"{w}|{c}|s{s}": (run_row(runs[f"{exp}_{w}_{c}_s{s}"]) if f"{exp}_{w}_{c}_s{s}" in runs else None)
            for w in worlds for c in conds for s in SEEDS}


def h9(e1):
    """Descriptive: FKC2 vs QS theory size, PC grid, certification (per seed)."""
    miss = missing(e1, [f"e1_{w}_{c}_s{s}" for w in INSTANCES for c in ("FKC2", "QS") for s in SEEDS])
    rows = {}
    for w in INSTANCES:
        rows[w] = {c: [{x: (run_row(e1[k])[x] if k in e1 else None)
                        for x in ("n_theory", "PC", "certified_levels", "R_status", "stop")}
                       for k in (f"e1_{w}_{c}_s{s}" for s in SEEDS)] for c in ("FKC2", "QS")}
    return dict(verdict="UNRESOLVED" if miss else "DESCRIPTIVE", missing_runs=miss, rows=rows)


# ---------------------------------------------------------------- E2
def h5(e1, e2):
    ws = ("IMP", "NAND")
    miss_a = missing(e1, [f"e1_{w}_FKC2_s{s}" for w in ws for s in SEEDS]) + missing(
        e2, [f"e2_{w}_NO_CONCEPT_s{s}" for w in ws for s in SEEDS])
    miss_b = missing(e2, [f"e2_{w}_{c}_s{s}" for w in ws for c in ("FOLD", "UNFOLD") for s in SEEDS])
    out = {}
    if miss_a:
        out["H5a"] = unresolved(miss_a)
    else:
        a = {}
        for w in ws:
            full = [ev(e1, "e1", w, "FKC2", s)["n_theory"] for s in SEEDS]
            nc = [ev(e2, "e2", w, "NO_CONCEPT", s)["n_theory"] for s in SEEDS]
            a[w] = dict(FULL=full, NO_CONCEPT=nc, within_25=[abs(x - y) <= 0.25 * y for x, y in zip(full, nc)])
        out["H5a"] = dict(verdict="SUPPORT" if all(all(r["within_25"]) for r in a.values()) else "NOT_SUPPORTED",
                          rows=a)
    if miss_b:
        out["H5b"] = unresolved(miss_b)
    else:
        b = {}
        for w in ws:
            fo = [ev(e2, "e2", w, "FOLD", s)["n_theory"] for s in SEEDS]
            un = [ev(e2, "e2", w, "UNFOLD", s)["n_theory"] for s in SEEDS]
            b[w] = dict(FOLD=fo, UNFOLD=un, fold_ge=[x >= y for x, y in zip(fo, un)])
        out["H5b"] = dict(verdict="SUPPORT" if all(sum(r["fold_ge"]) >= 2 for r in b.values()) else "NOT_SUPPORTED",
                          rows=b)
    return out


def e2_table(e1, e2):
    out = table(e1, "e1", exp_e2.WORLDS, ["FKC2"])
    out.update(table(e2, "e2", exp_e2.WORLDS, exp_e2.CONDS))
    return out


# ---------------------------------------------------------------- E3
def _e3_time(r):
    return r["restore_cpu"] + r["cert_t"] if r["cert_t"] is not None else exp_e3.BUDGET


def _e3_block(e3, w, agent, st):
    ks = [f"e3_{w}_{agent}_{st}_s{s}" for s in SEEDS]
    if missing(e3, ks):
        return None
    rs = [e3[k] for k in ks]
    return dict(t=[_e3_time(r) for r in rs], certified=[r["cert_t"] is not None for r in rs],
                restore=[r["restore_cpu"] for r in rs], pc_before=[r["pc_before"] for r in rs],
                pc_after=[r["pc_after"] for r in rs], new_axioms=[r["n_new_axioms"] for r in rs],
                new_certified=[r["n_new_certified"] for r in rs],
                derivable=[r["new_derivable_from_prior"] for r in rs], checked=[r["new_checked"] for r in rs],
                closure=[r["probe"]["level"]["classes"] for r in rs], job_cpu=[r["run_meta"]["cpu"] for r in rs])


def h6(e3):
    """a) FKC2 warm mean time < cold mean time (1/64 s tie band) on >= 5 of 7 worlds.
    b) pooled fraction of FKC2-warm new axioms derivable from prior axioms < FKC1-warm.
    Interpretation per world, in this order: TRANSFER when warm has an advantage (earlier on
    the mean, or certified earlier in 3/3 seeds) and needed no new certified axiom in any
    seed; DISCOVERY_CAPABILITY when in 3/3 seeds warm learned >= 1 new axiom and certified
    earlier than cold; any other advantage is WARM_ADVANTAGE_UNCLASSIFIED."""
    def ids(agent, st):
        return [f"e3_{w}_{agent}_{st}_s{s}" for w in exp_e3.WORLDS for s in SEEDS]

    miss_a = missing(e3, ids("FKC2", "cold") + ids("FKC2", "warm"))
    miss_b = missing(e3, ids("FKC2", "warm") + ids("FKC1", "warm"))
    rows = {w: {f"{a}_{st}": _e3_block(e3, w, a, st) for a in ("FKC2", "FKC1") for st in ("cold", "warm")}
            for w in exp_e3.WORLDS}
    earlier = later = 0
    for row in rows.values():
        c, wm = row["FKC2_cold"], row["FKC2_warm"]
        if c is None or wm is None:
            row["interpretation"] = "UNRESOLVED"
            continue
        mc, mw = float(np.mean(c["t"])), float(np.mean(wm["t"]))
        warm_earlier, cold_earlier = mw < mc - TIE, mc < mw - TIE
        earlier += warm_earlier
        later += cold_earlier
        seeds_earlier = all(cert and tw < tc for cert, tw, tc in zip(wm["certified"], wm["t"], c["t"]))
        learned = all(n >= 1 for n in wm["new_axioms"])
        if (warm_earlier or seeds_earlier) and all(n == 0 for n in wm["new_certified"]):
            interp = "TRANSFER"
        elif seeds_earlier and learned:
            interp = "DISCOVERY_CAPABILITY"
        else:
            interp = "WARM_ADVANTAGE_UNCLASSIFIED" if warm_earlier or seeds_earlier else "NO_ADVANTAGE"
        row.update(warm_earlier_mean=warm_earlier, cold_earlier_mean=cold_earlier, interpretation=interp)
    out = dict(H6_rows=rows)
    out["H6a"] = unresolved(miss_a) if miss_a else dict(
        verdict="SUPPORT" if earlier >= 5 else "NOT_SUPPORTED", worlds_warm_earlier=earlier,
        worlds_cold_earlier=later)
    if miss_b:
        out["H6b"] = unresolved(miss_b)
    else:
        pooled = {a: [sum(sum(rows[w][f"{a}_warm"][x]) for w in exp_e3.WORLDS)
                      for x in ("derivable", "checked", "new_axioms")] for a in ("FKC2", "FKC1")}
        frac = {a: (d / n if n else None) for a, (d, n, _) in pooled.items()}
        coverage = all(n == tot for _, n, tot in pooled.values())
        if frac["FKC2"] is None or frac["FKC1"] is None or not coverage:
            vb = "UNRESOLVED"
        else:
            vb = "SUPPORT" if frac["FKC2"] < frac["FKC1"] else "NOT_SUPPORTED"
        out["H6b"] = dict(verdict=vb, pooled_derivable_checked_new=pooled, fraction=frac, full_coverage=coverage)
    return out


# ---------------------------------------------------------------- E4
def h7(e4, stops):
    """SQUAG: >= 1 new law and certification at m=4 in 3/3 seeds.  MURSKII (exploratory):
    new laws at both m=4 and m=5 in >= 2/3 seeds.  Stop reasons of the lifetimes supplied
    (E3/E4 probes have none) must refer to levels <= m_max only."""
    def step(r, m):
        return next(x for x in r["steps"] if x["m"] == m)

    sq_ids = [f"e4_T3_021210102_s{s}" for s in SEEDS]
    mu_ids = [f"e4_T3_000001022_s{s}" for s in SEEDS]
    rows = {jid: dict(restore=r["restore_cpu"], pc_before=r["pc_before"], job_cpu=r["run_meta"]["cpu"],
                      steps=[{x: st[x] for x in ("m", "certified", "cert_t", "new_laws", "new_law_gaps", "gaps",
                                                 "R_status", "pc_after")}
                             for st in r["steps"]]) for jid, r in e4.items()}
    out = dict(unexpected_stop_reasons=sorted({s for s in stops if s not in STOPS}, key=str),
               stop_reasons_checked=len(stops), missing_runs=missing(e4, [j["id"] for j in exp_e4.jobs()]),
               rows=rows)
    if missing(e4, sq_ids):
        out["SQUAG"] = unresolved(missing(e4, sq_ids))
    else:
        sq_ok = [step(e4[k], 4)["new_laws"] >= 1 and step(e4[k], 4)["certified"] for k in sq_ids]
        out["SQUAG"] = dict(verdict="SUPPORT" if all(sq_ok) else "NOT_SUPPORTED", seeds=sq_ok)
    if missing(e4, mu_ids):
        out["MURSKII_exploratory"] = dict(predicted_direction=None, missing_runs=missing(e4, mu_ids))
    else:
        mu_ok = [step(e4[k], 4)["new_laws"] >= 1 and step(e4[k], 5)["new_laws"] >= 1 for k in mu_ids]
        out["MURSKII_exploratory"] = dict(predicted_direction=sum(mu_ok) >= 2, seeds=mu_ok)
    return out


# ---------------------------------------------------------------- E5
def _e5_certified(r):
    return r["summary"]["stop_reason"] == "ALL_LEVELS_CERTIFIED"


def _e5_time(r):
    return r["summary"]["saturated_t"] if _e5_certified(r) else exp_e5.BUDGET


def h8(e5):
    """LIB reaches ALL_LEVELS_CERTIFIED with less agent CPU than COLD in 3/3 paired seeds on
    MIN3, Z3P and SQUAGP (time = saturated_t if certified, else 60 s; a faster run must have
    reached the endpoint).  Discovery capability only if the same holds on R3_21 or MURSKII.
    LIB_RAND not faster than COLD in >= 2/3 seeds on every test world."""
    def block(name, c):
        ks = [f"e5_{name}_{c}_s{s}" for s in SEEDS]
        if missing(e5, ks):
            return None
        rs = [e5[k] for k in ks]
        return dict(time=[_e5_time(r) for r in rs], certified=[_e5_certified(r) for r in rs],
                    agent_t=[r["summary"]["t"] for r in rs], eval_cpu=[r["evals"][-1]["eval_cpu"] for r in rs],
                    library_size=[r["library_size"] for r in rs],
                    library_build_cpu=[r["library_build_cpu"] for r in rs],
                    library_tests=[r["summary"]["stats"].get("library_tests", 0) for r in rs],
                    library_added=[r["summary"]["stats"].get("library_added", 0) for r in rs],
                    n_theory=[r["evals"][-1]["n_theory"] for r in rs])

    def faster(b, cold):
        if b is None or cold is None:
            return None
        return [cert and a < c for cert, a, c in zip(b["certified"], b["time"], cold["time"])]

    rows = {}
    for name in exp_e5.TESTS:
        row = {c: block(name, c) for c in exp_e5.CONDS}
        row.update(lib_faster=faster(row["LIB"], row["COLD"]), rand_faster=faster(row["LIB_RAND"], row["COLD"]))
        rows[name] = row

    def verdict(names, key, rule):
        vals = [rows[n][key] for n in names]
        if None in vals:
            return dict(verdict="UNRESOLVED", missing_worlds=[n for n, v in zip(names, vals) if v is None])
        return dict(verdict="SUPPORT" if rule(vals) else "NOT_SUPPORTED")

    unrelated = [rows[n]["lib_faster"] for n in ("R3_21", "MURSKII")]
    return dict(reuse=verdict(("MIN3", "Z3P", "SQUAGP"), "lib_faster", lambda v: all(all(x) for x in v)),
                discovery_capability_claim=(None if None in unrelated else any(all(x) for x in unrelated)),
                lib_rand_not_faster=verdict(tuple(exp_e5.TESTS), "rand_faster", lambda v: all(sum(x) <= 1 for x in v)),
                missing_runs=missing(e5, [j["id"] for j in exp_e5.jobs()]), rows=rows)


# ---------------------------------------------------------------- H4 (all FKC2 runs)
def h4(runs, eligible, qs_ids):
    """Eligible: runs of the FKC2 agent conditions (E1 FKC2, E2 ablations, E5).  A known
    contradiction decides NOT_SUPPORTED; otherwise a missing eligible run leaves H4
    UNRESOLVED.  QS, a separately named baseline, is reported apart; a QS contradiction is a
    defect of the certificate machinery it shares with FKC2.  E3/E4 probes have no
    rediscovery samples and are not assessed."""
    def row(jid):
        rd = runs[jid]["evals"][-1]["rediscovery"]
        return (jid, rd["contradictions"], sum(d["agent_certified"] for d in rd.get("detail", [])),
                rd["sampled"], rd["derivable"], rd["new_certified"], rd["unknown"])

    rows = [row(j) for j in eligible if j in runs]
    qs = [row(j) for j in qs_ids if j in runs]
    miss = missing(runs, eligible)
    total = sum(x[1] for x in rows)
    verdict = "NOT_SUPPORTED" if total else "UNRESOLVED" if miss else "SUPPORT"
    return dict(verdict=verdict, contradictions=total, runs=len(rows), missing_runs=miss,
                sampled=sum(x[3] for x in rows), sampled_agent_certified=sum(x[2] for x in rows),
                derivable=sum(x[4] for x in rows), new_certified=sum(x[5] for x in rows),
                unknown=sum(x[6] for x in rows), offending=[x for x in rows if x[1]],
                qs_contradictions=sum(x[1] for x in qs), qs_offending=[x for x in qs if x[1]],
                qs_machinery_defect=any(x[1] for x in qs), not_assessed="E3, E4 (no rediscovery samples)")


def fkc2_ids(exp):
    return [j["id"] for j in MODS[exp].jobs() if exp != "e1" or j["cond"] == "FKC2"]


def stops_of(*parts):
    return [r["summary"].get("stop_reason") for runs in parts for r in runs.values() if "summary" in r]


def main():
    part = sys.argv[1]
    out = {}
    need = {"e1": ["e1"], "e2": ["e1", "e2"], "e3": ["e3"], "e4": ["e1", "e4"], "e5": ["e5"],
            "all": ["e1", "e2", "e3", "e4", "e5"]}[part]
    data = {x: load(x) for x in need}
    out["ledger"] = {x: ledger(x, *data[x]) for x in need}
    runs = {x: data[x][0] for x in need}
    if part in ("e1", "all"):
        e1 = runs["e1"]
        qs = {k: v for k, v in e1.items() if "_QS_" in k}
        others = [qs] + [runs[x] for x in ("e2", "e5") if x in runs]
        out.update(H1=h1(e1), H2=h2(e1), H3=h3(e1, others), H9=h9(e1),
                   H4_e1=h4(e1, fkc2_ids("e1"), list(qs)), E1_table=table(e1, "e1", INSTANCES, exp_e1.CONDS))
    if part in ("e2", "all"):
        out.update(h5(runs["e1"], runs["e2"]))
        out["E2_table"] = e2_table(runs["e1"], runs["e2"])
    if part in ("e3", "all"):
        out.update(h6(runs["e3"]))
    if part in ("e4", "all"):
        out["H7"] = h7(runs["e4"], stops_of(*[runs[x] for x in ("e1", "e2", "e5") if x in runs]))
    if part in ("e5", "all"):
        out["H8"] = h8(runs["e5"])
        out["E5_table"] = table(runs["e5"], "e5", list(exp_e5.TESTS), exp_e5.CONDS)
    if part == "all":
        merged = {**runs["e1"], **runs["e2"], **runs["e5"]}
        out["H4"] = h4(merged, fkc2_ids("e1") + fkc2_ids("e2") + fkc2_ids("e5"),
                       [k for k in runs["e1"] if "_QS_" in k])
        out["unsound_runs"] = {x: unsound(runs[x]) for x in ("e1", "e2", "e5")}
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
