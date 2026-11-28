"""Phase A: independent audit of v3.4 CSI (scope, Guard evidence reuse, recursive self-reinforcement,
inquiry initiation). Frozen v3.4 classes are imported unchanged; hooks live in subclasses here."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import sys

from common_sri import CSI, STUDY, beta_upper, check_root, dump, paired, run_path, seed
import numpy as np

from core_csi import Core, Frame, flat, mse, reg
from guard_csi import Guard, independent_assay, matched_iso
from world_csi import World, design, dims, ORDINARY

ARCHIVE = Path("/home/claude/v34in/cpu/runs")


# ------------------------------------------------------------------ evaluator-only truth
def oracle_subspace(world, kind, regimes=None, count=3000):
    """Least-squares projection of each noise-free hidden mechanism on the dictionary, then SVD.
    Evaluator only: uses mechanism(), never given to a Core."""
    fam = world.family
    if regimes is None:
        regimes = [k for k in range(13) if not (fam == "partial" and k % 3 == 2)]
    W = []
    for k in regimes:
        raw, _ = world.panel(("oracle", k), k, count)
        raw2, _ = world.panel(("oracle-int", k), k, count // 3, True)
        X = np.vstack((raw, raw2))
        mu = world.mechanism(X, k)
        Z = design(X, kind)
        W.append(np.linalg.lstsq(Z, mu, rcond=None)[0])
    W = np.stack(W)
    u, s, vt = np.linalg.svd(W, full_matrices=False)
    energy = np.cumsum(s ** 2) / np.sum(s ** 2)
    return vt, s, energy


def coverage(B, U):
    """Fraction of the true subspace U captured by span(B) and fraction of B inside span(U)."""
    if B is None:
        return None
    Pb = B @ B.T
    Pu = U @ U.T
    return {"truth_captured": float(np.trace(U.T @ Pb @ U) / U.shape[1]),
            "frame_inside_truth": float(np.trace(B.T @ Pu @ B) / B.shape[1]), "rank": int(B.shape[1])}


# ------------------------------------------------------------------ A1 scope
def a1_scope():
    rows = []
    harm = {}
    for p in sorted((ARCHIVE / "csiRep001").glob("*__*.json")):
        r = json.loads(p.read_bytes())
        for arm in ("Recursive", "First", "Flat"):
            for w in r["arms"][arm]["witnesses"]:
                rows.append({"family": r["family"], "root": r["root"], "arm": arm, "scope": w["scope"],
                             "seen": w["seen"]})
        if r["family"] == "partial":
            world = World("partial", r["root"])
            edges = world.edges
            rec = r["arms"]["Recursive"]["held"]
            dirc = r["arms"]["Direct"]["held"]
            d = {"shared": [], "independent": []}
            for a, b in zip(rec, dirc):
                k = world.schedule[sum(a["seen"] >= e for e in edges[1:])][1]
                d["independent" if k % 3 == 2 else "shared"].append(b["mse"] - a["mse"])
            harm[r["root"]] = {t: float(np.mean(v)) for t, v in d.items()}
    scopes = {}
    for x in rows:
        scopes.setdefault(tuple(x["scope"]), 0)
        scopes[tuple(x["scope"])] += 1
    # dynamic check: predict() is invariant to scope contents
    world = World("linear", 108201)
    stream = list(world.packet())
    c = Core("Recursive")
    for i in range(0, 1200, 8):
        xs = np.stack([a for a, _ in stream[i:i + 8]])
        ys = np.array([b for _, b in stream[i:i + 8]])
        c.observe(xs, ys)
    q, _ = world.panel(5, 13, 64, True)
    before = c.predict(q)
    c.scope = [tuple([9.9])] * len(c.scope)
    c.current_support = {42.0}
    after = c.predict(q)
    return {"frames": len(rows), "scope_values": {str(k): v for k, v in scopes.items()},
            "all_scopes_equal_full_ordinary": all(tuple(x["scope"]) == tuple(sorted(ORDINARY.tolist())) for x in rows),
            "predict_invariant_to_scope": bool(np.array_equal(before, after)),
            "current_support_reset_on_boundary": False,
            "partial_live_frame_minus_direct_by_true_regime": {
                "shared": paired({k: v["shared"] for k, v in harm.items()}),
                "independent": paired({k: v["independent"] for k, v in harm.items()})},
            "note": "positive = Recursive (live frame) better than Direct at evaluator intervention points; regime type is evaluator-only"}


# ------------------------------------------------------------------ A2 Guard reuse and lifetime false certification
class GuardAudit(Guard):
    def __init__(self):
        super().__init__()
        self.watch = []  # (frame, segment_count_at_gate, reused_deltas, fresh_deltas, passed)

    def try_structure(self):
        n = len(self.events)
        super().try_structure()
        for e in self.events[n:]:
            if e["event"] == "orientation_gate":
                frame = None
                if e["passed"] and self.pending is not None:
                    frame = self.pending[0]
                else:
                    # rebuild the rejected candidate from the matching proposal event (same key)
                    frame = self._last_candidate
                self.watch.append({"frame": frame, "at": self.segment_count, "reused": e["held_prior_segment_deltas"],
                                   "fresh": [], "gate_passed": e["passed"]})

    def end_segment(self, point):
        before = self.segment_count
        super().end_segment(point)
        if self.segment_count > before:
            s = self.segments[-1]
            x, y = s["x"], s["y"]
            for w in self.watch:
                if w["frame"] is not None and len(w["fresh"]) < 2 and self.segment_count > w["at"]:
                    f = w["frame"]
                    w["fresh"].append(mse(matched_iso(f, x[:8], y[:8], x[-16:]), y[-16:]) -
                                      mse(f.predict(x[:8], y[:8], x[-16:]), y[-16:]))


def _capture_candidate(core):
    """Wrap Core.try_structure's proposal selection so the audit can see rejected candidates."""
    orig = Core.try_structure

    def patched(self):
        n = len(self.events)
        frames = []
        real_max = max

        def spy(seq, key=None):
            seq = list(seq)
            best = real_max(seq, key=key) if key else real_max(seq)
            if seq and isinstance(seq[0], tuple) and len(seq[0]) == 3 and isinstance(seq[0][1], Frame):
                frames.append(best[1])
            return best
        import core_csi
        core_csi.max = spy
        try:
            orig(self)
        finally:
            del core_csi.max
        self._last_candidate = frames[-1] if frames else None
    return patched


def a2_job(family, root):
    check_root("audit_guard", root)
    world = World(family, root)
    stream = list(world.packet())
    x = np.stack([a for a, _ in stream]); y = np.array([b for _, b in stream])
    g = GuardAudit()
    g._last_candidate = None
    for i in range(0, len(y), 8):
        g.observe(x[i:i + 8], y[i:i + 8])
    ev = g.events
    proposals = [e for e in ev if e["event"] == "proposal"]
    gates = [e for e in ev if e["event"] == "orientation_gate"]
    commits = [e for e in ev if e["event"] == "commit"]
    rejects = [e for e in ev if e["event"] == "reject"]
    assay = independent_assay(world, g.archive[0]) if g.archive else None
    return {"family": family, "root": root, "proposals": len(proposals),
            "admitted": sum(e["admitted"] for e in proposals), "gates": len(gates),
            "gate_passed": sum(e["passed"] for e in gates), "prospective_tests": len(commits) + len(rejects),
            "commits": len(commits), "first_commit_seen": commits[0]["seen"] if commits else None,
            "watch": [{"reused": w["reused"], "fresh": w["fresh"], "gate_passed": w["gate_passed"]} for w in g.watch],
            "assay_8shot_iso_minus_learned": None if assay is None else float(np.mean([c[8]["iso"] - c[8]["learned"] for c in assay])),
            "assay_8shot_raw_minus_learned": None if assay is None else float(np.mean([c[8]["raw"] - c[8]["learned"] for c in assay]))}


def a2_summary(rows, archived):
    out = {"archived_csiGuard003": archived, "extended": {}}
    for fam in sorted({r["family"] for r in rows}):
        g = [r for r in rows if r["family"] == fam]
        lives = len(g)
        certified = sum(r["commits"] > 0 for r in g)
        tests = sum(r["prospective_tests"] for r in g)
        passes = sum(r["commits"] for r in g)
        w = [v for r in g for v in r["watch"] if v["fresh"]]
        reused = [np.mean(v["reused"]) for v in w]
        fresh = [np.mean(v["fresh"]) for v in w]
        out["extended"][fam] = {
            "lives": lives, "lives_with_commit": certified, "lifetime_rate": certified / lives,
            "lifetime_upper95": beta_upper(certified, lives),
            "gates": sum(r["gates"] for r in g), "gate_pass": sum(r["gate_passed"] for r in g),
            "gate_pass_rate": sum(r["gate_passed"] for r in g) / max(1, sum(r["gates"] for r in g)),
            "prospective_tests": tests, "prospective_passes": passes,
            "per_test_upper95": beta_upper(passes, tests) if tests else None,
            "mean_tests_per_life": tests / lives,
            "reused_minus_fresh_gate_delta": {"n_candidates": len(w), "reused_mean": float(np.mean(reused)) if w else None,
                                              "fresh_mean": float(np.mean(fresh)) if w else None,
                                              "fresh_positive_fraction": float(np.mean(np.array(fresh) > 0)) if w else None,
                                              "reused_positive_fraction": float(np.mean(np.array(reused) > 0)) if w else None},
            "first_commit_assay_vs_iso": paired({r["root"]: r["assay_8shot_iso_minus_learned"] for r in g
                                                 if r["assay_8shot_iso_minus_learned"] is not None}),
            "first_commit_assay_vs_iso_itt": paired({r["root"]: (r["assay_8shot_iso_minus_learned"] or 0.) for r in g})}
    return out


def archived_guard():
    out = {}
    for fam in ("linear", "nonlinear", "dynamic", "partial", "independent", "alias", "null"):
        att = []
        for p in sorted((ARCHIVE / "csiGuard003").glob(f"{fam}__*.json")):
            ev = json.loads(p.read_bytes())["arms"]["Guard"]["events"]
            gates = [e for e in ev if e["event"] == "orientation_gate"]
            att.append({"gates": len(gates), "gate_passed": sum(e["passed"] for e in gates),
                        "tests": sum(e["event"] in ("commit", "reject") for e in ev),
                        "commits": sum(e["event"] == "commit" for e in ev)})
        out[fam] = {k: sum(a[k] for a in att) for k in ("gates", "gate_passed", "tests", "commits")}
        out[fam]["lives"] = len(att)
    return out


# ------------------------------------------------------------------ A3 recursive self-reinforcement (natural lives)
class Hooked(Core):
    def __init__(self, arm, truth):
        super().__init__(arm)
        self.truth = truth  # evaluator-only dict kind -> basis (never used for decisions)
        self.segment_log = []

    def end_segment(self, point):
        n = self.segment_count
        live = self.live
        super().end_segment(point)
        if self.segment_count > n:
            s = self.segments[-1]
            row = {"segment": self.segment_count, "lineage": s["lineage"]}
            for k, U in self.truth.items():
                f, a = s["fits"][k], s["assisted"][k]
                P = U @ U.T
                row[k] = {"raw_outside_truth": float(np.sum(((np.eye(len(P)) - P) @ f) ** 2) / np.sum(f ** 2)),
                          "assisted_outside_truth": float(np.sum(((np.eye(len(P)) - P) @ a) ** 2) / np.sum(a ** 2))}
                if live is not None and live.kind == k:
                    L = live.basis @ live.basis.T
                    row[k]["raw_in_live"] = float(np.sum((L @ f) ** 2) / np.sum(f ** 2))
                    row[k]["assisted_in_live"] = float(np.sum((L @ a) ** 2) / np.sum(a ** 2))
            self.segment_log.append(row)


def a3_job(family, root):
    world = World(family, root)
    truth = {}
    for k in ("linear", "nonlinear", "dynamic"):
        vt, s, en = oracle_subspace(world, k)
        r = {"linear": 2, "nonlinear": 3, "dynamic": 3}[k] if family != "linear" else 2
        truth[k] = vt[:r].T
    stream = list(world.packet())
    x = np.stack([a for a, _ in stream]); y = np.array([b for _, b in stream])
    out = {"family": family, "root": root, "arms": {}}
    for arm in ("Recursive", "Flat", "First"):
        c = Hooked(arm, truth)
        for i in range(0, len(y), 8):
            c.observe(x[i:i + 8], y[i:i + 8])
        frames = [{"kind": f.kind, "rank": f.rank, "parent": f.parent is not None, **coverage(f.basis, truth[f.kind])}
                  for f in c.archive]
        out["arms"][arm] = {"frames": frames, "segments": c.segment_log if arm == "Recursive" else None}
    return out


def a3_summary(rows):
    out = {}
    for fam in sorted({r["family"] for r in rows}):
        g = [r for r in rows if r["family"] == fam]
        cell = {}
        for arm in ("Recursive", "Flat", "First"):
            last = {r["root"]: r["arms"][arm]["frames"][-1] for r in g if r["arms"][arm]["frames"]}
            cell[arm] = {"lives_with_frame": len(last),
                         "final_truth_captured": float(np.mean([v["truth_captured"] for v in last.values()])) if last else None,
                         "final_frame_inside_truth": float(np.mean([v["frame_inside_truth"] for v in last.values()])) if last else None}
        both = [r for r in g if r["arms"]["Recursive"]["frames"] and r["arms"]["Flat"]["frames"]]
        cell["recursive_minus_flat_final_inside_truth"] = paired({r["root"]: r["arms"]["Recursive"]["frames"][-1]["frame_inside_truth"] -
                                                                  r["arms"]["Flat"]["frames"][-1]["frame_inside_truth"] for r in both})
        seg = [s for r in g for s in r["arms"]["Recursive"]["segments"] if s["lineage"] is not None]
        assisted = []
        for r in g:
            vals = []
            for s in r["arms"]["Recursive"]["segments"]:
                for k in ("linear", "nonlinear", "dynamic"):
                    if "raw_in_live" in s[k]:
                        vals.append((s[k]["assisted_in_live"] - s[k]["raw_in_live"],
                                     s[k]["raw_outside_truth"] - s[k]["assisted_outside_truth"]))
            if vals:
                assisted.append((r["root"], np.mean([v[0] for v in vals]), np.mean([v[1] for v in vals])))
        cell["assisted_shift_toward_live"] = paired({a: b for a, b, _ in assisted})
        cell["assisted_shift_toward_truth"] = paired({a: c for a, _, c in assisted})
        out[fam] = cell
    return out


# ------------------------------------------------------------------ A4 inquiry initiation
def a4_inquiry():
    raw = json.loads((ARCHIVE / "csiInquiry002R/raw.json").read_bytes())
    revisits = [r for r in raw if "revisit" in r]
    src = (CSI / "src/inquiry_csi.py").read_text()
    return {"revisit_questions": len(revisits), "reverted": sum(r["reverted"] for r in revisits),
            "revisit_opened_by": "evaluator: job() calls question(Sensor(root,'revisit-'+mode), ..., 'Persistent') after installation",
            "evaluator_sets_law_in_revisit": "\"Persistent\",g)" in src,
            "core_initiated_recurrence_detection_tested": False,
            "first_question_opened_by": "evaluator job(): after source(), whenever an archived rival exists (eligible) and policy != NoQuestion",
            "source_archive_formation_endogenous": True,
            "frames_from_core_csi_used_as_explanations": "core_csi" in src and "Frame" in src}


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "a2":
        out = run_path("sriAuditGuard001", "A2 extended Guard lifetime false certification and evidence reuse",
                       ["audit_sri.py", "common_sri.py"], [CSI / "src/guard_csi.py"])
        Core.try_structure = _capture_candidate(Core)
        jobs = [(f, r) for f in ("null", "independent") for r in range(110301, 110365)]
        jobs += [(f, r) for f in ("partial", "linear", "nonlinear") for r in range(110301, 110317)]
        with ProcessPoolExecutor(2) as ex:
            rows = list(ex.map(a2_job, *zip(*jobs), chunksize=4))
        dump(out / "raw.json", rows)
        dump(out / "summary.json", a2_summary(rows, archived_guard()))
    elif part == "a3":
        out = run_path("sriAuditRecursive001", "A3 evaluator-only subspace audit of natural v3.4 lives (csiRep001 roots)",
                       ["audit_sri.py", "common_sri.py"])
        jobs = [(f, r) for f in ("linear", "nonlinear", "partial", "dynamic") for r in range(108201, 108213)]
        with ProcessPoolExecutor(2) as ex:
            rows = list(ex.map(a3_job, *zip(*jobs)))
        dump(out / "raw.json", rows)
        dump(out / "summary.json", a3_summary(rows))
    elif part == "a14":
        out = run_path("sriAuditScope001", "A1 scope and A4 inquiry initiation audit", ["audit_sri.py", "common_sri.py"])
        dump(out / "summary.json", {"A1": a1_scope(), "A4": a4_inquiry()})
