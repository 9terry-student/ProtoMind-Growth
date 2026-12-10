"""Forged-archive negative controls for fkc045/verify.py.

usage: python -B -u -m fkc045.negative_controls <clean_results_dir> <work_dir> [--workers N] [--only NAME,...]

Copies the clean archive to <work_dir>/clean (must pass) and to one directory per forgery, applies the forgery,
rewrites the affected zip members with the archive's own encoding and re-hashes SHA256SUMS (except where the
forgery is the SHA256SUMS coverage itself), so detection has to come from content checks. Every forgery must make
verification fail through one of its expected checks. Writes <work_dir>/negative_controls_report.json; exit 0 iff
the clean copy passes and every forgery is detected as expected.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fkc045 import verify as V  # noqa: E402


def _fmt_like(raw, obj):
    compact = json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    try:
        orig = json.loads(raw)
    except ValueError:
        return compact.encode("utf-8")
    if raw == json.dumps(orig, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8"):
        return compact.encode("utf-8")
    return V.canon(obj).encode("utf-8")


class Zip:
    def __init__(self, path):
        self.path = Path(path)
        with zipfile.ZipFile(self.path) as zf:
            self.infos = zf.infolist()
            self.raw = {i.filename: zf.read(i.filename) for i in self.infos}

    def get(self, name):
        return json.loads(self.raw[name])

    def put(self, name, obj):
        self.raw[name] = _fmt_like(self.raw[name], obj)

    def names(self):
        return [i.filename for i in self.infos]

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w") as zf:
            for i in self.infos:
                zi = zipfile.ZipInfo(i.filename, date_time=(1980, 1, 1, 0, 0, 0))
                zi.external_attr, zi.create_system = i.external_attr, i.create_system
                zf.writestr(zi, self.raw[i.filename], compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        tmp.replace(self.path)


def rehash(d):
    p = Path(d) / "SHA256SUMS"
    lines = []
    for line in p.read_bytes().decode("utf-8").split("\n"):
        if line:
            _dig, name = line.split("  ", 1)
            lines.append(f"{hashlib.sha256((Path(d) / name).read_bytes()).hexdigest()}  {name}")
    p.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def seed_zips(d):
    return sorted(Path(d).glob("seed_*.zip"))


def _sorted_keys(keys):
    return sorted(set(keys))


def _canon_sr(keys, base):
    return sorted(keys, key=lambda k: V.sort_key(*V.parse_key(k), set(base)))


def cycle_location(zp, member):
    prefix, leaf = member.rsplit("/", 1)
    if prefix == "ere":
        return f"seed=e1/e1/ERE/{leaf[:3]}"
    return f"seed={zp.stem.split('_')[1]}/{prefix}/{leaf[:3]}"


def _locate(d, pred):
    """First (zip path, prefix, period, revision member, event index) over ERE revision audits, latest cycle first."""
    cands = [(z, "e2/ERE/") for z in seed_zips(d)] + [(z, "e3/ERE/") for z in seed_zips(d)] + [(Path(d) / "e1_fixture.zip", "ere/")]
    for zp, pre in cands:
        if not zp.exists():
            continue
        Z = Zip(zp)
        revs = sorted((n for n in Z.names() if n.startswith(pre) and n.endswith("_revision.json")), reverse=True)
        if not revs:
            continue
        n = revs[0]
        a = Z.get(n)
        for i, ev in enumerate(a["decision_log"]):
            if pred(ev):
                return Z, pre, n, i
    return None


def _apply_revision_change(Z, pre, rn, audit, i, new_ev, add_key=None, del_key=None, delta_counts=None, summary_delta=None, deleted_add=None, deleted_rm=None):
    audit["decision_log"][i] = new_ev
    for k, v in (delta_counts or {}).items():
        audit["action_counts"][k] = audit["action_counts"].get(k, 0) + v
        if audit["action_counts"][k] == 0:
            del audit["action_counts"][k]
    for k, v in (summary_delta or {}).items():
        audit["summary_counts"][k] += v
    base = audit.get("revision_base_keys") or []
    if add_key:
        audit["output_sr_keys"] = _canon_sr(audit["output_sr_keys"] + [add_key], base)
        audit["examined_keys_out"] = _sorted_keys(audit["examined_keys_out"] + [add_key])
    if del_key:
        audit["output_sr_keys"] = [k for k in audit["output_sr_keys"] if k != del_key]
        audit["examined_keys_out"] = [k for k in audit["examined_keys_out"] if k != del_key]
    if deleted_add:
        audit["deleted_keys"] = _sorted_keys(audit["deleted_keys"] + [deleted_add])
    if deleted_rm:
        audit["deleted_keys"] = [k for k in audit["deleted_keys"] if k != deleted_rm]
    Z.put(rn, audit)
    cn = rn.replace("_revision.json", "_cycle.json")
    c = Z.get(cn)
    if add_key:
        c["active_out_keys"] = _sorted_keys(c["active_out_keys"] + [add_key])
        c["examined_keys_out"] = _sorted_keys(c["examined_keys_out"] + [add_key])
    if del_key:
        c["active_out_keys"] = [k for k in c["active_out_keys"] if k != del_key]
        c["examined_keys_out"] = [k for k in c["examined_keys_out"] if k != del_key]
        c["processed_keys_out"] = [k for k in c["processed_keys_out"] if k != del_key]
    rl = c["revision_ledger"]
    rl["action_counts"], rl["summary_counts"] = audit["action_counts"], audit["summary_counts"]
    rl["deleted_count"] = len(audit["deleted_keys"])
    Z.put(cn, c)
    fin = f"{pre}final.json"
    if fin in Z.raw and (add_key or del_key):
        f = Z.get(fin)
        if del_key:
            f["active_red"] = [x for x in f["active_red"] if V.key(V.T(x["lhs"]), V.T(x["rhs"])) != del_key]
            f["examined_keys"] = [k for k in f["examined_keys"] if k != del_key]
            f["processed_keys"] = [k for k in f["processed_keys"] if k != del_key]
        Z.put(fin, f)


# ---------------------------------------------------------------------------------------------- forgeries
def forge_u_witness_step(d):
    for zp in seed_zips(d):
        Z = Zip(zp)
        for n in Z.names():
            if not (n.startswith("e2/ERE/") and n.endswith("_cycle.json")):
                continue
            c = Z.get(n)
            recs = [(r, "") for r in c["base_gate"]] + [(r, "/expansion") for r in c["expansion"]["gate"]["experience_decisions"]]
            for r, scope in recs:
                if r["class"] != "U":
                    continue
                w = r["witness"]
                tr = w["left_trace"] or w["right_trace"]
                if tr:
                    tr[0]["path"] = list(tr[0]["path"]) + [0]
                    Z.put(n, c)
                    Z.save()
                    k = V.key(V.T(r["lhs"]), V.T(r["rhs"]))
                    return (f"{zp.name}:{n}: U witness {k} first trace step path altered",
                            f"{cycle_location(zp, n)}{scope}/{k}", None)
    return None


def forge_delete_to_maintain(d):
    hit = _locate(d, lambda ev: ev["phase"] == "phase2_entailment" and ev["action"] == "DELETE_ENTAILED_SHORT" and ev["kind"] == "sr")
    if hit is None:
        return None
    Z, pre, rn, i = hit
    a = Z.get(rn)
    ev = dict(a["decision_log"][i])
    l, r = V.T(ev["orig_lhs"]), V.T(ev["orig_rhs"])
    consts = []
    V.nonvar_subterms(l, consts)
    c0 = next(t for t in consts if type(t) is int)
    env = {v: c0 for v in V.tvars(l)}
    gl, gr = V.subst(l, env), V.subst(r, env)
    ev.update({"action": "MAINTAIN_EXECUTABLE_EXPERIENCE", "epistemic_status": "THEOREM_MAINTAINED", "experience_witness": {
        "relation_lhs": V.J(gl), "relation_rhs": V.J(gr),
        "left_trace": [{"rule_lhs": V.J(l), "rule_rhs": V.J(r), "path": [], "direction": "fwd", "to": V.J(gr)}], "right_trace": [],
        "left_nf": V.J(gr), "right_nf": V.J(gr), "base_left_nf": V.J(gr), "base_right_nf": V.J(gr), "kind": "EXPERIENCE_REMOVE",
        "without_left_nf": V.J(gl), "without_right_nf": V.J(gr)}})
    k = V.key(l, r)
    _apply_revision_change(Z, pre, rn, a, i, ev, add_key=k, delta_counts={"DELETE_ENTAILED_SHORT": -1, "MAINTAIN_EXECUTABLE_EXPERIENCE": 1},
                           summary_delta={"delete": -1, "phase2_maintain_executable_experience": 1}, deleted_rm=k)
    Z.save()
    return (f"{Z.path.name}:{rn}[{i}]: DELETE_ENTAILED_SHORT {k} turned into MAINTAIN_EXECUTABLE_EXPERIENCE with a fabricated witness",
            cycle_location(Z.path, rn), i)


def forge_contributing_law_deleted(d):
    hit = _locate(d, lambda ev: ev["action"] == "MAINTAIN_EXECUTABLE_EXPERIENCE" and int(ev.get("entailment_steps", 99)) <= 2)
    if hit is None:
        return None
    Z, pre, rn, i = hit
    a = Z.get(rn)
    ev = dict(a["decision_log"][i])
    ev.pop("experience_witness")
    ev.update({"action": "DELETE_ENTAILED_SHORT", "epistemic_status": "THEOREM_REMOVED_DERIVABLE"})
    k = V.key(V.T(ev["orig_lhs"]), V.T(ev["orig_rhs"]))
    _apply_revision_change(Z, pre, rn, a, i, ev, del_key=k, delta_counts={"DELETE_ENTAILED_SHORT": 1, "MAINTAIN_EXECUTABLE_EXPERIENCE": -1},
                           summary_delta={"delete": 1, "phase2_maintain_executable_experience": -1}, deleted_add=k)
    Z.save()
    return (f"{Z.path.name}:{rn}[{i}]: contributing law {k} recorded as DELETE_ENTAILED_SHORT with a consistent final state",
            cycle_location(Z.path, rn), i)


def forge_summary_join_r(d):
    sp = Path(d) / "summary.json"
    S = json.loads(sp.read_bytes())
    zp = seed_zips(d)[0]
    seed = int(zp.stem.split("_")[1])
    ent = next(x for x in S["seeds"] if x["seed"] == seed)
    ent["e2"]["arms"]["ERE"]["prospective"]["join_r_count"] += 1
    sp.write_bytes(json.dumps(S, indent=1, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
    Z = Zip(zp)
    sr = Z.get("seed_result.json")
    sr["e2"]["arms"]["ERE"]["prospective"]["join_r_count"] += 1
    Z.put("seed_result.json", sr)
    Z.save()
    return f"summary.json and {zp.name}:seed_result.json: ERE join_r_count + 1", f"seed={seed}/e2/ERE", None


def forge_eval_key_in_experience(d):
    zp = seed_zips(d)[0]
    Z = Zip(zp)
    pin = Z.get("e2/prospective_inputs.json")
    l, r = V.parse_key(pin["eval_keys"][0])
    n = f"e2/ERE/P{int(pin['freeze_period']):02d}_cycle.json"
    c = Z.get(n)
    rel = sorted({(V.T(a), V.T(b)) for a, b in c["experience"]} | {(l, r)}, key=V.exp_sort_key)
    c["experience"] = [[V.J(a), V.J(b)] for a, b in rel]
    Z.put(n, c)
    rn = n.replace("_cycle.json", "_revision.json")
    ra = Z.get(rn)
    ra["experience_count"] = len(rel)
    Z.put(rn, ra)
    Z.save()
    return (f"{zp.name}:{n}: evaluation key {pin['eval_keys'][0]} injected into the ERE cycle experience (sorted, count updated)",
            f"seed={zp.stem.split('_')[1]}", None)


def forge_sha256sums_coverage(d):
    p = Path(d) / "SHA256SUMS"
    lines = [ln for ln in p.read_bytes().decode().split("\n") if ln]
    p.write_bytes(("\n".join(lines[1:]) + "\n").encode())
    return f"SHA256SUMS: line for {lines[0].split('  ')[1]} removed (file kept)"


def forge_crlf_summary(d):
    sp = Path(d) / "summary.json"
    sp.write_bytes(sp.read_bytes().replace(b"\n", b"\r\n"))
    return "summary.json: LF replaced by CRLF"


def forge_frozen_law(d):
    zp = seed_zips(d)[0]
    Z = Zip(zp)
    n = next(x for x in Z.names() if x.startswith("e2/ERE/frozen_P"))
    fz = Z.get(n)
    law = next(x for x in fz["active_red"] if isinstance(x["lhs"], list) and x["lhs"][0] != "V")
    old = V.key(V.T(law["lhs"]), V.T(law["rhs"]))
    law["rhs"] = law["lhs"][0] if law["lhs"][0] != law["rhs"] else law["lhs"][1]
    law["rhs_size"] = V.size(V.T(law["rhs"]))
    Z.put(n, fz)
    Z.save()
    return (f"{zp.name}:{n}: frozen law {old} altered to {V.key(V.T(law['lhs']), V.T(law['rhs']))}",
            f"seed={zp.stem.split('_')[1]}/ERE", None)


def forge_flipped_verdict(d):
    sp = Path(d) / "summary.json"
    S = json.loads(sp.read_bytes())
    h = S["hypotheses"]
    h["verdicts"]["H1"] = "SUPPORTED" if h["verdicts"]["H1"] != "SUPPORTED" else "NOT_SUPPORTED"
    h["verdicts_by_kind"]["INTEGRITY"]["H1"] = h["verdicts"]["H1"]
    sp.write_bytes(json.dumps(S, indent=1, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
    return f"summary.json: H1 verdict flipped to {h['verdicts']['H1']}"


# name: (forgery, re-hash, expected (check name, substring of the recorded mismatch or None))
FORGERIES = {
    "u_witness_step": (forge_u_witness_step, True, [("expansion_gate_u_witness_replay", None), ("base_gate_witness_replay", None)]),
    "delete_to_maintain_fabricated_witness": (forge_delete_to_maintain, True, [("revision_replay_witnesses", "p2_experience_witness")]),
    "contributing_law_deleted": (forge_contributing_law_deleted, True, [("revision_replay_witnesses", "contributes_on_removal")]),
    "summary_join_r_count": (forge_summary_join_r, True, [("runner_vs_recomputed:prospective", None)]),
    "eval_key_in_experience": (forge_eval_key_in_experience, True, [("runner_vs_recomputed:eval_set.experience_leakage", None)]),
    "sha256sums_coverage": (forge_sha256sums_coverage, False, [("sha256sums_lists_exactly_runner_files", None)]),
    "crlf_summary": (forge_crlf_summary, True, [("summary_no_cr", None)]),
    "frozen_law_altered": (forge_frozen_law, True, [("frozen_bytes_equal_reproduction", None)]),
    "flipped_verdict": (forge_flipped_verdict, True, [("runner_vs_recomputed:verdict.H1", None)]),
}


def run_verify(d, workers):
    r = subprocess.run([sys.executable, "-B", "-u", "-m", "fkc045.verify", str(d), "--workers", str(workers)],
                       cwd=str(REPO_ROOT), capture_output=True, text=True)
    rp = Path(d) / "verify_report.json"
    rep = json.loads(rp.read_bytes()) if rp.exists() else None
    return r.returncode, r.stdout.strip()[-400:], r.stderr.strip()[-800:], rep


def copy_clean(src, dst):
    dst.mkdir(parents=True)
    for p in Path(src).iterdir():
        if p.is_file() and p.name not in V.LATER_FILES:
            shutil.copy2(p, dst / p.name)


def expected_hit(mismatch, expected, location, event):
    reasons = [reason for check, reason in expected if mismatch["check"] == check]
    if not reasons or (location is not None and mismatch["location"] != location):
        return False
    evidence = mismatch.get("recomputed")
    if event is not None:
        evidence = next((reason for i, reason in evidence if i == event), None)
        if evidence is None:
            return False
    return any(reason is None or reason in json.dumps(evidence) for reason in reasons)


def strict_provenance_controls(work):
    names = ("PROTOCOL.json", "HYPOTHESES.json")
    cases = (
        ("empty_code_hashes", lambda m, rows: (dict(m, code_sha256={}), rows), "manifest_code_hash_coverage"),
        ("empty_lock", lambda m, rows: (m, []), "registration_lock_coverage"),
        ("incomplete_lock", lambda m, rows: (m, rows[:1]), "registration_lock_coverage"),
        ("unrecorded_lock_digest",
         lambda m, rows: (dict(m, registry_sha256={k: v for k, v in m["registry_sha256"].items() if k in names}), rows),
         "manifest_lock_digest"),
        ("nonliteral_mode", lambda m, rows: (dict(m, run_mode="CONFIRMATORY_TEST"), rows), "manifest_run_mode_confirmatory"),
        ("unrecorded_clean_fields", lambda m, rows: ({k: v for k, v in m.items() if k != "dirty_files"}, rows), "manifest_clean_tree"),
        ("wrong_revision", lambda m, rows: (dict(m, git_head="b" * 40), rows), "manifest_git_head_matches_revision"),
        ("dirty_tracked_tree", lambda m, rows: (m, rows), "live_tracked_tree_clean"),
        ("live_source_differs_from_head", lambda m, rows: (m, rows), "live_provenance_files_match_head_blobs"),
        ("frozen_verifier_not_pinned", lambda m, rows: (dict(m, code_sha256=dict(m["code_sha256"], **{"fkc044/verify.py": "0" * 64})), rows),
         "frozen_verifier_pin"),
    )
    with TemporaryDirectory(dir=work) as area:
        root = Path(area)
        reg = root / "registry"
        reg.mkdir()
        for name in names:
            (reg / name).write_bytes((V.REG_DIR / name).read_bytes())
        P = json.loads((reg / "PROTOCOL.json").read_bytes())
        m = {"registry_sha256": {n: V.sha_f(reg / n) for n in names}, "code_sha256": {
            n: V.sha_f(V.REPO_ROOT / n) for n in (
                *(f"protomind_core/{x}.py" for x in ("__init__", "__main__", "core", "sk_engine", "verifier")),
                "fkc044/run.py", "fkc044/registry/PROTOCOL.json", "fkc044/verify.py",
                *(f"fkc045/{x}.py" for x in ("__init__", "run", "verify", "anatomy")),
                "fkc045/diagnostics/equiv_digest.py")}}
        rows = [f"{m['registry_sha256'][n]}  {n}\n" for n in names]
        lock = reg / "REGISTRATION_SHA256SUMS"
        m.update(run_mode="CONFIRMATORY", code_or_registry_dirty=False, dirty_files=[], git_head="a" * 40,
                 seeds=P["seeds"]["confirmatory"], scale=P["scale"]["confirmatory"], studies=["E1", "E2", "E3"],
                 registration_locked=True, process_sec_total=0,
                 seed_process_limit_sec=P["execution"]["cpu_budget_ceiling_sec"] / len(P["seeds"]["confirmatory"]))
        archive = root / "results"
        archive.mkdir()
        for name in ["e1_fixture.zip", *(f"seed_{s}.zip" for s in m["seeds"])]:
            with zipfile.ZipFile(archive / name, "w"):
                pass
        (archive / "summary.json").write_bytes(b"{}\n")
        (archive / "SHA256SUMS").write_bytes("".join(f"{V.sha_f(p)}  {p.name}\n" for p in sorted(archive.iterdir())).encode())
        checks = {}
        with patch.object(V, "REG_DIR", reg):
            for label, forge, expected in (("complete_provenance", lambda m, rows: (m, rows), None), *cases):
                forged, lock_rows = forge(m, rows)
                lock.write_bytes("".join(lock_rows).encode())
                forged = dict(forged, registry_sha256=dict(forged["registry_sha256"]))
                if label != "unrecorded_lock_digest":
                    forged["registry_sha256"][lock.name] = V.sha_f(lock)

                def git_response(cmd, **_):
                    op = cmd[4]
                    if op == "rev-parse":
                        stdout = m["git_head"] + "\n"
                    elif op == "status":
                        stdout = " M fkc045/verify.py\n" if label == "dirty_tracked_tree" else ""
                    elif op == "ls-tree":
                        paths = sorted(set(m["code_sha256"]) | {f"fkc045/registry/{n}" for n in (*names, lock.name)})
                        stdout = "".join(f"100644 blob {'c' * 40}\t{p}\n" for p in paths)
                    elif op == "hash-object":
                        stdout = ("d" * 40 + "\n" if label == "live_source_differs_from_head" else "") \
                            + ("c" * 40 + "\n") * (len(cmd[7:]) - int(label == "live_source_differs_from_head"))
                    else:
                        raise AssertionError(op)
                    return SimpleNamespace(stdout=stdout, stderr="", returncode=0)

                rep = V.Report()
                with patch.object(V.subprocess, "run", side_effect=git_response):
                    V.verify_provenance(rep, P, archive, {}, forged, True, {}, archive / "verify_report.json")
                names_failed = sorted({x["check"] for x in rep.mismatches})
                checks[label] = {"expected_failure": expected, "detected": expected in names_failed if expected else not names_failed,
                                 "failed_checks": names_failed}
        return checks


def gate_coverage_controls():
    sampled = {"op": "crit_pair", "round": 1, "lhs": [1, [2, 3]], "rhs": 4, "class": "S"}
    unsampled = dict(sampled, lhs=[5, [2, 3]])
    balanced = dict(sampled, rhs=[6, [2, 3]])
    gate = {"witness_samples": [sampled, balanced], "experience_decisions": [sampled, unsampled],
            "counts_by_op": {"crit_pair": {"S": 3}, "erase_lift": {}},
            "balanced_short_by_op": {"crit_pair": 1, "erase_lift": 0}}

    def mismatches(record):
        rep = V.Report()
        V.check_experience_decision_coverage(rep, record, "cycle")
        return {(m["check"], m["location"]) for m in rep.mismatches}

    omitted = mismatches(dict(gate, experience_decisions=[sampled]))
    tests = {
        "complete_reducing_s_coverage": not mismatches(gate),
        "unsampled_reducing_s_omitted": omitted == {("reducing_s_ledger_coverage", "cycle/crit_pair")},
        "sampled_reducing_s_omitted": ("sampled_reducing_s_in_experience_decisions", "cycle/expansion/(1,(2,3))==4")
        in mismatches(dict(gate, experience_decisions=[unsampled])),
        "missing_balanced_short_counts": ("balanced_short_operator_coverage", "cycle")
        in mismatches({k: v for k, v in gate.items() if k != "balanced_short_by_op"}),
        "missing_balanced_short_operator": ("balanced_short_operator_coverage", "cycle")
        in mismatches(dict(gate, balanced_short_by_op={"crit_pair": 1})),
        "extra_balanced_short_operator": ("balanced_short_operator_coverage", "cycle")
        in mismatches(dict(gate, balanced_short_by_op=dict(gate["balanced_short_by_op"], unknown=0))),
    }
    for name, value in (("bool", True), ("negative", -1), ("fractional", 1.0), ("string", "1")):
        tests[f"invalid_balanced_short_count_{name}"] = ("balanced_short_count_valid", "cycle/crit_pair") in mismatches(
            dict(gate, balanced_short_by_op=dict(gate["balanced_short_by_op"], crit_pair=value)))
    return tests


def review_controls(work):
    P = json.loads((V.REG_DIR / "PROTOCOL.json").read_bytes())
    acc = V.acc_of(P)
    base = V.Pool([(V.T([1, 2]), 3)], [], set(), acc["rw_steps"])
    tests = {"false_none": not V.replay_gate_witness(V.T([1, 2]), 3, "NONE", None, base, [], acc)[0]}
    lhs, rhs = [1, [2, 3]], 4
    middle = [5, [2, 3]]
    ev = {"phase": "phase3_dormant_review", "action": "REACTIVATE_OBSERVED_SHORTCUT", "kind": "sr",
          "orig_lhs": lhs, "orig_rhs": rhs, "trigger_term": lhs, "dormant_rewritten": rhs, "active_rewritten": lhs}
    audit = {"input_sr": [[middle, rhs]], "input_bal": [[middle, lhs]], "input_dorm_sr": [[lhs, rhs]], "input_dorm_bal": [],
             "examined_keys_in": [], "output_sr_keys": [V.key(V.T(middle), rhs), V.key(V.T(lhs), rhs)],
             "output_bal_keys": [V.key(V.T(middle), V.T(lhs))], "output_dorm_sr_keys": [], "output_dorm_bal_keys": [],
             "deleted_keys": [], "decision_log": [ev], "action_counts": {ev["action"]: 1},
             "summary_counts": dict.fromkeys(("phase2_examined", "phase2_deferred_budget", "phase2_skipped_previously_examined"), 0)}
    ctx = {"acc": acc, "arm": V.arm_cfg(P, "COH18_NO_PHASE2"), "base": set(), "experience": None, "ldb": None,
           "teids": [], "hit_free": True, "max_cands": acc["max_cands"]}
    rr = V.replay_revision(audit, ctx)
    tests["short_phase3_shortcut"] = any(i == 0 and why == "p3_shortcut_not_costly_entailed" for i, why in rr["failures"])
    pool = V.Pool([(V.T(middle), rhs)], [(V.T(middle), V.T(lhs))], set(), acc["rw_steps"])
    tests["false_none_bounded_proof"] = not V.replay_gate_witness(V.T(lhs), rhs, "NONE", None, pool, [], acc)[0]
    tests["true_none"] = V.replay_gate_witness(V.T(lhs), 6, "NONE", None, pool, [], acc)[0]
    alt, alt2 = [6, [2, 3]], [7, [2, 3]]
    pool = V.Pool([(V.T(middle), rhs), (V.T(alt2), rhs)],
                  [(V.T(lhs), V.T(x)) for x in (middle, alt)] + [(V.T(alt), V.T(alt2))], set(), acc["rw_steps"])
    longer = {"kind": "L", "meeting_term": rhs, "right_steps": [],
              "left_steps": [{"rule_lhs": a, "rule_rhs": b, "path": [], "direction": "fwd", "to": b}
                             for a, b in ((lhs, alt), (alt, alt2), (alt2, rhs))]}
    tests["alternate_long_trace_cannot_disguise_short_decision"] = (
        pool.bounded_class(V.T(lhs), rhs, acc) == "S"
        and not V.replay_gate_witness(V.T(lhs), rhs, "L", longer, pool, [], acc)[0])
    cell = V.stat_cell([1, -2])
    tests["incorrect_stat_n"] = not V.cells_match(cell, dict(cell, n=3))
    wall_seed = {"seed": P["seeds"]["pilot"][0]}
    for study in ("e2", "e3"):
        wall_seed[study] = {arm: {"theory_wall_sec": i, "reproduced_theory_wall_sec": -i}
                            for i, arm in enumerate(P[study]["arms"])}
    wall = V.wall_reproduction(P, [wall_seed])
    tests["all_wall_pairs_reported"] = (len(wall) == 110 and all(len(rows) == 1 and not rows[0]["sign_agrees"]
                                                              for rows in wall.values()))
    tests["revision_alert_bound_to_event"] = not expected_hit(
        {"check": "revision_replay_witnesses", "location": "cycle", "recomputed": [[0, "p3_shortcut_not_costly_entailed"]]},
        [("revision_replay_witnesses", "p3_shortcut")], "cycle", 1)
    with TemporaryDirectory(dir=work) as tmp:
        root = Path(tmp)
        reg = root / "registry"
        reg.mkdir()
        for n in ("PROTOCOL.json", "HYPOTHESES.json"):
            (reg / n).write_bytes((V.REG_DIR / n).read_bytes())
        results = root / "results"
        results.mkdir()
        m = {"run_mode": "PILOT_NON_CONFIRMATORY", "seeds": P["seeds"]["confirmatory"],
             "scale": P["scale"]["confirmatory"], "studies": ["E2", "E3"], "registration_locked": True,
             "code_or_registry_dirty": False, "dirty_files": [], "process_sec_total": 0,
             "core_version": P["core_version_target"], "phase": P["phase"]}
        (results / "summary.json").write_bytes(json.dumps({"manifest": m, "seeds": []}).encode())
        with patch.object(V, "REG_DIR", reg), patch.object(V, "run_tasks", return_value=[]) as dispatch:
            _, report = V.run_verification(results, False)
        tests["unlocked_confirmatory_never_dispatched"] = (not dispatch.called and report["result"] == "FAIL"
                                                          and "registration_sums_present" in report["failed_check_names"])
        vv = report["recomputed_hypotheses"]["verdicts"]
        tests["unlocked_confirmatory_verdicts_withheld"] = (vv["H1"] == "NOT_SUPPORTED"
                                                          and all(v == "WITHHELD_H1_NOT_SUPPORTED" for k, v in vv.items() if k != "H1"))
        with patch.object(V, "verify_provenance", return_value={}), patch.object(V, "run_tasks", return_value=[]) as dispatch:
            _, report = V.run_verification(results, True)
        tests["summary_seed_mismatch_prevents_dispatch"] = (
            not dispatch.called and "summary_seed_entries" in report["failed_check_names"])

        p = P["seeds"]["pilot"][0]
        clean_pilot = dict(m, seeds=[p], studies=["E1"])
        (results / "summary.json").write_bytes(json.dumps({"manifest": clean_pilot, "seeds": []}).encode())
        with patch.object(V, "verify_provenance", return_value={}), patch.object(V, "run_tasks", return_value=[]):
            _, report = V.run_verification(results, False)
        tests["clean_postlock_pilot_h1_observation"] = report["recomputed_h1_observed"]["registration_locked_and_clean"] is True

        (results / "verify_report.json").write_bytes(b'{"result":"PASS"}')
        (results / "e1_fixture.zip").write_bytes(b"not a zip")
        (results / "SHA256SUMS").write_bytes("".join(
            f"{V.sha_f(results / name)}  {name}\n" for name in ("e1_fixture.zip", "summary.json")).encode())
        try:
            with patch.object(V, "REG_DIR", reg), patch.object(V, "run_tasks", return_value=[]) as dispatch:
                _, report = V.run_verification(results, False)
            tests["corrupt_zip_replaces_stale_pass_without_dispatch"] = (
                not dispatch.called and report["result"] == "FAIL"
                and json.loads((results / "verify_report.json").read_bytes())["result"] == "FAIL"
                and report["recomputed_hypotheses"]["verdicts"]["H1"] == "NOT_SUPPORTED")
        except zipfile.BadZipFile:
            tests["corrupt_zip_replaces_stale_pass_without_dispatch"] = False
    return tests


def main(argv=None):
    ap = argparse.ArgumentParser(description="FKC-045 forged-archive negative controls")
    ap.add_argument("clean_results_dir")
    ap.add_argument("work_dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    work = Path(a.work_dir)
    if work.exists() and any(work.iterdir()):
        print(f"work dir {work} is not empty", file=sys.stderr)
        return 2
    work.mkdir(parents=True, exist_ok=True)
    out = {"clean_results_dir": str(a.clean_results_dir), "controls": {}}
    names = [x for x in a.only.split(",") if x] or [*FORGERIES, "strict_provenance", "review", "gate_coverage"]
    if "strict_provenance" in names:
        out["strict_provenance"] = strict_provenance_controls(work)
        names.remove("strict_provenance")
    ok_all = all(c["detected"] for c in out.get("strict_provenance", {}).values())
    if "gate_coverage" in names:
        out["gate_coverage"] = gate_coverage_controls()
        ok_all = ok_all and all(out["gate_coverage"].values())
        names.remove("gate_coverage")
    if "review" in names:
        out["review"] = review_controls(work)
        ok_all = ok_all and all(out["review"].values())
        names.remove("review")
    clean = work / "clean"
    if names:
        copy_clean(a.clean_results_dir, clean)
        rc, so, se, rep = run_verify(clean, a.workers)
        out["clean"] = {"exit": rc, "stdout": so, "failed_checks": None if rep is None else rep["failed_check_names"]}
        ok_all = ok_all and rc == 0
        print(f"[clean] exit={rc} {so}", flush=True)
    for name in names:
        fn, rehash_it, expected = FORGERIES[name]
        d = work / name
        copy_clean(a.clean_results_dir, d)
        mutation = fn(d)
        if mutation is None:
            out["controls"][name] = {"applied": False, "detected": False}
            ok_all = False
            print(f"[{name}] NOT APPLICABLE to this archive", flush=True)
            continue
        desc, location, event = mutation if isinstance(mutation, tuple) else (mutation, None, None)
        if rehash_it:
            rehash(d)
        rc, so, se, rep = run_verify(d, a.workers)
        mism = (rep or {}).get("mismatches", [])
        hits = [m for m in mism if expected_hit(m, expected, location, event)]
        detected = rc != 0 and bool(hits)
        ok_all = ok_all and detected
        out["controls"][name] = {"applied": True, "forgery": desc, "exit": rc, "detected_by_expected_check": bool(hits),
                                 "expected": [c for c, _s in expected], "failed_checks": None if rep is None else rep["failed_check_names"],
                                 "first_expected_hit": hits[0] if hits else None, "stderr": se if rep is None else ""}
        print(f"[{name}] exit={rc} detected={detected} failed={None if rep is None else rep['failed_check_names'][:8]}", flush=True)
    out["all_ok"] = ok_all
    (work / "negative_controls_report.json").write_bytes(
        json.dumps(out, indent=1, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8") + b"\n")
    print(f"negative controls: {'ALL OK' if ok_all else 'FAILURES'}", flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
