"""FKC-045 registered descriptive loss anatomy (PROTOCOL.json loss_anatomy). EVALUATOR_ONLY.

Reads only the result archives written by fkc045/run.py; nothing it computes reaches any Core.

python -B -u -m fkc045.anatomy <results_dir>
Writes <results_dir>/loss_anatomy.json.
"""
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from protomind_core import core as C  # noqa: E402
from protomind_core.core import GATE_NOT_MATERIALISED, AccessibilityGate, eq_key_str  # noqa: E402
from protomind_core.verifier import dumps_strict_json  # noqa: E402
from fkc044 import run as R44  # noqa: E402

PROTO = json.loads((REPO / "fkc045" / "registry" / "PROTOCOL.json").read_text(encoding="utf-8"))
LA = PROTO["loss_anatomy"]
JOIN = ("MEMBER", "J")


def _at(t, path):
    for b in path:
        t = t[int(b)]
    return t


def _put(t, path, new):
    if not path:
        return new
    b = int(path[0])
    return [_put(t[0], path[1:], new), t[1]] if b == 0 else [t[0], _put(t[1], path[1:], new)]


def _match(p, t, env):
    if type(p) is int:
        return p == t
    if p[0] == "V":
        if p[1] in env:
            return env[p[1]] == t
        env[p[1]] = t
        return True
    return type(t) is list and t[0] != "V" and _match(p[0], t[0], env) and _match(p[1], t[1], env)


def _subst(p, env):
    if type(p) is int:
        return p
    if p[0] == "V":
        return env[p[1]]
    return [_subst(p[0], env), _subst(p[1], env)]


def _psize(t):
    return 1 if type(t) is int or t[0] == "V" else _psize(t[0]) + _psize(t[1])


def replay_entailment(lhs, rhs, res, rules_red, rules_bal):
    """Independent replay of an ENTAILED_VERIFIED trace; reducing rules only forward."""
    rules = list(rules_red) + list(rules_bal)
    n_red = len(rules_red)
    ends = []
    used_bal = False
    for start, steps in ((lhs, res["left_steps"]), (rhs, res["right_steps"])):
        cur = start
        for st in steps:
            rid = int(st["rule_idx"])
            rl, rr = rules[rid]
            if st["direction"] == "bwd":
                if rid < n_red:
                    return None
                rl, rr = rr, rl
            if rid >= n_red:
                used_bal = True
            env = {}
            if not _match(rl, _at(cur, st["path"]), env):
                return None
            cur = _put(cur, st["path"], _subst(rr, env))
            if cur != st["to"]:
                return None
        ends.append(cur)
    if ends[0] != ends[1] or ends[0] != res["meeting_term"]:
        return None
    return {"steps": len(res["left_steps"]) + len(res["right_steps"]), "uses_balanced": used_bal}


def _ev2(t, cmap, asg, tbl):
    if type(t) is int:
        return cmap[t]
    if t[0] == "V":
        return asg[t[1]]
    return tbl[(_ev2(t[0], cmap, asg, tbl) << 1) | _ev2(t[1], cmap, asg, tbl)]


def _vars(t, out):
    if type(t) is int:
        return out
    if t[0] == "V":
        out.add(t[1])
        return out
    _vars(t[0], out)
    _vars(t[1], out)
    return out


def check_countermodel(lhs, rhs, cm, laws):
    """Independent check: every law holds in the 2-element magma and the ground relation fails."""
    tbl = [int(x) for x in cm["table"]]
    cmap = {int(k): int(v) for k, v in cm["const_map"].items()}
    try:
        for l, r in laws:
            vs = sorted(_vars(l, set()) | _vars(r, set()))
            for mask in range(1 << len(vs)):
                asg = {v: (mask >> i) & 1 for i, v in enumerate(vs)}
                if _ev2(l, cmap, asg, tbl) != _ev2(r, cmap, asg, tbl):
                    return False
        return _ev2(lhs, cmap, {}, tbl) != _ev2(rhs, cmap, {}, tbl)
    except KeyError:
        return False


class SeedArchive:
    def __init__(self, zpath):
        self.z = zipfile.ZipFile(zpath)
        self.names = set(self.z.namelist())

    def j(self, name):
        return json.loads(self.z.read(name))

    def audits(self, arm, kind, until):
        out = []
        for p in range(1, until + 1):
            n = f"e2/{arm}/P{p:02d}_{kind}.json"
            if n in self.names:
                out.append((p, self.j(n)))
        return out


def law_fates(sa, arm, freeze, frozen):
    """Last recorded event at or before the freeze for every law key of the arm (archive only)."""
    last = {}
    ever_input = set()

    def _note(k, ev):
        if k not in last or ev[:2] > last[k][:2]:
            last[k] = ev

    for p, cy in sa.audits(arm, "cycle", freeze):
        ever_input |= set(cy["revision_input_keys"])
        for b in cy["base_gate"]:
            if b["class"] in GATE_NOT_MATERIALISED:
                _note(eq_key_str(b["lhs"], b["rhs"]), (p, 0, f"base_gate_withheld:{b['class']}"))
    for p, aud in sa.audits(arm, "revision", freeze):
        for n, ev in enumerate(aud["decision_log"]):
            _note(eq_key_str(ev["orig_lhs"], ev["orig_rhs"]), (p, 1 + n, f"revision:{ev['action']}"))
    dormant = {eq_key_str(lw["lhs"], lw["rhs"]) for lw in frozen["dormant_red"] + frozen["dormant_bal"]}

    def fate(k):
        if k in dormant:
            return "dormant_at_freeze"
        if k in last:
            return last[k][2]
        return "in_revision_input_no_decision" if k in ever_input else "not_in_revision_input"
    return fate


def experience_justified(sa, freeze):
    keys = set()
    for _p, cy in sa.audits("ERE", "cycle", freeze):
        for b in cy["base_gate"]:
            if b["class"] == "U":
                keys.add(eq_key_str(b["lhs"], b["rhs"]))
        for g in cy["expansion"]["gate"]["experience_decisions"]:
            if g["class"] == "U":
                keys.add(eq_key_str(g["lhs"], g["rhs"]))
    for _p, aud in sa.audits("ERE", "revision", freeze):
        for ev in aud["decision_log"]:
            if ev["action"] in ("MAINTAIN_EXECUTABLE_EXPERIENCE", "REACTIVATE_EXECUTABLE_EXPERIENCE"):
                keys.add(eq_key_str(ev["orig_lhs"], ev["orig_rhs"]))
    return keys


def witness_rules(entry):
    if entry["class"] == "MEMBER":
        return [entry["key"]]
    w = entry["witness"]
    return sorted({eq_key_str(s["rule_lhs"], s["rule_rhs"]) for s in w["left_trace"] + w["right_trace"]})


def acc_steps(entry):
    w = entry["witness"]
    if entry["class"] in ("S", "L"):
        return len(w["left_steps"]) + len(w["right_steps"])
    if entry["class"] in ("J", "EQ"):
        return len(w["left_trace"]) + len(w["right_trace"])
    return 0


def anatomy_seed(zpath, acc):
    sa = SeedArchive(zpath)
    inp = sa.j("e2/prospective_inputs.json")
    freeze = int(inp["freeze_period"])
    old_rep = {int(k): v for k, v in inp["old_rep"].items()}
    new_rep = {int(k): v for k, v in inp["new_rep"].items()}
    _o, all_new, _m, _oo = R44.classify_new_ground(inp["old_edges"], old_rep, inp["new_edges"], new_rep,
                                                  inp["new_teids"], int(inp["max_pat_size"]))
    if sorted(all_new) != list(inp["eval_keys"]):
        raise RuntimeError(f"{zpath}: evaluation set does not rebuild from prospective_inputs")
    items = {k: all_new[k]["pair"] for k in all_new}
    arms = (LA["comparator"],) + tuple(LA["references"])
    frozen = {a: sa.j(f"e2/{a}/frozen_P{freeze:02d}.json") for a in arms}
    pros = {a: sa.j(f"e2/{a}/prospective.json") for a in arms}
    jr = {a: {e["key"]: e for e in pros[a]["join_r_explained"]} for a in arms}
    accx = {a: {e["key"]: e for e in pros[a]["acc_explained"]} for a in arms}
    ext = LA["extended_budget"]
    cmp_ = LA["comparator"]
    x_red = {eq_key_str(lw["lhs"], lw["rhs"]): lw for lw in frozen[cmp_]["active_red"]}
    out = {"seed": int(sa.j("seed_result.json")["seed"]), "freeze_period": freeze, "n_eval": len(items), "vs_comparator": {}}
    for y in LA["references"]:
        fy = frozen[y]
        y_red_pairs = [(lw["lhs"], lw["rhs"]) for lw in fy["active_red"]]
        y_bal_pairs = [(lw["lhs"], lw["rhs"]) for lw in fy["active_bal"]]
        y_keys = {eq_key_str(l, r) for l, r in y_red_pairs + y_bal_pairs}
        g_all = AccessibilityGate(fy["active_red"], fy["active_bal"], **acc)
        lost = sorted(k for k in jr[cmp_] if k not in jr[y])
        gained = sorted(k for k in jr[y] if k not in jr[cmp_])
        fate = law_fates(sa, y, freeze, fy)
        cls_lost = Counter()
        steps_hist = Counter()
        restored = 0
        missing_all = set()
        rows = []
        for k in lost:
            e = accx[y].get(k)
            c = e["class"] if e else "NONE"
            cls_lost[c] += 1
            if e:
                steps_hist[str(acc_steps(e))] += 1
            miss = [r for r in witness_rules(jr[cmp_][k]) if r not in y_keys]
            missing_all.update(miss)
            add = [x_red[r] for r in miss if r in x_red]
            l, r = items[k]
            c_aug, _ = AccessibilityGate(fy["active_red"] + add, [], **acc).classify(l, r)
            restored += int(c_aug in JOIN)
            rows.append({"key": k, "class": c, "missing": miss, "restored_by_missing": c_aug in JOIN})
        miss_fate = Counter()
        miss_cls = Counter()
        for r in sorted(missing_all):
            miss_fate[fate(r)] += 1
            lw = x_red.get(r)
            if lw is None:
                miss_cls["not_reducing_in_comparator"] += 1
                continue
            miss_cls[g_all.classify(lw["lhs"], lw["rhs"])[0]] += 1
        none_res = Counter()
        none_steps = Counter()
        replay_fail = 0
        cm_fail = 0
        idx = C.build_entailment_index(y_red_pairs, y_bal_pairs, allow_expanding_steps=False)
        for row in rows:
            if row["class"] != "NONE":
                continue
            l, r = items[row["key"]]
            res = C.check_equational_entailment(
                l, r, y_red_pairs, y_bal_pairs, max_nodes=int(ext["max_nodes"]), max_term_size=int(ext["max_term_size"]),
                fwd_rewrite_steps=int(ext["fwd_rewrite_steps"]), allow_expanding_steps=False, enable_countermodel=False,
                index=idx)
            if res["status"] == "ENTAILED_VERIFIED":
                rp = replay_entailment(l, r, res, y_red_pairs, y_bal_pairs)
                if rp is None:
                    replay_fail += 1
                    row["extended"] = "REPLAY_FAILED"
                    continue
                none_res["ENTAILED_EXTENDED_BUDGET"] += 1
                none_steps[str(rp["steps"])] += 1
                row["extended"] = "ENTAILED_EXTENDED_BUDGET"
                row["extended_steps"] = rp["steps"]
                row["extended_uses_balanced"] = rp["uses_balanced"]
                continue
            cm = C._find_finite_magma_2_countermodel(l, r, y_red_pairs + y_bal_pairs, max_bt=int(LA["countermodel"]["max_bt"]),
                                                     max_vars=int(LA["countermodel"]["max_vars"]))
            if cm is not None:
                if check_countermodel(l, r, cm, y_red_pairs + y_bal_pairs):
                    none_res["NOT_ENTAILED_BY_FROZEN_LAWS"] += 1
                    row["extended"] = "NOT_ENTAILED_BY_FROZEN_LAWS"
                else:
                    cm_fail += 1
                    row["extended"] = "COUNTERMODEL_CHECK_FAILED"
                continue
            none_res["UNRESOLVED_WITHIN_BUDGET"] += 1
            row["extended"] = "UNRESOLVED_WITHIN_BUDGET"
        out["vs_comparator"][y] = {
            "lost_join_r": len(lost),
            "gained_join_r": len(gained),
            "lost_class_in_reference": dict(sorted(cls_lost.items())),
            "lost_accessible_witness_steps_hist": dict(sorted(steps_hist.items(), key=lambda kv: int(kv[0]))),
            "lost_restored_by_comparator_missing_laws": int(restored),
            "missing_laws": len(missing_all),
            "missing_law_fate_in_reference": dict(sorted(miss_fate.items())),
            "missing_law_class_in_reference": dict(sorted(miss_cls.items())),
            "lost_none_extended": dict(sorted(none_res.items())),
            "lost_none_extended_steps_hist": dict(sorted(none_steps.items(), key=lambda kv: int(kv[0]))),
            "replay_failures": int(replay_fail),
            "countermodel_check_failures": int(cm_fail),
            "representative": rows[:int(LA["representative_per_seed"])],
        }
    ex_keys = experience_justified(sa, freeze)
    gain = sorted(k for k in jr["ERE"] if k not in jr["COH18"])
    uses = sum(1 for k in gain if set(witness_rules(jr["ERE"][k])) & ex_keys)
    out["ere_vs_coh18"] = {
        "gained_join_r": len(gain),
        "lost_join_r": sum(1 for k in jr["COH18"] if k not in jr["ERE"]),
        "gained_witness_uses_experience_justified_law": int(uses),
        "experience_justified_keys_at_or_before_freeze": len(ex_keys),
    }
    return out


def _sum_dicts(ds):
    tot = Counter()
    for d in ds:
        for k, v in d.items():
            tot[k] += int(v)
    return dict(sorted(tot.items()))


def main():
    rdir = Path(sys.argv[1]).resolve()
    summ = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
    seeds = [int(s) for s in summ["manifest"]["seeds"]]
    acc = R44.acc_params(PROTO)
    per_seed = []
    for s in seeds:
        per_seed.append(anatomy_seed(rdir / f"seed_{s}.zip", acc))
        print(f"[anatomy] seed={s} done", flush=True)
    agg = {}
    for y in LA["references"]:
        rows = [r["vs_comparator"][y] for r in per_seed]
        agg[y] = {
            "lost_join_r": sum(r["lost_join_r"] for r in rows),
            "gained_join_r": sum(r["gained_join_r"] for r in rows),
            "lost_class_in_reference": _sum_dicts(r["lost_class_in_reference"] for r in rows),
            "lost_restored_by_comparator_missing_laws": sum(r["lost_restored_by_comparator_missing_laws"] for r in rows),
            "missing_law_fate_in_reference": _sum_dicts(r["missing_law_fate_in_reference"] for r in rows),
            "missing_law_class_in_reference": _sum_dicts(r["missing_law_class_in_reference"] for r in rows),
            "lost_none_extended": _sum_dicts(r["lost_none_extended"] for r in rows),
            "replay_failures": sum(r["replay_failures"] for r in rows),
            "countermodel_check_failures": sum(r["countermodel_check_failures"] for r in rows),
        }
    agg["ere_vs_coh18"] = _sum_dicts(r["ere_vs_coh18"] for r in per_seed)
    res = {"run_mode": summ["manifest"]["run_mode"], "summary_sha256": R44.sha256_file(rdir / "summary.json"),
           "registration": {k: v for k, v in LA.items() if k != "definitions"}, "aggregate": agg, "seeds": per_seed}
    (rdir / "loss_anatomy.json").write_bytes(dumps_strict_json(res, indent=1, sort_keys=True).encode("utf-8"))
    print(json.dumps(agg, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
