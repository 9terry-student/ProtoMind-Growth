"""FKC-044 exploratory diagnosis of the FKC-043 delete/re-derive cycle (Core v1.7.0, unmodified).

Wraps ProtoMindCore.expand_equational_knowledge and revise_knowledge_state on the instance
(no Core code change) for the FKC-043 E4 ENDO_CARRY_REVISE configuration and classifies every
law that enters the revision input in each refresh cycle.

Usage: python -B -u fkc044/diagnostics/diag_churn_v170.py <seed> <out_json> [scale]
"""
import gzip
import json
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from protomind_core import core as C  # noqa: E402
from protomind_core.verifier import VerifyStatus  # noqa: E402
from fkc043.run import build_core_e4  # noqa: E402

BIDIR_SAMPLE_PER_CYCLE = 150


def _k(lw):
    return C.eq_key_str(lw["lhs"], lw["rhs"])


def _kp(pair):
    return C.eq_key_str(pair[0], pair[1])


def main():
    seed = int(sys.argv[1])
    out_path = Path(sys.argv[2])
    scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    reg4 = json.loads((REPO / "fkc043" / "registry" / "E4_CONTINUOUS_CYCLIC_DEVELOPMENT.json").read_text(encoding="utf-8"))
    ocfg = reg4["online_revision_config_for_auto_arm"]
    core = build_core_e4(seed, reg4, "ENDO_CARRY_REVISE", scale)

    orig_expand = core.expand_equational_knowledge
    orig_revise = core.revise_knowledge_state
    ctx = {}
    hist = {
        "ever_x": set(),
        "ever_deleted": {},
        "ever_modified_orig": {},
        "ever_del_fkc043": set(),
        "prev_active": set(),
        "prev_dormant": set(),
        "prev_modified_new": set(),
        "prev_base": set(),
    }
    cycles = []

    def expand_wrap(base_tier2a, base_tier2b, **kw):
        carried = [_k(lw) for lw in (core._online_carried_red + core._online_carried_bal)]
        t0 = time.perf_counter()
        out = orig_expand(base_tier2a, base_tier2b, **kw)
        ctx["exp"] = {
            "in_sr": list(base_tier2a),
            "in_eq": list(base_tier2b),
            "carried_keys": set(carried),
            "out": out,
            "wall": time.perf_counter() - t0,
        }
        return out

    def revise_wrap(raw_sr, raw_bal, base_keys=None, **kw):
        ex = ctx.pop("exp")
        out = ex["out"]
        base = {f"{a}=={b}" for a, b in (base_keys or ())}
        carried = ex["carried_keys"]
        x_laws = list(raw_sr) + list(raw_bal)
        x_keys = [_k(d) for d in x_laws]
        x_set = set(x_keys)
        in_keys = {_k(d) for d in (ex["in_sr"] + ex["in_eq"])}

        w_sr_exp = [(d["lhs"], d["rhs"]) for d in ex["in_sr"]]
        w_sr_rev = [
            (d["lhs"], d["rhs"])
            for d in sorted(ex["in_sr"], key=lambda d: C._revision_law_sort_key(d, set(base_keys or ())))
        ]
        w_bal = [(d["lhs"], d["rhs"]) for d in ex["in_eq"]]
        nf_exp = C._make_rw_nf(w_sr_exp) if w_sr_exp else None
        nf_rev = C._make_rw_nf(w_sr_rev) if w_sr_rev else None

        def join6(nf, l, r):
            if nf is None:
                return l == r
            return nf(l, 6) == nf(r, 6)

        cat = Counter()
        cat_join_exp = Counter()
        cat_join_rev = Counter()
        src_by_cat = {}
        modified_parent_by_cat = Counter()
        derived_new_items = []
        for d, k in zip(x_laws, x_keys):
            if k in carried:
                cat["carried"] += 1
                continue
            is_base = k in base
            if is_base:
                if k in hist["ever_deleted"]:
                    c = "base_reextracted_after_delete"
                elif k in hist["ever_modified_orig"]:
                    c = "base_reextracted_after_modify"
                elif k in hist["ever_x"]:
                    c = "base_return_other"
                else:
                    c = "base_first"
            else:
                if k in hist["prev_dormant"]:
                    c = "derived_while_dormant"
                elif k in hist["ever_deleted"]:
                    c = "rederived_after_delete__" + hist["ever_deleted"][k][1]
                elif k in hist["ever_modified_orig"]:
                    c = "rederived_after_modify_original"
                elif k in hist["ever_x"]:
                    c = "derived_return_other"
                else:
                    c = "derived_first"
                derived_new_items.append((c, d))
            cat[c] += 1
            if not is_base:
                if join6(nf_exp, d["lhs"], d["rhs"]):
                    cat_join_exp[c] += 1
                if join6(nf_rev, d["lhs"], d["rhs"]):
                    cat_join_rev[c] += 1
                src_by_cat.setdefault(c, Counter())[str(d.get("source", "?"))] += 1
                pk = {_kp(p) for p in d.get("parent_laws", ())}
                if pk & hist["prev_modified_new"]:
                    modified_parent_by_cat[c] += 1

        bidir = Counter()
        n_items = len(derived_new_items)
        if n_items:
            stride = max(1, n_items // BIDIR_SAMPLE_PER_CYCLE)
            for c, d in derived_new_items[::stride][:BIDIR_SAMPLE_PER_CYCLE]:
                res = C.check_equational_entailment(
                    d["lhs"], d["rhs"], w_sr_rev, w_bal,
                    max_nodes=int(ocfg["online_revision_phase2_max_nodes"]),
                    max_term_size=int(ocfg["online_revision_phase2_max_term_size"]),
                    fwd_rewrite_steps=int(ocfg["online_revision_rw_steps"]),
                    allow_expanding_steps=False,
                    enable_countermodel=False,
                )
                grp = "after_delete" if c.startswith("rederived_after_delete") else c
                bidir[f"{grp}|{res['status']}"] += 1

        dag = out.get("derivation_dag_all_proved", {})
        dag_join_exp = 0
        for ent in dag.values():
            if join6(nf_exp, ent["lhs"], ent["rhs"]):
                dag_join_exp += 1

        fkc043_counter = len(x_set & hist["ever_del_fkc043"])

        t0 = time.perf_counter()
        op_state, audit = orig_revise(raw_sr, raw_bal, base_keys=base_keys, **kw)
        rev_wall = time.perf_counter() - t0

        acts = {}
        mod_new = set()
        for ev in audit["decision_log"]:
            ok = C.eq_key_str(ev["orig_lhs"], ev["orig_rhs"])
            acts[ok] = ev["action"]
            if ev["action"].startswith("MODIFY_"):
                mod_new.add(C.eq_key_str(ev["new_lhs"], ev["new_rhs"]))
        deleted = set(audit["deleted_keys"])
        fate_by_cat = {}
        for (c, d) in derived_new_items:
            k = _k(d)
            a = acts.get(k, "MAINTAIN_UNTOUCHED")
            fate_by_cat.setdefault(c, Counter())[a] += 1
        for d, k in zip(x_laws, x_keys):
            if k in carried or k not in base:
                continue
            if k in hist["ever_deleted"]:
                c = "base_reextracted_after_delete"
            elif k in hist["ever_modified_orig"]:
                c = "base_reextracted_after_modify"
            elif k in hist["ever_x"]:
                c = "base_return_other"
            else:
                c = "base_first"
            fate_by_cat.setdefault(c, Counter())[acts.get(k, "MAINTAIN_UNTOUCHED")] += 1
        carried_fate = Counter(acts.get(k, "MAINTAIN_UNTOUCHED") for k in x_keys if k in carried)

        period = int(core.completed_periods) + 1
        cycles.append({
            "period": period,
            "n_base": len(base),
            "n_carried_in": len(carried),
            "n_expansion_input": len(in_keys),
            "n_revision_input": len(x_set),
            "n_dormant_in": len(hist["prev_dormant"]),
            "categories": dict(cat),
            "join6_expansion_order_by_cat": dict(cat_join_exp),
            "join6_revision_order_by_cat": dict(cat_join_rev),
            "source_by_cat": {c: dict(v) for c, v in src_by_cat.items()},
            "modified_parent_by_cat": dict(modified_parent_by_cat),
            "bidir_sample_status": dict(bidir),
            "fate_by_cat": {c: dict(v) for c, v in fate_by_cat.items()},
            "carried_fate": dict(carried_fate),
            "expansion_proved_all": len(dag),
            "expansion_proved_join6_from_input": int(dag_join_exp),
            "expansion_status_5key": out.get("status_5key"),
            "expansion_vops": int(out["cost_ledger"]["verifier_db_ops_total"]),
            "expansion_wall": round(ex["wall"], 3),
            "revision_vops": int(audit["cost_ledger"]["verifier_db_ops_total"]),
            "revision_wall": round(rev_wall, 3),
            "revision_summary": audit["summary_counts"],
            "revision_actions": audit["action_counts"],
            "fkc043_rederived_counter": int(fkc043_counter),
            "n_active_out": len(op_state["active_reducing"]) + len(op_state["active_balanced"]),
            "n_dormant_out": len(op_state["dormant_reducing"]) + len(op_state["dormant_balanced"]),
            "n_deleted": len(deleted),
            "n_modified": len(mod_new),
        })
        print(json.dumps({"seed": seed, "period": period, "cat": dict(cat), "fkc043": fkc043_counter,
                          "active_out": cycles[-1]["n_active_out"]}), flush=True)

        hist["ever_x"].update(x_set)
        for k in deleted:
            hist["ever_deleted"][k] = (period, acts.get(k, "?"))
        for k, a in acts.items():
            if a.startswith("MODIFY_"):
                hist["ever_modified_orig"].setdefault(k, period)
        hist["ever_del_fkc043"].update(deleted)
        hist["prev_active"] = {_k(d) for d in (op_state["active_reducing"] + op_state["active_balanced"])}
        hist["prev_dormant"] = {_k(d) for d in (op_state["dormant_reducing"] + op_state["dormant_balanced"])}
        hist["prev_modified_new"] = mod_new
        hist["prev_base"] = base
        return op_state, audit

    core.expand_equational_knowledge = expand_wrap
    core.revise_knowledge_state = revise_wrap
    t_all = time.perf_counter()
    core.run_all_periods()
    res = {
        "seed": seed,
        "scale": scale,
        "core_version": C.__dict__.get("__version__", None),
        "discovered_unique": len(core.discovered),
        "wall_sec": round(time.perf_counter() - t_all, 2),
        "cycles": cycles,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        json.dump(res, fh, sort_keys=True)
    print("DONE", seed, res["wall_sec"], flush=True)


if __name__ == "__main__":
    main()
