"""Phase F: structure preservation and trajectory transplants on struct_quads.

python scripts/struct_analysis.py <stage4 run dir> <out_json>
For each condition and K: per-role accuracy; for transplants (donor role X), how often the receiver's prediction
equals the donor's answer versus its own answer, against the coincidence rate under the receiver's own trajectory;
A-vs-D functional consistency (same value after the first reduction).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exp2.analysis import load_run, mcnemar_exact  # noqa: E402
from exp2.run import load_rows  # noqa: E402


def rate(xs):
    """Mean of booleans; None when undefined (no rows)."""
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def same(p, q):
    return p is not None and p == q


def main():
    res = load_run(sys.argv[1])
    data = load_rows(ROOT / "data", "struct_quads")
    meta = {d["example_id"]: d for d in data}
    ans = {(d["quad_id"], d["quad_role"]): d["final_answer"] for d in data}
    out = {}
    for (cid, split), v in res.items():
        if split != "struct_quads":
            continue
        donor = cid.split("_tr")[1] if "_tr" in cid else None
        rows = v["rows"]
        for K in sorted({r["K"] for r in rows}):
            rk = [r for r in rows if r["K"] == K]
            by = {(meta[r["example_id"]]["quad_id"], meta[r["example_id"]]["quad_role"]): r for r in rk}
            entry = {"acc_by_role": {}}
            for role in "ABCD":
                rr = [r for (q, ro), r in by.items() if ro == role]
                entry["acc_by_role"][role] = sum(r["correct"] for r in rr) / max(len(rr), 1)
            # A vs D: equal true answers by construction; does the model give the same prediction?
            qs = sorted({q for q, _ in by})
            entry["A_D_same_pred"] = rate(same(by[(q, "A")]["pred"], by[(q, "D")]["pred"]) for q in qs)
            entry["A_D_both_correct"] = sum(by[(q, "A")]["correct"] and by[(q, "D")]["correct"] for q in qs) / len(qs)
            if donor:
                d = {}
                for role in "ABCD":
                    if role == donor:
                        continue
                    recv = [(q, by[(q, role)]) for q in qs]
                    diff_ans = [(q, r) for q, r in recv if ans[(q, donor)] != ans[(q, role)]]
                    d[role] = {"n_answers_differ": len(diff_ans),
                               "pred_eq_donor_answer": rate(r["pred"] == ans[(q, donor)] for q, r in diff_ans),
                               "pred_eq_own_answer": rate(r["pred"] == ans[(q, role)] for q, r in diff_ans)}
                entry["transplant_from_" + donor] = d
            out.setdefault(cid, {})[str(K)] = entry
    # coincidence baseline and paired influence: transplant vs the receiver's own trajectory
    for own, tr in (("Q_VF", "Q_VF_trA"), ("Q_VF", "Q_VF_trB"), ("Q_greedy", "Q_greedy_trA")):
        if own not in out or tr not in out:
            continue
        donor = tr.split("_tr")[1]
        own_rows, tr_rows = res[(own, "struct_quads")]["rows"], res[(tr, "struct_quads")]["rows"]
        for K in out[tr]:
            o = {r["example_id"]: r for r in own_rows if r["K"] == int(K)}
            t = {r["example_id"]: r for r in tr_rows if r["K"] == int(K)}
            infl = {}
            for role in "ABCD":
                if role == donor:
                    continue
                ids = [e for e in t if meta[e]["quad_role"] == role
                       and ans[(meta[e]["quad_id"], donor)] != meta[e]["final_answer"]]
                da = lambda e: ans[(meta[e]["quad_id"], donor)]
                hit_t = [t[e]["pred"] == da(e) for e in ids]
                hit_o = [o[e]["pred"] == da(e) for e in ids]
                b = sum(x and not y for x, y in zip(hit_t, hit_o))
                c = sum(y and not x for x, y in zip(hit_t, hit_o))
                infl[role] = {"n": len(ids), "donor_answer_rate_transplant": rate(hit_t),
                              "donor_answer_rate_own_trajectory": rate(hit_o),
                              "pred_changed_vs_own": rate(not same(t[e]["pred"], o[e]["pred"]) for e in ids),
                              "p_mcnemar": mcnemar_exact(b, c) if ids else None}
            out[tr][K]["influence_vs_own"] = infl
    Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1), encoding="utf-8")
    for cid in out:
        ks = list(out[cid])
        k = ks[len(ks) // 2]
        print(cid, k, json.dumps(out[cid][k])[:400])


if __name__ == "__main__":
    main()
