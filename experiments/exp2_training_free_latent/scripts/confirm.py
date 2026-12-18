"""Preregistered confirmatory statistics (RESEARCH_PLAN section 7) for stage3.

python scripts/confirm.py <stage3_run_dir> <out_json>
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exp2.analysis import acc_ci, breakdown, by_K, compare, holm, load_run  # noqa: E402
from exp2.run import load_rows  # noqa: E402


def main():
    run_dir, out = sys.argv[1], Path(sys.argv[2])
    sel = json.loads((ROOT / "configs" / "selection.json").read_text(encoding="utf-8"))
    res = load_run(run_dir)
    R = lambda cid, split="test": res[(cid, split)]["rows"]
    K = sel["vf"]["K"]
    fam = {
        "P1_VF_vs_K0": compare(R("VF"), K, R("VF"), 0),
        "P2a_VF_vs_A6": compare(R("VF"), K, R("A6"), K),
        "P2b_VF_vs_A7": compare(R("VF"), K, R("A7_random"), K),
        "P2c_VF_vs_A8": compare(R("VF"), K, R("A8_static_VF"), K),
        "P2d_VF_vs_A9": compare(R("VF"), K, R("A9_shuffle_VF"), K),
        "P3_VF_vs_VOC": compare(R("VF"), K, R("VOC"), sel["voc"]["K"]),
        "P5_VF_vs_P5": compare(R("VF"), K, R("P5"), sel["p5"]["K"]),
    }
    if ("P4_raw", "test") in res:
        fam["P4_VF_vs_raw"] = compare(R("VF"), K, R("P4_raw"), K)
    adj = holm({k: v["p_mcnemar"] for k, v in fam.items()})
    for k in fam:
        fam[k]["p_holm"] = adj[k]
        fam[k]["verdict"] = ("supported" if adj[k] < 0.05 and fam[k]["diff"] > 0 else
                             "opposite_direction" if adj[k] < 0.05 else "insufficient_evidence")
    h6 = all(fam[k]["verdict"] == "supported" for k in ("P2a_VF_vs_A6", "P2b_VF_vs_A7", "P2c_VF_vs_A8", "P2d_VF_vs_A9"))
    result = {"selection": sel, "K": K, "family": fam,
              "H1": fam["P1_VF_vs_K0"]["verdict"], "H6_all_controls_beaten": h6}
    # failure check 3: does the answer depend on the latent content? identical-prediction rate vs controls
    vf = by_K(R("VF"), K)
    agree = {}
    for c, kk in (("VF", 0), ("A6", K), ("A7_random", K), ("A8_static_VF", K), ("A9_shuffle_VF", K)):
        o = by_K(R(c), kk)
        agree[f"{c}@{kk}"] = sum(vf[e]["pred"] == o[e]["pred"] for e in vf) / len(vf)
    result["prediction_agreement_with_VF"] = agree
    # replication and generalization (exploratory, unadjusted)
    rep = {}
    for split in ["test_s17", "test_s123", "gen_unseen_values", "gen_unseen_structure", "gen_unseen_opcomp",
                  "gen_deeper", "gen_negative", "single_token"]:
        if ("VF", split) not in res:
            continue
        r = {"VF_vs_K0": compare(R("VF", split), K, R("VF", split), 0)}
        for c in ("A6", "A7_random", "A8_static_VF", "A9_shuffle_VF"):
            r[f"VF_vs_{c}"] = compare(R("VF", split), K, R(c, split), K)
        r["acc"] = {c: acc_ci(R(c, split), K)[0] for c in ("VF", "A6", "A7_random", "A8_static_VF", "A9_shuffle_VF")}
        r["acc_K0"] = acc_ci(R("VF", split), 0)[0]
        if ("A3_cot_concise", split) in res:
            r["acc_A3_cot_concise"] = acc_ci(R("A3_cot_concise", split), 384)[0]
        rep[split] = r
    result["replication_generalization"] = rep
    # breakdowns and diagnostic subsets on the main test split
    data = load_rows(ROOT / "data", "test")
    bd = {}
    for key in ("operator_count", "dependency_depth", "shape", "multi_token_answer", "n_ready_ops_initial"):
        bd[key] = {c: breakdown(R(c), kk, data, key) for c, kk in (("VF", K), ("VF", 0), ("A6", K),
                                                                   ("A3_cot_concise", 384), ("A5_greedy", K))}
    meta = {d["example_id"]: d for d in data}
    ops = {}
    for op in "+-*/":
        ids = {e for e, d in meta.items() if op in d["operator_types"]}
        ops[op] = {c: sum(r["correct"] for r in by_K(R(c), kk).values() if r["example_id"] in ids) / len(ids)
                   for c, kk in (("VF", K), ("VF", 0), ("A6", K), ("A3_cot_concise", 384))}
    bd["operator_present"] = ops
    k0 = by_K(R("VF"), 0)
    cot = by_K(R("A3_cot_concise"), 384)
    subsets = {
        "cot_solved_direct_failed": {e for e in meta if cot[e]["correct"] and not k0[e]["correct"]},
        "direct_solved": {e for e in meta if k0[e]["correct"]},
        "multi_dependent (depth>=3)": {e for e, d in meta.items() if d["dependency_depth"] >= 3},
        "independent_subexpressions (ready ops>=2)": {e for e, d in meta.items() if d["n_ready_ops_initial"] >= 2},
        "multi_token_answer": {e for e, d in meta.items() if d["multi_token_answer"]},
    }
    sub = {}
    for name, ids in subsets.items():
        sub[name] = {"n": len(ids)}
        for c, kk in (("VF", K), ("VF", 0), ("A6", K), ("A9_shuffle_VF", K), ("A3_cot_concise", 384)):
            rows = by_K(R(c), kk)
            sub[name][f"{c}@{kk}"] = sum(rows[e]["correct"] for e in ids) / max(len(ids), 1)
    result["breakdowns"] = bd
    result["subsets"] = sub
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: {kk: (round(v[kk], 4) if isinstance(v[kk], float) else v[kk])
                          for kk in ("acc_a", "acc_b", "diff", "p_holm", "verdict")} for k, v in fam.items()}, indent=1))
    print("H1:", result["H1"], " H6:", h6)


if __name__ == "__main__":
    main()
