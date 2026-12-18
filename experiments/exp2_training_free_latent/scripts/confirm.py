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
    if sel["p5"]["role"] == "intermediate":  # H4 oriented as intermediate/distributed minus final layer
        p5 = compare(R("P5"), sel["p5"]["K"], R("VF"), K)
    else:
        p5 = compare(R("VF"), K, R("P5"), sel["p5"]["K"])
    fam = {
        "P1_VF_vs_K0": compare(R("VF"), K, R("VF"), 0),
        "P2a_VF_vs_A6": compare(R("VF"), K, R("A6"), K),
        "P2b_VF_vs_A7": compare(R("VF"), K, R("A7_random"), K),
        "P2c_VF_vs_A8": compare(R("VF"), K, R("A8_static_VF"), K),
        "P2d_VF_vs_A9": compare(R("VF"), K, R("A9_shuffle_VF"), K),
        "P3_VF_vs_VOC": compare(R("VF"), K, R("VOC"), sel["voc"]["K"]),
        "P5_intermediate_minus_final": p5,
    }
    if "p4_raw" in sel:  # registered by the selection; a missing result must fail, not shrink the family
        fam["P4_VF_vs_raw"] = compare(R("VF"), K, R("P4_raw"), K)
    n_expected = 7 + ("p4_raw" in sel)
    assert len(fam) == n_expected and all(v["n"] == 1000 for v in fam.values()), {k: v["n"] for k, v in fam.items()}
    adj = holm({k: v["p_mcnemar"] for k, v in fam.items()})
    for k in fam:
        f = fam[k]
        f["p_holm"] = adj[k]
        sig = adj[k] < 0.05 and (f["ci95"][0] > 0 or f["ci95"][1] < 0)
        f["verdict"] = ("supported" if sig and f["diff"] > 0 else
                        "opposite_direction" if sig else "insufficient_evidence")
    h6 = all(fam[k]["verdict"] == "supported" for k in ("P2a_VF_vs_A6", "P2b_VF_vs_A7", "P2c_VF_vs_A8", "P2d_VF_vs_A9"))
    result = {"selection": sel, "K": K, "family": fam,
              "H1": fam["P1_VF_vs_K0"]["verdict"], "H6_all_controls_beaten": h6}
    # failure check 3: does the answer depend on the latent content? identical parsed predictions vs controls
    vf = by_K(R("VF"), K)
    agree = {}
    for c, kk in (("VF", 0), ("A6", K), ("A7_random", K), ("A8_static_VF", K), ("A9_shuffle_VF", K)):
        o = by_K(R(c), kk)
        agree[f"{c}@{kk}"] = sum(vf[e]["pred"] is not None and vf[e]["pred"] == o[e]["pred"] for e in vf) / len(vf)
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
        if split.startswith("test_s"):  # registered rule: same sign as the primary test split and unadjusted p < 0.05
            primary = {"VF_vs_K0": "P1_VF_vs_K0", "VF_vs_A6": "P2a_VF_vs_A6", "VF_vs_A7_random": "P2b_VF_vs_A7",
                       "VF_vs_A8_static_VF": "P2c_VF_vs_A8", "VF_vs_A9_shuffle_VF": "P2d_VF_vs_A9"}
            sign = lambda x: (x > 0) - (x < 0)
            r["replicated"] = {k: sign(r[k]["diff"]) == sign(fam[p]["diff"]) != 0 and r[k]["p_mcnemar"] < 0.05
                               for k, p in primary.items()}
        rep[split] = r
    result["replication_generalization"] = rep
    # breakdowns and diagnostic subsets on the main test split
    data = load_rows(ROOT / "data", "test")
    bd = {}
    for key in ("operator_count", "dependency_depth", "shape", "multi_token_answer", "n_ready_ops_initial"):
        bd[key] = {f"{c}@{kk}": breakdown(R(c), kk, data, key)
                   for c, kk in (("VF", K), ("VF", 0), ("A6", K), ("A3_cot_concise", 384), ("A5_greedy", K))}
    meta = {d["example_id"]: d for d in data}
    ops = {}
    for op in "+-*/":
        ids = {e for e, d in meta.items() if op in d["operator_types"]}
        ops[op] = {f"{c}@{kk}": sum(r["correct"] for r in by_K(R(c), kk).values() if r["example_id"] in ids) / len(ids)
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
    # exploratory comparisons on test (unadjusted): explicit baselines, KV/mask/reinject ablations, free readout
    exp_cmp = {}
    def add_cmp(name, ca, ka, cb, kb):
        if (ca, "test") in res and (cb, "test") in res:
            ra, rb = by_K(R(ca), ka), by_K(R(cb), kb)
            ids = sorted(ra.keys() & rb.keys())
            if ids:
                exp_cmp[name] = compare([ra[i] for i in ids], ka, [rb[i] for i in ids], kb)

    add_cmp("VF_vs_A5_greedy_sameK", "VF", K, "A5_greedy", K)
    add_cmp("VF_vs_CAL", "VF", K, "CAL", sel["cal"]["K"])
    add_cmp("VF_vs_A3_cot_concise", "VF", K, "A3_cot_concise", 384)
    add_cmp("VF_vs_A4_cot_rewrite", "VF", K, "A4_cot_rewrite", 384)
    add_cmp("VF_vs_A2_cot_think_sub300", "VF", K, "A2_cot_think", 1536)
    for dcid in ("D_W0_VF", "D_W1_VF", "D_W4_VF", "D_W16_VF",
                 "D_maskexpr_lat_VF", "D_maskexpr_all_VF", "D_maskprompt_fin_VF"):
        add_cmp(f"{dcid}_vs_VF", dcid, K, "VF", K)
        add_cmp(f"{dcid}_vs_K0", dcid, K, dcid, 0)
    add_cmp("D_maskprompt_fin_A6_vs_A6", "D_maskprompt_fin_A6", K, "A6", K)
    add_cmp("D7_expression_vs_D7_dots", "D7_expression", K, "D7_dots", K)
    add_cmp("D7_expression_vs_K0", "D7_expression", K, "D7_expression", 0)
    add_cmp("D7_dots_vs_K0", "D7_dots", K, "D7_dots", 0)
    add_cmp("D7_expression_vs_maskprompt_fin_VF", "D7_expression", K, "D_maskprompt_fin_VF", K)
    free_readout = {}
    for cid, kk in (("VF", 0), ("VF", K), ("A6", K), ("A7_random", K), ("A8_static_VF", K),
                    ("A9_shuffle_VF", K), ("VOC", sel["voc"]["K"]), ("CAL", sel["cal"]["K"]), ("A5_greedy", K)):
        if (cid, "test") in res:
            rs = list(by_K(R(cid), kk).values())
            if rs and "correct_free" in rs[0]:
                free_readout[f"{cid}@{kk}"] = {
                    "n": len(rs),
                    "acc_numeric": sum(r["correct"] for r in rs) / len(rs),
                    "parse_fail_numeric": sum(r["pred"] is None for r in rs) / len(rs),
                    "acc_free": sum(r["correct_free"] for r in rs) / len(rs),
                    "parse_fail_free": sum(r["pred_free"] is None for r in rs) / len(rs),
                }
    result["exploratory"] = {"comparisons": exp_cmp, "free_readout": free_readout}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: {kk: (round(v[kk], 4) if isinstance(v[kk], float) else v[kk])
                          for kk in ("acc_a", "acc_b", "diff", "p_holm", "verdict")} for k, v in fam.items()}, indent=1))
    print("H1:", result["H1"], " H6:", h6)


if __name__ == "__main__":
    main()
