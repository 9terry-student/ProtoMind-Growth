"""Single source of the stage configs: python scripts/make_configs.py <stage>  -> configs/<stage>.json"""
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KS = [0, 1, 2, 4, 8, 16, 32, 64]


def load_selection():
    """configs/selection.json (written by select_stage3.py); EXP2_SELECTION overrides the path for dry runs."""
    return json.loads(Path(os.environ.get("EXP2_SELECTION", ROOT / "configs" / "selection.json")).read_text(encoding="utf-8"))


def H(source="post", transform="norm", scale="mean", **kw):
    return dict({"type": "hidden", "source": source, "transform": transform, "scale": scale}, **kw)


def C(id, policy, K=KS, **kw):
    return dict({"id": id, "policy": policy, "K": K}, **kw)


def stage1_smoke():
    conds = [
        C("A5_greedy", {"type": "greedy"}, [0, 4, 16, 64], stop=True),
        C("B1_post_raw", H("post", "raw")),
        C("B1_pre_raw", H("pre", "raw")),
        C("B2_post_mean", H("post", "norm", "mean"), keep_bank=True),
        C("B2_pre_mean", H("pre", "norm", "mean")),
        C("B4_L7_mean", H(7)),
        C("B4_L14_mean", H(14)),
        C("B4_L21_mean", H(21)),
        C("B6_soft_T1", {"type": "soft", "T": 1.0}),
        C("B7_soft_top8", {"type": "soft", "T": 1.0, "topk": 8}),
        C("A6_pause_dot", {"type": "pause", "token": "."}),
        C("A7_random", {"type": "random", "seed": 42}),
        C("A8_static_post_mean", {"type": "static", "inner": H("post", "norm", "mean")}),
        C("A9_shuffle_post_mean", {"type": "replay", "bank": "B2_post_mean"}, donor="derangement"),
        C("A9_replay_self_post_mean", {"type": "replay", "bank": "B2_post_mean"}, donor="identity"),
        C("F_readout_post_mean", H("post", "norm", "mean"), [0, 16], final="readout"),
        C("F_prefix_post_mean", H("post", "norm", "mean"), [0, 16], final="answer_prefix"),
        C("F_instr_post_mean", H("post", "norm", "mean"), [0, 16], final="instruction"),
        C("A2_cot_think", {"type": "greedy"}, [1024], stop=True, batch_size=16, splits={"dev": {"limit": 32}}),
        C("A3_cot_concise", {"type": "greedy"}, [384], stop=True, mode="nonthinking", variant="concise",
          final="nonthinking", batch_size=32),
        C("A4_cot_rewrite", {"type": "greedy"}, [384], stop=True, mode="nonthinking", variant="rewrite",
          final="nonthinking", batch_size=32),
    ]
    g0 = ["A5_greedy", "B1_post_raw", "B1_pre_raw", "B2_post_mean", "B2_pre_mean", "B4_L7_mean", "B4_L14_mean",
          "B4_L21_mean", "A9_shuffle_post_mean", "A9_replay_self_post_mean", "A3_cot_concise"]
    g1 = [c["id"] for c in conds if c["id"] not in g0]
    return {"run_name": "stage1_smoke", "batch_size": 64, "diag": True, "splits": {"dev": {"limit": 64}},
            "conditions": conds, "groups": [g0, g1]}


def stage2_screen():
    KL = KS + [128, 256]
    conds = [
        # explicit and discrete references
        C("A5_greedy", {"type": "greedy"}, KL, stop=True),
        C("A2_cot_think", {"type": "greedy"}, [1536], stop=True, batch_size=16),
        C("A3_cot_concise", {"type": "greedy"}, [384], stop=True, mode="nonthinking", variant="concise",
          final="nonthinking", batch_size=32),
        C("A4_cot_rewrite", {"type": "greedy"}, [384], stop=True, mode="nonthinking", variant="rewrite",
          final="nonthinking", batch_size=32),
        # information-free extra computation
        C("A6_pause_dot", {"type": "pause", "token": "."}, KL),
        C("A6_pause_nl", {"type": "pause", "token": "\n"}),
        C("A6_pause_space", {"type": "pause", "token": " "}),
        C("A7_random", {"type": "random", "seed": 42}),
        C("A8_static_post_mean", {"type": "static", "inner": H("post")}),
        C("A8_static_L14_mean", {"type": "static", "inner": H(14)}),
        C("A9_shuffle_post_mean", {"type": "replay", "bank": "B2_post_mean"}, donor="derangement"),
        C("A9_shuffle_L14_mean", {"type": "replay", "bank": "B4_L14_mean"}, donor="derangement"),
        # B1-B3 raw / scale / pre-vs-post
        C("B1_post_raw", H("post", "raw")),
        C("B1_pre_raw", H("pre", "raw")),
        C("B2_post_mean", H("post", "norm", "mean"), KL, keep_bank=True),
        C("B2_post_median", H("post", "norm", "median")),
        C("B2_post_example", H("post", "norm", "example")),
        C("B2_post_half", H("post", "norm", 0.7697)),
        C("B2_post_double", H("post", "norm", 3.0788)),
        C("B3_post_rms", H("post", "norm", "rms")),
        C("B3_pre_rms", H("pre", "norm", "rms")),
        C("B2_pre_mean", H("pre", "norm", "mean")),
    ]
    # B4 layer sweep (residual after decoder layer l, 0-based; 27 = 'pre')
    for l in [1, 3, 5, 7, 10, 12, 14, 16, 18, 21, 24, 26]:
        conds.append(C(f"B4_L{l}_mean", H(l), keep_bank=(l == 14)))
    conds += [
        C("B5_L14_L21_post", H([14, 21, "post"])),
        C("B5_L7_L14_L21", H([7, 14, 21])),
        C("B5_L21_pre", H([21, "pre"])),
        C("B5_sum_L14_L21_pre", H([14, 21, "pre"], combine="sum")),
        C("B9_post_beta25", H("post", beta=0.25)),
        C("B9_post_beta50", H("post", beta=0.5)),
        C("B9_post_beta75", H("post", beta=0.75)),
        C("B8cal_post", H("post", "cal")),
        C("B8cal_pre", H("pre", "cal")),
        C("B8cal_L14", H(14, "cal")),
        C("B8cal_L21", H(21, "cal")),
        C("B6_soft_T05", {"type": "soft", "T": 0.5}),
        C("B6_soft_T1", {"type": "soft", "T": 1.0}, KL),
        C("B6_soft_T2", {"type": "soft", "T": 2.0}),
    ]
    for k in [2, 4, 8, 16, 32]:
        conds.append(C(f"B7_top{k}", {"type": "soft", "T": 1.0, "topk": k}))
    # finalization variants
    for f in ["readout", "answer_prefix", "instruction"]:
        conds.append(C(f"F_{f}_post_mean", H("post"), [0, 4, 16, 64], final=f))
        conds.append(C(f"F_{f}_greedy", {"type": "greedy"}, [0, 4, 16, 64], final=f, stop=True))
    # KV / context ablations on two fixed candidates
    for name, pol in [("post_mean", H("post")), ("L14_mean", H(14))]:
        for W in [0, 1, 4, 16]:
            conds.append(C(f"D_W{W}_{name}", pol, mask={"W": W}))
        conds.append(C(f"D_maskexpr_lat_{name}", pol, mask={"mask_expr": ["latent"]}))
        conds.append(C(f"D_maskexpr_all_{name}", pol, mask={"mask_expr": ["latent", "final"]}))
        conds.append(C(f"D_maskprompt_fin_{name}", pol, mask={"mask_prompt": ["final"]}))
    conds.append(C("D_maskexpr_all_greedy", {"type": "greedy"}, KL, stop=True, mask={"mask_expr": ["latent", "final"]}))
    conds.append(C("D_maskprompt_fin_greedy", {"type": "greedy"}, KL, stop=True, mask={"mask_prompt": ["final"]}))
    # Phase G: partial replacement inside concise explicit CoT (non-thinking), causal schedules only
    G = dict(stop=True, mode="nonthinking", variant="concise", final="nonthinking", batch_size=32)
    KG = [64, 128, 256]
    for r in [0.25, 0.5, 0.75, 1.0]:
        conds.append(C(f"G_even{int(r * 100)}_post", {"type": "hybrid", "inner": H("post"), "rule": "even", "ratio": r}, KG, **G))
    conds += [
        C("G_even50_softT1", {"type": "hybrid", "inner": {"type": "soft", "T": 1.0}, "rule": "even", "ratio": 0.5}, KG, **G),
        C("G_even50_softT2", {"type": "hybrid", "inner": {"type": "soft", "T": 2.0}, "rule": "even", "ratio": 0.5}, KG, **G),
        C("G_even50_pause", {"type": "hybrid", "inner": {"type": "pause", "token": "."}, "rule": "even", "ratio": 0.5}, KG, **G),
        C("G_digits_post", {"type": "hybrid", "inner": H("post"), "rule": "digits_latent"}, KG, **G),
        C("G_digits_softT1", {"type": "hybrid", "inner": {"type": "soft", "T": 1.0}, "rule": "digits_latent"}, KG, **G),
        C("G_digits_pause", {"type": "hybrid", "inner": {"type": "pause", "token": "."}, "rule": "digits_latent"}, KG, **G),
        C("G_digits_random", {"type": "hybrid", "inner": {"type": "random", "seed": 42}, "rule": "digits_latent"}, KG, **G),
        C("G_nondigits_post", {"type": "hybrid", "inner": H("post"), "rule": "nondigits_latent"}, KG, **G),
        C("G_rewrite_digits_post", {"type": "hybrid", "inner": H("post"), "rule": "digits_latent"}, KG,
          **dict(G, variant="rewrite")),
    ]
    return finish("stage2_screen", conds, {"dev": {}}, n_rows=300)


def stage2b_inject():
    """B4i depth-matched injection screening on dev (same split and engine as stage2)."""
    I = lambda layer, source, scale="match": {"type": "inject", "layer": layer, "source": source, "scale": scale}
    conds = []
    for l in [4, 8, 12, 16, 20, 24]:
        # one-layer loop: the previous position's output of layer l becomes the new position's input to layer l
        conds.append(C(f"B4i_L{l}_same", I(l, l, "raw"), keep_bank=(l == 20)))
        conds.append(C(f"B4i_L{l}_pre", I(l, "pre"), keep_bank=(l == 12)))
    conds += [
        C("B4i_L8_from16", I(8, 16)),
        C("B4i_L14_from21", I(14, 21)),
        C("B4i_L16_from24", I(16, 24)),
        C("A8_static_B4i_L12_pre", {"type": "static", "inner": I(12, "pre")}),
        C("A9_shuffle_B4i_L12_pre", {"type": "replay", "bank": "B4i_L12_pre"}, donor="derangement"),
        C("A8_static_B4i_L20_same", {"type": "static", "inner": I(20, 20, "raw")}),
        C("A9_shuffle_B4i_L20_same", {"type": "replay", "bank": "B4i_L20_same"}, donor="derangement"),
    ]
    return finish("stage2_screen", conds, {"dev": {}}, n_rows=300)


def stage2c_linsoft():
    """B8lin (first-order soft embedding through the embedding cross-covariance) and exact soft embeddings at the
    matching high temperatures, dev screening (same split and engine as stage2)."""
    L = lambda s: {"type": "linsoft", "scale": s}
    conds = [
        C("B8lin_post_dev", L("dev"), keep_bank=True),
        C("A8_static_B8lin_post_dev", {"type": "static", "inner": L("dev")}),
        C("A9_shuffle_B8lin_post_dev", {"type": "replay", "bank": "B8lin_post_dev"}, donor="derangement"),
        C("B8lin_post_T32", L(32.0)),
        C("B8lin_post_T128", L(128.0)),
        C("B6_soft_T8", {"type": "soft", "T": 8.0}),
        C("B6_soft_T32", {"type": "soft", "T": 32.0}),
        C("B6_soft_T128", {"type": "soft", "T": 128.0}),
    ]
    return finish("stage2_screen", conds, {"dev": {}}, n_rows=300)


def stage2r_screen():
    """Dev screening rerun with the numeric-constrained primary readout (and the free readout recorded):
    every selection-relevant thinking-mode condition of stage2/2b/2c. Explicit CoT baselines (A2-A4), Phase G and
    the KV ablations are not rerun here (unaffected / rerun on test in stages 3-4)."""
    conds = []
    for c in stage2_screen()["conditions"] + stage2b_inject()["conditions"] + stage2c_linsoft()["conditions"]:
        if c["id"].startswith(("A2_", "A3_", "A4_", "G_", "D_")):
            continue
        conds.append(c)
    return finish("stage2r_screen", conds, {"dev": {}}, n_rows=300)


TEST_SPLITS = {"test": {}}
REP_GEN = ["test_s17", "test_s123", "gen_unseen_values", "gen_unseen_structure", "gen_unseen_opcomp",
           "gen_deeper", "gen_negative", "single_token"]


def stage3_confirm():
    """Preregistered confirmatory runs (RESEARCH_PLAN section 7) from configs/selection.json."""
    sel = load_selection()
    vf, K = sel["vf"], sel["vf"]["K"]
    KT = sorted(set(KS) | {K})
    every = dict(TEST_SPLITS, **{s: {} for s in REP_GEN})
    paired = dict(TEST_SPLITS, **{s: {"K": [0, K]} for s in REP_GEN})
    conds = [
        C("VF", vf["policy"], KT, keep_bank=True, splits=paired),
        C("A6", sel["a6"]["policy"], KT, splits=paired),
        C("A7_random", {"type": "random", "seed": 42}, KT, splits=paired),
        C("A8_static_VF", {"type": "static", "inner": vf["policy"]}, KT, splits=paired),
        C("A9_shuffle_VF", {"type": "replay", "bank": "VF"}, KT, donor="derangement", splits=paired),
        C("A5_greedy", {"type": "greedy"}, sorted(set(KS + [128, 256]) | {K}), stop=True, splits=paired),
        C("A3_cot_concise", {"type": "greedy"}, [384], stop=True, mode="nonthinking", variant="concise",
          final="nonthinking", batch_size=32, splits=every),
        C("VOC", sel["voc"]["policy"], sorted(set(KS) | {K, sel["voc"]["K"]}), splits=TEST_SPLITS),
        C("CAL", sel["cal"]["policy"], sorted(set(KS) | {sel["cal"]["K"]}), splits=TEST_SPLITS),
        C("P5", sel["p5"]["policy"], sorted(set(KS) | {sel["p5"]["K"]}), splits=TEST_SPLITS),
        # fp32 weights (~7.6 GiB) + 16 rows x 1600 positions of KV (~5.6 GiB) ran out of memory on a T4 in stage2
        C("A2_cot_think", {"type": "greedy"}, [1536], stop=True, batch_size=8, splits={"test": {"limit": 300}}),
        C("A4_cot_rewrite", {"type": "greedy"}, [384], stop=True, mode="nonthinking", variant="rewrite",
          final="nonthinking", batch_size=32, splits=TEST_SPLITS),
    ]
    if "p4_raw" in sel:
        conds.append(C("P4_raw", sel["p4_raw"]["policy"], KT, splits=TEST_SPLITS))
    # exploratory mechanism ablations on test with VF*
    for W in [0, 1, 4, 16]:
        conds.append(C(f"D_W{W}_VF", vf["policy"], KT, mask={"W": W}, splits=TEST_SPLITS))
    conds += [
        C("D_maskexpr_lat_VF", vf["policy"], KT, mask={"mask_expr": ["latent"]}, splits=TEST_SPLITS),
        C("D_maskexpr_all_VF", vf["policy"], KT, mask={"mask_expr": ["latent", "final"]}, splits=TEST_SPLITS),
        C("D_maskprompt_fin_VF", vf["policy"], KT, mask={"mask_prompt": ["final"]}, splits=TEST_SPLITS),
        C("D_maskprompt_fin_A6", sel["a6"]["policy"], KT, mask={"mask_prompt": ["final"]}, splits=TEST_SPLITS),
    ]
    for reinject in ("expression", "dots"):
        conds.append(C(f"D7_{reinject}", vf["policy"], [0, K], mask={"mask_prompt": ["final"]},
                       reinject=reinject, splits=TEST_SPLITS))
    n_rows = {c["id"]: {s: sp.get("limit", 1000 if s == "test" else (500 if s.startswith("test_s") else 300))
                         for s, sp in c["splits"].items()} for c in conds}
    return finish("stage3_confirm", conds, TEST_SPLITS, n_rows=n_rows)


def stage4_struct():
    """Phase F (struct_quads + trajectory transplants) from configs/selection.json, and every Phase G condition of
    stage2 rerun unchanged on the first 500 test problems (exploratory; no selection)."""
    sel = load_selection()
    g_conds = [c for c in stage2_screen()["conditions"] if c["id"].startswith("G_")]
    vf, K = sel["vf"], sel["vf"]["K"]
    KT = sorted(set(KS) | {K})
    Q = {"struct_quads": {}}
    conds = [
        C("Q_VF", vf["policy"], KT, keep_bank=True, splits=Q),
        C("Q_VF_trA", {"type": "replay", "bank": "Q_VF"}, KT, donor="quad:A", splits=Q),
        C("Q_VF_trB", {"type": "replay", "bank": "Q_VF"}, KT, donor="quad:B", splits=Q),
        C("Q_A6", sel["a6"]["policy"], KT, splits=Q),
        # positive control for the transplant measurement: explicit greedy thoughts of the donor
        # no stopping: a replay bank needs every donor step (a donor's own answer text may enter the transplant)
        C("Q_greedy", {"type": "greedy"}, sorted(set(KS + [128, 256]) | {K}), keep_bank=True, splits=Q),
        C("Q_greedy_trA", {"type": "replay", "bank": "Q_greedy"}, sorted(set(KS + [128, 256]) | {K}),
          donor="quad:A", splits=Q),
        C("Q_A3_cot_concise", {"type": "greedy"}, [384], stop=True, mode="nonthinking", variant="concise",
          final="nonthinking", batch_size=32, splits=Q),
    ]
    g_conds += [dict(g_conds[0], id="G_even10_post", policy=dict(g_conds[0]["policy"], ratio=0.1)),
                dict(g_conds[0], id="G_explicit", policy={"type": "greedy"}),
                dict(g_conds[0], id="G_rewrite_explicit", variant="rewrite", policy={"type": "greedy"})]
    # every Phase G condition, the explicit references included, reads its answer after the reasoning ends:
    # replaced steps leave no text, so a text-scored EOS row would miss answer digits written in latent steps
    for g in g_conds:
        conds.append(dict(g, K=[0] + g["K"], batch_size=64, eos_final=True, splits={"test": {"limit": 500}}))
    n_rows = {c["id"]: sum(600 if s == "struct_quads" else 500 for s in c["splits"]) for c in conds}
    return finish("stage4_struct", conds, Q, n_rows=n_rows)


def stage4_timing():
    """Production-style latency (no diagnostics); run alone on one GPU."""
    sel = load_selection()
    K = sel["vf"]["K"]
    budgets = {"VF": {0, K, 64}, "A6": {K}, "A7_random": {K}, "A8_static_VF": {K},
               "VOC": {K, sel["voc"]["K"]}, "CAL": {sel["cal"]["K"]}, "A5_greedy": {K, 64},
               "A3_cot_concise": {384}, "A4_cot_rewrite": {384}, "A2_cot_think": {1536}}
    conds = [dict(c, K=k) for c in stage3_confirm()["conditions"] for k in sorted(budgets.get(c["id"], set()))]
    return {"run_name": "stage4_timing", "batch_size": 64, "diag": False, "splits": {"test": {}},
            "conditions": conds, "timing": {"split": "test", "limit": 400, "batch_sizes": [1, 16], "reps": 4,
                                            "reps_b1": 12}}


def map_layers(policy, L_from=28, L_to=36):
    """Transfer a 1.7B policy to a deeper model: integer layer indices scaled by depth (no re-selection)."""
    p = json.loads(json.dumps(policy))
    sc = lambda v: round(v * L_to / L_from) if isinstance(v, int) else v
    for key in ("source", "layer"):
        if key in p:
            p[key] = [sc(v) for v in p[key]] if isinstance(p[key], list) else sc(p[key])
    if "inner" in p:
        p["inner"] = map_layers(p["inner"], L_from, L_to)
    return p


def stage5_qwen3_4b():
    """Exploratory cross-model replication: Qwen3-4B (fp16; fp32 does not fit a 15 GiB T4), selected 1.7B
    configuration transferred without re-selection, first 500 test problems."""
    sel = load_selection()
    vf, K = map_layers(sel["vf"]["policy"]), sel["vf"]["K"]
    KT = sorted(set(KS) | {K})
    S = {"test": {"limit": 500}}
    conds = [
        C("VF", vf, KT, keep_bank=True),
        C("A6", sel["a6"]["policy"], KT),
        C("A7_random", {"type": "random", "seed": 42}, KT),
        C("A8_static_VF", {"type": "static", "inner": vf}, KT),
        C("A9_shuffle_VF", {"type": "replay", "bank": "VF"}, KT, donor="derangement"),
        C("VOC", sel["voc"]["policy"], sorted(set(KS) | {sel["voc"]["K"]})),
        C("A5_greedy", {"type": "greedy"}, sorted(set(KS + [128, 256]) | {K}), stop=True),
        C("A3_cot_concise", {"type": "greedy"}, [384], stop=True, mode="nonthinking", variant="concise",
          final="nonthinking", batch_size=32),
    ]
    cfg = finish("stage5_qwen3_4b", conds, S, n_rows=500)
    cfg.update({"model_id": "Qwen/Qwen3-4B", "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
                "dtype": "float16"})
    return cfg


def est_cost(c, n_rows, default_bs=64):
    if isinstance(n_rows, dict):
        n_rows = n_rows[c["id"]]
        if isinstance(n_rows, dict):
            return sum(est_cost(dict(c, K=c["splits"][s].get("K", c["K"])), n, default_bs)
                       for s, n in n_rows.items())
    bs = c.get("batch_size", default_bs)
    K = c["K"] if isinstance(c["K"], list) else [c["K"]]
    steps = max(K)
    if c.get("stop") and c.get("mode") == "nonthinking" and c["policy"]["type"] == "greedy":
        steps = min(steps, 100)  # explicit concise/rewrite CoT stops at the Answer marker (~50 tokens)
    return math.ceil(n_rows / bs) * (steps + 8 * len(K)) * (1.0 if bs >= 32 else 0.8)


def finish(run_name, conds, splits, n_rows, n_groups=2):
    """Order bank sources before replays and pack conditions into GPU groups by estimated cost
    (a replay shares a process with its bank source)."""
    order = {c["id"]: i for i, c in enumerate(conds)}
    for c in conds:
        if c["policy"]["type"] == "replay":
            order[c["id"]] = order[c["policy"]["bank"]] + 0.5
    conds.sort(key=lambda c: order[c["id"]])
    units = {}
    for c in conds:
        root = c["policy"]["bank"] if c["policy"]["type"] == "replay" else c["id"]
        units.setdefault(root, []).append(c)
    groups, load = [[] for _ in range(n_groups)], [0.0] * n_groups
    for root, cs in sorted(units.items(), key=lambda kv: -sum(est_cost(c, n_rows) for c in kv[1])):
        g = load.index(min(load))
        groups[g] += [c["id"] for c in cs]
        load[g] += sum(est_cost(c, n_rows) for c in cs)
    print("estimated group loads (forward-steps x batches):", [round(x) for x in load])
    return {"run_name": run_name, "batch_size": 64, "diag": True, "splits": splits, "conditions": conds,
            "groups": groups}


STAGES = {"stage1_smoke": stage1_smoke, "stage2_screen": stage2_screen, "stage3_confirm": stage3_confirm,
          "stage4_struct": stage4_struct, "stage4_timing": stage4_timing, "stage2b_inject": stage2b_inject,
          "stage5_qwen3_4b": stage5_qwen3_4b, "stage2c_linsoft": stage2c_linsoft, "stage2r_screen": stage2r_screen}

if __name__ == "__main__":
    name = sys.argv[1]
    cfg = STAGES[name]()
    ids = [(c["id"], c["K"]) if cfg.get("timing") else c["id"] for c in cfg["conditions"]]
    assert len(ids) == len(set(ids))
    if "groups" in cfg:
        flat = [i for g in cfg["groups"] for i in g]
        assert sorted(flat) == sorted(ids), set(ids) ^ set(flat)
    out = Path(os.environ.get("EXP2_CONFIG_DIR", ROOT / "configs"))
    out.mkdir(exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print(name, len(ids), "conditions")
