"""Single source of the stage configs: python scripts/make_configs.py <stage>  -> configs/<stage>.json"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KS = [0, 1, 2, 4, 8, 16, 32, 64]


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
    # order: bank sources before their replays
    order = {c["id"]: i for i, c in enumerate(conds)}
    for c in conds:
        if c["policy"]["type"] == "replay":
            order[c["id"]] = order[c["policy"]["bank"]] + 0.5
    conds.sort(key=lambda c: order[c["id"]])
    heavy = ["A2_cot_think"]
    g0 = heavy + ["A3_cot_concise", "A4_cot_rewrite"]
    rest = [c["id"] for c in conds if c["id"] not in g0]
    # replays must share a process with their bank source
    pairs = {c["id"]: c["policy"]["bank"] for c in conds if c["policy"]["type"] == "replay"}
    g1 = []
    for i in rest:
        if i in pairs or i in pairs.values():
            g1.append(i)
    others = [i for i in rest if i not in g1]
    # balance: A2 (~45 min) + A3/A4 on g0, plus a share of the light conditions
    g0 += others[:len(others) // 4]
    g1 += others[len(others) // 4:]
    return {"run_name": "stage2_screen", "batch_size": 64, "diag": True, "splits": {"dev": {}},
            "conditions": conds, "groups": [g0, g1]}


STAGES = {"stage1_smoke": stage1_smoke, "stage2_screen": stage2_screen}

if __name__ == "__main__":
    name = sys.argv[1]
    cfg = STAGES[name]()
    ids = [c["id"] for c in cfg["conditions"]]
    assert len(ids) == len(set(ids))
    if "groups" in cfg:
        flat = [i for g in cfg["groups"] for i in g]
        assert sorted(flat) == sorted(ids), set(ids) ^ set(flat)
    (ROOT / "configs").mkdir(exist_ok=True)
    (ROOT / "configs" / f"{name}.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print(name, len(ids), "conditions")
