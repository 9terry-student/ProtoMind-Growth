"""Summaries and figures for one run directory.

python scripts/analyze.py <run_dir> <out_dir> [--split <split>]
Writes table.csv (condition x split x K), stability.csv (per-step trajectory statistics), and figures.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exp2.analysis import load_run, wilson  # noqa: E402


def table(res):
    out = []
    for (cid, split), v in res.items():
        s = v["summary"]
        rows = pd.DataFrame(v["rows"])
        for K, g in rows.groupby("K"):
            k = int(g["correct"].sum())
            lo, hi = wilson(k, len(g))
            out.append({
                "id": cid, "split": split, "K": K, "n": len(g), "acc": k / len(g), "ci_lo": lo, "ci_hi": hi,
                "uses_vocab": s["uses_vocab"], "calibration": s["calibration"],
                "parse_fail": float(g["pred"].isna().mean()),
                "thought_tokens": g["n_thought"].mean(), "latent_steps": g["n_latent"].mean(),
                "forward_passes": g["forward_passes"].mean(), "vocab_proj": g["vocab_proj"].mean(),
                "argmax_ops": g["argmax_ops"].mean(), "kv_entries": g["kv_entries"].mean(),
                "answer_tokens": g["n_answer"].mean(), "stopped": g["stopped"].mean(),
                "wall_s_condition": s["wall_s"], "peak_mem_gib": s["peak_mem_gib"], "batch_size": s["batch_size"],
            })
    return pd.DataFrame(out).sort_values(["split", "id", "K"])


def stability(run_dir, res):
    out = []
    for (cid, split), v in res.items():
        p = Path(run_dir) / f"{cid}__{split}.diag.npz"
        if not p.exists():
            continue
        with np.load(p) as archive:
            z = {k: archive[k] for k in archive.files}
        cross = v["summary"].get("cross_by_step") or []
        T = z["e_norm"].shape[0]
        for t in range(T):
            act = z["active"][t] > 0
            if not act.any():
                continue
            r = {"id": cid, "split": split, "step": t, "n_active": int(act.sum())}
            for k in ("e_norm", "post_norm", "pre_norm", "cos_prev", "top1_p", "ent", "cos_top1emb", "nn_cos",
                      "mix_maxp", "mix_eff"):
                if k in z:
                    values = z[k][t][act]
                    r[k] = float(np.nanmean(values)) if not np.isnan(values).all() else np.nan
            if t < len(cross) and cross[t]:
                r.update(cross[t])
            out.append(r)
    return pd.DataFrame(out)


def plot_acc_vs_K(tab, ids, path, title, split="dev"):
    plt.figure(figsize=(7, 4.5))
    for cid in ids:
        g = tab[(tab.id == cid) & (tab.split == split)]
        if g.empty:
            continue
        x = g.K.clip(lower=0.5)
        yerr = [(g.acc - g.ci_lo).clip(lower=0), (g.ci_hi - g.acc).clip(lower=0)]
        plt.errorbar(x, g.acc, yerr=yerr, marker="o", ms=3, capsize=2, label=cid)
    plt.xscale("log", base=2)
    plt.xlabel("continuous / discrete steps K (K=0 drawn at 0.5)")
    plt.ylabel("accuracy")
    plt.title(title)
    plt.legend(fontsize=7)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_stability(st, ids, cols, path, split="dev"):
    fig, axes = plt.subplots(1, len(cols), figsize=(4.2 * len(cols), 3.6))
    for ax, c in zip(axes, cols):
        for cid in ids:
            g = st[(st.id == cid) & (st.split == split)]
            if g.empty or c not in g:
                continue
            ax.plot(g.step + 1, g[c], label=cid)
        ax.set_xscale("log", base=2)
        ax.set_title(c)
        ax.grid(alpha=0.3)
        if c in ("e_norm", "pre_norm", "total_var"):
            ax.set_yscale("log")
    axes[0].legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--split", default=None, help="split for figures (default: dev if present, else test)")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = load_run(a.run_dir)
    tab = table(res)
    tab.to_csv(out / "table.csv", index=False)
    st = stability(a.run_dir, res)
    st.to_csv(out / "stability.csv", index=False)
    splits = sorted(set(tab.split))
    split = a.split or ("dev" if "dev" in splits else "test" if "test" in splits else splits[0])
    ids = sorted(set(tab[tab.split == split].id))
    stage2 = {
        "methods_vs_controls": ["A5_greedy", "B2_post_mean", "B4_L14_mean", "B6_soft_T1", "A6_pause_dot",
                                "A7_random", "A8_static_post_mean", "A9_shuffle_post_mean"],
        "raw_vs_normalized": ["B1_post_raw", "B1_pre_raw", "B2_post_mean", "B2_pre_mean", "B3_post_rms",
                              "B3_pre_rms", "B8cal_post", "B8cal_pre"],
        "scales": ["B2_post_mean", "B2_post_median", "B2_post_example", "B2_post_half", "B2_post_double"],
        "multilayer_residual": ["B2_post_mean", "B5_L14_L21_post", "B5_L7_L14_L21", "B5_L21_pre",
                                "B5_sum_L14_L21_pre", "B9_post_beta25", "B9_post_beta50", "B9_post_beta75"],
        "soft": ["A5_greedy", "B6_soft_T05", "B6_soft_T1", "B6_soft_T2", "B7_top2", "B7_top8", "B7_top32"],
        "pauses": ["A6_pause_dot", "A6_pause_nl", "A6_pause_space", "A7_random", "B2_post_mean"],
        "inject": [i for i in ids if i.startswith("B4i_") or i.endswith("B4i_L12_pre") or i.endswith("B4i_L20_same")],
    }
    d_ids = [i for i in ids if i.startswith("D_")]
    for j in range(0, len(d_ids), 8):
        stage2[f"cache_{j // 8}"] = d_ids[j:j + 8]
    covered = {i for g in stage2.values() for i in g}
    rest = [i for i in ids if i not in covered]
    for j in range(0, len(rest), 8):
        stage2[f"other_{j // 8}"] = rest[j:j + 8]
    for name, g in stage2.items():
        g = [i for i in g if i in ids]
        if g:
            plot_acc_vs_K(tab, g, out / f"acc_vs_K_{name}.png", f"{name} ({split})", split)
    layer_ids = sorted([i for i in ids if i.startswith("B4_L")], key=lambda s: int(s.split("_L")[1].split("_")[0]))
    if layer_ids:
        plt.figure(figsize=(7, 4))
        for K in (1, 4, 16, 64):
            ys = [tab[(tab.id == i) & (tab.K == K) & (tab.split == split)].acc.mean() for i in layer_ids]
            xs = [int(i.split("_L")[1].split("_")[0]) for i in layer_ids]
            plt.plot(xs, ys, marker="o", label=f"K={K}")
        k0 = tab[(tab.K == 0) & (tab.split == split) & (tab.id == "B2_post_mean")].acc
        if len(k0):
            plt.axhline(float(k0.iloc[0]), color="k", ls="--", label="K=0")
        plt.xlabel("source layer (residual after decoder layer l)")
        plt.ylabel(f"{split} accuracy")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(out / "layer_sweep.png", dpi=130)
        plt.close()
    if not st.empty and (st.split == split).any():
        if "B2_post_mean" in ids:
            sid = [i for i in stage2["methods_vs_controls"] + ["B1_post_raw", "B1_pre_raw"] if i in ids]
        else:
            sid = ids[:10]
        plot_stability(st, sid, ["e_norm", "cos_prev", "pair_cos", "eff_rank", "nn_cos"], out / "stability.png", split)
    d = tab[(tab.split == split) & (tab.forward_passes > 0)]
    if not d.empty:
        plt.figure(figsize=(7, 4.5))
        for vocab, mk in ((False, "o"), (True, "^")):
            g = d[d.uses_vocab == vocab]
            plt.scatter(g.forward_passes, g.acc, s=8, marker=mk, alpha=0.6, label=f"uses_vocab={vocab}")
        plt.xscale("log")
        plt.xlabel("mean forward passes per example")
        plt.ylabel(f"{split} accuracy")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(out / "acc_vs_forward_passes.png", dpi=130)
        plt.close()
    print(out, len(tab), "rows; figures for split", split)


if __name__ == "__main__":
    main()
