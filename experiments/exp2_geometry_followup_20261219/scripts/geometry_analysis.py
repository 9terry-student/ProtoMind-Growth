"""python scripts/geometry_analysis.py <results_raw> <data_dir> <tokenizer.json> <out_dir>

Post-hoc exploratory analysis of the recorded EXP2 diagnostics (CPU only: no model weights, no new runs).
The diagnostics hold per-step scalars only (norms, cosines, argmax / nearest-token ids, batch statistics),
never state vectors, so direction statements are limited to cosines against token embeddings and to cross-row
batch statistics. Recorder semantics (exp2/run.py:Recorder.record, called before each forward):
  e_norm / nn_cos / nn_id / cos_top1emb describe the fed vector (the injected residual for inject policies);
  post_norm / pre_norm / top1_id / top1_p describe the state that produced this step's input, so top1_id is
  the token greedy decoding would feed at this step."""
import json
import re
import string
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp2.analysis import compare, mcnemar_exact  # noqa: E402

RAW, DATA, TOKJSON, OUT = (Path(a) for a in sys.argv[1:5])
RUNS = {"stage2r": (RAW / "stage2r/results/stage2r_screen", "dev"),
        "stage3": (RAW / "stage3_v2/results/stage3_confirm", "test"),
        "stage4": (RAW / "stage4_v2/results/stage4_struct", "test")}
TOK = Tokenizer.from_file(str(TOKJSON))
OPS = set("+-*/×÷−")
CLASSES = ["digit", "operator", "syntax", "punct", "space", "word", "special", "other"]


def fl(x):
    x = float(x)
    return None if np.isnan(x) else x


@lru_cache(None)
def tclass(i):
    s = TOK.decode([int(i)], skip_special_tokens=False)
    if re.fullmatch(r"\d+", s):  # same rule as Runner.digit_ids
        return "digit"
    t = s.strip()
    if t in ("<think>", "</think>") or (t.startswith("<|") and t.endswith("|>")):
        return "special"
    if t == "":
        return "space"
    if len(t) == 1 and t in OPS:
        return "operator"
    if any(c in OPS or c in "=()" for c in t):
        return "syntax"
    if all(c in string.punctuation for c in t):
        return "punct"
    if t.isalpha():
        return "word"
    return "other"


@lru_cache(None)
def data_rows(split):
    return [json.loads(l) for l in open(DATA / f"{split}.jsonl", encoding="utf-8")]


def conds(run):
    d, split = RUNS[run]
    return sorted(p.name[: -len(f"__{split}.summary.json")] for p in d.glob(f"*__{split}.summary.json"))


@lru_cache(None)
def load(run, cid):
    d, split = RUNS[run]
    tag = d / f"{cid}__{split}"
    s = json.load(open(f"{tag}.summary.json", encoding="utf-8"))
    rows = [json.loads(l) for l in open(f"{tag}.jsonl", encoding="utf-8")]
    npz = Path(f"{tag}.diag.npz")
    z = dict(np.load(npz)) if npz.exists() else None
    meta = data_rows(split)[: s["n"]]
    assert (s["id"], s["split"]) == (cid, split)
    assert len(rows) == len(meta) * len(s["acc_by_K"])
    if z is not None:
        assert z["e_norm"].shape[1] == s["n"] == len(meta)
        for k, result in s["acc_by_K"].items():
            items = [r for r in rows if r["K"] == int(k)]
            assert [r["example_id"] for r in items] == [r["example_id"] for r in meta]
            assert [r["correct"] for r in items] == [r["pred"] == d["final_answer"] for r, d in zip(items, meta)]
            assert np.mean([r["correct"] for r in items]) == result["acc"]
            active = z["active"][:int(k)] > 0
            for field, value in (("n_latent", 0), ("n_thought", 1)):
                counts = (active & (z["discrete"][:int(k)] == value)).sum(0)
                assert np.array_equal(counts, [r[field] for r in items]), (cid, k, field)
    return {"s": s, "rows": rows, "z": z, "meta": meta}


def ks(o):
    return sorted(int(k) for k in o["s"]["acc_by_K"])


def by_row(o, K, key="correct"):
    m = {r["example_id"]: r for r in o["rows"] if r["K"] == K}
    return np.array([m[d["example_id"]][key] for d in o["meta"]])


def family(s):
    p = s["cond"]["policy"]
    t = p["type"]
    return "hybrid_" + p["inner"]["type"] if t == "hybrid" else t


def cont(z, K):
    k = min(K, z["active"].shape[0])
    return (z["active"][:k] > 0) & (z["discrete"][:k] == 0)


def row_mean(z, key, mask):
    x = np.where(mask, z[key][: mask.shape[0]], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, 0, dtype=np.float64)


def auc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, bool)
    ok = ~np.isnan(x)
    x, y = x[ok], y[ok]
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None, None
    r = stats.rankdata(x)
    a = (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return float(a), float(stats.mannwhitneyu(x[y], x[~y], alternative="two-sided").pvalue)


def strat_auc(x, y, strata):
    """AUC within strata, weighted by the number of (positive, negative) pairs."""
    num = den = 0.0
    for v in np.unique(strata):
        m = strata == v
        a, _ = auc(x[m], y[m])
        if a is not None:
            w = float(np.sum(y[m] & ~np.isnan(x[m])) * np.sum(~y[m] & ~np.isnan(x[m])))
            num, den = num + a * w, den + w
    return num / den if den else None


# ---------------------------------------------------------------- 1. nearest-embedding cosine vs accuracy
def sec1():
    table = []
    for run in RUNS:
        for cid in conds(run):
            o = load(run, cid)
            z = o["z"]
            if z is None:
                continue
            for k in ks(o):
                m = cont(z, k) if k else None
                if not k or not m.any():
                    continue
                act = z["active"][: m.shape[0]] > 0
                sl = lambda key: z[key][: m.shape[0]][m]
                table.append({"run": run, "id": cid, "family": family(o["s"]), "K": k,
                              "acc": o["s"]["acc_by_K"][str(k)]["acc"], "nn_cos": fl(sl("nn_cos").mean()),
                              "cos_top1emb": fl(sl("cos_top1emb").mean()), "e_norm_median": fl(np.median(sl("e_norm"))),
                              "frac_continuous": fl(m.sum() / act.sum())})
    corr = {}
    for run, K in (("stage2r", 16), ("stage3", 16), ("stage4", 256)):
        rows = [r for r in table if r["run"] == run and r["K"] == K]
        standard = [r for r in rows if not r["id"].startswith(("D_", "D7_", "F_", "G_rewrite_"))]
        for name, sub in (("all", rows), ("without_prompt_and_mask_ablations", standard),
                          ("hidden_inject_only", [r for r in rows if r["family"] in ("hidden", "inject")])):
            if len(sub) >= 4:
                rho = stats.spearmanr([r["nn_cos"] for r in sub], [r["acc"] for r in sub])[0]
                corr[f"{run}@K{K}:{name}"] = {"n_conditions": len(sub), "spearman": fl(rho)}
    # row level: does a row's own nn_cos track its correctness, and is it only a difficulty marker?
    refs = {"stage3": ("A3_cot_concise", 384), "stage4": ("G_explicit", 256), "stage2r": ("A5_greedy", 256)}
    targets = [("stage3", "VOC", 256), ("stage3", "VOC", 16), ("stage2r", "B6_soft_T1", 256),
               ("stage2r", "B6_soft_T2", 64), ("stage4", "G_even50_softT1", 256), ("stage4", "G_even50_softT2", 256),
               ("stage4", "G_digits_softT1", 256), ("stage4", "G_even50_post", 256), ("stage4", "G_digits_post", 256),
               ("stage3", "VF", 16), ("stage3", "CAL", 64), ("stage3", "P5", 16)]
    row_level = []
    for run, cid, K in targets:
        o = load(run, cid)
        if str(K) not in o["s"]["acc_by_K"]:
            continue
        z = o["z"]
        m = cont(z, K)
        x = row_mean(z, "nn_cos", m)
        conf = row_mean(z, "top1_p", m)
        y = by_row(o, K).astype(bool)
        rc, rk = refs[run]
        ro = load(run, rc)
        rk = rk if rk in ks(ro) else max(ks(ro))
        yr = by_row(ro, rk).astype(bool)
        opc = np.array([d["operator_count"] for d in o["meta"]])
        a, p = auc(x, y)
        ar, pr = auc(x, yr)
        ok = ~np.isnan(x) & ~np.isnan(conf)
        row_level.append({
            "run": run, "id": cid, "K": K, "acc": fl(y.mean()), "n_rows_with_continuous": int((~np.isnan(x)).sum()),
            "row_nn_cos_mean": fl(np.nanmean(x)), "row_nn_cos_sd": fl(np.nanstd(x)),
            "auc_own_correct": a, "p_own": p, "auc_own_within_operator_count": strat_auc(x, y, opc),
            "reference": f"{rc}@{rk}", "auc_reference_correct": ar, "p_reference": pr,
            "auc_own_given_reference_correct": auc(x[yr], y[yr])[0],
            "n_correct_wrong_given_reference_correct": [int((y & yr & np.isfinite(x)).sum()), int((~y & yr & np.isfinite(x)).sum())],
            "auc_top1_p": auc(conf, y)[0],
            "spearman_nn_cos_vs_top1_p": fl(stats.spearmanr(x[ok], conf[ok])[0]) if ok.sum() > 3 else None})
    return {"table": table, "condition_level_spearman": corr, "row_level": row_level}


# ---------------------------------------------------------------- 2. norms and directions
def first_steps(z):
    """Per row: first active continuous step (or -1)."""
    cm = (z["active"] > 0) & (z["discrete"] == 0)
    t0 = np.where(cm.any(0), cm.argmax(0), -1)
    return t0


def sec2():
    ex = load("stage4", "G_explicit")["z"]
    m = (ex["active"] > 0) & (ex["discrete"] > 0)
    ids = ex["tok_id"][m].astype(int)
    cls = np.array([tclass(i) for i in ids])
    tok_norms = {}
    for c in CLASSES + ["all"]:
        sel = np.ones_like(cls, bool) if c == "all" else cls == c
        if sel.sum() == 0:
            continue
        en, pn, qn = ex["e_norm"][m][sel], ex["post_norm"][m][sel], ex["pre_norm"][m][sel]
        tok_norms[c] = {"n_steps": int(sel.sum()), "emb_norm_mean": fl(en.mean()), "emb_norm_sd": fl(en.std()),
                        "emb_norm_p5_p50_p95": [fl(v) for v in np.percentile(en, [5, 50, 95])],
                        "post_norm_median": fl(np.median(pn)), "pre_norm_median": fl(np.median(qn)),
                        "post_over_emb_median": fl(np.median(pn / en)), "pre_over_emb_median": fl(np.median(qn / en))}
    g = load("stage4", "G_even50_post")["z"]
    gm = (g["active"] > 0) & (g["discrete"] == 0)
    scale_used = fl(np.median(g["e_norm"][gm]))
    # direction of the native final state vs the embedding of the token it predicts: the first replaced step of
    # each 'post' hybrid row is on-distribution (identical prefix to explicit CoT, checked in sec3)
    direction = {}
    pooled = {}
    for cid in ("G_even100_post", "G_even75_post", "G_even50_post", "G_even25_post", "G_even10_post", "G_digits_post", "G_nondigits_post"):
        z = load("stage4", cid)["z"]
        t0 = first_steps(z)
        for i in np.where(t0 >= 0)[0]:
            key = (int(i), int(t0[i]))
            event = (tclass(z["top1_id"][t0[i], i]), float(z["cos_top1emb"][t0[i], i]),
                     float(z["nn_cos"][t0[i], i]), int(z["nn_id"][t0[i], i] == z["top1_id"][t0[i], i]))
            assert pooled.setdefault(key, event) == event
    arr = list(pooled.values())
    for c in CLASSES + ["all"]:
        sel = [a for a in arr if c == "all" or a[0] == c]
        if sel:
            direction[c] = {"n": len(sel), "cos_post_vs_predicted_token_emb_mean": fl(np.mean([a[1] for a in sel])),
                            "nn_cos_mean": fl(np.mean([a[2] for a in sel])),
                            "nearest_is_predicted_rate": fl(np.mean([a[3] for a in sel]))}
    allrep = {}
    for cid in ("G_even100_post", "G_even50_post", "G_digits_post", "G_nondigits_post", "G_even50_softT1", "G_even50_pause"):
        z = load("stage4", cid)["z"]
        cm = (z["active"] > 0) & (z["discrete"] == 0)
        allrep[cid] = {"n_steps": int(cm.sum()), "nn_cos_mean": fl(z["nn_cos"][cm].mean()),
                       "cos_top1emb_mean": fl(z["cos_top1emb"][cm].mean()),
                       "nearest_is_predicted_rate": fl((z["nn_id"][cm] == z["top1_id"][cm]).mean())}
    # depth profile on dev: direction of the last prompt position's residual after layer l (step 0, on-distribution)
    depth = []
    srcs = [(f"B4_L{l}_mean", l) for l in (1, 3, 5, 7, 10, 12, 14, 16, 18, 21, 24, 26)] + [("B2_pre_mean", "pre"),
                                                                                          ("B2_post_mean", "post")]
    for cid, l in srcs:
        o = load("stage2r", cid)
        z = o["z"]
        a = z["active"][0] > 0
        depth.append({"id": cid, "layer": l, "nn_cos_t0": fl(z["nn_cos"][0][a].mean()),
                      "acc_K16": o["s"]["acc_by_K"]["16"]["acc"]})
    raw = []
    for cid, l in [(f"B4i_L{l}_same", l) for l in (4, 8, 12, 16, 20, 24)] + [("B1_pre_raw", "pre"), ("B1_post_raw", "post")]:
        z = load("stage2r", cid)["z"]
        a = z["active"][0] > 0
        raw.append({"id": cid, "layer_output": l, "raw_norm_t0_median": fl(np.median(z["e_norm"][0][a])),
                    "nn_cos_t0": fl(z["nn_cos"][0][a].mean())})
    rnd = load("stage2r", "A7_random")["z"]
    return {"token_embedding_and_state_norms_by_class": tok_norms, "hidden_feedback_scale_used": scale_used,
            "first_replaced_step_direction_by_predicted_class": direction, "all_replaced_steps": allrep,
            "depth_direction_dev": depth, "depth_raw_norm_dev": raw,
            "random_direction_nn_cos": fl(rnd["nn_cos"][:16][(rnd["active"][:16] > 0)].mean())}


# ---------------------------------------------------------------- 3/4. replacement position and token class
def first_rep(cid, ref):
    """One replacement on an identical prefix: is the very next prediction unchanged vs explicit CoT?"""
    o, z, zr = load("stage4", cid), load("stage4", cid)["z"], ref["z"]
    nthr = by_row(ref, 256, "n_thought")
    t0s = first_steps(z)
    out = {}
    T = min(z["active"].shape[0], zr["active"].shape[0])
    for i, t0 in enumerate(t0s):
        if t0 < 0 or t0 + 1 >= T or not (z["active"][t0 + 1, i] > 0 and zr["active"][t0 + 1, i] > 0):
            continue
        assert np.array_equal(z["tok_id"][:t0, i], zr["tok_id"][:t0, i]), (cid, i)
        rep = int(zr["tok_id"][t0, i])
        assert int(z["top1_id"][t0, i]) == rep, (cid, i)
        out[i] = {"t0": int(t0), "rel": t0 / max(int(nthr[i]), 1), "cls": tclass(rep),
                  "kept": bool(z["top1_id"][t0 + 1, i] == zr["top1_id"][t0 + 1, i])}
    return out


def sec34():
    ref = load("stage4", "G_explicit")
    summ = {}
    for cid in conds("stage4"):
        if cid.startswith("G_") and not cid.startswith("G_rewrite"):
            a = load("stage4", cid)["s"]["acc_by_K"]
            summ[cid] = {k: a[k]["acc"] for k in ("64", "128", "256")}
    fr = {cid: first_rep(cid, ref) for cid in conds("stage4")
          if cid.startswith("G_") and not cid.startswith("G_rewrite") and cid != "G_explicit"}
    per_cond = {cid: {"n": len(v), "kept_rate": fl(np.mean([x["kept"] for x in v.values()])) if v else None,
                      "t0_values": sorted({x["t0"] for x in v.values()})[:8]} for cid, v in fr.items()}
    # paired comparisons of the input type at the same first-replacement position
    paired = {}
    for group in (("G_digits_post", "G_digits_softT1", "G_digits_pause", "G_digits_random"),
                  ("G_even50_post", "G_even50_softT1", "G_even50_softT2", "G_even50_pause")):
        common = sorted(set.intersection(*(set(fr[c]) for c in group)))
        assert all(len({fr[c][i]["t0"] for c in group}) == 1 for i in common)
        for a in range(len(group)):
            for b in range(a + 1, len(group)):
                xa = np.array([fr[group[a]][i]["kept"] for i in common])
                xb = np.array([fr[group[b]][i]["kept"] for i in common])
                n10, n01 = int((xa & ~xb).sum()), int((~xa & xb).sum())
                paired[f"{group[a]}_vs_{group[b]}"] = {"n": len(common), "kept_a": fl(xa.mean()), "kept_b": fl(xb.mean()),
                                                      "a_only": n10, "b_only": n01, "p_mcnemar": mcnemar_exact(n10, n01)}
    # hidden 'post' replacement: unique (row, t0) events; duplicates across conditions must agree
    ev = {}
    for cid in ("G_even100_post", "G_even75_post", "G_even50_post", "G_even25_post", "G_even10_post", "G_digits_post",
                "G_nondigits_post"):
        for i, x in fr[cid].items():
            key = (i, x["t0"])
            assert key not in ev or ev[key]["kept"] == x["kept"], key
            ev[key] = x
    evs = list(ev.values())
    by_cls = {c: {"n": len(s), "kept_rate": fl(np.mean([x["kept"] for x in s]))}
              for c in CLASSES if (s := [x for x in evs if x["cls"] == c])}
    by_t0 = {}
    for pos in sorted({x["t0"] for x in evs}):
        s = [x for x in evs if x["t0"] == pos]
        if s:
            by_t0[str(pos)] = {"n": len(s), "kept_rate": fl(np.mean([x["kept"] for x in s])),
                                       "by_class": {c: {"n": len(sc), "kept_rate": fl(np.mean([x["kept"] for x in sc]))}
                                                    for c in CLASSES if (sc := [x for x in s if x["cls"] == c])}}
    # the same positions under pause / random / soft inputs: context-only and token-like baselines per (t0, class)
    base = {}
    for cid in ("G_digits_pause", "G_digits_random", "G_digits_softT1", "G_even50_pause", "G_even50_softT1"):
        cells = {}
        for x in fr[cid].values():
            cells.setdefault(f"t0={x['t0']}:{x['cls']}", []).append(x["kept"])
        base[cid] = {k: {"n": len(v), "kept_rate": fl(np.mean(v))} for k, v in sorted(cells.items())}
    post_cells = {}
    for cid in ("G_digits_post", "G_even50_post"):
        cells = {}
        for x in fr[cid].values():
            cells.setdefault(f"t0={x['t0']}:{x['cls']}", []).append(x["kept"])
        post_cells[cid] = {k: {"n": len(v), "kept_rate": fl(np.mean(v))} for k, v in sorted(cells.items())}
    dig = [x for x in fr["G_digits_post"].values()]
    by_rel_digit = {}
    for lo, hi in ((0, .25), (.25, .5), (.5, .75), (.75, 1.01)):
        s = [x for x in dig if lo <= x["rel"] < hi]
        if s:
            by_rel_digit[f"{lo}-{hi}"] = {"n": len(s), "kept_rate": fl(np.mean([x["kept"] for x in s]))}
    # end-task effect of replacement fraction and of digits vs non-digits (recorded accuracies)
    cmp_ = {}
    for a, b in (("G_digits_post", "G_nondigits_post"), ("G_digits_post", "G_explicit"), ("G_nondigits_post", "G_explicit"),
                 ("G_digits_softT1", "G_digits_post"), ("G_digits_pause", "G_digits_post"), ("G_digits_random", "G_digits_post"),
                 ("G_even10_post", "G_explicit"), ("G_even50_softT1", "G_explicit"), ("G_digits_post", "G_even10_post")):
        c = compare(load("stage4", a)["rows"], 256, load("stage4", b)["rows"], 256)
        cmp_[f"{a}_vs_{b}@256"] = {k: c[k] for k in ("n", "acc_a", "acc_b", "diff", "ci95", "a_only", "b_only", "p_mcnemar")}
    return {"phase_g_accuracy": summ, "first_replacement_per_condition": per_cond, "first_replacement_paired": paired,
            "post_first_replacement_by_class": by_cls, "post_first_replacement_by_t0": by_t0,
            "first_replacement_cells_post": post_cells, "first_replacement_cells_baselines": base,
            "digits_post_first_replacement_by_relative_position": by_rel_digit, "end_task_comparisons": cmp_,
            "n_unique_post_events": len(evs)}


# ---------------------------------------------------------------- 5/6. trajectory distinctness, iteration, collapse
STEPS = (0, 1, 3, 7, 15, 31, 63, 127, 255)
TRAJ = [("stage3", c) for c in ("VF", "A6", "A7_random", "A8_static_VF", "A9_shuffle_VF", "VOC", "CAL", "P5")] + \
       [("stage2r", c) for c in ("B1_post_raw", "B2_post_mean", "B2_pre_mean", "B4_L14_mean", "B5_L7_L14_L21",
                                 "B9_post_beta50", "B8cal_pre", "B8lin_post_dev", "B6_soft_T1", "B4i_L8_same",
                                 "B4i_L20_same", "B4i_L12_pre", "B4i_L8_from16", "B4i_L14_from21", "B4i_L16_from24")]


def answer_hit(o, t):
    z = o["z"]
    a = z["active"][t] > 0
    first = np.array([str(d["final_answer"])[0] for d in o["meta"]])
    first = first[a]
    txt = np.array([TOK.decode([int(v)], skip_special_tokens=False).strip() for v in z["top1_id"][t][a]])
    hit = (txt == first).mean()
    freq = {c: (first == c).mean() for c in set(first)}
    base = np.mean([freq.get(s, 0.0) for s in txt])
    return fl(hit), fl(base), fl(len(set(z["top1_id"][t][a].tolist())) / a.sum())


def step_stats(o, t):
    z, cr = o["z"], o["s"]["cross_by_step"]
    if t >= z["active"].shape[0] or t >= len(cr) or cr[t] is None:
        return None
    a = z["active"][t] > 0
    en = z["e_norm"][t][a]
    prefix = z["nn_id"][:t + 1, a].T
    assert np.isfinite(prefix).all()
    _, multiplicity = np.unique(prefix, axis=0, return_counts=True)
    hit, base, uniq = answer_hit(o, t)
    return {"t": t, "pair_cos": fl(cr[t]["pair_cos"]), "eff_rank": fl(cr[t]["eff_rank"]),
            "active_n": int(a.sum()), "distinct_nearest_ids": int(len(np.unique(prefix[:, -1]))),
            "distinct_nearest_prefixes": len(multiplicity), "singleton_rows": int((multiplicity == 1).sum()),
            "largest_prefix_group": int(multiplicity.max()),
            "specific_energy_frac": fl(cr[t]["total_var"] / np.mean(en.astype(float) ** 2)), "e_norm_mean": fl(en.mean()),
            "cos_prev_mean": fl(np.nanmean(z["cos_prev"][t][a])) if t else None, "nn_cos_mean": fl(z["nn_cos"][t][a].mean()),
            "top1_answer_first_char_hit": hit, "hit_chance": base, "top1_unique_frac": uniq}


def sec56():
    traj = {}
    for run, cid in TRAJ:
        o = load(run, cid)
        traj[f"{run}:{cid}"] = {"acc_by_K": {k: v["acc"] for k, v in o["s"]["acc_by_K"].items()},
                                "steps": [s for t in STEPS if (s := step_stats(o, t))]}
    collapse = []
    for run in ("stage3", "stage2r"):
        for cid in conds(run):
            o = load(run, cid)
            z = o["z"]
            if z is None or family(o["s"]) in ("greedy",) or not cont(z, max(ks(o))).any():
                continue
            last = min(max(ks(o)), z["active"].shape[0]) - 1
            s0, s15, sl = step_stats(o, 0), step_stats(o, min(15, last)), step_stats(o, last)
            if not (s0 and sl and s15):
                continue
            collapse.append({"run": run, "id": cid, "family": family(o["s"]), "last_step": last,
                             "acc_K16": o["s"]["acc_by_K"].get("16", {}).get("acc"),
                             "acc_last": o["s"]["acc_by_K"][str(max(ks(o)))]["acc"],
                             "pair_cos_t0": s0["pair_cos"], "pair_cos_t15": s15["pair_cos"], "pair_cos_last": sl["pair_cos"],
                             "spec_energy_t0": s0["specific_energy_frac"], "spec_energy_t15": s15["specific_energy_frac"],
                             "spec_energy_last": sl["specific_energy_frac"], "eff_rank_last": sl["eff_rank"],
                             "cos_prev_t15": s15["cos_prev_mean"], "cos_prev_last": sl["cos_prev_mean"],
                             "norm_ratio_last_over_t0": fl(sl["e_norm_mean"] / s0["e_norm_mean"])})
    return {"trajectories": traj, "collapse_table": collapse}


# ---------------------------------------------------------------- 7. mid-layer reuse / cross-layer recurrence inventory
INVENTORY = {
    "B4_L{l}_mean": "residual after layer l (previous position) fed as the next layer-0 input, rescaled to the mean "
                    "embedding norm: deep-to-input re-entry along the token axis",
    "B4i_L{l}_same": "output of layer l (previous position) replaces the next position's input to layer l (raw): "
                     "same-depth one-layer loop along the token axis; layers < l see the '.' embedding",
    "B4i_L{l}_pre": "last-layer pre-norm residual replaces the next position's input to layer l (norm matched): "
                    "deep-to-mid cross-layer recurrence along the token axis",
    "B4i_L{a}_from{b}": "output of layer b replaces the next position's input to layer a < b (norm matched): "
                        "mid-to-shallower cross-layer recurrence along the token axis",
    "B5_*": "unit-average or sum of several layers' residuals fed as the layer-0 input"}


def sec7():
    pause = load("stage2r", "A6_pause_dot")
    out = []
    names = [c for c in conds("stage2r") if c.startswith(("B4_L", "B4i_", "B5_", "A8_static_B4i", "A9_shuffle_B4i"))]
    for cid in names:
        o = load("stage2r", cid)
        accs = {int(k): v["acc"] for k, v in o["s"]["acc_by_K"].items() if int(k) > 0}
        kb = max(accs, key=lambda k: (accs[k], -k))
        c16 = compare(o["rows"], 16, pause["rows"], 16)
        c0 = compare(o["rows"], 16, o["rows"], 0)
        out.append({"id": cid, "acc_K0": o["s"]["acc_by_K"]["0"]["acc"], "acc_K16": accs[16], "best_K": kb,
                    "acc_best": accs[kb], "pause_K16": c16["acc_b"], "vs_pause_K16_diff": c16["diff"],
                    "vs_pause_K16_p": c16["p_mcnemar"], "vs_K0_at_K16_p": c0["p_mcnemar"]})
    return {"definitions": INVENTORY, "dev_results": out,
            "in_place_depth_recurrence_run_in_exp2": False}


# ---------------------------------------------------------------- figures
def figures(r1, r56):
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a, (run, K) in zip(ax, (("stage2r", 16), ("stage4", 256))):
        rows = [r for r in r1["table"] if r["run"] == run and r["K"] == K]
        for fam in sorted({r["family"] for r in rows}):
            s = [r for r in rows if r["family"] == fam]
            a.scatter([r["nn_cos"] for r in s], [r["acc"] for r in s], label=fam, s=18)
        a.set_xlabel("Nearest embedding cosine (non-discrete steps)")
        a.set_ylabel(f"accuracy @K={K}")
        a.set_title(f"{run} ({RUNS[run][1]})")
        a.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "nn_cos_vs_acc.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for key, a in zip(("specific_energy_frac", "pair_cos", "cos_prev_mean"), ax):
        for name, v in r56["trajectories"].items():
            if name.startswith("stage3:") and name not in ("stage3:A9_shuffle_VF", "stage3:A8_static_VF"):
                st = [s for s in v["steps"] if s[key] is not None]
                a.plot([s["t"] + 1 for s in st], [s[key] for s in st], marker="o", label=name[7:])
        a.set_xscale("log", base=2)
        a.set_xlabel("latent step (1-based)")
        a.set_title({"specific_energy_frac": "Within-batch variance / mean squared norm",
                     "pair_cos": "Between-example cosine", "cos_prev_mean": "Consecutive-step cosine"}[key], fontsize=10)
        a.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "trajectory_collapse_stage3.png", dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    res = {"note": "post-hoc exploratory; existing raw data only; no confirmatory claim",
           "1_nn_cos_vs_accuracy": sec1(), "2_norm_direction": sec2(), "3_4_position_token_class": sec34(),
           "5_6_trajectory_collapse": sec56(), "7_layer_reuse_inventory": sec7()}
    figures(res["1_nn_cos_vs_accuracy"], res["5_6_trajectory_collapse"])
    json.dump(res, open(OUT / "geometry.json", "x", encoding="utf-8"), indent=1, ensure_ascii=False, allow_nan=False)
    print("wrote", OUT / "geometry.json")


if __name__ == "__main__":
    main()
