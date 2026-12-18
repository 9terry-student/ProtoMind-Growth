"""Experiment runner: python -m exp2.run --config configs/<stage>.json --out <dir> [--group g] [--data data]

Writes, per condition and split: <id>__<split>.jsonl (one row per example and checkpoint K),
<id>__<split>.diag.npz (per-step trajectory diagnostics), <id>__<split>.summary.json (written last = completion
marker; existing summaries are skipped on resume). Ground-truth answers are read only for scoring after the
prediction is produced.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .engine import FINALIZERS, MODEL_ID, REVISION, Runner, load_frozen, parse_cot_text, window_mask
from .policies import RandomEmb, Replay, build_policy, unit


def load_rows(data_dir, split, limit=None):
    rows = [json.loads(l) for l in open(Path(data_dir) / f"{split}.jsonl", encoding="utf-8")]
    return rows[:limit] if limit else rows


class Recorder:
    def __init__(self, R, diag_vocab=True, keep_bank=False):
        self.diag_vocab, self.keep_bank = diag_vocab, keep_bank
        self.steps, self.cross, self.bank = [], [], []
        self.prev = None
        if diag_vocab and not hasattr(R, "_E_rownorm"):
            R._E_rownorm = R.E.float().norm(dim=1)

    def record(self, R, st, t, step, active):
        # the fed state: the injected residual when the policy injects, else the input vector
        inj = step.get("inject")
        e = next(iter(inj.values())).float() if inj else step["embeds"].float()
        nan = torch.full((st.B,), float("nan"), device=e.device)
        r = {"e_norm": e.norm(dim=-1), "post_norm": st.post.norm(dim=-1),
             "cos_prev": torch.nn.functional.cosine_similarity(e, self.prev, -1) if self.prev is not None else nan,
             "active": active.float(), "discrete": step["discrete"].float()}
        self.prev = e
        if "pre" in st.cap:
            r["pre_norm"] = st.cap["pre"].norm(dim=-1)
        if self.diag_vocab:
            p = torch.softmax(R.diag_logits(st.post), -1)
            top = p.max(-1)
            r["top1_p"], r["top1_id"] = top.values, top.indices.float()
            r["ent"] = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)
            r["cos_top1emb"] = torch.nn.functional.cosine_similarity(e, R.E[top.indices].float(), -1)
            sims = (e @ R.E.float().T) / (e.norm(dim=-1, keepdim=True) * R._E_rownorm[None] + 1e-6)
            nn = sims.max(-1)
            r["nn_cos"], r["nn_id"] = nn.values, nn.indices.float()
            del p, sims
        if step.get("mix"):
            r["mix_maxp"], r["mix_eff"] = step["mix"]["maxp"], step["mix"]["eff"]
        r["tok_id"] = step["ids"].float() if step.get("ids") is not None else nan
        self.steps.append({k: v.detach().float().cpu() for k, v in r.items()})
        X = e[active]
        if X.shape[0] >= 2:
            Xn = unit(X)
            G = Xn @ Xn.T
            n = X.shape[0]
            Xc = X - X.mean(0)
            s = torch.linalg.svdvals(Xc)
            q = s / s.sum().clamp_min(1e-12)
            self.cross.append({"pair_cos": ((G.sum() - n) / (n * (n - 1))).item(),
                               "eff_rank": torch.exp(-(q * torch.log(q.clamp_min(1e-30))).sum()).item(),
                               "total_var": (Xc ** 2).sum(1).mean().item(), "n": n})
        else:
            self.cross.append(None)
        if self.keep_bank:
            (layer, v), = inj.items() if inj else ((None, None),)
            self.bank.append((step["embeds"].float().cpu(), None if v is None else v.float().cpu(), layer))

    def bank_entries(self):
        """Per-row trajectories: {row: {"e": (K, d), "inj": (K, d) or None, "layer": int or None}}."""
        E = torch.stack([b[0] for b in self.bank], 1)
        layer = self.bank[0][2]
        I = torch.stack([b[1] for b in self.bank], 1) if layer is not None else None
        return {i: {"e": E[i], "inj": None if I is None else I[i], "layer": layer} for i in range(E.shape[0])}

    def arrays(self):
        if not self.steps:
            return {}
        return {k: torch.stack([s[k] for s in self.steps]).numpy().astype(np.float32) for k in self.steps[0]}


def calibrate(R, rows, sources, batch_size):
    """Label-free per-dimension mean/std of each source representation over dev prompt tokens (first real
    token, an attention sink, excluded)."""
    acc = {str(s): [0.0, 0.0, 0] for s in sources}
    R.capture = set(s for s in sources if s != "post")
    R.capture_all = True
    try:
        for b in range(0, len(rows), batch_size):
            prompts = [R.build_prompt(r["original_expression"]) for r in rows[b:b + batch_size]]
            st = R.prefill(prompts)
            valid = st.mask.bool()
            first = valid.long().cumsum(1) == 1
            keep = valid & ~first
            pre = R._cap.get("pre")
            for s in sources:
                h = R.base.norm(pre).float() if s == "post" else R._cap[s]
                x = h[keep]
                a = acc[str(s)]
                a[0] = a[0] + x.sum(0)
                a[1] = a[1] + (x.double() ** 2).sum(0)
                a[2] += x.shape[0]
            del st
    finally:
        R.capture_all = False
    out = {}
    for k, (s1, s2, n) in acc.items():
        m = s1 / n
        v = (s2 / n - m.double() ** 2).clamp_min(0).float()
        out[k] = (m, v.sqrt())
    return out


def donor_map(rows, spec):
    n = len(rows)
    if spec == "identity":
        return list(range(n))
    if spec == "derangement":
        return [(i + n // 2) % n for i in range(n)]
    if spec.startswith("quad:"):
        role = spec.split(":")[1]
        idx = {(r["quad_id"], r["quad_role"]): i for i, r in enumerate(rows)}
        return [idx[(r["quad_id"], role)] for r in rows]
    raise ValueError(spec)


def stop_tensor(R, cond):
    if not cond.get("stop"):
        return None
    ids = {R.think_close_id} | R.eos_ids if cond.get("mode", "thinking") == "thinking" else set(R.eos_ids)
    return torch.tensor(sorted(ids), device=R.device)


def final_tokens(R, st, final, expressions, reinject):
    texts = R.finalize_texts(st, final)
    if reinject is None:
        return texts
    assert reinject in ("expression", "dots")
    prefix, dot = R.text_ids("\n"), R.text_ids(".")
    assert len(dot) == 1
    for i, x in enumerate(expressions):
        ids = R.text_ids(x)
        texts[i] = prefix + (ids if reinject == "expression" else dot * len(ids)) + texts[i]
    return texts


def run_condition(R, cond, split, rows, cfg, out_dir, banks, cal_stats):
    tag = f"{cond['id']}__{split}"
    summ_path = out_dir / f"{tag}.summary.json"
    policy = build_policy(cond["policy"], cal_stats, {k: v.get(split) for k, v in banks.items()})
    diag = cfg.get("diag", True)
    R.capture = set(policy.needs) | ({"pre"} if diag else set())
    W = cond.get("mask", {}).get("W")
    mask_fn = window_mask(**cond.get("mask", {}))
    stop_ids = stop_tensor(R, cond)
    cps = cond["K"] if isinstance(cond["K"], list) else [cond["K"]]
    mode, variant, final = cond.get("mode", "thinking"), cond.get("variant", "base"), cond.get("final", "think_answer")
    marker = mode == "nonthinking" and bool(cond.get("stop"))
    # hybrids: latent steps leave no text, so an EOS ends the reasoning and the answer is read like a budget stop
    eos_final = bool(cond.get("eos_final"))
    final_masked = "final" in (cond.get("mask", {}).get("mask_expr") or []) + (cond.get("mask", {}).get("mask_prompt") or [])
    # the first answer token must come from a forward pass made under the final-phase mask
    assert not (final_masked and (final == "readout" or marker)), "final-phase masks need appended final text"
    # a dropped EOS leaves the post-EOS state in place until the final text is fed
    assert not (eos_final and final == "readout"), "eos_final needs appended final text"
    max_new = cond.get("max_answer", 6 if final != "readout" else 8)
    keep_bank = cond.get("keep_bank", False)
    donors = donor_map(rows, cond["donor"]) if isinstance(policy, Replay) else None
    bs = cond.get("batch_size", cfg.get("batch_size", 64))
    out_rows, diag_arrays, cross_all, bank = [], [], [], {}
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    R.path_vocab_calls = 0
    t0 = time.time()
    for b0 in range(0, len(rows), bs):
        batch = rows[b0:b0 + bs]
        expressions = [r["original_expression"] for r in batch]
        st = R.prefill([R.build_prompt(x, mode, variant) for x in expressions])
        p = policy
        while p is not None:
            if isinstance(p, RandomEmb):
                p.batch_key = b0 // bs
            p = getattr(p, "inner", None)
        if donors is not None:
            policy.donors = donors[b0:b0 + bs]
        rec = Recorder(R, diag_vocab=diag, keep_bank=keep_bank)

        def on_cp(st, k, active):
            snap = R.snapshot(st)
            dropped = st.eos_stop.clone() if eos_final else torch.zeros_like(st.eos_stop)
            if eos_final:
                R.drop_eos(st)
            fixed = final_tokens(R, st, final, expressions, cond.get("reinject"))
            fixed_lens = [len(t) for t in fixed]
            pre_vocab, pre_argmax = st.n_vocab_proj.clone(), st.n_argmax.clone()
            st.phase = "final"
            R.append_texts(st, fixed, mask_fn=mask_fn)
            snap_final = R.snapshot(st)
            free_preds, free_texts, _ = R.generate_answer(st, max_new=max_new, parse=FINALIZERS[final][2],
                                                          mask_fn=mask_fn)
            R.restore(st, snap_final)
            preds, texts, n_ans = R.generate_numeric(st, max_new=max_new, mask_fn=mask_fn)
            R.restore(st, snap)
            for i, r in enumerate(batch):
                steps = int(st.n_latent[i] + st.n_thought[i])
                thought = None
                if int(st.n_thought[i]) > 0 and (k == max(cps) or bool(st.eos_stop[i])):
                    ids = [int(s["tok_id"][i]) for s in rec.steps[:steps] if s["discrete"][i] > 0]
                    thought = R.tok.decode(ids)
                prompt = int(st.prompt_len[i])
                pred_cot, cot_src = parse_cot_text(thought) if bool(st.eos_stop[i]) else (None, None)
                if bool(st.eos_stop[i]) and not eos_final:
                    # finished explicit text: scored from the text; production cost excludes feeding the EOS
                    pred, src = pred_cot, cot_src
                    pred_free, ans_text, ans_free = pred, None, None
                    acct = {"fixed_len": 0, "n_answer": 0, "forward_passes": steps,
                            "vocab_proj": int(pre_vocab[i]), "argmax_ops": int(pre_argmax[i]),
                            "kv_entries": prompt + steps - 1}
                else:
                    pred, src, ans_text = preds[i], "final_numeric", texts[i]
                    pred_free, ans_free = free_preds[i], free_texts[i]
                    # </think> is fed together with the final text (no fusion when no text is appended);
                    # a dropped EOS is never fed, the final text takes its place
                    drop = int(dropped[i])
                    fused = 1 if (bool(st.think_closed[i]) and fixed_lens[i] > 0) or drop else 0
                    acct = {"fixed_len": fixed_lens[i], "n_answer": n_ans[i],
                            "forward_passes": 1 + steps - fused + (1 if fixed_lens[i] else 0) + max(n_ans[i] - 1, 0),
                            "vocab_proj": int(pre_vocab[i]) + n_ans[i], "argmax_ops": int(pre_argmax[i]) + n_ans[i],
                            "kv_entries": prompt + steps - drop + fixed_lens[i] + max(n_ans[i] - 1, 0)}
                out_rows.append(dict({
                    "example_id": r["example_id"], "K": k, "pred": pred, "answer_source": src,
                    "correct": pred is not None and pred == r["final_answer"],
                    "pred_free": pred_free, "correct_free": pred_free is not None and pred_free == r["final_answer"],
                    "ans_text": ans_text, "ans_text_free": ans_free,
                    "n_latent": int(st.n_latent[i]), "n_thought": int(st.n_thought[i]),
                    "stopped": bool(not active[i]), "think_closed": bool(st.think_closed[i]),
                    "eos_stop": bool(st.eos_stop[i]), "marker_stop": bool(st.marker_stop[i]),
                    "prompt_len": prompt,
                    "kv_latent_attended": steps - int(dropped[i]) if W is None else min(W, steps - int(dropped[i])),
                    "thought": thought, "pred_cot": pred_cot}, **acct))

        R.run_steps(st, cps, policy, on_cp, mask_fn, rec, stop_ids, marker)
        a = rec.arrays()
        if a:
            diag_arrays.append(a)
        cross_all.append(rec.cross)
        if keep_bank:
            for i, entry in rec.bank_entries().items():
                bank[b0 + i] = entry
        del st
    wall = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else None
    if keep_bank:
        banks.setdefault(cond["id"], {})[split] = bank
    with open(out_dir / f"{tag}.jsonl", "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if diag_arrays:
        keys = diag_arrays[0].keys()
        K_eff = max(a["e_norm"].shape[0] for a in diag_arrays)
        cat = {}
        for k in keys:
            parts = []
            for a in diag_arrays:
                x = a[k]
                if x.shape[0] < K_eff:
                    x = np.concatenate([x, np.full((K_eff - x.shape[0], x.shape[1]), np.nan, np.float32)])
                parts.append(x)
            cat[k] = np.concatenate(parts, 1).astype(np.float32)
        np.savez_compressed(out_dir / f"{tag}.diag.npz", **cat)
    cross = []
    for t in range(max((len(c) for c in cross_all), default=0)):
        vals = [c[t] for c in cross_all if t < len(c) and c[t] is not None]
        if vals:
            w = sum(v["n"] for v in vals)
            cross.append({k: sum(v[k] * v["n"] for v in vals) / w for k in ("pair_cos", "eff_rank", "total_var")})
        else:
            cross.append(None)
    acc = {}
    for k in cps:
        rk = [r for r in out_rows if r["K"] == k]
        acc[str(k)] = {"n": len(rk), "acc": sum(r["correct"] for r in rk) / max(len(rk), 1),
                       "parse_fail": sum(r["pred"] is None for r in rk) / max(len(rk), 1),
                       "acc_free": sum(r["correct_free"] for r in rk) / max(len(rk), 1),
                       "parse_fail_free": sum(r["pred_free"] is None for r in rk) / max(len(rk), 1),
                       "mean_forward": float(np.mean([r["forward_passes"] for r in rk])),
                       "mean_thought": float(np.mean([r["n_thought"] for r in rk])),
                       "mean_latent": float(np.mean([r["n_latent"] for r in rk])),
                       "mean_vocab_proj": float(np.mean([r["vocab_proj"] for r in rk])),
                       "mean_kv": float(np.mean([r["kv_entries"] for r in rk]))}
    summary = {"id": cond["id"], "split": split, "cond": cond, "n": len(rows), "acc_by_K": acc,
               "uses_vocab": policy.uses_vocab, "calibration": policy.calibration, "wall_s": wall,
               "peak_mem_gib": peak, "batch_size": bs, "diag": diag, "cross_by_step": cross,
               "path_vocab_calls_total": R.path_vocab_calls}
    json.dump(summary, open(summ_path, "w"), indent=1)
    print(f"[done] {tag} wall={wall:.0f}s peak={peak} " + " ".join(f"K{k}={v['acc']:.3f}" for k, v in acc.items()),
          flush=True)
    return summary


def time_condition(R, cond, rows, bs, reps, cal_stats=None, warmup=1):
    """Production-style latency: no recorder, no diagnostics, single K, cuda-synchronized."""
    policy = build_policy(cond["policy"], cal_stats, None)
    R.capture = set(policy.needs)
    mask_fn = window_mask(**cond.get("mask", {}))
    stop_ids = stop_tensor(R, cond)
    K = cond["K"] if not isinstance(cond["K"], list) else max(cond["K"])
    mode, variant, final = cond.get("mode", "thinking"), cond.get("variant", "base"), cond.get("final", "think_answer")
    marker = mode == "nonthinking" and bool(cond.get("stop"))
    times, toks = [], []
    batches = [rows[i:i + bs] for i in range(0, len(rows), bs)][:warmup + reps]
    torch.cuda.reset_peak_memory_stats()
    for j, batch in enumerate(batches):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        st = R.prefill([R.build_prompt(r["original_expression"], mode, variant) for r in batch])
        R.run_steps(st, [K], policy, None, mask_fn, None, stop_ids, marker)
        if cond.get("eos_final"):
            R.drop_eos(st)
        if not bool(st.eos_stop.all()):
            R.finalize(st, final, max_new=cond.get("max_answer", 6 if final != "readout" else 8), mask_fn=mask_fn)
        torch.cuda.synchronize()
        if j >= warmup:
            times.append(time.perf_counter() - t0)
            toks.append(float((st.n_latent + st.n_thought).float().mean()))
        del st
    return {"id": cond["id"], "K": K, "batch_size": bs, "reps": len(times), "sec_per_batch": times,
            "mean_sec_per_batch": float(np.mean(times)), "examples_per_sec": bs / float(np.mean(times)),
            "mean_steps": float(np.mean(toks)), "peak_mem_gib": torch.cuda.max_memory_allocated() / 2 ** 30}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=str(Path(__file__).resolve().parents[1] / "data"))
    ap.add_argument("--group", type=int, default=None)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = json.load(open(args.config))
    out_dir = Path(args.out) / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    conds = cfg["conditions"]
    if args.group is not None and "groups" in cfg:
        keep = set(cfg["groups"][args.group])
        conds = [c for c in conds if c["id"] in keep]
    torch.manual_seed(0)
    model, tok = load_frozen(cfg.get("model_id", MODEL_ID), cfg.get("revision", REVISION),
                             getattr(torch, cfg.get("dtype", "float32")))
    R = Runner(model, tok)
    meta = {"model_id": cfg.get("model_id", MODEL_ID), "revision": cfg.get("revision", REVISION),
            "dtype": cfg.get("dtype", "float32"), "emb_stats": {k: R.emb_stats[k] for k in ("mean", "median", "rms")},
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "n_layers": R.L, "group": args.group}
    import transformers
    meta["transformers"] = transformers.__version__
    json.dump(meta, open(out_dir / f"meta_g{args.group}.json", "w"), indent=1)
    cal_stats = None
    def cal_source(p):
        if p.get("transform") == "cal":
            return p.get("source", "post")
        return cal_source(p["inner"]) if "inner" in p else None

    cal_sources = sorted({json.dumps(cal_source(c["policy"])) for c in conds if cal_source(c["policy"]) is not None})
    if cal_sources:
        srcs = [json.loads(s) for s in cal_sources]
        cal_stats = calibrate(R, load_rows(args.data, "dev"), srcs + (["pre"] if "post" in srcs else []),
                              cfg.get("batch_size", 64))
        torch.save({k: (m.cpu(), s.cpu()) for k, (m, s) in cal_stats.items()}, out_dir / f"cal_stats_g{args.group}.pt")
    if cfg.get("timing"):
        res = []
        for c in conds:
            rows = load_rows(args.data, cfg["timing"]["split"], cfg["timing"].get("limit"))
            # a condition's own batch_size is its memory limit (A2 at 1536 tokens does not fit 16 rows on a T4)
            for bs in sorted({min(b, c.get("batch_size", b)) for b in cfg["timing"]["batch_sizes"]}):
                reps = cfg["timing"]["reps"] if bs > 1 else cfg["timing"].get("reps_b1", 16)
                r = time_condition(R, c, rows, bs, reps, cal_stats)
                print("[time]", json.dumps(r), flush=True)
                res.append(r)
                json.dump(res, open(out_dir / f"timing_g{args.group}.json", "w"), indent=1)
        return
    banks = {}
    needed_banks = {c["policy"].get("bank") for c in conds if c["policy"]["type"] == "replay"}
    for c in conds:
        for split, sp in c.get("splits", cfg["splits"]).items():
            rows = load_rows(args.data, split, sp.get("limit") if isinstance(sp, dict) else None)
            tag = f"{c['id']}__{split}"
            if (out_dir / f"{tag}.summary.json").exists() and c["id"] not in needed_banks:
                print("[skip]", tag, flush=True)
                continue
            if c["id"] in needed_banks:
                c = dict(c, keep_bank=True)
            run_condition(R, dict(c, K=sp["K"]) if "K" in sp else c, split, rows, cfg, out_dir, banks, cal_stats)


if __name__ == "__main__":
    main()
