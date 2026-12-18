"""Engine correctness tests. Default: tiny random Qwen3 with the real tokenizer (CPU).
EXP2_REAL=1: the real frozen Qwen3-1.7B on CUDA (run at the start of every GPU job)."""
import json
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from exp2.engine import EXPR, FINALIZERS, MODEL_ID, REVISION, Runner, freeze, window_mask  # noqa: E402
from exp2.policies import Greedy, Hidden, Replay, Soft  # noqa: E402
from exp2 import run as runmod  # noqa: E402

REAL = os.environ.get("EXP2_REAL") == "1"
EXPRS = ["(1 + 2) * (2 + 3)", "8 / 2 - 2", "7 * 9 - 7 * (4 + 4)", "5 + 4 * (3 - (4 - 2))"]


@pytest.fixture(scope="module")
def R():
    from transformers import AutoTokenizer
    torch.set_grad_enabled(False)
    if REAL:
        from exp2.engine import load_frozen
        model, tok = load_frozen()
    else:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
        cfg = Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True,
                          max_position_embeddings=4096)
        torch.manual_seed(0)
        model = Qwen3ForCausalLM(cfg).eval()
        freeze(model)
    return Runner(model, tok)


@pytest.fixture(autouse=True)
def _free_memory():
    """Batch states captured in closures form reference cycles; collect them so GPU tests do not accumulate."""
    yield
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def tol(R):
    return dict(atol=2e-3, rtol=2e-3) if REAL else dict(atol=1e-5, rtol=1e-4)


def prompts(R, exprs=EXPRS):
    return [R.build_prompt(e) for e in exprs]


def test_frozen(R):
    assert not any(p.requires_grad for p in R.model.parameters())
    assert not torch.is_grad_enabled()


def test_expr_span(R):
    for e in EXPRS:
        ids, ct = R.build_prompt(e)
        sub = R.tok.decode([i for i, c in zip(ids, ct) if c == EXPR]).strip()
        assert sub == e


def test_greedy_matches_generate(R):
    ps = prompts(R)
    K = 10
    st = R.prefill(ps)
    rec = runmod.Recorder(R, diag_vocab=False)
    R.run_steps(st, [K], Greedy(), None, None, rec, None)
    mine = torch.stack([s["tok_id"] for s in rec.steps], 1).long()
    for i, (ids, _) in enumerate(ps):
        x = torch.tensor([ids], device=R.device)
        g = R.model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=K, do_sample=False,
                             pad_token_id=R.pad_id)[0, len(ids):]
        assert g.tolist() == mine[i, :len(g)].tolist(), i


def test_embeds_equal_ids(R):
    ps = prompts(R)
    a = R.prefill(ps)
    b = R.prefill(ps)
    nxt = R.logits(a.post, a).argmax(-1)
    R.forward(a, ids=nxt[:, None])
    R.forward(b, embeds=R.E[nxt][:, None, :])
    torch.testing.assert_close(a.post, b.post, **tol(R))


def latent_traj(R, ps, K, mask_fn=None, policy=None):
    st = R.prefill(ps)
    rec = runmod.Recorder(R, diag_vocab=False, keep_bank=True)
    R.run_steps(st, [K], policy or Hidden("post", "norm", "mean"), None, mask_fn, rec, None)
    return torch.stack([b[0] for b in rec.bank], 1), st, rec


def test_inject_identity_and_effect(R):
    """Injecting at layer i exactly what layer i would receive is a no-op; injecting something else is not."""
    ps = prompts(R)
    a, b, c = R.prefill(ps), R.prefill(ps), R.prefill(ps)
    e = R.E[:a.B][:, None, :]
    R.capture = {0}
    R.forward(a, embeds=e)
    R.inject = {1: a.cap[0]}
    R.forward(b, embeds=e)
    R.inject = {1: a.cap[0] * 3}
    R.forward(c, embeds=e)
    R.inject = None
    torch.testing.assert_close(a.post, b.post, **tol(R))
    assert not torch.allclose(a.post, c.post, atol=1e-4)


def test_inject_is_closed_loop(R):
    """The injected source must depend on what the previous injection produced (no open-loop base-token copy)."""
    from exp2.policies import Inject
    with pytest.raises(AssertionError):
        Inject(2, 1, "raw")
    ps = prompts(R)
    R.capture = {1, 2, "pre"}
    _, _, rec_a = latent_traj(R, ps, 4, policy=Inject(2, 2, "raw"))

    class Kick(Inject):
        def next(self, R, st, t, active):
            out = super().next(R, st, t, active)
            if t == 0:
                out["inject"] = {self.layer: out["inject"][self.layer] * 3}
            return out

    _, _, rec_b = latent_traj(R, ps, 4, policy=Kick(2, 2, "raw"))
    assert not torch.allclose(rec_a.bank[3][1], rec_b.bank[3][1], atol=1e-4)
    rec = runmod.Recorder(R, diag_vocab=False)
    st = R.prefill(ps)
    R.run_steps(st, [3], Inject(2, "pre"), None, None, rec, None)
    assert rec.cross[1]["total_var"] > 0  # diagnostics measure the injected residual, not the fixed base token


def test_inject_policy_batch_replay_static(R):
    from exp2.policies import Inject, Static
    ps = prompts(R)
    R.capture = {1, 2, "pre"}
    pol = lambda: Inject(2, "pre", "match")
    # one step has no loop amplification: batch must equal single at the engine tolerance
    e1, s1, _ = latent_traj(R, ps, 1, policy=pol())
    for i, p in enumerate(ps[:2]):
        _, ss, _ = latent_traj(R, [p], 1, policy=pol())
        torch.testing.assert_close(s1.post[i], ss.post[0], **tol(R))
    # after 5 closed-loop steps through a high-norm residual, padding-dependent fp32 rounding (GPU) is amplified;
    # bound the relative deviation instead of the absolute one (exact on CPU)
    eb, sb, rec = latent_traj(R, ps, 5, policy=pol())
    for i, p in enumerate(ps[:2]):
        es, ss, _ = latent_traj(R, [p], 5, policy=pol())
        rel = ((sb.post[i] - ss.post[0]).norm() / ss.post[0].norm()).item()
        assert rel < (1e-2 if REAL else 1e-5), f"row {i}: relative deviation {rel:.2e} after 5 inject steps"
    a = R.finalize(sb, "think_answer")[1]
    rp = Replay(rec.bank_entries())
    rp.donors = list(range(len(ps)))
    st2 = R.prefill(ps)
    R.run_steps(st2, [5], rp, None, None, None, None)
    assert R.finalize(st2, "think_answer")[1] == a
    st3 = R.prefill(ps)
    rec3 = runmod.Recorder(R, diag_vocab=False, keep_bank=True)
    R.run_steps(st3, [3], Static(pol()), None, None, rec3, None)
    inj = [b[1] for b in rec3.bank]
    assert torch.equal(inj[0], inj[2]) and rec3.bank[0][2] == 2


def test_batch_equals_single(R):
    ps = prompts(R)
    eb, sb, _ = latent_traj(R, ps, 6)
    for i, p in enumerate(ps):
        es, ss, _ = latent_traj(R, [p], 6)
        torch.testing.assert_close(eb[i], es[0], **tol(R))
        torch.testing.assert_close(sb.post[i], ss.post[0], **tol(R))


def test_masked_columns_are_invisible(R):
    ps = prompts(R)
    a = R.prefill(ps)
    b = R.prefill(ps)
    junk = torch.randn(a.B, 3, R.E.shape[1], device=R.device) * 5
    R.forward(a, embeds=junk.to(R.dtype), valid=torch.zeros(a.B, 3, dtype=torch.bool, device=R.device))
    e = R.E[:a.B][:, None, :]
    R.forward(a, embeds=e)
    R.forward(b, embeds=e)
    torch.testing.assert_close(a.post, b.post, **tol(R))
    assert torch.equal(a.next_pos, b.next_pos)


def test_window_semantics(R):
    ps = prompts(R)
    e_full, s_full, _ = latent_traj(R, ps, 5)
    e_big, s_big, _ = latent_traj(R, ps, 5, window_mask(W=10 ** 6))
    torch.testing.assert_close(e_full, e_big, **tol(R))
    e_0, s_0, _ = latent_traj(R, ps, 5, window_mask(W=0))
    torch.testing.assert_close(e_full[:, :2], e_0[:, :2], **tol(R))  # step 0,1 identical: no older latent yet
    assert not torch.allclose(e_full[:, 3:], e_0[:, 3:], atol=1e-6)


def test_checkpoint_restore_equals_fresh(R):
    ps = prompts(R)
    got = {}

    def cp(st, k, active):
        snap = R.snapshot(st)
        got[k] = R.finalize(st, "think_answer")[1]
        R.restore(st, snap)

    st = R.prefill(ps)
    R.run_steps(st, [0, 2, 5], Hidden("post", "norm", "mean"), cp, None, None, None)
    for k in (0, 2, 5):
        st2 = R.prefill(ps)
        R.run_steps(st2, [k], Hidden("post", "norm", "mean"), None, None, None, None) if k else None
        assert R.finalize(st2, "think_answer")[1] == got[k], k


def test_replay_identity_reproduces(R):
    ps = prompts(R)
    bank_e, st, rec = latent_traj(R, ps, 6)
    a = R.finalize(st, "think_answer")[1]
    rp = Replay(rec.bank_entries())
    rp.donors = list(range(len(ps)))
    st2 = R.prefill(ps)
    R.run_steps(st2, [6], rp, None, None, None, None)
    assert R.finalize(st2, "think_answer")[1] == a


def test_vocab_free_path_has_no_projection(R):
    ps = prompts(R)
    R.capture = {"pre", 1}
    st = R.prefill(ps)
    c0 = R.path_vocab_calls
    R.run_steps(st, [8], Hidden([1, "pre", "post"], "norm", "mean"), None, None,
                runmod.Recorder(R, diag_vocab=True), None)
    assert R.path_vocab_calls == c0
    st = R.prefill(ps)
    R.run_steps(st, [3], Soft(1.0, 4), None, None, None, None)
    assert R.path_vocab_calls == c0 + 3


def test_predictions_do_not_depend_on_labels(R, tmp_path):
    rows = [json.loads(l) for l in open(ROOT / "data" / "dev.jsonl", encoding="utf-8")][:4]
    cond = {"id": "t", "policy": {"type": "hidden", "source": "post", "transform": "norm"}, "K": [0, 3]}
    cfg = {"batch_size": 4, "diag": True}
    s1 = runmod.run_condition(R, cond, "dev", rows, cfg, tmp_path, {}, None)
    rows2 = [dict(r, final_answer=r["final_answer"] + 1) for r in rows]
    cond2 = dict(cond, id="t2")
    runmod.run_condition(R, cond2, "dev", rows2, cfg, tmp_path, {}, None)
    p1 = [json.loads(l)["pred"] for l in open(tmp_path / "t__dev.jsonl")]
    p2 = [json.loads(l)["pred"] for l in open(tmp_path / "t2__dev.jsonl")]
    assert p1 == p2 and s1["n"] == 4


class Script(Greedy):
    """Discrete policy emitting fixed token ids per row (test only)."""

    def __init__(self, seqs):
        self.seqs = seqs

    def next(self, R, st, t, active):
        ids = torch.tensor([s[min(t, len(s) - 1)] for s in self.seqs], device=R.device)
        return self._out(st, R.E[ids].float(), ids=ids, discrete=True)


def test_stop_masks_finished_examples(R):
    """Row 0 stops at step 0 while row 1 keeps running: row 0's finalization (incl. readout, which appends
    no text) must not change with the later masked steps and must equal its unbatched result."""
    ps = [R.build_prompt(EXPRS[0]), R.build_prompt(EXPRS[1], mode="nonthinking")]
    stop_tok = R.think_close_id
    other = R.text_ids(" so")[0]
    pol = lambda: Script([[stop_tok], [other]])
    got = {}

    def cp(st, k, active):
        if k == 1:
            assert not active[0] and active[1]
        for fin in ("think_answer", "readout"):
            snap = R.snapshot(st)
            got[(k, fin)] = R.finalize(st, fin)[1]
            R.restore(st, snap)

    st = R.prefill(ps)
    R.run_steps(st, [1, 4], pol(), cp, None, None, torch.tensor([stop_tok], device=R.device))
    single = {}

    def cp1(st, k, active):
        for fin in ("think_answer", "readout"):
            snap = R.snapshot(st)
            single[fin] = R.finalize(st, fin)[1]
            R.restore(st, snap)

    st1 = R.prefill(ps[:1])
    R.run_steps(st1, [4], Script([[stop_tok]]), cp1, None, None, torch.tensor([stop_tok], device=R.device))
    for fin in ("think_answer", "readout"):
        assert got[(1, fin)][0] == got[(4, fin)][0] == single[fin][0], fin


def test_marker_stop_and_empty_final_text(R):
    ps = prompts(R)[:2]
    a, colon = R.text_ids("Answer")[0], R.text_ids(":")[0]
    other = R.text_ids(" so")[0]
    st = R.prefill(ps)
    R.run_steps(st, [5], Script([[other, a, colon, other], [other, other, other, other]]), None, None, None, None,
                marker=True)
    assert bool(st.marker_stop[0]) and not bool(st.marker_stop[1])
    assert int(st.n_thought[0]) == 3 and int(st.n_thought[1]) == 5
    texts = R.finalize_texts(st, "nonthinking")
    assert texts[0] == [] and texts[1] == R.text_ids("\nAnswer:")


def test_hybrid_accounting(R):
    from exp2.policies import Hybrid, Pause
    ps = prompts(R)
    st = R.prefill(ps)
    R.run_steps(st, [6], Hybrid(Hidden("post"), "even", 0.5), None, None, None, None)
    assert st.n_vocab_proj.tolist() == [3] * len(ps) and st.n_argmax.tolist() == [3] * len(ps)
    assert st.n_latent.tolist() == [3] * len(ps) and st.n_thought.tolist() == [3] * len(ps)
    st = R.prefill(ps)
    R.run_steps(st, [6], Hybrid(Soft(1.0), "digits_latent"), None, None, None, None)
    assert st.n_vocab_proj.tolist() == [6] * len(ps)
    st = R.prefill(ps)
    R.run_steps(st, [4], Hybrid(Pause("."), "even", 1.0), None, None, None, None)
    assert st.n_vocab_proj.tolist() == [0] * len(ps)


def test_linsoft_untied_direction_and_remainder():
    from types import SimpleNamespace
    from exp2.policies import LinSoft

    r = SimpleNamespace(E=torch.tensor([[1., 2.], [2., -1.], [-1., 5.], [2., 2.]]),
                        W=torch.tensor([[1., -1.], [3., 0.], [0., 2.], [0., 3.]]), tok=range(3))
    st = SimpleNamespace(B=3, post=torch.tensor([[1., 2.], [-2., 1.], [0., 0.]]))
    mean = torch.tensor([1., 2.], dtype=torch.float64)
    tangent = torch.tensor([[.25, .75], [-1.75, 6.], [0., 0.]], dtype=torch.float64)
    quadratic = torch.tensor([[.875, .375], [2.875, -6.], [0., 0.]], dtype=torch.float64)
    logits = st.post.double() @ r.W.double().T
    # Dyadic inputs keep the first-order value exactly representable in float32.
    for T in (512, 1024, 2048):
        lin = LinSoft(T)
        lin.start(r, st)
        actual = lin.next(r, st, 0, None)["embeds"].double()
        torch.testing.assert_close(actual, mean + tangent / T, atol=0, rtol=0)
        exact = torch.softmax(logits / T, -1) @ r.E.double()
        torch.testing.assert_close((exact - actual) * T**2, quadratic, atol=22 / T, rtol=0)

    lin = LinSoft("dev")
    lin.start(r, st)
    actual = lin.next(r, st, 0, None)["embeds"].double()
    radius = (10**.5 + 13**.5) / 3
    norm = tangent.norm(dim=1, keepdim=True)
    expected = mean + radius * tangent / (norm + 1e-6)
    torch.testing.assert_close(actual, expected, atol=5e-7, rtol=0)
    torch.testing.assert_close((actual - mean).norm(dim=1, keepdim=True),
                               radius * norm / (norm + 1e-6), atol=5e-7, rtol=0)


def test_linsoft_matches_soft_at_high_temperature(R):
    """Check relative error on the model, including float32 rounding in the transition."""
    from exp2.policies import LinSoft
    st = R.prefill(prompts(R))
    h = st.post.double()
    V, chunk = R.E.shape[0], 16384
    rows = lambda M: [M[i:i + chunk] for i in range(0, V, chunk)]
    z = torch.cat([h @ w.double().T for w in rows(R.W)], 1)  # float64 logits without a full float64 copy of W
    e_mean = sum(e.double().sum(0) for e in rows(R.E)) / V
    errs = []
    for T in ((200.0, 2000.0) if REAL else (20.0, 200.0)):  # real logits span ~40, so linearity needs larger T
        p = torch.softmax(z / T, -1)
        s = sum(p[:, i:i + chunk] @ e.double() for i, e in zip(range(0, V, chunk), rows(R.E)))  # exact soft embedding
        lin = LinSoft(T)
        lin.start(R, st)
        l = lin.next(R, st, 0, None)["embeds"].double()
        errs.append(((s - l).norm(dim=-1) / (s - e_mean).norm(dim=-1)).max().item())
    assert errs[1] < errs[0] / 3 and errs[1] < 0.05, errs  # relative error of the first-order term ~ 1/T
    c0 = R.path_vocab_calls
    lin = LinSoft("dev")
    lin.start(R, st)
    lin.next(R, st, 0, None)
    assert R.path_vocab_calls == c0


def test_numeric_readout_always_integer_and_free_readout_recorded(R, tmp_path):
    """The primary readout is constrained to an integer (never a parse failure, never non-numeric text before the
    digits); the free readout is still recorded; accounting uses the numeric readout."""
    ps = prompts(R)
    st = R.prefill(ps)
    preds, texts, n = R.finalize(st, "think_answer")
    assert all(p is not None for p in preds)
    assert all(t.lstrip(" -")[:1].isdigit() for t in texts), texts
    rows = [json.loads(l) for l in open(ROOT / "data" / "gen_negative.jsonl", encoding="utf-8")][:4]
    s = runmod.run_condition(R, {"id": "num", "policy": {"type": "pause", "token": "."}, "K": [0, 2]}, "gen_negative",
                             rows, {"batch_size": 4, "diag": False}, tmp_path, {}, None)
    out = [json.loads(l) for l in open(tmp_path / "num__gen_negative.jsonl")]
    assert all(r["pred"] is not None and "pred_free" in r for r in out)
    assert all(r["vocab_proj"] == r["n_answer"] for r in out)  # vocab-free trajectory: projections = answer tokens
    assert "acc_free" in s["acc_by_K"]["0"]


def test_reinjection_uses_only_expression_with_matched_positions(R):
    st = R.prefill(prompts(R))
    expr = runmod.final_tokens(R, st, "think_answer", EXPRS, "expression")
    dots = runmod.final_tokens(R, st, "think_answer", EXPRS, "dots")
    for e, d, x, suffix in zip(expr, dots, EXPRS, R.finalize_texts(st, "think_answer")):
        assert R.tok.decode(e) == "\n" + x + R.tok.decode(suffix)
        assert len(e) == len(d)
        assert d[-len(suffix):] == suffix
        assert R.tok.decode(d[:-len(suffix)]) == "\n" + "." * len(R.text_ids(x))


def test_drop_eos_equals_stopping_before_eos(R, tmp_path, monkeypatch):
    """eos_final: an EOS-stopped row read through the final text must equal the same row stopped just before its
    EOS (fresh, unbatched), and its cost must count neither the EOS forward nor its KV entry."""
    ps = [R.build_prompt(EXPRS[1], mode="nonthinking", variant="concise"),
          R.build_prompt(EXPRS[2], mode="nonthinking", variant="concise")]
    x, y, z = (R.text_ids(s)[0] for s in ("4", " -", "2"))
    eos = R.im_end_id
    stop = torch.tensor(sorted(R.eos_ids), device=R.device)
    st = R.prefill(ps)
    R.run_steps(st, [4], Script([[x, y, eos, eos], [x, y, z, z]]), None, None, None, stop, False)
    assert st.eos_stop.tolist() == [True, False]
    snap = R.snapshot(st)
    R.drop_eos(st)
    R.append_texts(st, R.finalize_texts(st, "nonthinking"))
    h_batch = st.post[0].clone()
    p_b, t_b, _ = R.generate_numeric(st)
    R.restore(st, snap)
    assert st.eos_stop.tolist() == [True, False] and st.mask[0, int(st.eos_col[0])] == 1

    ref = R.prefill(ps[:1])
    R.run_steps(ref, [2], Script([[x, y]]), None, None, None, None, False)
    R.append_texts(ref, R.finalize_texts(ref, "nonthinking"))
    torch.testing.assert_close(h_batch, ref.post[0], **tol(R))
    p_r, t_r, _ = R.generate_numeric(ref)
    assert (p_b[0], t_b[0]) == (p_r[0], t_r[0])

    rows = [json.loads(l) for l in open(ROOT / "data" / "dev.jsonl", encoding="utf-8")][:2]
    rows[0]["original_expression"], rows[1]["original_expression"] = EXPRS[1], EXPRS[2]
    monkeypatch.setattr(runmod, "build_policy", lambda *a, **k: Script([[x, y, eos, eos], [x, y, z, z]]))
    cond = {"id": "g", "policy": {"type": "greedy"}, "K": [4], "stop": True, "mode": "nonthinking",
            "variant": "concise", "final": "nonthinking", "eos_final": True}
    runmod.run_condition(R, cond, "dev", rows, {"batch_size": 2, "diag": False}, tmp_path, {}, None)
    out = [json.loads(l) for l in open(tmp_path / "g__dev.jsonl")]
    r0 = out[0]
    assert r0["eos_stop"] and r0["answer_source"] == "final_numeric" and r0["pred"] == p_r[0]
    assert r0["pred_cot"] == 4  # the text-scored answer is still recorded
    fixed = len(R.text_ids(FINALIZERS["nonthinking"][0]))
    assert r0["fixed_len"] == fixed and r0["n_thought"] == 3
    # prefill + the two thoughts + final text + answer tokens after the first; the EOS is neither fed nor cached
    assert r0["forward_passes"] == 1 + 2 + 1 + r0["n_answer"] - 1
    assert r0["kv_entries"] == r0["prompt_len"] + 2 + fixed + r0["n_answer"] - 1
    assert r0["kv_latent_attended"] == 2
    with pytest.raises(AssertionError, match="eos_final needs appended final text"):
        runmod.run_condition(R, dict(cond, id="g2", final="readout"), "dev", rows, {"batch_size": 2, "diag": False},
                             tmp_path, {}, None)


def test_parse_answer_truncates_at_eos(R):
    t = lambda s: R.text_ids(s)
    row = [R.im_end_id] + t("\n2 +")
    assert R.parse_answer(row, "search") == (None, "", 1)
    row = t(" 15") + [R.im_end_id] + t("7")
    p, txt, n = R.parse_answer(row, "anchored")
    assert p == 15 and n == len(t(" 15")) + 1
    row = t(" -3\n") + t("99")
    p, txt, n = R.parse_answer(row, "anchored")
    assert p == -3 and n == len(t(" -3")) + 1
