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

from exp2.engine import EXPR, MODEL_ID, REVISION, Runner, freeze, window_mask  # noqa: E402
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


def latent_traj(R, ps, K, mask_fn=None):
    st = R.prefill(ps)
    rec = runmod.Recorder(R, diag_vocab=False, keep_bank=True)
    R.run_steps(st, [K], Hidden("post", "norm", "mean"), None, mask_fn, rec, None)
    return torch.stack(rec.bank, 1), st


def test_batch_equals_single(R):
    ps = prompts(R)
    eb, sb = latent_traj(R, ps, 6)
    for i, p in enumerate(ps):
        es, ss = latent_traj(R, [p], 6)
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
    e_full, s_full = latent_traj(R, ps, 5)
    e_big, s_big = latent_traj(R, ps, 5, window_mask(W=10 ** 6))
    torch.testing.assert_close(e_full, e_big, **tol(R))
    e_0, s_0 = latent_traj(R, ps, 5, window_mask(W=0))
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
    bank_e, st = latent_traj(R, ps, 6)
    a = R.finalize(st, "think_answer")[1]
    rp = Replay({i: bank_e[i] for i in range(len(ps))})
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


def test_stop_masks_finished_examples(R):
    """A finished example's later (masked) steps must not change its finalization."""
    ps = prompts(R)[:2]
    st = R.prefill(ps)
    first = R.logits(st.post, st).argmax(-1)
    stop = first[:1]  # example 0 stops at its first greedy token
    got = {}

    def cp(st, k, active):
        snap = R.snapshot(st)
        got[k] = R.finalize(st, "think_answer")[1]
        R.restore(st, snap)

    st = R.prefill(ps)
    R.run_steps(st, [1, 4], Greedy(), cp, None, None, stop)
    assert got[1][0] == got[4][0]
