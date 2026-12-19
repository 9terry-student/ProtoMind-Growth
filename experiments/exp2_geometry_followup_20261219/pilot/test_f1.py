import json
import math

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import f1
from exp2.engine import Runner, freeze


class Tokenizer:
    vocab = list("0123456789") + [" ", " -", "-", ".", "Answer", ":", "x", "y", "stop",
                                  "<think>", "</think>", "<|im_end|>", "<|endoftext|>", "late"]
    pad_token_id = 22

    def __len__(self):
        return len(self.vocab)

    def convert_tokens_to_ids(self, token):
        return self.vocab.index(token)

    def __call__(self, text, **kwargs):
        if text == "\nAnswer:":
            return {"input_ids": [14, 15]}
        return {"input_ids": [self.vocab.index(text)] if text in self.vocab else [14, 14]}

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)


@pytest.fixture(scope="module")
def runner():
    tok = Tokenizer()
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                      head_dim=8, tie_word_embeddings=False)
    with torch.random.fork_rng(devices=[]):
        model = Qwen3ForCausalLM(cfg).eval()
    freeze(model)
    for p in model.parameters():
        p.zero_()
    model.model.norm.weight.fill_(1.)
    e, w = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    e[16, 0] = e[17, 6] = e[18, 5] = e[23, 3] = 1
    e[1, :2] = torch.tensor([0.2, 1.])
    e[2, 6:8] = torch.tensor([0.2, 1.])
    e[14, 2] = e[15, 3] = e[10, 4] = e[3, 5] = e[13, 5] = 1
    w[1, 0] = w[2, 6] = w[14, 1] = w[14, 7] = w[15, 2] = 1
    w[10, 3] = w[3, 4] = w[21, 5] = 1
    R = Runner(model, tok)
    R.build_prompt = lambda expr, mode, variant: (R.text_ids(expr), [1])
    return R


def row(eid, expr="x", answer=3):
    return dict(example_id=eid, original_expression=expr, final_answer=answer)


def test_reference_and_evaluator_only(runner):
    a, b, stopped = f1.run(runner, [row("a"), row("b", answer=-4), row("c", "stop")], "A")
    assert a["position"] == 0 and a["token_id"] == a["nearest_id"] == 1
    assert a["kept"] and a["original_next_id"] == 14 and a["kl"] == 0
    assert a["pred"] == b["pred"] == 3 and a["stop"] == "marker"
    assert a["discrete"] == 3 and a["digit_margin"] > 0 > b["digit_margin"]
    assert stopped["invalid_reason"] == "no_digit_before_eos" and stopped["pred"] == 3
    assert stopped["forward_passes"] == stopped["logical_forward_passes"] + 1
    assert stopped["actual_forwards"] == stopped["forward_passes"] + 1
    assert runner.capture == set() and runner.inject is None
    json.dumps([a, b, stopped], allow_nan=False)


def test_single_intervention_continues_freely(runner):
    r, = f1.run(runner, [row(1)], "Dot")
    assert not r["kept"] and r["nearest_changed"] and r["next_id"] == 21
    assert r["stop"] == "eos" and r["pred"] == 3 and r["steps"] == 2
    assert r["kl"] > 0 > r["delta_logp"]


def test_donors_and_actual_input(runner):
    rows = [row("a"), row("b"), row("c", "y")]
    a, b, c = f1.run(runner, rows, "G:0.25:fixed")
    assert a["source_id"] == "b" and b["source_id"] == "a" and a["match"] == "token_position"
    assert c["match"] == "digit_position" and c["source_id"] in ("a", "b")
    assert c["norm"] == pytest.approx(c["token_norm"])
    assert c["angle"] == pytest.approx(math.atan(.25))
    invalid, = f1.run(runner, [row("alone")], "G:0.25:fixed")
    assert not invalid["eligible"] and invalid["invalid_reason"] == "no_position_donor"


def test_residual_controls_and_endpoints():
    e = torch.tensor([2., 0., 0.], dtype=torch.float64)
    h = torch.tensor([-3., 4., 0.], dtype=torch.float64)
    d = f1._project(h, e)

    def v(arm):
        return f1._vector(f1._arm(arm), e, h, d, "abc", 7)

    assert v("C").tolist() == [-3., 0., 0.]
    assert v("D").tolist() == [0., 2., 0.]
    assert v("E:0.25:raw").tolist() == [2., .5, 0.]
    assert v("H:0.25:raw").tolist() == [2., -.5, 0.]
    assert v("TokenRawNorm").tolist() == [5., 0., 0.]
    assert torch.allclose(v("B"), v("N:1"))
    assert torch.allclose(v("B"), torch.tensor([-1.2, 1.6, 0.], dtype=e.dtype))
    assert v("F:0.25:fixed").norm() == pytest.approx(2.)
    assert v("R:0.5")[0] == pytest.approx(v("N:0.5")[0])
    assert not torch.equal(v("R:0.5"), v("R:0.5:1"))
    with pytest.raises(ValueError, match="degenerate"):
        f1._project(-e, e)


def test_numerical_gate(runner):
    result = f1.gate(runner, [row(1), row(2, "y")])
    assert result["ok"] and result["eligible"] == 2, result
    json.dumps(result, allow_nan=False)


def test_s_bank_matches_only_same_step_token_and_never_self(runner):
    source = f1.bank(runner, [row("donor"), row("other", "y")])
    source = json.loads(json.dumps(source, allow_nan=False))
    rows = [dict(example_id="recipient", original_expression="x"), row("donor")]
    a, b = f1.local(runner, rows, "S", bank=source)
    assert a["donor_id"] == "donor" and a["angle"] == pytest.approx(a["theta"] / 2)
    assert not b["eligible"] and b["invalid_reason"] == "no_exact_bank_donor"
    assert a["pred"] is None and a["stop"] == "first_digit"
    assert a["forward_passes"] == 2 and a["vocab_proj"] == 2
    assert a["actual_forwards"] == a["batch_forward_calls"] == 3
    assert a["actual_vocab_proj"] == a["batch_vocab_calls"] == 4
    source[0]["position"] = 1
    unmatched, = f1.local(runner, rows[:1], "S:0.5", bank=source)
    assert not unmatched["eligible"] and unmatched["kept"] is None


def test_local_mixed_steps_and_soft(runner):
    a, b = f1.local(runner, [row("a"), row("b", "late")], "Soft")
    assert a["eligible"] and a["position"] == 0 and a["original_next_id"] == 14
    assert b["eligible"] and b["position"] == 1 and b["original_next_id"] == 21
    assert b["batch_forward_calls"] == 5 and a["steps"] == 1 and b["steps"] == 2
