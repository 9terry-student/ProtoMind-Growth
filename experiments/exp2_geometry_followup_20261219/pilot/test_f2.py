"""CPU-only tiny frozen Qwen3, exact offline tokenizer; no checkpoint weights."""
import json

import pytest
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

import f2
from exp2.engine import MODEL_ID, REVISION, Runner, freeze


ROWS = [{"example_id": "short", "original_expression": "1 + 2"},
        {"example_id": "long", "original_expression": "(123 + 45) * 67 - 89"}]


@pytest.fixture(scope="module")
def runner():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    config = Qwen3Config(vocab_size=len(tok), hidden_size=16, intermediate_size=24,
                         num_hidden_layers=28, num_attention_heads=2, num_key_value_heads=1,
                         head_dim=8, pad_token_id=tok.pad_token_id, attn_implementation="sdpa")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = Qwen3ForCausalLM(config).cpu().eval()
    freeze(model)
    return Runner(model, tok)


def test_cached_causal_identity_and_geometry_gate(runner):
    report = f2.gate(runner, ROWS)
    json.dumps(report, allow_nan=False)
    assert report["ok"] and report["NR2_kv_pairs"] == 44
    assert report["normal_logit_max_abs"] == report["Sham_logit_max_abs"] == 0
    assert report["Reset_logit_max_abs"] == 0
    assert report["Rotate_geometry"]["rotate_cos_abs"] < 1e-5


@pytest.mark.parametrize("arm,r", [
    ("normal", 0), ("PL1", 1), ("PL2", 2), ("PL4", 4), ("NR1", 1), ("NR2", 2),
    ("NR4", 4), ("Rotate", 2), ("Reverse", 2), ("Pause16", 0), ("Reset", 2),
    ("Sham", 2), ("Scale2", 2), ("Reinject2", 2), ("Preserve2", 2)])
def test_all_position_depth_and_cost(runner, arm, r):
    out = f2.run(runner, ROWS, arm)
    json.dumps(out, allow_nan=False)
    assert [o["example_id"] for o in out] == ["short", "long"]
    assert out[0]["padding"] > 0 and out[1]["padding"] == 0
    extra = 16 if arm == "Pause16" else 0
    for o in out:
        assert not o["instability"]
        assert o["discrete"] == extra
        assert o["forward_passes"] == 1 + extra + o["vocab_proj"]
        count = o["prompt_tokens"] + o["fixed_tokens"] + extra + o["vocab_proj"] - 1
        assert count == o["processed_tokens"] == o["valid_mask_count"] == o["next_position"]
        assert o["kv_columns"] == count + o["padding"]
        assert o["layer_applications"] == (28 + 8 * r) * o["kv_columns"]
        assert o["kv_bytes"] == o["layer_applications"] * 2 * 8 * 4
        assert len(o["layer_norms_prompt_last_max_mean"]) == 8 * (r + 1)
        order = list(range(12, 20))
        assert o["block_layers"] == order + (order[::-1] if arm == "Reverse" else order) * r
        if arm.startswith("NR") or arm == "Preserve2":
            norms = [v[0] for v in o["prompt_pass_norm_cos_relres"]]
            assert norms[1:] == pytest.approx([norms[0]] * r, rel=1e-5)


@pytest.mark.parametrize("arm", ["PL2", "Scale2", "Reinject2", "Preserve2"])
def test_actual_prompt_reentry_at_every_token(runner, arm):
    inputs, outputs, tail = [], [], []
    pre = runner.layers[12].register_forward_pre_hook(lambda _, x: inputs.append(x[0]))
    post = runner.layers[19].register_forward_hook(lambda _, x, y: outputs.append(y))
    end = runner.layers[20].register_forward_pre_hook(lambda _, x: tail.append(x[0]))
    try:
        f2.run(runner, ROWS[:1], arm)
    finally:
        pre.remove()
        post.remove()
        end.remove()
    assert inputs[0].size(1) == len(runner.build_prompt("1 + 2")[0])
    y = outputs[0]
    prev = y
    for j in (1, 2):
        torch.testing.assert_close(inputs[j], prev)
        if arm == "Scale2":
            prev = (prev + outputs[j]) / 2
        elif arm == "Reinject2":
            prev = (outputs[j] + y) / 2
        elif arm == "Preserve2":
            prev = torch.nn.functional.normalize(outputs[j], dim=-1) * y.norm(dim=-1, keepdim=True)
        else:
            prev = outputs[j]
    torch.testing.assert_close(tail[0], prev)


def test_arm_switches_leave_runner_and_model_unchanged(runner):
    def hooks():
        return [(tuple(m._forward_pre_hooks), tuple(m._forward_hooks)) for m in runner.model.modules()]

    state, original_hooks = vars(runner).copy(), hooks()
    for arm in ("Rotate", "Reinject2", "Pause16", "normal"):
        f2.run(runner, ROWS, arm)
        assert hooks() == original_hooks
        assert vars(runner).keys() == state.keys()
        assert all(vars(runner)[k] is value for k, value in state.items())
        assert not runner._cap and not runner.capture and runner.inject is None


def test_bad_norm_is_recorded_without_poisoning_runner(runner):
    before = f2.run(runner, ROWS[:1], "normal")
    hook = runner.layers[19].register_forward_hook(lambda _, x, y: torch.zeros_like(y))
    try:
        bad, = f2.run(runner, ROWS[:1], "NR2")
    finally:
        hook.remove()
    assert bad["instability"] and bad["pred"] is None
    json.dumps(bad, allow_nan=False)
    assert before == f2.run(runner, ROWS[:1], "normal")
