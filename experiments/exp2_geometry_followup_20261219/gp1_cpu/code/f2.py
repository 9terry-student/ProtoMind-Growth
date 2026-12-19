"""Frozen Qwen3 F2. Each forward uses one original mask/RoPE and one cache per pass."""
from hashlib import sha256
from types import SimpleNamespace

import torch
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask

from exp2.engine import Runner
from exp2.policies import Pause


BLOCK = range(12, 20)
REPEATS = {"normal": 0, "Pause16": 0,
           **{f"{kind}{r}": r for kind in ("PL", "NR") for r in (1, 2, 4)},
           **{name: 2 for name in ("Rotate", "Reverse", "Reset", "Sham",
                                   "Scale2", "Reinject2", "Preserve2")}}
ATOL, RTOL, GEOM = 2e-3, 2e-3, 1e-5
ALPHA, BETA = 0.5, 0.5


def _check(condition, message):
    if not condition:
        raise AssertionError(message)


def _norm(x):
    return x.float().norm(dim=-1, keepdim=True)


def _unit(x):
    n = _norm(x)
    return x / n.masked_fill(n == 0, 1)


def _noise(keys, pos, width):
    gen = torch.Generator(device="cpu")
    z = torch.empty((*pos.shape, width), dtype=torch.float32, device="cpu")
    for i, positions in enumerate(pos.tolist()):
        for j, p in enumerate(positions):
            digest = sha256(f"42:{keys[i]}:{p}:Rotate".encode()).digest()
            gen.manual_seed(int.from_bytes(digest[:8], "big"))
            z[i, j].normal_(generator=gen)
    return z.to(pos.device)


def _rotate(y, h, z):
    a = _unit(y)
    c = (a * _unit(h)).sum(-1, keepdim=True).clamp(-1, 1)
    q = _unit(z - a * (z * a).sum(-1, keepdim=True))
    out = _norm(h) * (c * a + (1 - c.square()).sqrt() * q)
    return torch.where(c.abs() == 1, h, out), c


def _kv(cache, order):
    for j, i in order:
        slot = cache[j].layers[i]
        yield slot.keys
        yield slot.values


class _Blocks:
    def __init__(self, R, keys, arm, audit=False):
        self.model = R.base
        self.keys, self.arm, self.audit = keys, arm, audit
        self.r = REPEATS[arm]
        self.calls, self.norms, self.geometry = [], [], []
        self.failed = torch.zeros(len(keys), dtype=torch.bool, device=R.device)
        self.errors = {}
        self.order = [(0, i) for i in range(20)]
        for j in range(1, self.r + 1):
            self.order.extend((j, i) for i in (reversed(BLOCK) if arm == "Reverse" else BLOCK))
        self.order.extend((0, i) for i in range(20, 28))

    def _error(self, key, err, valid):
        err = err.squeeze(-1).masked_fill(~valid, 0).amax(1)
        self.errors[key] = torch.maximum(self.errors.get(key, err), err)
        self.failed |= ~torch.isfinite(err) | (err > GEOM)

    def __call__(self, *, input_ids, attention_mask, position_ids, past_key_values,
                 use_cache, inputs_embeds=None):
        m, arm = self.model, self.arm
        h = m.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        n = h.size(1)
        valid = attention_mask[:, -n:].bool()
        cache = past_key_values
        if cache is None:
            cache = [DynamicCache(config=m.config) if use_cache else None for _ in range(self.r + 1)]
        mask = create_causal_mask(config=m.config, inputs_embeds=h, attention_mask=attention_mask,
                                  past_key_values=cache[0], position_ids=position_ids)
        rope = m.rotary_emb(h, position_ids)
        expected = attention_mask.cumsum(1)[:, -n:] - 1
        self.failed |= (valid & (position_ids != expected)).any(1)
        if self.audit:
            _check(torch.equal(expected[valid], position_ids[valid]), "position drift")
            _check(attention_mask.size(1) == sum(self.calls) + n, "mask width")
        self.calls.append(n)
        observed, norms = [], []

        def layers(x, j, indices):
            for i in indices:
                x = m.layers[i](x, attention_mask=mask, position_embeddings=rope,
                                position_ids=position_ids, past_key_values=cache[j],
                                use_cache=use_cache)
                observed.append((j, i))
                norms.append(_norm(x).squeeze(-1))
            return x

        x = layers(h, 0, range(12))
        h = y = layers(x, 0, BLOCK)
        nx, ny = _norm(x), _norm(y)
        if len(self.calls) == 1:
            self.geometry.append(ny[:, -1])
        nr = arm.startswith("NR") or arm in ("Reset", "Sham", "Reverse", "Rotate")
        for j in range(1, self.r + 1):
            prev = h
            if nr:
                h = nx * _unit(y if arm == "Reset" else h)
                self._error("input_norm_rel", (_norm(h) / nx - 1).abs(), valid)
            h = layers(h, j, reversed(BLOCK) if arm == "Reverse" else BLOCK)
            if nr or arm == "Preserve2":
                h = ny * _unit(h)
                self._error("output_norm_rel", (_norm(h) / ny - 1).abs(), valid)
            elif arm == "Scale2":
                h = prev + ALPHA * (h - prev)
            elif arm == "Reinject2":
                h = (1 - BETA) * h + BETA * y
            self.failed |= ((_norm(h).squeeze(-1) == 0) & valid).any(1)
            if len(self.calls) == 1:
                a, b = prev[:, -1], h[:, -1]
                self.geometry.append(torch.cat([_norm(b), (_unit(a) * _unit(b)).sum(-1, keepdim=True),
                                                _norm(b - a) / _norm(a)], -1))
        if arm == "Sham":
            h = y
        if arm == "Rotate":
            z = _noise(self.keys, position_ids, h.size(-1))
            if self.audit:
                _check(torch.equal(z, _noise(self.keys, position_ids, h.size(-1))), "Rotate seed")
            rotated, c = _rotate(y, h, z)
            self._error("rotate_cos_abs", ((_unit(rotated) * _unit(y)).sum(-1, keepdim=True) - c).abs(), valid)
            self._error("rotate_norm_rel", (_norm(rotated) / _norm(h) - 1).abs(), valid)
            h = rotated
        out = m.norm(layers(h, 0, range(20, 28)))
        _check(observed == self.order, "layer order or count")
        all_norms = torch.stack(norms + [_norm(out).squeeze(-1)], 1)
        self.failed |= (((all_norms == 0) | ~all_norms.isfinite()) & valid[:, None]).any((1, 2))
        self.norms.append(all_norms[:, 12:20 + 8 * self.r].masked_fill(~valid[:, None], 0))
        if use_cache and self.audit:
            tensors = list(_kv(cache, self.order))
            _check(len({t.data_ptr() for t in tensors}) == 2 * len(self.order), "KV aliases")
            _check(all(t.size(-2) == attention_mask.size(1) for t in tensors), "KV width")
            _check(not self.failed.any(), "invalid position, geometry or activation")
        return SimpleNamespace(last_hidden_state=out, past_key_values=cache if use_cache else None)


class _Pilot(Runner):
    """Reuse EXP2 batching, accounting and numeric greedy without installing hooks on R."""
    def __init__(self, R, rows, arm, audit=False):
        _check(R.L == 28 and not R.base.has_sliding_layers, "expected 28 full-attention layers")
        _check(not R.model.training and not any(p.requires_grad for p in R.model.parameters()),
               "expected frozen eval model")
        _check(R.dtype == torch.float32 and R.base.config._attn_implementation == "sdpa",
               "F2 requires fp32 SDPA")
        _check(not R.capture and R.inject is None, "Runner still has active interventions")
        self.__dict__.update(vars(R))
        self.trace = [] if audit else None
        if arm is not None:
            self.base = _Blocks(R, [r["example_id"] for r in rows], arm, audit)

    def logits(self, h, st, rows=None):
        lg = super().logits(h, st, rows)
        if self.trace is not None:
            self.trace.append(lg)
        if isinstance(self.base, _Blocks):
            self.base.failed |= ~lg.isfinite().all(1)
        return lg

    def decode(self, rows, arm):
        st = self.prefill([self.build_prompt(row["original_expression"]) for row in rows])
        if arm == "Pause16":
            self.run_steps(st, [16], Pause("."))
        return st, self.finalize(st)


@torch.inference_mode()
def run(R, rows, arm):
    p = _Pilot(R, rows, arm)
    st, (preds, texts, lengths) = p.decode(rows, arm)
    b = p.base
    width = st.mask.size(1)
    slots = list(_kv(st.cache, b.order))
    _check(all(t.size(-2) == width for t in slots) and sum(b.calls) == width, "cache/mask mismatch")
    _check(torch.equal(st.mask.sum(1), st.next_pos), "mask/position mismatch")
    kv_bytes = sum(t.nbytes for t in slots) // st.B
    norms = torch.cat(b.norms, -1)
    summary = torch.stack([b.norms[0][:, :, -1], norms.amax(-1),
                           norms.sum(-1) / st.n_tokens[:, None]], -1)
    geom = torch.cat(b.geometry, -1)
    b.failed |= ~geom.isfinite().all(1) | ~summary.isfinite().all((1, 2))
    result = []
    for i, row in enumerate(rows):
        failed = bool(b.failed[i])
        tokens, prompt = int(st.n_tokens[i]), int(st.prompt_len[i])
        result.append(dict(
            example_id=row["example_id"], arm=arm, pred=None if failed else preds[i],
            answer_text=texts[i], answer_tokens=lengths[i], discrete=16 if arm == "Pause16" else 0,
            forward_passes=int(st.n_forward[i]), vocab_proj=int(st.n_vocab_proj[i]),
            prompt_tokens=prompt, fixed_tokens=int(st.n_fixed[i]), processed_tokens=tokens,
            padding=width - tokens, batch_tail_tokens=int(st.n_vocab_proj[i]) - lengths[i],
            layers_per_token=len(b.order), layer_calls=len(b.calls) * len(b.order),
            prefix_layer_applications=prompt * len(b.order), layer_applications=width * len(b.order),
            valid_layer_applications=tokens * len(b.order), kv_bytes=kv_bytes, kv_columns=width,
            valid_mask_count=int(st.mask[i].sum()), next_position=int(st.next_pos[i]),
            instability=failed,
            max_errors=None if failed else {k: float(v[i]) for k, v in b.errors.items()},
            block_layers=[layer for _, layer in b.order[12:20 + 8 * b.r]],
            layer_norms_prompt_last_max_mean=None if failed else summary[i].tolist(),
            prompt_pass_norm_cos_relres=None if failed else [v[i].tolist() for v in b.geometry]))
    return result


@torch.inference_mode()
def gate(R, rows):
    rows = rows[:2]
    _check(rows, "gate needs a dev example")
    report = dict(atol=ATOL, rtol=RTOL, geometry_tol=GEOM, near_tie="no prediction exceptions",
                  examples=[r["example_id"] for r in rows])

    def compare(key, a, b):
        torch.testing.assert_close(a, b, atol=ATOL, rtol=RTOL)
        report[key] = float((a - b).abs().max())

    def trajectory(arm):
        p = _Pilot(R, rows, arm, audit=True)
        st, answer = p.decode(rows, arm)
        _check(torch.isfinite(torch.stack(p.trace)).all(), "nonfinite logits")
        return answer, torch.stack(p.trace)

    for ref, arms in ((None, ("normal", "Sham")), ("NR1", ("Reset",))):
        answers, logits = trajectory(ref)
        for arm in arms:
            other, trace = trajectory(arm)
            _check(answers == other, f"{arm} prediction identity")
            compare(arm + "_logit_max_abs", logits, trace)

    prompts = [R.build_prompt(r["original_expression"])[0] for r in rows]
    suffix = R.text_ids("\n</think>\n\nAnswer:") + [int(R.single_digit_ids[0])]
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(q + suffix, device=R.device) for q in prompts],
        batch_first=True, padding_value=R.pad_id, padding_side="left")
    lengths = torch.tensor([len(q) + len(suffix) for q in prompts], device=R.device)
    mask = (torch.arange(ids.size(1), device=R.device) >= ids.size(1) - lengths[:, None]).long()
    pos = (mask.cumsum(1) - 1).clamp_min(0)

    def full(arm, x, m, p, items):
        path = _Pilot(R, items, arm, audit=True).base
        out = path(input_ids=x, attention_mask=m, position_ids=p, past_key_values=None, use_cache=False)
        _check(not path.failed.any(), "invalid uncached pass")
        return out.last_hidden_state

    for arm in ("NR2", "Rotate", "Reverse"):
        expected = full(arm, ids, mask, pos, rows)
        changed = ids.clone()
        changed[:, -2:] = R.single_digit_ids[1:3]
        prefix = mask[:, :-2].bool()
        compare(arm + "_causal_max_abs", expected[:, :-2][prefix],
                full(arm, changed, mask, pos, rows)[:, :-2][prefix])
        path = _Pilot(R, rows, arm, audit=True).base
        cache, pieces, start = None, [], 0
        for end in (ids.size(1) - len(suffix), ids.size(1) - 1, ids.size(1)):
            out = path(input_ids=ids[:, start:end], attention_mask=mask[:, :end],
                       position_ids=pos[:, start:end], past_key_values=cache, use_cache=True)
            pieces.append(out.last_hidden_state)
            cache, start = out.past_key_values, end
        compare(arm + "_cached_max_abs", expected[mask.bool()], torch.cat(pieces, 1)[mask.bool()])
        report[arm + "_geometry"] = {k: float(v.max()) for k, v in path.errors.items()}
        report[arm + "_kv_pairs"] = len(path.order)
        _check(len(path.order) == 44, "r=2 layer count")
        for i, row in enumerate(rows):
            one = ids[i, mask[i].bool()][None]
            single = full(arm, one, torch.ones_like(one), torch.arange(one.size(1), device=R.device)[None], [row])
            compare(f"{arm}_single_{i}_max_abs", expected[i, mask[i].bool()], single[0])
    report["ok"] = True
    return report
