"""Single first-digit substitutions in frozen Phase G. Positions are zero-based reasoning steps."""
import hashlib
import math
from contextlib import contextmanager

import torch

from exp2.engine import THOUGHT


STEPS = 256
EPS = 1e-6


def _key(*parts):
    return hashlib.sha256(repr((42, *parts)).encode()).digest()


def _arm(name):
    fields = name.split(":")
    k = fields[0]
    if name in ("A", "B", "C", "D", "TokenRawNorm", "NativeRawNorm", "Soft", "Dot"):
        return k, None, None, 0
    if name in ("S", "S:0.5"):
        return "S", .5, None, 0
    if k in ("E", "F", "G", "H") and len(fields) == 3 and fields[2] in ("fixed", "raw"):
        alpha = float(fields[1])
        if math.isfinite(alpha) and alpha > 0:
            return k, alpha, fields[2], 0
    if k in ("N", "R") and (len(fields) == 2 or (k == "R" and len(fields) == 3)):
        lam = float(fields[1])
        draw = int(fields[2]) if len(fields) == 3 else 0
        if 0 < lam <= 1 and 0 <= draw < 4:
            return k, lam, None, draw
    if k in ("Token", "Native") and len(fields) == 2 and float(fields[1]) in (0.5, 2):
        return k, float(fields[1]), None, 0
    raise ValueError(f"Unknown F1 arm {name!r}; use A for zero, B for N:1")


def _unit(x):
    return x / x.norm()


def _cos(x, y):
    return float((_unit(x) @ _unit(y)).clamp(-1, 1))


def _parallel(h, e):
    return ((h @ e) / (e @ e)) * e


def _project(z, e):
    q = z - _parallel(z, e)
    if not q.norm() > EPS * z.norm():
        raise ValueError("degenerate_orthogonal")
    return _unit(q)


def _random(e, eid, t, draw):
    seed = int.from_bytes(_key(eid, t, draw)[:8], "big")
    gen = torch.Generator().manual_seed(seed)
    return _project(torch.randn(e.shape, generator=gen, dtype=e.dtype), e)


def _arc(e, q, angle):
    return math.cos(angle) * e + math.sin(angle) * e.norm() * q


def _vector(spec, e, h, d, eid, t, donor=None):
    k, x, mode, draw = spec
    if k == "A":
        return e
    if k == "B":
        return e.norm() * _unit(h)
    if k == "C":
        return _parallel(h, e)
    if k == "D":
        return e.norm() * d
    if k == "TokenRawNorm":
        return h.norm() * _unit(e)
    if k == "NativeRawNorm":
        return h
    if k in ("Token", "Native"):
        return x * e.norm() * _unit(e if k == "Token" else h)
    q = _random(e, eid, t, draw) if k in ("F", "R") else d
    if k == "S":
        q = _project(donor, e)
    if k in ("N", "R", "S"):
        return _arc(e, q, x * math.acos(_cos(e, h)))
    if k == "G":
        q = _project(donor, e)
    if k == "H":
        q = -q
    v = e + x * (e.norm() * q)
    return e.norm() * _unit(v) if mode == "fixed" else v


def _donor(i, pool, out):
    target = out[i]
    candidates = [j for j in pool if out[j]["example_id"] != target["example_id"]]
    if not candidates:
        return None
    return min(candidates, key=lambda j: (
        out[j]["token_id"] != target["token_id"],
        _key("donor", target["example_id"], target["position"], out[j]["example_id"])))


def _nearest(R, vectors):
    if not hasattr(R, "_E_rownorm"):
        R._E_rownorm = torch.cat([block.float().norm(dim=1) for block in R.E.split(8192)])
    dots = torch.cat([vectors @ block.float().T for block in R.E.split(8192)], dim=1)
    sims = dots / vectors.norm(dim=1, keepdim=True) / R._E_rownorm
    top = sims.masked_fill(R._E_rownorm == 0, -torch.inf).max(1)
    return zip(top.indices.tolist(), top.values.clamp(-1, 1).tolist())


@contextmanager
def _capture(R):
    old = R.capture, R.capture_all, R.inject, R._cap
    R.capture, R.capture_all, R.inject = {"pre"}, False, None
    try:
        yield
    finally:
        R.capture, R.capture_all, R.inject, R._cap = old


class _FirstDigit:
    needs = {"pre"}

    def __init__(self, rows, arm, checking=False, bank=None):
        self.spec = _arm(arm)
        self.bank = bank
        self.checking = checking
        self.events = {}
        self.kv_unchanged = True
        self.n_steps = self.references = self.extra_proj = self.nearest_calls = self.soft_calls = 0
        self.complete = False
        self.out = [dict(example_id=r["example_id"], recipient_id=r["example_id"], arm=arm,
                         source_id=None, donor_id=None, match=None, position=None, eligible=False,
                         invalid_reason="no_digit", kept=None, nearest_changed=None) for r in rows]

    def start(self, R, st):
        self.seen = torch.zeros(st.B, device=R.device, dtype=torch.bool)
        self.pending = []

    def finish(self, R, st):
        assert not self.pending

    def _reference(self, R, st, ids, active):
        self.references += 1
        snap = R.snapshot(st)
        if self.checking:
            kv = [(layer.keys.clone(), layer.values.clone()) for layer in st.cache.layers]
        try:
            R.forward(st, ids=ids[:, None], valid=active[:, None], col_type=THOUGHT)
            self.reference = R.diag_logits(st.post)[self.pending]
            self.ref_post = st.post[self.pending]
        finally:
            R.restore(st, snap)
        if self.checking:
            self.kv_unchanged &= all(torch.equal(layer.keys, k) and torch.equal(layer.values, v)
                                     for layer, (k, v) in zip(st.cache.layers, kv))

    def _after(self, st, logits):
        ix = self.pending
        new = logits[ix].log_softmax(-1)
        orig = self.reference.log_softmax(-1) if self.reference is not None else new
        lp, orig_id = orig.max(1)
        delta = new.gather(1, orig_id[:, None]).flatten() - lp
        kl = (orig.exp() * (orig - new)).sum(1)
        for j, i in enumerate(ix):
            post, pre = st.post[i], st.cap["pre"][i]
            ref = self.ref_post[j] if self.reference is not None else post
            next_id = int(new[j].argmax())
            self.out[i].update(original_next_id=int(orig_id[j]), next_id=next_id,
                               kept=next_id == int(orig_id[j]), original_next_p=float(lp[j].exp()),
                               kl=float(kl[j]), delta_logp=float(delta[j]),
                               after_pre_norm=float(pre.norm()), after_post_norm=float(post.norm()),
                               after_pre_post_cos=_cos(pre, post), original_post_cos=_cos(ref, post))
        self.pending = []

    def next(self, R, st, t, active):
        self.n_steps += 1
        counted = active
        if self.pending:
            counted = active.clone()
            counted[self.pending] = True
        logits = R.logits(st.post, st, counted)
        ids = logits.argmax(-1)
        st.n_argmax += active.long()
        if self.pending:
            self._after(st, logits)
        emb = R.E[ids].float()
        disc = torch.ones_like(active)
        step = dict(embeds=emb, ids=ids, discrete=disc)
        if self.complete:
            return step
        first = active & ~self.seen & torch.isin(ids, R.digit_ids)
        self.seen |= first
        ix = first.nonzero().flatten().tolist()
        if not ix:
            return step
        self.complete = bool((self.seen | ~active).all())
        k = self.spec[0]
        pool = {}
        states = torch.stack([emb[ix], st.post[ix], st.cap["pre"][ix]], 1).cpu().double()
        for i, (e, h, pre) in zip(ix, states):
            r = self.out[i]
            r.update(position=t, token_id=int(ids[i]), rope_position=int(st.next_pos[i]),
                     token_norm=float(e.norm()), post_norm=float(h.norm()), pre_norm=float(pre.norm()))
            if t == STEPS - 1:
                r["invalid_reason"] = "no_next_step"
                continue
            if not min(e.norm(), h.norm(), pre.norm()) > EPS:
                r["invalid_reason"] = "zero_norm"
                continue
            try:
                d = _project(h, e)
            except ValueError as exc:
                r["invalid_reason"] = str(exc)
                continue
            pool[i] = e, h, d, pre
            r.update(pre_post_cos=_cos(pre, h), pre_token_cos=_cos(pre, e),
                     post_token_cos=_cos(h, e), theta=math.acos(_cos(e, h)),
                     residual_norm=float((h - _parallel(h, e)).norm()))
        if k == "Soft" and pool:
            p = logits[list(pool)].softmax(-1)
            soft = sum(a @ b.float() for a, b in zip(p.split(8192, 1), R.E.split(8192))).cpu().double()
            self.soft_calls += 1
        for j, (i, (e, h, d, pre)) in enumerate(pool.items()):
            r = self.out[i]
            eid = r["example_id"]
            donor = None
            if k == "S":
                matches = [b for b in self.bank or () if b["example_id"] != eid
                           and b["token_id"] == r["token_id"] and b["position"] == t]
                if not matches:
                    r["invalid_reason"] = "no_exact_bank_donor"
                    continue
                other = min(matches, key=lambda b: _key("bank", eid, t, b["example_id"]))
                donor = torch.tensor(other["post"], dtype=e.dtype)
                r.update(donor_id=other["example_id"], source_id=other["example_id"],
                         source_token_id=other["token_id"], source_position=t, match="bank_token_position")
            elif k == "G":
                src = _donor(i, pool, self.out)
                if src is None:
                    r["invalid_reason"] = "no_position_donor"
                    continue
                other = self.out[src]
                donor = pool[src][2]
                exact = r["token_id"] == other["token_id"]
                r.update(donor_id=other["example_id"], source_id=other["example_id"],
                         source_token_id=other["token_id"], source_position=t,
                         match="token_position" if exact else "digit_position")
            elif k not in ("F", "R", "Dot"):
                r.update(source_id=eid, source_token_id=r["token_id"], source_position=t)
            try:
                if k == "Dot":
                    dot, = R.text_ids(".")
                    v = R.E[dot].cpu().double()
                    r["source_token_id"] = dot
                elif k == "Soft":
                    v = soft[j]
                else:
                    v = _vector(self.spec, e, h, d, eid, t, donor)
            except ValueError as exc:
                r["invalid_reason"] = str(exc)
                continue
            fed = v.to(R.dtype).double()
            if not torch.isfinite(fed).all() or fed.norm() <= EPS:
                r["invalid_reason"] = "invalid_input_norm"
                continue
            self.events[i] = e, h, d
            emb[i] = fed.to(R.device)
            disc[i] = k in ("A", "Dot")
            self.pending.append(i)
            r.update(eligible=True, invalid_reason=None, norm=float(fed.norm()),
                     angle=math.acos(_cos(e, fed)), token_cos=_cos(e, fed),
                     input_post_cos=_cos(fed, h), input_pre_cos=_cos(fed, pre))
        if self.pending:
            self.nearest_calls += 1
            for i, (nn, cos) in zip(self.pending, _nearest(R, emb[self.pending])):
                r = self.out[i]
                r.update(nearest_id=nn, nearest_cos=cos, nearest_angle=math.acos(cos),
                         nearest_changed=nn != r["token_id"])
            self.reference = None
            if k != "A" or self.checking:
                self._reference(R, st, ids, active)
        return step


def _reason(R, rows, arm, checking=False, local_only=False, bank=None):
    policy = _FirstDigit(rows, arm, checking, bank)
    st = R.prefill([R.build_prompt(r["original_expression"], "nonthinking", "concise") for r in rows])

    def stop_at_digit(st, t, active):
        if t > policy.n_steps:
            return
        active &= ~policy.seen
        if policy.pending and not active.any():
            counted = torch.zeros_like(active)
            counted[policy.pending] = True
            policy._after(st, R.logits(st.post, st, counted))
            policy.extra_proj += 1

    early = checking or local_only
    R.run_steps(st, range(1, STEPS + 1) if early else [STEPS], policy,
                on_checkpoint=stop_at_digit if early else None,
                stop_ids=torch.tensor(sorted(R.eos_ids), device=R.device), marker=True)
    return policy, st


def _costs(policy, st, eos, final=False, answer_calls=0, fixed_call=0):
    batch_fwd = 1 + policy.n_steps + policy.references + fixed_call + answer_calls
    batch_proj = (policy.n_steps + policy.extra_proj + policy.references + policy.nearest_calls
                  + policy.soft_calls + answer_calls + int(final))
    for i, r in enumerate(policy.out):
        n = int(st.n_thought[i])
        steps = n + int(st.n_latent[i])
        ref = int(r["eligible"] and (r["arm"] != "A" or policy.checking))
        extra = ref + int(final)
        stop = "eos" if eos[i] else "marker" if st.marker_stop[i] else "budget"
        if not final and r["position"] is not None:
            stop = "first_digit"
        if r["invalid_reason"] == "no_digit":
            r["invalid_reason"] = "no_digit_before_" + stop
        fwd, proj = int(st.n_forward[i]), int(st.n_vocab_proj[i])
        near = int(r["nearest_changed"] is not None)
        proj += int(r["arm"] == "Soft" and r["eligible"])
        r.update(steps=steps, discrete=n, stop=stop, prompt_len=int(st.prompt_len[i]),
                 diagnostic_forwards=extra, diagnostic_vocab_proj=extra + near,
                 forward_passes=fwd, vocab_proj=proj, actual_forwards=fwd + extra,
                 actual_vocab_proj=proj + extra + near, batch_forward_calls=batch_fwd,
                 batch_vocab_calls=batch_proj, kv_entries=int(st.n_tokens[i]))


@torch.no_grad()
def bank(R, rows):
    """Persist the returned list as a fixed dev bank; only valid source events are included."""
    with _capture(R):
        policy, st = _reason(R, rows, "A", local_only=True)
        _costs(policy, st, st.eos_stop.tolist())
        return [dict(policy.out[i], post=policy.events[i][1].tolist())
                for i in range(len(rows)) if i in policy.events]


@torch.no_grad()
def local(R, rows, arm, bank=None):
    """Stop after measuring the next distribution; no answer readout or labels."""
    with _capture(R):
        policy, st = _reason(R, rows, arm, local_only=True, bank=bank)
        _costs(policy, st, st.eos_stop.tolist())
        for r in policy.out:
            r.update(pred=None, digit_margin=None)
        return policy.out


@torch.no_grad()
def run(R, rows, arm):
    """A is the shared zero endpoint, B the native unit-radius endpoint. R:<lambda>[:0..3]."""
    with _capture(R):
        policy, st = _reason(R, rows, arm)
        eos = st.eos_stop.tolist()
        R.drop_eos(st)
        fixed = R.finalize_texts(st, "nonthinking")
        st.phase = "final"
        R.append_texts(st, fixed)
        snap = R.snapshot(st)
        before = R.path_vocab_calls
        preds, texts, lens = R.generate_numeric(st, max_new=6)
        _costs(policy, st, eos, True, R.path_vocab_calls - before, int(any(fixed)))
        R.restore(st, snap)
        R.append_texts(st, [[R.sp_id] for _ in rows])
        digits = [R.text_ids(str(i))[0] for i in range(10)]
        scores = R.diag_logits(st.post)[:, digits].cpu()
        for i, r in enumerate(policy.out):
            gold = int(str(abs(int(rows[i]["final_answer"])))[0])
            margin = float(scores[i, gold] - scores[i, torch.arange(10) != gold].max())
            steps = r["steps"]
            f, a = len(fixed[i]), lens[i]
            drop = int(eos[i])
            r.update(pred=preds[i], answer_text=texts[i], digit_margin=margin,
                     fixed_len=f, n_answer=a, logical_forward_passes=steps - drop + int(f > 0) + a,
                     logical_vocab_proj=steps + a, logical_kv_entries=int(st.prompt_len[i]) + steps - drop + f + a - 1)
        return policy.out


@torch.no_grad()
def gate(R, rows):
    """Check actual first-digit prefixes, including the ID vs embedding branch and KV crop."""
    with _capture(R):
        mixed, _ = _reason(R, rows[:4], "A", True)
        checks = dict(kv_unchanged=mixed.kv_unchanged, zero_reproduced=False,
                      single_mixed=False, random_reproducible=False)
        errors = dict(relative_norm=0., cosine=0., orthogonality=0., native_endpoint=0.,
                      raw_endpoint=0., zero_endpoint=0.)
        if mixed.events:
            first = next(iter(mixed.events))
            single, _ = _reason(R, [rows[first]], "A", True)
            checks["kv_unchanged"] &= single.kv_unchanged
            checks["zero_reproduced"] = all(r["kept"] and abs(r["kl"]) <= EPS
                                            for r in mixed.out + single.out if r["eligible"])
            checks["single_mixed"] = all(single.out[0].get(k) == mixed.out[first].get(k)
                                          for k in ("position", "token_id", "next_id", "eligible"))
            checks["random_reproducible"] = True
        for i, (e, h, d) in mixed.events.items():
            r = mixed.out[i]
            eid, t, theta = r["example_id"], r["position"], r["theta"]
            z = _random(e, eid, t, 0)
            checks["random_reproducible"] &= torch.equal(z, _random(e, eid, t, 0))
            end = _arc(e, d, theta)
            errors["zero_endpoint"] = max(errors["zero_endpoint"], float((_arc(e, d, 0) - e).norm()))
            errors["native_endpoint"] = max(errors["native_endpoint"], float((end/e.norm() - _unit(h)).norm()))
            errors["raw_endpoint"] = max(errors["raw_endpoint"], float((end*h.norm()/e.norm()-h).norm()/h.norm()))
            for q in (d, z):
                errors["orthogonality"] = max(errors["orthogonality"], abs(_cos(e, q)))
                for lam in (0.25, 0.5, 0.75, 1.):
                    v = _arc(e, q, theta * lam).to(R.dtype).double()
                    errors["relative_norm"] = max(errors["relative_norm"], abs(float(v.norm()/e.norm()) - 1))
                    errors["cosine"] = max(errors["cosine"], abs(_cos(e, v) - math.cos(theta * lam)))
        tol = max(EPS, torch.finfo(R.dtype).eps)
        ok = all(checks.values()) and max(errors.values()) <= tol
        return dict(ok=ok, n=len(mixed.out), eligible=len(mixed.events), tolerance=tol,
                    checks=checks, max_errors=errors)
