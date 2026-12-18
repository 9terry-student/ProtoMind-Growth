"""Transition policies: how the next input vector is produced from the current state.

Each policy declares whether its trajectory uses vocabulary projection (`uses_vocab`) and what statistics it
relies on (`calibration`: 'none' = nothing beyond the frozen model and the current input, 'dev_unsupervised' =
label-free statistics measured on dev prompts). next() returns dict(embeds (B,d) float, discrete (B,) bool,
ids (B,) long or None, mix optional diagnostics).
"""
import math

import torch

EPS = 1e-6


def unit(x):
    return x / (x.norm(dim=-1, keepdim=True) + EPS)


def scale_of(R, st, scale):
    if scale in ("mean", "median", "rms"):
        return R.emb_stats[scale]
    if scale == "example":
        return st.emb_norm_example[:, None]
    return float(scale)


class Policy:
    uses_vocab = False
    calibration = "none"
    needs = frozenset()

    def start(self, R, st):
        pass

    def finish(self, R, st):
        pass

    def _out(self, st, e, ids=None, discrete=False, mix=None):
        d = torch.full((st.B,), bool(discrete), dtype=torch.bool, device=e.device) if isinstance(discrete, bool) else discrete
        return {"embeds": e, "discrete": d, "ids": ids, "mix": mix}


class Hidden(Policy):
    """Vocabulary-free feedback of a hidden representation.
    source: 'post' (after final RMSNorm), 'pre' (last-layer residual before final norm), int layer index
            (residual stream after that decoder layer, 0-based), or a list of these (multi-layer).
    transform: 'raw' | 'norm' (scale * unit vector) | 'cal' (per-dim standardize with dev stats, then map to
               the embedding matrix per-dim mean/std).
    combine (lists): 'mean_unit' (average of unit vectors) or 'sum' (residual accumulation of raw vectors).
    beta: optional residual mixing with the previous fed vector (B9)."""

    def __init__(self, source="post", transform="norm", scale="mean", combine="mean_unit", beta=None, cal=None):
        self.source, self.transform, self.scale, self.combine, self.beta = source, transform, scale, combine, beta
        self.cal = cal
        srcs = source if isinstance(source, list) else [source]
        self.needs = frozenset(s for s in srcs if s != "post")
        if transform == "cal":
            self.calibration = "dev_unsupervised"
            assert cal is not None and not isinstance(source, list)

    def rep(self, st):
        get = lambda s: st.post if s == "post" else st.cap[s]
        if isinstance(self.source, list):
            hs = [get(s) for s in self.source]
            return torch.stack([unit(h) for h in hs]).mean(0) if self.combine == "mean_unit" else torch.stack(hs).sum(0)
        return get(self.source)

    def start(self, R, st):
        self.prev = None

    def next(self, R, st, t, active):
        h = self.rep(st)
        if self.transform == "raw":
            e = h
        elif self.transform == "norm":
            e = scale_of(R, st, self.scale) * unit(h)
        elif self.transform == "cal":
            m, s = self.cal
            e = R.emb_stats["dim_mean"] + R.emb_stats["dim_std"] * (h - m) / (s + EPS)
        else:
            raise ValueError(self.transform)
        if self.beta is not None and self.prev is not None:
            e = e.norm(dim=-1, keepdim=True) * unit(self.beta * unit(e) + (1 - self.beta) * unit(self.prev))
        self.prev = e
        return self._out(st, e)


class Soft(Policy):
    """Expected input embedding under the next-token distribution (B6 full vocab / B7 top-k)."""
    uses_vocab = True

    def __init__(self, T=1.0, topk=None):
        self.T, self.topk = T, topk

    def next(self, R, st, t, active, lg=None):
        lg = (R.logits(st.post, st, active) if lg is None else lg) / self.T
        if self.topk:
            v, ix = lg.topk(self.topk, dim=-1)
            p = torch.softmax(v, -1)
            e = torch.einsum("bk,bkd->bd", p, R.E[ix].float())
        else:
            p = torch.softmax(lg, -1)
            e = p @ R.E.float()
        H = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)
        return self._out(st, e, mix={"maxp": p.max(-1).values, "ent": H, "eff": H.exp()})


def emb_cross_cov(R):
    """mean input embedding e_bar and C = (1/V) sum_i (E_i - e_bar)(W_i - w_bar)^T over the same V rows the soft
    embedding mixes (the full projection), plus the mean deviation norm of the input rows of real tokens.
    Cached on the runner (frozen weights only)."""
    if not hasattr(R, "_emb_cov"):
        V, d, chunk = R.E.shape[0], R.E.shape[1], 16384
        rows = lambda M: (M[i:i + chunk].double() for i in range(0, V, chunk))  # float64 without a full copy
        mx = sum(x.sum(0) for x in rows(R.E)) / V
        my = sum(y.sum(0) for y in rows(R.W)) / V
        C = torch.zeros(d, d, dtype=torch.float64, device=R.E.device)
        for x, y in zip(rows(R.E), rows(R.W)):
            C += (x - mx).T @ (y - my)
        C /= V
        n_real = len(R.tok)
        dev = sum((x - mx).norm(dim=1).sum() for x in rows(R.E[:n_real])) / n_real
        R._emb_cov = (mx.float(), C.float(), float(dev))
    return R._emb_cov


class LinSoft(Policy):
    """B8lin: first-order (high-temperature) expansion of the soft embedding,
    E^T softmax(W h / T) = e_bar + (1/T) C h + O(1/T^2), with C the input/output embedding cross-covariance.
    scale 'dev': rescale the tangent using real-token deviations from the all-row mean and EPS-smoothed
    normalization (not a finite-temperature approximation); float T: the literal first-order term.
    Frozen weights only; no per-step vocabulary projection (C is d x d)."""

    def __init__(self, scale="dev"):
        self.scale = scale

    def start(self, R, st):
        self.mx, self.C, self.dev = emb_cross_cov(R)

    def next(self, R, st, t, active):
        d = st.post @ self.C.T
        e = self.mx + (self.dev * unit(d) if self.scale == "dev" else d / float(self.scale))
        return self._out(st, e)


class Greedy(Policy):
    """Ordinary discrete greedy decoding (explicit thought tokens)."""
    uses_vocab = True

    def next(self, R, st, t, active):
        ids = R.logits(st.post, st, active).argmax(-1)
        st.n_argmax += active.long()
        return self._out(st, R.E[ids].float(), ids=ids, discrete=True)


class Pause(Policy):
    """Fixed existing-token embedding repeated each step (A6)."""

    def __init__(self, token):
        self.token = token

    def start(self, R, st):
        ids = R.text_ids(self.token)
        assert len(ids) == 1, (self.token, ids)
        self.e = R.E[ids[0]].float()

    def next(self, R, st, t, active):
        return self._out(st, self.e[None].expand(st.B, -1).contiguous())


class RandomEmb(Policy):
    """Fresh Gaussian direction each step, scaled to an embedding norm (A7)."""

    def __init__(self, seed=42, scale="mean"):
        self.seed, self.scale = seed, scale
        self.batch_key = 0

    def next(self, R, st, t, active):
        g = torch.Generator(device="cpu").manual_seed(self.seed * 1_000_003 + self.batch_key * 10_007 + t)
        z = torch.randn(st.B, R.E.shape[1], generator=g).to(R.device)
        return self._out(st, scale_of(R, st, self.scale) * unit(z))


class Inject(Policy):
    """Depth-matched injection (B4i): at the new position, the input residual of decoder layer `layer` is
    replaced by the previous position's representation `source` (int m = output of layer m, 'pre', 'post').
    scale 'match' rescales it to the norm of the previous position's own input to that layer (output of
    layer-1); 'raw' uses it as-is. Layers below `layer` see a fixed base-token embedding."""

    def __init__(self, layer, source, scale="match", base="."):
        # a source below `layer` is computed from the base token before the injection: no closed loop
        assert layer >= 1 and (isinstance(source, str) or source >= layer), (layer, source)
        self.layer, self.source, self.scale, self.base = layer, source, scale, base
        need = {source} if source != "post" else set()
        if scale == "match":
            need.add(layer - 1)
        self.needs = frozenset(need)

    def start(self, R, st):
        assert self.layer < R.L and (isinstance(self.source, str) or self.source < R.L)
        ids = R.text_ids(self.base)
        assert len(ids) == 1, (self.base, ids)
        self.e = R.E[ids[0]].float()

    def next(self, R, st, t, active):
        v = st.post if self.source == "post" else st.cap[self.source]
        if self.scale == "match":
            v = st.cap[self.layer - 1].norm(dim=-1, keepdim=True) * unit(v)
        out = self._out(st, self.e[None].expand(st.B, -1).contiguous())
        out["inject"] = {self.layer: v}
        return out


class Static(Policy):
    """First step (input vector and any injected residual) of an inner policy repeated without update (A8)."""

    def __init__(self, inner):
        self.inner = inner
        self.needs = inner.needs
        self.uses_vocab = inner.uses_vocab
        self.calibration = inner.calibration

    def start(self, R, st):
        self.inner.start(R, st)
        self.s0 = None

    def next(self, R, st, t, active):
        if self.s0 is None:
            self.s0 = self.inner.next(R, st, t, active)
        out = self._out(st, self.s0["embeds"])
        if self.s0.get("inject") is not None:
            out["inject"] = self.s0["inject"]
        return out


class Replay(Policy):
    """Open-loop injection of stored steps (A9 shuffled feedback, own-replay check, structural transplants).
    bank: {example_index: {"e": (K, d), "inj": (K, d) or None, "layer": int or None}}; donors set per batch."""

    def __init__(self, bank):
        self.bank = bank
        self.donors = None

    def next(self, R, st, t, active):
        entries = [self.bank[d] for d in self.donors]
        out = self._out(st, torch.stack([b["e"][t] for b in entries]).to(R.device))
        if entries[0]["inj"] is not None:
            out["inject"] = {entries[0]["layer"]: torch.stack([b["inj"][t] for b in entries]).to(R.device)}
        return out


class Hybrid(Policy):
    """Discrete greedy thinking in which some transitions are replaced by an inner continuous policy (Phase G).
    rule 'even': a fraction `ratio` of steps (evenly spread, causal) is continuous for all examples;
    'digits_latent': steps whose greedy token is a digit are continuous; 'nondigits_latent': the converse."""
    uses_vocab = True

    def __init__(self, inner, rule="even", ratio=0.5):
        # per-row rules call the inner policy on the whole batch, so a stateful inner would make rows interact
        assert rule == "even" or not (isinstance(inner, Static) or getattr(inner, "beta", None) is not None), \
            "per-row hybrid rules need a stateless inner policy"
        assert not isinstance(inner, (Inject, Replay)), "hybrid mixes input vectors only; it cannot carry injections"
        self.inner, self.rule, self.ratio = inner, rule, ratio
        self.needs = inner.needs
        self.calibration = inner.calibration

    def start(self, R, st):
        self.inner.start(R, st)

    def _inner(self, R, st, t, active, lg=None):
        if isinstance(self.inner, Soft):
            return self.inner.next(R, st, t, active, lg=lg)["embeds"]
        return self.inner.next(R, st, t, active)["embeds"]

    def next(self, R, st, t, active):
        if self.rule == "even":
            # the schedule is fixed in advance: continuous steps need no vocabulary projection
            if math.floor((t + 1) * self.ratio) > math.floor(t * self.ratio):
                return self._out(st, self._inner(R, st, t, active), discrete=False)
            ids = R.logits(st.post, st, active).argmax(-1)
            st.n_argmax += active.long()
            return self._out(st, R.E[ids].float(), ids=ids, discrete=True)
        lg = R.logits(st.post, st, active)
        ids = lg.argmax(-1)
        st.n_argmax += active.long()
        dig = torch.isin(ids, R.digit_ids)
        lat = dig if self.rule == "digits_latent" else ~dig
        e = R.E[ids].float()
        if bool((lat & active).any()):
            e = torch.where(lat[:, None], self._inner(R, st, t, active, lg), e)
        return self._out(st, e, ids=ids, discrete=~lat)


def build_policy(spec, cal_stats=None, banks=None):
    t = spec["type"]
    if t == "hidden":
        src = spec.get("source", "post")
        key = str(src)
        return Hidden(src, spec.get("transform", "norm"), spec.get("scale", "mean"), spec.get("combine", "mean_unit"),
                      spec.get("beta"), cal=(cal_stats or {}).get(key))
    if t == "soft":
        return Soft(spec.get("T", 1.0), spec.get("topk"))
    if t == "linsoft":
        return LinSoft(spec.get("scale", "dev"))
    if t == "greedy":
        return Greedy()
    if t == "pause":
        return Pause(spec["token"])
    if t == "random":
        return RandomEmb(spec.get("seed", 42), spec.get("scale", "mean"))
    if t == "inject":
        return Inject(spec["layer"], spec["source"], spec.get("scale", "match"), spec.get("base", "."))
    if t == "static":
        return Static(build_policy(spec["inner"], cal_stats, banks))
    if t == "replay":
        return Replay(banks[spec["bank"]])
    if t == "hybrid":
        return Hybrid(build_policy(spec["inner"], cal_stats, banks), spec.get("rule", "even"), spec.get("ratio", 0.5))
    raise ValueError(t)
