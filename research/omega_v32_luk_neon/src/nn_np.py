"""NumPy float32 port of the v3.0 SFK / v3.1 RSL learners (PyTorch unavailable in this platform).

Semantics follow the frozen torch sources exactly where they are observable:
  * parameter names/layout = torch state_dict (Linear y = x W^T + b, nn.GRU gate order r,z,n);
  * initialization reproduces torch.manual_seed + nn.Linear/nn.GRU default init by regenerating
    torch's CPU mt19937 stream and its uniform_real transformation (verified end-to-end against
    v3.1 edge checkpoints in verify_luk.py);
  * Adam(lr, betas=(0.9,0.999), eps=1e-8) single-tensor update and clip_grad_norm_(2.0).
Floating-point summation order differs from MKL, so values match to ~1e-6 rather than bitwise.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

F32 = np.float32
BUS = 12


def seed(*pieces):
    return int.from_bytes(hashlib.sha256("|".join(map(str, pieces)).encode()).digest()[:4], "little")


# ----------------------------------------------------------------------------- torch-identical RNG
class TorchCPUGen:
    """torch.manual_seed(s) CPU generator: mt19937(s & 0xffffffff), uniform_real for float32."""

    def __init__(self, s):
        self.bg = np.random.MT19937(0)
        self.bg._legacy_seeding(int(s) & 0xFFFFFFFF)

    def raw(self, n):
        return self.bg.random_raw(n).astype(np.uint64)

    def uniform(self, shape, lo, hi):
        n = int(np.prod(shape)) if len(shape) else 1
        v = self.raw(n) & np.uint64((1 << 24) - 1)
        x = v.astype(np.float64) * (1.0 / (1 << 24))
        lo32, hi32 = F32(lo), F32(hi)
        diff = np.float64(F32(hi32 - lo32))
        return (x * diff + np.float64(lo32)).astype(F32).reshape(shape)


def linear_init(gen, out_f, in_f):
    bound_w = math.sqrt(3.0) * (math.sqrt(2.0 / (1 + 5)) / math.sqrt(in_f))
    w = gen.uniform((out_f, in_f), -bound_w, bound_w)
    bb = 1.0 / math.sqrt(in_f)
    b = gen.uniform((out_f,), -bb, bb)
    return w, b


def gru_init(gen, inp, hid):
    s = 1.0 / math.sqrt(hid)
    p = {"weight_ih_l0": gen.uniform((3 * hid, inp), -s, s), "weight_hh_l0": gen.uniform((3 * hid, hid), -s, s),
         "bias_ih_l0": gen.uniform((3 * hid,), -s, s), "bias_hh_l0": gen.uniform((3 * hid,), -s, s)}
    p["bias_ih_l0"][hid:2 * hid] = np.linspace(0.0, 3.0, hid, dtype=np.float64).astype(F32)
    return p


# ----------------------------------------------------------------------------- primitives
def sig(x):
    return (1.0 / (1.0 + np.exp(-x))).astype(F32)


def trace_of(obs, act):
    current = obs[:, :-1]
    previous = np.concatenate((np.zeros_like(act[:, :1]), act[:, :-1]), axis=1)
    fast = slow = current[:, 0]
    fs, ss = [], []
    for t in range(current.shape[1]):
        value = current[:, t]
        fast = F32(0.5) * fast + F32(0.5) * value
        slow = F32(0.85) * slow + F32(0.15) * value
        fs.append(fast)
        ss.append(slow)
    return np.concatenate((current, np.stack(fs, 1), np.stack(ss, 1), act, previous), axis=-1).astype(F32)


def gru_fwd(p, x, h0=None):
    W_ih, W_hh, b_ih, b_hh = p["weight_ih_l0"], p["weight_hh_l0"], p["bias_ih_l0"], p["bias_hh_l0"]
    H = W_hh.shape[1]
    B, T, _ = x.shape
    gi = x @ W_ih.T + b_ih
    h = np.zeros((B, H), F32) if h0 is None else h0
    hs = np.empty((B, T, H), F32)
    cache = []
    for t in range(T):
        gh = h @ W_hh.T + b_hh
        r = sig(gi[:, t, :H] + gh[:, :H])
        z = sig(gi[:, t, H:2 * H] + gh[:, H:2 * H])
        hn = gh[:, 2 * H:]
        n = np.tanh(gi[:, t, 2 * H:] + r * hn)
        hnew = (F32(1) - z) * n + z * h
        cache.append((h, r, z, n, hn))
        h = hnew
        hs[:, t] = h
    return hs, cache


def gru_bwd(p, x, cache, dhs):
    W_ih, W_hh = p["weight_ih_l0"], p["weight_hh_l0"]
    H = W_hh.shape[1]
    B, T, _ = x.shape
    dgi = np.empty((B, T, 3 * H), F32)
    dW_hh = np.zeros_like(W_hh)
    db_hh = np.zeros(3 * H, F32)
    dh = np.zeros((B, H), F32)
    for t in range(T - 1, -1, -1):
        h, r, z, n, hn = cache[t]
        dh = dh + dhs[:, t]
        dn = dh * (F32(1) - z)
        dz = dh * (h - n)
        dhprev = dh * z
        da_n = dn * (F32(1) - n * n)
        dr = da_n * hn
        da_r = dr * r * (F32(1) - r)
        da_z = dz * z * (F32(1) - z)
        dgh = np.concatenate((da_r, da_z, da_n * r), axis=1)
        dgi[:, t] = np.concatenate((da_r, da_z, da_n), axis=1)
        dW_hh += dgh.T @ h
        db_hh += dgh.sum(0)
        dh = dhprev + dgh @ W_hh
    xf = x.reshape(B * T, -1)
    dgf = dgi.reshape(B * T, -1)
    return {"weight_ih_l0": dgf.T @ xf, "weight_hh_l0": dW_hh, "bias_ih_l0": dgf.sum(0), "bias_hh_l0": db_hh}, \
        (dgf @ W_ih).reshape(B, T, -1)


def lin(p, k, x):
    return x @ p[k + ".weight"].T + p[k + ".bias"]


def lin_bwd(p, k, x, dy, g):
    xf, df = x.reshape(-1, x.shape[-1]), dy.reshape(-1, dy.shape[-1])
    g[k + ".weight"] = g.get(k + ".weight", 0) + df.T @ xf
    g[k + ".bias"] = g.get(k + ".bias", 0) + df.sum(0)
    return dy @ p[k + ".weight"]


# ----------------------------------------------------------------------------- learners
class Child:
    """SFK Child / RSL StatefulChild (state, trace, window, wide); state_dict-compatible."""

    def __init__(self, kind, init, params=None):
        self.kind, self.initial_seed = kind, init
        if params is not None:
            self.p = {k: np.asarray(v, F32).copy() for k, v in params.items()}
            return
        g = TorchCPUGen(seed("child_init", init, kind))
        p = {}
        width = 36 if kind == "wide" else 20
        if kind in ("state", "wide"):
            p.update({"cell." + k: v for k, v in gru_init(g, 7 + BUS, width).items()})
        if kind == "trace":
            p["project.0.weight"], p["project.0.bias"] = linear_init(g, 40, 18)
            p["project.2.weight"], p["project.2.bias"] = linear_init(g, 20, 40)
        if kind == "window":
            p["project.0.weight"], p["project.0.bias"] = linear_init(g, 11, 32 * 7)
            p["project.2.weight"], p["project.2.bias"] = linear_init(g, 20, 11)
        p["read.0.weight"], p["read.0.bias"] = linear_init(g, 26, width + 7)
        p["read.2.weight"], p["read.2.bias"] = linear_init(g, 4, 26)
        p["read.2.weight"][:] = 0
        p["read.2.bias"][:] = 0
        self.p = p

    def fresh(self):
        return Child(self.kind, self.initial_seed)

    def copy(self):
        return Child(self.kind, self.initial_seed, self.p)

    def nparams(self):
        return sum(v.size for v in self.p.values())

    def cellp(self):
        return {k[5:]: v for k, v in self.p.items() if k.startswith("cell.")}

    def forward(self, item, bus=None, need_cache=False):
        obs, act, trace = item
        local = np.concatenate((obs[:, :-1], act), axis=-1)
        c = {"local": local}
        if self.kind in ("state", "wide"):
            if bus is None:
                bus = np.zeros((*local.shape[:-1], BUS), F32)
            x = np.concatenate((local, bus), -1)
            state, gc = gru_fwd(self.cellp(), x)
            c.update(x=x, gc=gc)
        elif self.kind == "trace":
            a0 = lin(self.p, "project.0", trace)
            h0 = np.tanh(a0)
            state = np.tanh(lin(self.p, "project.2", h0))
            c.update(inp=trace, h0=h0)
        else:
            B, T, D = local.shape
            pad = np.concatenate((np.zeros((B, 31, D), F32), local), 1)
            idx = np.arange(T)[:, None] + np.arange(32)[None, :]
            win = pad[:, idx, :]                      # B,T,32,D
            hist = win.transpose(0, 1, 3, 2).reshape(B, T, D * 32)
            h0 = np.tanh(lin(self.p, "project.0", hist))
            state = np.tanh(lin(self.p, "project.2", h0))
            c.update(inp=hist, h0=h0)
        z = np.concatenate((state, local), -1)
        r0 = np.tanh(lin(self.p, "read.0", z))
        out = lin(self.p, "read.2", r0)
        c.update(state=state, z=z, r0=r0)
        return (out, state[..., :BUS], c) if need_cache else (out, state[..., :BUS])

    def backward(self, c, dout):
        g = {}
        dr0 = lin_bwd(self.p, "read.2", c["r0"], dout, g)
        dz = lin_bwd(self.p, "read.0", c["z"], dr0 * (F32(1) - c["r0"] ** 2), g)
        W = c["state"].shape[-1]
        dstate = dz[..., :W]
        if self.kind in ("state", "wide"):
            gg, _ = gru_bwd(self.cellp(), c["x"], c["gc"], dstate)
            g.update({"cell." + k: v for k, v in gg.items()})
        else:
            ds = dstate * (F32(1) - c["state"] ** 2)
            dh0 = lin_bwd(self.p, "project.2", c["h0"], ds, g)
            lin_bwd(self.p, "project.0", c["inp"], dh0 * (F32(1) - c["h0"] ** 2), g)
        return g


class WideTrace:
    """v3.1 WideTrace comparator (Parent wide_trace with one forecast head)."""

    def __init__(self, root, params=None):
        self.kind, self.initial_seed = "wide_trace", root
        if params is not None:
            self.p = {k: np.asarray(v, F32).copy() for k, v in params.items()}
            return
        g = TorchCPUGen(seed("parent_init", root, "wide_trace"))
        p = {}
        p["project.0.weight"], p["project.0.bias"] = linear_init(g, 64, 18)
        p["project.2.weight"], p["project.2.bias"] = linear_init(g, BUS, 64)
        p["read.0.0.weight"], p["read.0.0.bias"] = linear_init(g, 24, BUS + 3)
        p["read.0.2.weight"], p["read.0.2.bias"] = linear_init(g, 4, 24)
        for _ in range(2):   # heads 1,2 consume RNG and are then deleted
            linear_init(g, 24, BUS + 3)
            linear_init(g, 4, 24)
        self.p = p

    def copy(self):
        return WideTrace(self.initial_seed, self.p)

    def nparams(self):
        return sum(v.size for v in self.p.values())

    def forward(self, item, bus=None, need_cache=False):
        obs, act, trace = item
        h0 = np.tanh(lin(self.p, "project.0", trace))
        hid = lin(self.p, "project.2", h0)
        z = np.concatenate((hid, act), -1)
        r0 = np.tanh(lin(self.p, "read.0.0", z))
        out = lin(self.p, "read.0.2", r0)
        c = dict(trace=trace, h0=h0, z=z, r0=r0)
        return (out, hid, c) if need_cache else (out, hid)

    def backward(self, c, dout):
        g = {}
        dr0 = lin_bwd(self.p, "read.0.2", c["r0"], dout, g)
        dz = lin_bwd(self.p, "read.0.0", c["z"], dr0 * (F32(1) - c["r0"] ** 2), g)
        dh0 = lin_bwd(self.p, "project.2", c["h0"], dz[..., :BUS], g)
        lin_bwd(self.p, "project.0", c["trace"], dh0 * (F32(1) - c["h0"] ** 2), g)
        return g


# ----------------------------------------------------------------------------- loss/optim
def loss_weight(act):
    return (F32(1) + F32(3) * (np.abs(act[..., 2:3]) > F32(0.80)).astype(F32))


def sensory_loss(pred, target, act):
    w = loss_weight(act)
    return float(((pred - target) ** 2 * w).astype(F32).mean(dtype=np.float64))


def sensory_grad(pred, target, act):
    w = loss_weight(act)
    n = pred.size
    return (F32(2.0 / n) * (pred - target) * w).astype(F32)


class Adam:
    def __init__(self, model, lr):
        self.model, self.lr = model, F32(lr)
        self.m = {k: np.zeros_like(v) for k, v in model.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in model.p.items()}
        self.t = 0

    def copy_for(self, model):
        o = Adam(model, float(self.lr))
        o.m = {k: v.copy() for k, v in self.m.items()}
        o.v = {k: v.copy() for k, v in self.v.items()}
        o.t = self.t
        return o

    def step(self, g):
        self.t += 1
        b1, b2, eps = F32(0.9), F32(0.999), F32(1e-8)
        bc1 = 1 - 0.9 ** self.t
        bc2s = math.sqrt(1 - 0.999 ** self.t)
        step = F32(float(self.lr) / bc1)
        for k, p in self.model.p.items():
            gk = g[k]
            self.m[k] += (F32(1) - b1) * (gk - self.m[k])
            self.v[k] = self.v[k] * b2 + (F32(1) - b2) * gk * gk
            denom = np.sqrt(self.v[k]) / F32(bc2s) + eps
            p -= step * self.m[k] / denom

    def hash(self):
        h = hashlib.sha256()
        for k in self.model.p:
            h.update(self.m[k].tobytes())
            h.update(self.v[k].tobytes())
        return h.hexdigest()


def clip(g, max_norm=2.0):
    total = math.sqrt(sum(float(np.square(v, dtype=np.float64).sum()) for v in g.values()))
    coef = min(max_norm / (total + 1e-6), 1.0)
    if coef < 1.0:
        for k in g:
            g[k] = (g[k] * F32(coef)).astype(F32)
    return g


def train(model, opt, item, background, bus, updates):
    target, act = item[0][:, 1:], item[1]
    for _ in range(updates):
        out, _, c = model.forward(item, bus, need_cache=True)
        dout = sensory_grad(background + out, target, act)
        opt.step(clip(model.backward(c, dout)))


def predict(model, item, bus=None):
    return model.forward(item, bus)[0]


def loss(pred, item):
    return sensory_loss(pred, item[0][:, 1:], item[1])


def gain(bg, addition, item):
    return loss(bg, item) - loss(bg + addition, item)


def weights_hash(model):
    h = hashlib.sha256()
    for k in model.p:
        h.update(model.p[k].tobytes())
    return h.hexdigest()


VAR = 0.20
READ = (30, 38, 46)


def fixed_nll(mse):
    return (math.log(2 * math.pi * VAR) + mse / VAR) * 0.5


def scores(pred, obs, query=True):
    target = obs[:, 1:]
    if query:
        pred, target = pred[:, list(READ)], target[:, list(READ)]
    mse = float(np.square(pred - target, dtype=np.float64).mean())
    var = float(np.square(target - target.mean(axis=(0, 1), keepdims=True), dtype=np.float64).mean())
    return {"nll": fixed_nll(mse), "mse": mse, "nmse": mse / max(var, 1e-12)}
