"""Gradient baselines (torch) for R005. ESN-400 and LOOM_full are the inherited R003 numpy implementations
(loom0.baselines.ESN, loom0.core.LoomCore) and are imported, not rewritten.

GRUWM  action-conditioned GRU world model (R004 B-3 port): h_{t+1} = GRU(h_t, [x_t, e(a_t)]),
       x_hat_{t+1} = x_t + W h_{t+1} + b; trained on H-step open-loop loss after a ctx warm-up.
Provenance: EXTERNAL_RESEARCH_AGENT."""
import math
import numpy as np
import torch
from .model import _split, stack_eps

DT = torch.float64


class GRUWM:
    def __init__(self, d_o, m, seed, kh=32, H=10, ctx=10):
        self.d_o, self.m, self.kh, self.H, self.ctx = d_o, m, kh, H, ctx
        torch.manual_seed(int(seed) % (2 ** 62))
        self.cell = torch.nn.GRUCell(d_o + m, kh).double()
        self.out = torch.nn.Linear(kh, d_o).double()
        torch.nn.init.zeros_(self.out.weight); torch.nn.init.zeros_(self.out.bias)
        self.mu = np.zeros(d_o); self.sd = np.ones(d_o); self.steps_done = 0; self.hist = []
        self.rng = np.random.default_rng(int(seed) % (2 ** 32))

    def params(self):
        return list(self.cell.parameters()) + list(self.out.parameters())

    def run(self, X, A, ctx, H):
        """X (B, ctx+1, d_o) context obs (std), A (B, ctx+H) -> predictions (B,H,d_o)."""
        B = X.shape[0]; h = torch.zeros(B, self.kh, dtype=DT)
        oh = torch.nn.functional.one_hot(A, self.m).to(DT)
        for t in range(ctx):
            h = self.cell(torch.cat([X[:, t], oh[:, t]], 1), h)
        x = X[:, ctx]; out = []
        for j in range(H):
            h = self.cell(torch.cat([x, oh[:, ctx + j]], 1), h)
            x = torch.clamp(x + self.out(h), -50, 50); out.append(x)
        return torch.stack(out, 1)

    def train(self, eps, steps=1500, B=64, lr=3e-3, val_every=100, patience=600, lr_min_frac=0.1):
        tr, va = _split(eps)
        if self.steps_done == 0:
            O = np.vstack([e["O"] for e in tr]); self.mu, self.sd = O.mean(0), O.std(0) + 1e-6
        Xtr, Atr = stack_eps(tr); Xva, Ava = stack_eps(va)
        Xt = torch.as_tensor((Xtr - self.mu) / self.sd); At = torch.as_tensor(Atr)
        Xv = torch.as_tensor((Xva - self.mu) / self.sd); Av = torch.as_tensor(Ava)
        T = At.shape[1]; L = self.ctx + self.H
        opt = torch.optim.Adam(self.params(), lr=lr)
        sv = torch.arange(0, T - L + 1, 7); iv = torch.arange(Xv.shape[0])
        vi, vs = iv.repeat_interleave(len(sv)), sv.repeat(len(iv))
        def val():
            with torch.no_grad():
                Xw = torch.stack([Xv[vi, vs + k] for k in range(self.ctx + 1)], 1)
                Aw = torch.stack([Av[vi, vs + k] for k in range(L)], 1)
                tg = torch.stack([Xv[vi, vs + self.ctx + 1 + j] for j in range(self.H)], 1)
                return float(((self.run(Xw, Aw, self.ctx, self.H) - tg) ** 2).mean())
        best = (val(), [p.detach().clone() for p in self.params()]); last = 0; events = []; it = 0
        for it in range(steps):
            for gp in opt.param_groups:
                gp["lr"] = lr * (lr_min_frac + (1 - lr_min_frac) * 0.5 * (1 + math.cos(math.pi * it / steps)))
            i = torch.as_tensor(self.rng.integers(len(tr), size=B)); s = torch.as_tensor(self.rng.integers(0, T - L + 1, size=B))
            Xw = torch.stack([Xt[i, s + k] for k in range(self.ctx + 1)], 1)
            Aw = torch.stack([At[i, s + k] for k in range(L)], 1)
            tg = torch.stack([Xt[i, s + self.ctx + 1 + j] for j in range(self.H)], 1)
            opt.zero_grad(); loss = ((self.run(Xw, Aw, self.ctx, self.H) - tg) ** 2).mean()
            if not torch.isfinite(loss):
                events.append(dict(it=it, event="NONFINITE")); break
            loss.backward(); torch.nn.utils.clip_grad_norm_(self.params(), 10.0); opt.step()
            if (it + 1) % val_every == 0 or it == steps - 1:
                ve = val(); self.hist.append(dict(it=self.steps_done + it + 1, train=float(loss.detach()), val=ve))
                if ve < best[0] - 1e-9:
                    best = (ve, [p.detach().clone() for p in self.params()]); last = it
                elif it - last >= patience:
                    events.append(dict(it=it, event="EARLY_STOP")); break
        with torch.no_grad():
            for p, b in zip(self.params(), best[1]):
                p.copy_(b)
        self.steps_done += it + 1
        return dict(steps_used=it + 1, best_val=best[0], events=events)

    def predict(self, ev):
        with torch.no_grad():
            X = torch.as_tensor((ev["ctxO"] - self.mu) / self.sd)
            ctx = ev["ctxA"].shape[1]
            A = torch.as_tensor(np.concatenate([ev["ctxA"], ev["futA"]], 1))
            return self.run(X, A, ctx, ev["futA"].shape[1]).numpy() * self.sd + self.mu

    def n_params(self):
        return int(sum(p.numel() for p in self.params()))

    def state(self):
        return dict(mu=self.mu, sd=self.sd, params={k: v.detach().numpy() for k, v in
                    list(self.cell.state_dict().items()) + [("out." + k, v) for k, v in self.out.state_dict().items()]})
