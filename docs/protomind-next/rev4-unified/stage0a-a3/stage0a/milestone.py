"""Stage 0a temporal-credit path (ii) — REPORT ONLY, not part of the PASS/FAIL verdict.
A milestone parameter theta_m (saved before window m, i.e. trained on windows < m) scores the
agent's own LATER training experience (windows m .. m_next-1), which theta_m has not been
trained on. This is out-of-sample for theta_m but it is NOT the exact online path: the true online
learner changed theta every window and only milestones {0,20,40,80} are stored. Each row's
factual action law nu_t is known (query episodes: even t In-Support, odd t OOD).

Per row t of every query episode: d_hat(h_t, a_t, b) for the row's node grid, factual y_t,
b0 = o_t. Optional evaluator targets (W1 closed form, W2 incremental grid filter) for alignment.
"""
import argparse, io, sys, time
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from .common import ROOTS, FAMILIES, U, nodes, K_NODES, jdump
from .targets import w2_delta

SEGMENTS = ((0, 0, 20), (20, 20, 40), (40, 40, 80))     # (milestone theta, first window, end window)


def row_parts(m, u, b, traces, alt):
    """Per-row effects for all rows (mixture, internal K1, internal K2-mix). Mirrors unified.query."""
    import torch
    o, a, y = traces.unbind(-1)
    h = u.encode(m.k1.gru, traces)
    mu, var = m.k1.predict(h, a, b.parent.k1)
    logs = [-u.nll(mu, var, y)]
    eff = [mu - m.k1.predict(h, alt, b.parent.k1)[0]]
    for i, kind in enumerate(b.kinds):
        strict = kind == "null"
        ws, wc = b.k2_state[:, i], b.k2_operator[:, i]
        v = b.k2_var[:, i, None, None, None]
        lt = m.k2.transition(o, a, strict); mu2 = m.k2.emissions(o, a, ws, wc)
        ll, past, _ = u.log_filter(lt, u.gaussian(mu2, v, y[..., None, None]))
        lt_a = m.k2.transition(o, alt, strict); mu_a = m.k2.emissions(o, alt, ws, wc)
        eff.append(((past[..., :, None] + lt).exp() * mu2).sum((-1, -2)) - ((past[..., :, None] + lt_a).exp() * mu_a).sum((-1, -2)))
        logs.append(ll)
    logs = torch.stack(logs, -1); eff = torch.stack(eff, -1)
    past = torch.cat((torch.zeros_like(logs[:, :1]), logs.cumsum(1)[:, :-1]), 1)
    post = torch.log_softmax(b.log_weights[:, None] + past, -1).exp()
    rel = torch.softmax(b.log_weights[:, None, 1:] + past[..., 1:], -1)
    return (post * eff).sum(-1), eff[..., 0], (rel * eff[..., 1:]).sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True); ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--K", type=int, default=K_NODES)
    ap.add_argument("--roots", type=str, default=""); ap.add_argument("--targets", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(a.source))
    import torch
    import unified as u
    from pm_astra_next import worlds
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    roots = [int(x) for x in a.roots.split(",")] if a.roots else list(ROOTS)
    ai, wi = nodes("in", a.K); ao, wo = nodes("ood", a.K)
    a.out.mkdir(parents=True, exist_ok=True)
    with ZipFile(a.raw) as z:
        for f in FAMILIES:
            for r in roots:
                t0 = time.time(); rec = dict(family=f, root=r, K=a.K, segments=[])
                arrays = {}
                for (ms, w0, w1) in SEGMENTS:
                    m = u.make(U).eval()
                    m.load_state_dict(torch.load(io.BytesIO(z.read(f"jobs/{f}_{r}_{U}/w{ms}_theta.pt")), weights_only=True, map_location="cpu"))
                    S_list = {k: [] for k in ("mix", "k1", "k2")}; Y = []; B0 = []; Dn = []; Dr = []; consist = 0.0
                    with torch.no_grad():
                        for i in range(w0, w1):
                            S, Qn = worlds.train_streams(f, r, i, 4)
                            s, q = torch.from_numpy(S), torch.from_numpy(Qn)
                            p = None
                            for g in range(3):
                                b, _ = m.adapt(s[g], p)
                                tr = q[g]; N, L, _ = tr.shape
                                ood = torch.tensor([t % 2 == 1 for t in range(L)])
                                gk = {k: torch.zeros(N, L, dtype=torch.float64) for k in S_list}
                                for k in range(a.K):
                                    alt = torch.where(ood, torch.tensor(ao[k]), torch.tensor(ai[k])).to(torch.float64).expand(N, L).contiguous()
                                    wk = torch.where(ood, torch.tensor(wo[k]), torch.tensor(wi[k])).to(torch.float64)
                                    fm, e1, e2 = row_parts(m, u, b, tr, alt)
                                    _, eq, _, _ = m.query(b, tr, alt)
                                    consist = max(consist, float((eq - fm).abs().max()))
                                    for key, v in (("mix", fm), ("k1", e1), ("k2", e2)):
                                        gk[key] += wk * v
                                for key in S_list:
                                    S_list[key].append(gk[key].numpy())
                                Y.append(tr[..., 2].numpy()); B0.append(tr[..., 0].numpy())
                                if a.targets:
                                    dn = np.zeros((N, L, a.K))
                                    for n in range(N):
                                        lawi = i * 4 + n; d = worlds.law(f, r, lawi)
                                        acts = tr[n, :, 1].numpy(); ob = np.r_[tr[n, 0, 0].item(), tr[n, :, 2].numpy()]
                                        for t in range(L):
                                            grid = ao if t % 2 == 1 else ai
                                            if f == "W1":
                                                sfun = lambda x: worlds.signal("W1", d, g, x)
                                                dn[n, t] = [0.35 * (sfun(acts[t]) - sfun(bb)) for bb in grid]
                                            else:
                                                from .targets import w2_filter
                                                qg, wp = w2_filter(list(ob[:t + 1]), list(acts[:t]), d, g, worlds)
                                                dn[n, t] = [w2_delta(qg, wp, d, g, float(acts[t]), float(bb), worlds) for bb in grid]
                                    Dn.append(dn)
                                p = b.parent
                    seg = dict(milestone=ms, windows=[w0, w1], mix_vs_query_maxdiff=consist)
                    y = np.stack(Y); b0 = np.stack(B0)
                    for key in S_list:
                        gg = np.stack(S_list[key])            # g(h,a) = E_B d_hat
                        sc = 2 * gg * gg - 4 * gg * (y - b0)
                        arrays[f"S_{key}_w{ms}"] = sc
                        seg[f"mean_S_{key}"] = float(sc.mean())
                    if a.targets:
                        dn = np.stack(Dn); arrays[f"delta_nodes_w{ms}"] = dn
                        wgt = np.stack([wo if t % 2 == 1 else wi for t in range(dn.shape[2])])
                        h_true = np.einsum("...tk,tk->...t", dn, wgt)      # h(a_t) = E_B Delta(a_t, B)
                        seg["mean_null_risk_2h2"] = float((2 * h_true ** 2).mean())
                        for key in S_list:
                            gg = np.stack(S_list[key])
                            seg[f"mean_E2_{key}"] = float((2 * (gg - h_true) ** 2).mean())
                            seg[f"calib_{key}"] = seg[f"mean_S_{key}"] - (seg[f"mean_E2_{key}"] - seg["mean_null_risk_2h2"])
                    rec["segments"].append(seg)
                np.savez_compressed(a.out / f"milestone_{f}_{r}.npz", **arrays)
                rec["seconds"] = time.time() - t0
                jdump(a.out / f"milestone_{f}_{r}.json", rec); print("milestone", f, r, f"{rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
