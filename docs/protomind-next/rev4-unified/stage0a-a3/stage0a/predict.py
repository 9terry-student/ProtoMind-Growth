"""Stage 0a predictions (PyTorch CPU FP64, read-only checkpoints, optimizer.step = 0).
For every observed root and family: w80 Unified (mixture, internal K1, internal K2) and independent
K2Only effect predictions d_hat(h, A_fact, b) at (i) the realised alternate A and (ii) the split's
quadrature nodes. Evaluator targets (d['Y'], d['PF']) are NOT read in this module.

query_parts is copied verbatim from Neon's diagnose_branches.py (Research 006 evidence,
sha256 ff612732...00d5) so that branch readouts are identical to the audited Phase A arrays.
"""
import argparse, io, sys, time
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from .common import ROOTS, FAMILIES, U, K2ONLY, STEPS, probe_node_grid, K_NODES
from .integrity import identity, read_json, require, scalar, sha_json, write_worker


def load(z, name):
    import torch
    return torch.load(io.BytesIO(z.read(name)), weights_only=True, map_location="cpu")


def query_parts(m, u, ev, b, traces, alternate):
    """Neon diagnose_branches.query_parts (verbatim logic)."""
    import torch
    count, probes, length, _ = traces.shape
    t = traces.reshape(-1, length, 3)
    alt = t[:, :, 1].clone()
    alt[:, -1] = alternate.flatten()
    bb = ev.repeat(b, probes)
    o, a, y = t.unbind(-1)
    h = u.encode(m.k1.gru, t)
    mu, var = m.k1.predict(h, a, bb.parent.k1)
    logs = [-u.nll(mu, var, y)]
    effects = [mu[:, -1] - m.k1.predict(h, alt, bb.parent.k1)[0][:, -1]]
    for i, k in enumerate(bb.kinds):
        ws, wc = bb.k2_state[:, i], bb.k2_operator[:, i]
        lt = m.k2.transition(o, a, k == "null")
        mu = m.k2.emissions(o, a, ws, wc)
        var = bb.k2_var[:, i, None, None, None]
        ll, prior, _ = u.log_filter(lt, u.gaussian(mu, var, y[..., None, None]))
        log_t_alt = m.k2.transition(o, alt, k == "null")
        mu_alt = m.k2.emissions(o, alt, ws, wc)
        log_prior = prior[:, -1, :, None]
        ef = ((log_prior + lt[:, -1]).exp() * mu[:, -1] - (log_prior + log_t_alt[:, -1]).exp() * mu_alt[:, -1]).sum((-2, -1))
        effects.append(ef)
        logs.append(ll)
    ll = torch.stack(logs, -1)
    eff = torch.stack(effects, -1)
    pre = bb.log_weights + ll[:, :-1].sum(1)
    post = pre.softmax(-1)
    rel = pre[:, 1:].softmax(-1)
    e1, e2 = eff[:, 0], (rel * eff[:, 1:]).sum(-1)
    full = (eff * post).sum(-1)
    shape = (count, probes)
    return [x.reshape(*shape) for x in (full, e1, e2, post[:, 0])]


def run_root(z, u, ev, f, r, K, checks):
    import torch
    d = load(z, f"eval_data/{f}_{r}.pt")
    S, Q, A = d["S"], d["Q"], d["A"]                      # Y / PF intentionally unused
    G, L, P = A.shape
    altn, _ = probe_node_grid(P, K)
    altn_t = torch.from_numpy(altn).to(torch.float64)
    m = u.make(U).eval(); m.load_state_dict(load(z, f"jobs/{f}_{r}_{U}/w80_theta.pt"))
    mk = u.make(K2ONLY).eval(); mk.load_state_dict(load(z, f"jobs/{f}_{r}_{K2ONLY}/w80_theta.pt"))
    arch_u = load(z, f"jobs/{f}_{r}_{U}/w80_raw.pt")["raw"]
    arch_k = load(z, f"jobs/{f}_{r}_{K2ONLY}/w80_raw.pt")["raw"]
    T_ = len(STEPS)
    out = {k: np.zeros((G, T_, L, P, K)) for k in ("mix_n", "k1_n", "k2_n", "k2only_n")}
    out.update({k: np.zeros((G, T_, L, P)) for k in ("mix_r", "k1_r", "k2_r", "k2only_r", "pi_prefix")})
    rep = []
    p = None; pk = None
    for g in range(G):
        for ti, T in enumerate(STEPS):
            b, _ = m.adapt(S[g, :, :T], p)
            full, e1, e2, pi = query_parts(m, u, ev, b, Q[g], A[g])
            bk, _ = ev.adapt(mk, K2ONLY, S[g, :, :T], pk)
            ek = ev.get_prediction(mk, bk, Q[g], A[g], K2ONLY)[0]
            rep.append(dict(g=g + 1, T=T, mix_vs_archived=float((full - arch_u[g, ti, ..., 4]).abs().max()),
                            k2only_vs_archived=float((ek - arch_k[g, ti, ..., 4]).abs().max())))
            for key, v in (("mix_r", full), ("k1_r", e1), ("k2_r", e2), ("k2only_r", ek), ("pi_prefix", pi)):
                out[key][g, ti] = v.numpy()
            for k in range(K):
                ak = altn_t[:, k].expand(L, P).contiguous()
                fk, e1k, e2k, _ = query_parts(m, u, ev, b, Q[g], ak)
                ekk = ev.get_prediction(mk, bk, Q[g], ak, K2ONLY)[0]
                out["mix_n"][g, ti, ..., k] = fk.numpy(); out["k1_n"][g, ti, ..., k] = e1k.numpy()
                out["k2_n"][g, ti, ..., k] = e2k.numpy(); out["k2only_n"][g, ti, ..., k] = ekk.numpy()
            if checks and g >= 1 and T == 24:
                # future-leak check: last factual y shifted by +17 must not change any node prediction
                q2 = Q[g].clone(); q2[:, :, -1, 2] += 17
                mx = 0.0
                for k in range(K):
                    ak = altn_t[:, k].expand(L, P).contiguous()
                    a0 = query_parts(m, u, ev, b, Q[g], ak); a1 = query_parts(m, u, ev, b, q2, ak)
                    mx = max(mx, max(scalar(float((x - y).abs().max()), "future difference") for x, y in zip(a0[:3], a1[:3])))
                rep[-1]["future_y_shift_node_maxdiff"] = mx
                # gauge check: parent scale gauge (-2.5, both) must leave node predictions unchanged
                bg, _ = m.adapt(S[g, :, :T], ev.scale_p(p, -2.5, "both"))
                mg = 0.0
                for k in range(K):
                    ak = altn_t[:, k].expand(L, P).contiguous()
                    a0 = query_parts(m, u, ev, b, Q[g], ak); a1 = query_parts(m, u, ev, bg, Q[g], ak)
                    mg = max(mg, max(scalar(float((x - y).abs().max()), "gauge difference") for x, y in zip(a0[:3], a1[:3])))
                rep[-1]["parent_gauge_node_maxdiff"] = mg
        p = b.parent; pk = bk.parent
    out["y_fact"] = Q[:, :, :, -1, 2].numpy(); out["o_last"] = Q[:, :, :, -1, 0].numpy()
    out["a_fact"] = Q[:, :, :, -1, 1].numpy(); out["A_real"] = A.numpy(); out["alt_nodes"] = altn
    return out, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True); ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--K", type=int, default=K_NODES)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--roots", type=str, default="")
    ap.add_argument("--context", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.source))
    import torch
    import unified as u, eval_r41 as ev
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True, exist_ok=True)
    roots = [int(x) for x in a.roots.split(",")] if a.roots else list(ROOTS)
    require(len(roots) == len(set(roots)) and all(r in ROOTS for r in roots), "unexpected roots")
    context = read_json(a.context)
    require(torch.__version__ == context["environment"]["torch"], "torch runtime mismatch")
    context_sha = sha_json(context)
    jobs = [(f, r) for r in roots for f in FAMILIES][a.shard::a.shards]
    with ZipFile(a.raw) as z:
        for f, r in jobs:
            t0 = time.time()
            with torch.no_grad():
                arrs, rep = run_root(z, u, ev, f, r, a.K, checks=(r == ROOTS[0]))
            ident = identity("pred", f, r, a.K, context_sha)
            write_worker(a.out, ident, arrs, dict(seconds=time.time() - t0,
                                                 torch=torch.__version__, replay=rep))
            print("pred", f, r, a.K, f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
