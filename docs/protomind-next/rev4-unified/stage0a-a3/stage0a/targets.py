"""EVALUATOR-ONLY targets for Stage 0a (numpy/scipy; frozen worlds module). Outputs go only to the
judge (analyze.py), never to score.py or to any model.

Delta*(h,a,b) = E[y | h, do(a)] - E[y | h, do(b)] at the last probe row.
 W1: exact closed form .35*(signal(a)-signal(b))  (identical to the archived fork: noise cancels).
 W2: frozen deterministic midpoint-grid posterior filter (w2_exact_grid_target, G=64), filtered ONCE
     per probe and evaluated at all alternate actions (moments only depend on (a,b)).
"""
import numpy as np
from scipy.special import expit, logsumexp


def w2_filter(obs, acts, d, g, worlds, G=64, radius=6.0):
    """Returns (q_grid, w_prob[2,G]) exactly as in worlds.w2_exact_grid_target before the moments."""
    sigma = 0.015; inv_2s2 = 1.0 / (2.0 * sigma * sigma); half_w = radius * sigma
    mid = (np.arange(G, dtype=np.float64) + 0.5) / G
    lo0 = max(-0.5, obs[0] - half_w); hi0 = min(0.5, obs[0] + half_w)
    q = (-0.5 + mid) if (hi0 <= lo0 + 1e-12) else (lo0 + (hi0 - lo0) * mid)
    lp_q0 = -((obs[0] - q) ** 2) * inv_2s2
    log_w = np.stack([lp_q0 - np.log(2.0), lp_q0 - np.log(2.0)], axis=0); log_w -= logsumexp(log_w)
    for a_t, y_t in zip(acts, obs[1:]):
        q_next = (y_t - half_w) + (2.0 * half_w) * mid
        fv = worlds.signal("W2", d, g, a_t); pf = expit(1.8 * a_t + 0.6 * q)
        m_00 = np.tanh(0.55 * q - 0.45 * fv - 0.15); m_01 = np.tanh(0.55 * q + 0.45 * fv - 0.15)
        m_10 = np.tanh(0.55 * q - 0.45 * fv + 0.15); m_11 = np.tanh(0.55 * q + 0.45 * fv + 0.15)
        lp_stay = np.log(np.maximum(1e-300, 1.0 - pf)); lp_flip = np.log(np.maximum(1e-300, pf))
        t_00 = log_w[0][:, None] + lp_stay[:, None] - ((q_next[None, :] - m_00[:, None]) ** 2) * inv_2s2
        t_10 = log_w[1][:, None] + lp_flip[:, None] - ((q_next[None, :] - m_10[:, None]) ** 2) * inv_2s2
        lw_neg = logsumexp(np.concatenate([t_00, t_10], axis=0), axis=0)
        t_01 = log_w[0][:, None] + lp_flip[:, None] - ((q_next[None, :] - m_01[:, None]) ** 2) * inv_2s2
        t_11 = log_w[1][:, None] + lp_stay[:, None] - ((q_next[None, :] - m_11[:, None]) ** 2) * inv_2s2
        lw_pos = logsumexp(np.concatenate([t_01, t_11], axis=0), axis=0)
        lp_obs = -((y_t - q_next) ** 2) * inv_2s2
        log_w = np.stack([lw_neg + lp_obs, lw_pos + lp_obs], axis=0); log_w -= logsumexp(log_w)
        q = q_next
    return q, np.exp(log_w)


def w2_delta(q, wp, d, g, a, b, worlds):
    mp, _ = worlds.w2_moments(q, 1.0, d, g, a, b); mn, _ = worlds.w2_moments(q, -1.0, d, g, a, b)
    return float(np.sum(wp[1] * mp + wp[0] * mn))


def probe_targets(f, root, Q, A, alt_nodes, worlds):
    """Q [G,L,P,5,3], A [G,L,P] realised alternate, alt_nodes [P,K].
    Returns delta_real [G,L,P], delta_nodes [G,L,P,K]."""
    G, L, P = A.shape; K = alt_nodes.shape[1]
    dr = np.zeros((G, L, P)); dn = np.zeros((G, L, P, K))
    for i in range(L):
        j = 900000 + i; sg = 1 if i < L // 2 else -1
        d = worlds.law(f, root, j, sg)
        for g in range(G):
            for p in range(P):
                tr = Q[g, i, p]; a = float(tr[-1, 1])
                if f == "W1":
                    s = lambda x: worlds.signal("W1", d, g, x)
                    dr[g, i, p] = 0.35 * (s(a) - s(float(A[g, i, p])))
                    dn[g, i, p] = [0.35 * (s(a) - s(float(b))) for b in alt_nodes[p]]
                else:
                    obs = [float(tr[0, 0])] + [float(v) for v in tr[:4, 2]]; acts = [float(v) for v in tr[:4, 1]]
                    q, wp = w2_filter(obs, acts, d, g, worlds)
                    dr[g, i, p] = w2_delta(q, wp, d, g, a, float(A[g, i, p]), worlds)
                    dn[g, i, p] = [w2_delta(q, wp, d, g, a, float(b), worlds) for b in alt_nodes[p]]
    return dr, dn
