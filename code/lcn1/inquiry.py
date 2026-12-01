"""NOUS-LCN-1 interventional identity and value-aware inquiry (Study B; CORE: never imports world / evaluator code).

Identity relation of two functional cells a, b (each with a scalar principle theta, estimated from experience):
  same     one principle:              theta_b = theta_a in every context and under every intervention
  coinc    distinct, equal by chance:  theta_a = mu_a + al_a u + e_a,   theta_b = mu_b + al_b u + e_b  (independent)
  common   distinct, common driver:    theta_a = mu_a + al u,   theta_b = mu_b + al u   (identical natural covariation)
  partial  shared part + own part:     theta_b = theta_a + e_b   (b uses a's principle plus its own component)
u_k: unobserved context variable of experience k (N(0,1)); e: idiosyncratic context deviations (N(0, psi)).
Experiences (actions) and their effect: obs (natural context), do_u (context variable shifted by d_u), do_a (a's own
control shifted by delta: moves b iff same or partial), do_b (moves a iff same).
Every hypothesis is linear-Gaussian in its latents, so the marginal likelihood of all estimates (theta_hat with the
Laplace variance of each fit) is an exact Gaussian; the predictive of a new experience is a Gaussian mixture.
Decisions: tie / untie / partial-tie / abstain with a loss matrix (wrong tie is expensive: contamination spreads;
abstain keeps HOLD at a small cost). Policies: passive, random, EIG (entropy), value-aware (expected decision-loss
reduction minus action cost; stops when no action pays), oracle (evaluation reference only).
Identifiability is decided by the available action menu: with only obs / do_u, 'same' and 'common' predict identical
data for ever (F014-O L6) and the value-aware policy abstains instead of guessing."""
import functools
import numpy as np

H = ("same", "coinc", "common", "partial")
D = ("tie", "untie", "partial", "abstain")
LOSS = np.array([[0, 20, 20, 6], [6, 0, 0, 4], [2, 8, 8, 0], [2.5, 2.5, 2.5, 2.5]], float)     # [decision, hypothesis]
COST = dict(obs=1.0, do_u=2.0, do_a=3.0, do_b=3.0)
PRI = dict(mu=(0.75, 0.1 ** 2), al=0.03 ** 2, psi=0.03 ** 2)


def _rows(h, k, act, delta, du):
    """the two rows (theta_a,k, theta_b,k): (set of Gaussian latents, alpha id, deterministic shift, u-mean, k)."""
    sa = delta if act == "do_a" else 0.0; sb = delta if act == "do_b" else 0.0; um = du if act == "do_u" else 0.0
    ea, eb = f"ea{k}", f"eb{k}"
    if h == "same":
        ra = ({"mu_a", ea}, "a", sa + sb); rb = ra
    elif h == "coinc":
        ra = ({"mu_a", ea}, "a", sa); rb = ({"mu_b", eb}, "b", sb)
    elif h == "common":
        ra = ({"mu_a"}, "a", sa); rb = ({"mu_b"}, "a", sb)
    else:  # partial
        ra = ({"mu_a", ea}, "a", sa); rb = ({"mu_a", ea, eb}, "a", sa + sb)
    return [(r[0], r[1], r[2], um, k) for r in (ra, rb)]


def design(h, acts, delta=0.08, du=1.5):
    return _design(h, tuple(acts), delta, du)


@functools.lru_cache(maxsize=20000)
def _design(h, acts, delta, du):
    """mean m (2K,) and covariance C (2K, 2K) of (theta_a,k, theta_b,k)_k under hypothesis h. The product alpha * u
    (unobserved context variable) is moment-matched: Cov(al u_k, al u_k') = var(al) E[u_k u_k'] [approximation]."""
    rows = [r for k, a in enumerate(acts) for r in _rows(h, k, a, delta, du)]; n = len(rows)
    var = lambda name: PRI["mu"][1] if name.startswith("mu") else PRI["psi"]
    m = np.array([PRI["mu"][0] + r[2] for r in rows]); C = np.zeros((n, n))
    for i, (gi, ai, _, ui, ki) in enumerate(rows):
        for j, (gj, aj, _, uj, kj) in enumerate(rows):
            C[i, j] = sum(var(x) for x in gi & gj)
            if ai == aj:
                C[i, j] += PRI["al"] * ((1.0 if ki == kj else 0.0) + ui * uj)
    return m, C


def loglik(h, acts, y, v):
    m, C = design(h, acts); C = C + np.diag(v); d = y - m
    s, ld = np.linalg.slogdet(C); return float(-0.5 * d @ np.linalg.solve(C, d) - 0.5 * ld - 0.5 * len(y) * np.log(2 * np.pi))


def posterior(acts, y, v, prior=None):
    pr = np.ones(len(H)) / len(H) if prior is None else np.asarray(prior, float)
    lp = np.array([loglik(h, acts, y, v) for h in H]) + np.log(pr + 1e-300); lp -= lp.max(); p = np.exp(lp); return p / p.sum()


def decide(post):
    el = LOSS @ post; return D[int(np.argmin(el))], float(el.min())


def predictive_samples(acts, y, v, post, act, v_new, rng, n=48):
    """samples of the new experience's estimates (2,) from the Gaussian-mixture predictive."""
    out = []
    hs = rng.choice(len(H), size=n, p=post)
    for hi in hs:
        m, C = design(H[hi], list(acts) + [act]); C = C + np.diag(np.r_[v, v_new])
        k = len(y)
        if k:
            S11 = C[:k, :k]; S21 = C[k:, :k]; mu = m[k:] + S21 @ np.linalg.solve(S11, y - m[:k]); Sc = C[k:, k:] - S21 @ np.linalg.solve(S11, S21.T)
        else:
            mu, Sc = m, C
        out.append(rng.multivariate_normal(mu, 0.5 * (Sc + Sc.T)))
    return out


def entropy(p):
    p = p[p > 0]; return float(-(p * np.log(p)).sum())


def choose(policy, acts, y, v, prior, menu, spent, budget, rng, v_new):
    """returns the next action or None (stop)."""
    post = posterior(acts, y, v, prior); afford = [a for a in menu if spent + COST[a] <= budget]
    if not afford:
        return None
    if policy == "passive":
        return "obs" if "obs" in afford and spent + COST["obs"] <= min(budget, 8) else None
    if policy == "random":
        return rng.choice(afford) if spent < 12 else None
    best = None
    for a in afford:
        smp = predictive_samples(acts, y, v, post, a, v_new, rng)
        if policy == "eig":
            val = entropy(post) - np.mean([entropy(posterior(list(acts) + [a], np.r_[y, s], np.r_[v, v_new], prior)) for s in smp])
            net = val / COST[a]
        else:  # value-aware
            cur = decide(post)[1]
            val = cur - np.mean([decide(posterior(list(acts) + [a], np.r_[y, s], np.r_[v, v_new], prior))[1] for s in smp])
            net = val - 0.1 * COST[a]
        if best is None or net > best[0]:
            best = (net, a)
    if policy == "eig":
        return best[1] if post.max() < 0.95 and best[0] > 1e-3 else None
    return best[1] if best[0] > 0 else None
