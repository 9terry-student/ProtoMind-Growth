import time
import numpy as np
from scipy.stats import t as tdist, norm
from scipy.optimize import minimize_scalar

t0 = time.process_time()

print("== C2: pseudo-true lambda when the new action g(z)=c z + eps z^2 (true chart lambda0=0) ==")
z = np.linspace(-1, 1, 4001)


def phi(lam, v):
    return v if abs(lam) < 1e-12 else np.expm1(lam * v) / lam


def loss(lam, c, eps):
    w, gw = phi(lam, z), phi(lam, c * z + eps * z * z)
    A = np.column_stack([w, np.ones_like(w)])
    r = gw - A @ np.linalg.lstsq(A, gw, rcond=None)[0]
    return np.mean(r * r)


for c in (1.05, 1.25):
    for eps in (0.0, 0.005, 0.02):
        lam_hat = minimize_scalar(lambda l: loss(l, c, eps), bounds=(-3, 3), method="bounded", options={"xatol": 1e-7}).x
        print(f"c={c:.2f} eps={eps:.3f}: lambda_hat={lam_hat:+.4f}  first-order prediction -2eps/(c(c-1))={-2*eps/(c*(c-1)):+.4f}"
              f"  L(0.1)/L''-scale: rms nonaffinity at lambda=0.1, eps=0: {np.sqrt(loss(0.1, c, 0.0)):.2e}")

print("== C4: one-step R2 of identity / wrong-label F / true F on SOW-1 latent ==")
rng = np.random.default_rng(2309201)
GEN = np.array([(1.0, 0.0), (1.0, 0.35), (1.0, -0.35), (1.25, 0.0), (0.8, 0.0), (1.25, 0.35)])
n, T = 36, 5
for trial in range(1):
    a = rng.integers(0, 6, (2000, T)); s = np.empty((2000, T + 1)); s[:, 0] = rng.uniform(-.65, .65, 2000)
    for k in range(T):
        s[:, k + 1] = GEN[a[:, k], 0] * s[:, k] + GEN[a[:, k], 1]
    zt, zn, at = s[:, :-1].ravel(), s[:, 1:].ravel(), a.ravel()
    perm = np.array([0, 2, 1, 4, 3, 5])
    for name, G in (("identity", np.tile([1.0, 0.0], (6, 1))), ("true F", GEN), ("F with +/- swapped", GEN[perm]),
                    ("F with random relabel", GEN[np.random.default_rng(2309202).permutation(6)])):
        pred = G[at, 0] * zt + G[at, 1]
        r2 = 1 - np.mean((zn - pred) ** 2) / zn.var()
        r2inc = 1 - np.mean((zn - pred) ** 2) / np.var(zn - zt)
        print(f"{name:24s} R2(level)={r2:.3f}  R2(increment)={r2inc:+.3f}")

print("== C4: false acceptance P(transfer beats scratch on point estimate) when transfer is worse by eps*sd_d ==")
for nn in (10, 20, 36):
    row = []
    for eps in (0.1, 0.25, 0.5):
        p = norm.cdf(-eps * np.sqrt(nn))
        row.append(f"eps={eps}: single {p:.3f} best-of-5 {1-(1-p)**5:.3f}")
    print(f"n={nn}: " + " | ".join(row))

print("== C5: paired tests on per-episode excess loss, n=36, tau=1, 95% two-sided CI as in structure_outcome ==")


def ci_t(x):
    m, se = x.mean(-1), x.std(-1, ddof=1) / np.sqrt(x.shape[-1])
    q = tdist.ppf(.975, x.shape[-1] - 1)
    return m - q * se, m + q * se


def ci_yuen(x, g=0.2):
    n = x.shape[-1]; k = int(np.floor(g * n)); xs = np.sort(x, -1)
    tm = xs[..., k:n - k].mean(-1)
    lo_v, hi_v = xs[..., [k]], xs[..., [n - k - 1]]
    xw = np.clip(xs, lo_v, hi_v)
    sw = xw.std(-1, ddof=1)
    se = sw / ((1 - 2 * g) * np.sqrt(n))
    q = tdist.ppf(.975, n - 2 * k - 1)
    return tm - q * se, tm + q * se


def ci_huber(x, c=1.345):
    n = x.shape[-1]
    med = np.median(x, -1, keepdims=True)
    s = np.median(np.abs(x - med), -1, keepdims=True) / 0.6745 + 1e-300
    mu = med.copy()
    for _ in range(50):
        u = (x - mu) / s
        wts = np.where(np.abs(u) <= c, 1.0, c / np.abs(u))
        mu = (wts * x).sum(-1, keepdims=True) / wts.sum(-1, keepdims=True)
    u = (x - mu) / s
    psi = np.clip(u, -c, c); dpsi = (np.abs(u) <= c).astype(float)
    se = s[..., 0] * np.sqrt((psi ** 2).mean(-1)) / np.maximum(dpsi.mean(-1), 1e-12) / np.sqrt(n)
    q = tdist.ppf(.975, n - 1)
    return mu[..., 0] - q * se, mu[..., 0] + q * se


R = 4000
rng = np.random.default_rng(2309301)
N36 = 36


def scenario(name, draw):
    x = draw(rng, (R, N36))
    true_mean = draw(np.random.default_rng(2309302), (400000,)).mean()
    out = [f"{name:62s} E[D]~{true_mean:5.2f}"]
    for tn, f in (("t", ci_t), ("yuen20", ci_yuen), ("huber", ci_huber)):
        lo, hi = f(x)
        out.append(f"{tn}: REJ={np.mean(lo > 1):.3f} WITHIN={np.mean(hi <= 1):.3f}")
    print(" | ".join(out))


sd = 2.0
for mu in (1.0, 3.0):
    scenario(f"symmetric t3 noise, mean={mu}", lambda r, sh, mu=mu: mu + sd * r.standard_t(3, sh) / np.sqrt(3))
    scenario(f"symmetric normal noise, mean={mu}", lambda r, sh, mu=mu: mu + sd * r.standard_normal(sh))


def sparse(r, sh, p, S, noise=0.5):
    b = r.random(sh) < p
    heavy = b * (S + 2 * np.sqrt(S) * r.standard_t(3, sh))
    return heavy + noise * r.standard_normal(sh)


for p, S in ((0.15, 6.67), (0.15, 13.3), (0.15, 20.0), (0.30, 6.67)):
    scenario(f"sparse signal p={p}, S={S} (signal eps have t3 cross-term)", lambda r, sh, p=p, S=S: sparse(r, sh, p, S))
mu_ln = -0.5
for shift in (1.0, 2.0):
    scenario(f"right-skew lognormal(sd=1) centred to mean={shift}",
             lambda r, sh, shift=shift: shift + 1.5 * (np.exp(r.normal(0, 1, sh) - 0.5) - 1))
scenario("left-skew: bulk N(1.5,0.5), 10% eps at -5+N(0,2)",
         lambda r, sh: np.where(r.random(sh) < 0.10, -5 + 2 * r.standard_normal(sh), 1.5 + 0.5 * r.standard_normal(sh)))
print(f"cpu_s={time.process_time()-t0:.1f}")
