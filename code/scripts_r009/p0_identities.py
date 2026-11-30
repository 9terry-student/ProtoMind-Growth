"""R9-P0 identities U1-U5 (seeds 972001-972099). Writes analysis_r009/P0_IDENTITIES.json.
U1 conjugate prior from old data == pooled fit (P2').  U2 sufficient-statistic downdate == refit (P6).
U3 finite-word completeness (P10a): equivalent pairs agree on words <= 12; perturbed pairs differ on some word of length <= n1+n2-1.
U4 code-length gains: vectorised Target.gains == explicit refit code-length difference.
U5 evaluator isolation: cps/ imports no world/evaluator package."""
import os, sys, json, itertools, re
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, CODE)
import numpy as np
from cps.core0 import Target

out = {}
rng = np.random.default_rng(972001)
# U1
X1, X2 = rng.normal(size=(40, 5)), rng.normal(size=(30, 5)); w = rng.normal(size=5)
y1, y2 = X1 @ w + 0.1 * rng.normal(size=40), X2 @ w + 0.1 * rng.normal(size=30)
lam = 0.5
P0 = lam * np.eye(5); P1 = P0 + X1.T @ X1; m1 = np.linalg.solve(P1, X1.T @ y1)
post = np.linalg.solve(P1 + X2.T @ X2, P1 @ m1 + X2.T @ y2)
X, y = np.vstack([X1, X2]), np.r_[y1, y2]; pooled = np.linalg.solve(P0 + X.T @ X, X.T @ y)
out["U1_maxdiff"] = float(np.abs(post - pooled).max())
# U2
G, b = X.T @ X, X.T @ y; G2, b2 = G - X2.T @ X2, b - X2.T @ y2
out["U2_maxdiff"] = float(np.abs(np.linalg.solve(P0 + G2, b2) - np.linalg.solve(P0 + X1.T @ X1, X1.T @ y1)).max())
# U3
def words(L, A):
    for l in range(L + 1):
        yield from itertools.product(range(A), repeat=l)
def pred(M, c, z, w):
    for a in w: z = M[a] @ z
    return c @ z
ok_eq, ok_det = 0, 0
r3 = np.random.default_rng(972002)
for trial in range(100):
    n, A = int(r3.integers(2, 5)), 2
    M = [r3.normal(size=(n, n)) / np.sqrt(n) for _ in range(A)]; c = r3.normal(size=n); z = r3.normal(size=n)
    Tm = r3.normal(size=(n, n)) + 2 * np.eye(n); Ti = np.linalg.inv(Tm)
    M2 = [Tm @ m @ Ti for m in M]; c2 = c @ Ti; z2 = Tm @ z                  # similar realisation
    ok_eq += all(abs(pred(M, c, z, w) - pred(M2, c2, z2, w)) < 1e-8 * (1 + abs(pred(M, c, z, w))) for w in words(12 if n < 4 else 9, A))
    M3 = [m.copy() for m in M2]; M3[1] = M3[1] + 1e-3 * r3.normal(size=(n, n))  # perturbed
    ok_det += any(abs(pred(M, c, z, w) - pred(M3, c2, z2, w)) > 1e-12 for w in words(2 * n - 1, A))
out["U3_equivalent_agree"] = f"{ok_eq}/100"; out["U3_perturbed_detected_within_n1+n2-1"] = f"{ok_det}/100"
# U4
r4 = np.random.default_rng(972003); n = 500
y = r4.normal(size=n); base = [np.ones(n), r4.normal(size=n)]; C = r4.normal(size=(n, 6)); y += 0.5 * C[:, 2]
t = Target(y, base); g = t.gains(C); L0 = t.L(); diffs = []
for k in range(6):
    t2 = Target(y, base + [C[:, k]]); diffs.append(L0 - t2.L())
out["U4_maxdiff"] = float(np.abs(g - np.array(diffs)).max())
# U5
bad = []
for f in os.listdir(os.path.join(CODE, "cps")):
    if f.endswith(".py"):
        s = open(os.path.join(CODE, "cps", f), encoding="utf-8").read()
        bad += [f + ":" + m for m in re.findall(r"^\s*(?:from|import)\s+(kcg|kcd|loom0|hcd|kcloom|nous_h|scripts\w*)", s, re.M)]
out["U5_isolation_violations"] = bad
out["PASS"] = bool(out["U1_maxdiff"] < 1e-10 and out["U2_maxdiff"] < 1e-10 and ok_eq == 100 and ok_det == 100 and out["U4_maxdiff"] < 1e-8 and not bad)
os.makedirs(os.path.join(os.path.dirname(CODE), "analysis_r009"), exist_ok=True)
json.dump(out, open(os.path.join(os.path.dirname(CODE), "analysis_r009", "P0_IDENTITIES.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
