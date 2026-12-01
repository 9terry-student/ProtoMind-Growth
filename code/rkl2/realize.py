"""RKL-2 state formation by minimal realisation (R012 D12-05). CORE module.

A continuous representation (posterior-mean FIR kernel w of a KSE latent) is turned into a NEW state-space operator whose
state dimension r is not taken from a human family list (the rational family of D12 stops at 2 poles) but formed from the
kernel itself: Ho-Kalman / ERA on the Hankel matrix of the Markov parameters,
    g = w[d0:],  Hk[i, j] = g[1 + i + j],  Hk = U S V',  O = U_r S_r^1/2,  Ctr = S_r^1/2 V_r',
    A = pinv(O[:-1]) O[1:],  B = Ctr[:, 0],  C = O[0],  D = g[0],
then G(z) = z^-d0 (D + C (zI - A)^-1 B) is written as a rational operator (numerator taps d0.., denominator of order r),
which keeps closure under composition (series connection) and can be stored, reused and composed like any operator.
The order r (1..R_MAX) is chosen by the same storage-aware sequential code as every other form."""
import numpy as np
from scipy.signal import ss2tf

R_MAX = 6


def realise(w, r, rel=0.1):
    """returns (b dict, a tuple) of the order-r realisation of kernel w, or None (unstable / degenerate)."""
    a_ = np.abs(w)
    if a_.max() < 1e-12:
        return None
    d0 = int(np.flatnonzero(a_ > rel * a_.max())[0]); g = np.asarray(w[d0:], float)
    m = (len(g) - 1) // 2
    if m < r + 1:
        return None
    Hk = np.array([[g[1 + i + j] for j in range(m)] for i in range(m)])
    U, S, Vt = np.linalg.svd(Hk)
    if S[r - 1] < 1e-9 * S[0]:
        return None
    sq = np.sqrt(S[:r]); O = U[:, :r] * sq; Ct = (Vt[:r].T * sq).T
    A = np.linalg.pinv(O[:-1]) @ O[1:]; B = Ct[:, 0]; C = O[0]
    if np.max(np.abs(np.linalg.eigvals(A))) >= 0.995:
        return None
    num, den = ss2tf(A, B[:, None], C[None, :], np.array([[g[0]]]))
    num = np.atleast_1d(num[0]); den = np.asarray(den, float)
    if not np.all(np.isfinite(num)) or not np.all(np.isfinite(den)):
        return None
    b = {d0 + k: float(v) for k, v in enumerate(num) if abs(v) > 1e-12}
    return b, tuple(float(x) for x in -den[1:])
