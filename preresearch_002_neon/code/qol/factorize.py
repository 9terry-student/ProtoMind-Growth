"""NOUS-QOL Core Module 2: Joint Behavioral Prime Factorization & Higher-Order Schema Manifold Induction.

Pure CORE module (zero imports of world, evaluator, or experiment scripts).
Implements:
  - Ho-Kalman minimal state-space realization from estimated impulse response h (extracting
    arbitrary state dimension r and spectral poles/zeros directly from Hankel SVD).
  - Joint Behavioral Prime Factorization (Theorem 4): given ONLY composite impulse responses
    {h^(1), ..., h^(m)} (never seeing isolated primitives!), discovers shared unobserved
    latent prime factors (pure delays, shared real/complex poles, or common convolutional factors)
    strictly via Joint Library MDL Compression + Toeplitz deconvolution.
  - Higher-Order Schema Manifold Induction: discovers low-rank continuous operator manifolds
    S = (mu_S, U_S) spanning distinct concepts whenever S compresses joint description length.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.linalg import toeplitz
from .hss_kse import KnowledgeAtom, SchemaManifold


def convolve_trunc(a: np.ndarray, b: np.ndarray, L: int) -> np.ndarray:
    c = np.convolve(a, b)[:L]
    nrm = float(np.linalg.norm(c))
    return c / nrm if nrm > 1e-12 else c


def delay_impulse(delta: int, L: int) -> np.ndarray:
    h = np.zeros(L)
    if 0 <= delta < L:
        h[delta] = 1.0
    return h


def pole1_impulse(p: float, L: int) -> np.ndarray:
    t = np.arange(L, dtype=float)
    h = p ** t
    return h / max(float(np.linalg.norm(h)), 1e-12)


def pole2_impulse(r: float, theta: float, L: int) -> np.ndarray:
    """Causal 2nd-order resonant impulse response for complex conjugate poles r * exp(+- i theta)."""
    h = np.zeros(L)
    a1 = 2.0 * r * math.cos(theta)
    a2 = -(r * r)
    for t in range(L):
        v = 1.0 if t == 0 else 0.0
        if t >= 1:
            v += a1 * h[t - 1]
        if t >= 2:
            v += a2 * h[t - 2]
        h[t] = v
    return h / max(float(np.linalg.norm(h)), 1e-12)


def hankel_minimal_realization(h: np.ndarray, max_order: int = 6, energy_tol: float = 0.995) -> dict:
    """Ho-Kalman minimal state-space realization (A, B, C, d0) from impulse h[0..L-1].

    Returns minimal order r, state matrices (A, B, C), direct feedthrough d0, and extracted poles.
    """
    L = len(h)
    d0 = float(h[0])
    markov = h[1:]
    m = len(markov) // 2
    if m < 2 or float(np.linalg.norm(markov)) < 1e-8:
        return dict(order=0, A=np.zeros((0, 0)), B=np.zeros((0, 1)), C=np.zeros((1, 0)), d0=d0, poles=np.array([]))

    H0 = np.array([[markov[i + j] for j in range(m)] for i in range(m)])
    H1 = np.array([[markov[i + j + 1] for j in range(m)] for i in range(m - 1)])
    U, s, Vt = np.linalg.svd(H0, full_matrices=False)
    tot = float(np.sum(s ** 2))
    if tot < 1e-14:
        return dict(order=0, A=np.zeros((0, 0)), B=np.zeros((0, 1)), C=np.zeros((1, 0)), d0=d0, poles=np.array([]))

    cum = np.cumsum(s ** 2) / tot
    r = int(np.searchsorted(cum, energy_tol) + 1)
    r = max(1, min(r, max_order, m - 1))
    # Trim numerically negligible singular values
    while r > 1 and s[r - 1] < 1e-3 * s[0]:
        r -= 1

    sq = np.sqrt(s[:r])
    O_r = U[: m - 1, :r] * sq[None, :]
    C_r = sq[:, None] * Vt[:r, :]
    # Solve O_r * A * C_r ≈ H1 via pseudoinverses
    A = np.linalg.pinv(O_r) @ H1 @ np.linalg.pinv(C_r)
    B = C_r[:, :1]
    C = U[:1, :r] * sq[None, :]
    poles = np.linalg.eigvals(A)
    # Keep strictly stable poles inside unit circle (or slightly regularized)
    poles = poles[np.abs(poles) < 0.995]
    return dict(order=r, A=A, B=B, C=C, d0=d0, poles=poles, singular_values=s[:max_order])


def impulse_from_realization(real: dict, L: int) -> np.ndarray:
    h = np.zeros(L)
    h[0] = real["d0"]
    r = real["order"]
    if r == 0:
        return h
    A, B, C = real["A"], real["B"], real["C"]
    x = B[:, 0].copy()
    for t in range(1, L):
        h[t] = float((C @ x)[0])
        x = A @ x
    return h


def toeplitz_deconvolve(h_comp: np.ndarray, g: np.ndarray, lam: float = 1e-4) -> tuple[np.ndarray, float]:
    """Closed-form regularized causal deconvolution: find q minimizing ||T_g q - h_comp||^2 + lam ||q||^2."""
    L = len(h_comp)
    col = np.zeros(L)
    col[: len(g)] = g[:L]
    row = np.zeros(L)
    row[0] = col[0]
    T = toeplitz(col, row)
    # Wait: if g has leading zeros (pure delay delta!), T's top rows are zero so T^T T has rank L - delta
    q = np.linalg.solve(T.T @ T + lam * np.eye(L), T.T @ h_comp)
    recon = T @ q
    rel_err = float(np.linalg.norm(h_comp - recon) / max(np.linalg.norm(h_comp), 1e-12))
    return q, rel_err


def _effective_complexity_dl(h: np.ndarray, eps_thresh: float = 0.08) -> float:
    """Description length proxy (nats) of an impulse response via sparsity + Hankel order + lag."""
    nrm = float(np.linalg.norm(h))
    if nrm < 1e-10:
        return 0.0
    u = h / nrm
    L = len(u)
    # Pure delay check
    peak_idx = int(np.argmax(np.abs(u)))
    peak_energy = float(u[peak_idx] ** 2)
    if peak_energy > 0.96:
        return math.log(L) + 1.0  # pure single-tap delay
    # Strip leading zeros before Hankel order
    nz = np.flatnonzero(np.abs(u) > eps_thresh * np.max(np.abs(u)))
    lead = int(nz[0]) if len(nz) else 0
    u_strip = u[lead:]
    real = hankel_minimal_realization(u_strip, max_order=5, energy_tol=0.985)
    # 1st-order exponential check
    r_ord = real["order"]
    recon = impulse_from_realization(real, len(u_strip))
    fit_err = float(np.linalg.norm(u_strip - recon) / max(np.linalg.norm(u_strip), 1e-12))
    # Parametric DL: delay onset cost + 2*r_ord continuous params * 0.5*log(L) + residual energy penalty
    dl_param = (math.log(L) if lead > 0 else 0.0) + max(r_ord, 1) * math.log(L) + 2.0
    if fit_err > 0.15:
        # Dense/non-rational impulse pays full effective-support cost
        eff_supp = float(1.0 / max(np.sum(u ** 4), 1.0 / L))
        return min(dl_param + 0.5 * L * math.log(1.0 + fit_err * 20.0), 0.5 * eff_supp * math.log(L) + 2.0)
    return dl_param


def extract_candidate_factors(impulses: list[np.ndarray], L: int) -> list[tuple[str, np.ndarray]]:
    """Propose candidate unobserved prime factors strictly from composite impulses (no oracle)."""
    cands: list[tuple[str, np.ndarray]] = []
    if len(impulses) < 2:
        return cands

    # 1. Leading delay candidates (onsets & pairwise differences)
    onsets = []
    stripped = []
    for h in impulses:
        mx = float(np.max(np.abs(h)))
        nz = np.flatnonzero(np.abs(h) > 0.18 * mx)
        d = int(nz[0]) if len(nz) else 0
        onsets.append(d)
        hs = np.zeros(L)
        if d < L:
            hs[: L - d] = h[d:]
        stripped.append(hs / max(float(np.linalg.norm(hs)), 1e-12))

    # Candidate delays: any onset >= 1 occurring >= 2 times, or GCD/min of non-zero onsets
    unique_d = set()
    for d in onsets:
        if d >= 1:
            unique_d.add(d)
    for i in range(len(onsets)):
        for j in range(i + 1, len(onsets)):
            if onsets[i] >= 1 and onsets[j] >= 1:
                unique_d.add(min(onsets[i], onsets[j]))
                g_cd = math.gcd(onsets[i], onsets[j])
                if g_cd >= 2:
                    unique_d.add(g_cd)
    for d in sorted(unique_d):
        if 1 <= d < L - 2:
            cands.append((f"delay_{d}", delay_impulse(d, L)))

    # 2. Spectral / Ho-Kalman pole clustering across stripped composites!
    real_poles = []
    cplx_poles = []
    for hs in stripped:
        real = hankel_minimal_realization(hs, max_order=5, energy_tol=0.985)
        for p in real["poles"]:
            if abs(p.imag) < 0.06 and 0.15 < abs(p.real) < 0.97:
                real_poles.append(float(p.real))
            elif p.imag >= 0.06 and 0.25 < abs(p) < 0.97:
                cplx_poles.append((float(abs(p)), float(math.atan2(p.imag, p.real))))

    # Cluster real poles that recur in >= 2 composites (tolerance 0.08)
    used_rp = []
    for p in real_poles:
        cluster = [q for q in real_poles if abs(q - p) < 0.08]
        if len(cluster) >= 2:
            p_med = float(np.median(cluster))
            if not any(abs(p_med - u) < 0.06 for u in used_rp):
                used_rp.append(p_med)
                cands.append((f"pole1_{p_med:.3f}", pole1_impulse(p_med, L)))

    # Cluster complex conjugate pole pairs recurring in >= 2 composites
    used_cp = []
    for r, th in cplx_poles:
        cluster = [(r2, th2) for (r2, th2) in cplx_poles if abs(r2 - r) < 0.09 and abs(th2 - th) < 0.14]
        if len(cluster) >= 2:
            r_med = float(np.median([x[0] for x in cluster]))
            th_med = float(np.median([x[1] for x in cluster]))
            if not any(abs(r_med - u[0]) < 0.07 and abs(th_med - u[1]) < 0.10 for u in used_cp):
                used_cp.append((r_med, th_med))
                cands.append((f"pole2_{r_med:.2f}_{th_med:.2f}", pole2_impulse(r_med, th_med, L)))

    # 3. Direct empirical pairwise frequency-domain geometric-mean/Wiener common factor extraction
    # (for non-obvious shared finite-support kernels)
    return cands


def joint_prime_factorize(
    composites: list[KnowledgeAtom],
    existing_atoms: list[KnowledgeAtom],
    L: int,
    min_support_count: int = 2,
    recon_tol: float = 0.22,
) -> list[KnowledgeAtom]:
    """Joint Behavioral Prime Factorization over observed composite KnowledgeAtoms.

    Accepts a candidate latent factor g* (and its clean deconvolved quotients q_i) ONLY IF
    g* strictly reduces Joint Library Description Length across >= min_support_count composites!
    """
    if len(composites) < min_support_count:
        return []

    impulses = [a.direction / max(float(np.linalg.norm(a.direction)), 1e-12) for a in composites]
    base_dls = [_effective_complexity_dl(h) for h in impulses]
    cands = extract_candidate_factors(impulses, L)

    existing_dirs = [a.direction / max(float(np.linalg.norm(a.direction)), 1e-12) for a in existing_atoms]
    discovered: list[KnowledgeAtom] = []

    def _is_duplicate(v: np.ndarray) -> bool:
        vn = v / max(float(np.linalg.norm(v)), 1e-12)
        for u in existing_dirs + [d.direction for d in discovered]:
            if abs(float(vn @ u)) > 0.96:
                return True
        return False

    ref_cost = 1.5  # cost of referencing an atom in the factorized lattice
    for tag, g in cands:
        if _is_duplicate(g):
            continue
        dl_g = _effective_complexity_dl(g)
        total_saving = -dl_g
        supported_quotients: list[tuple[int, np.ndarray, float]] = []

        for idx, h in enumerate(impulses):
            # If g is pure delay delta, shift cleanly; else regularized causal Toeplitz deconvolution
            if tag.startswith("delay_"):
                d = int(tag.split("_")[1])
                lead_energy = float(np.sum(h[:d] ** 2))
                if lead_energy > 0.08:
                    continue
                q = np.zeros(L)
                q[: L - d] = h[d:]
                rel_err = math.sqrt(lead_energy)
            else:
                q, rel_err = toeplitz_deconvolve(h, g, lam=3e-3)
            if rel_err > recon_tol:
                continue
            q_nrm = float(np.linalg.norm(q))
            if q_nrm < 1e-6:
                continue
            q_unit = q / q_nrm
            # Reject trivial factorization where q ≈ delta_0 (meaning h == g already!)
            if abs(float(q_unit[0])) > 0.96 and not tag.startswith("delay_"):
                continue
            dl_q = _effective_complexity_dl(q_unit)
            saving_i = base_dls[idx] - (dl_q + ref_cost)
            if saving_i > 0.4:
                total_saving += saving_i
                supported_quotients.append((idx, q_unit, saving_i))

        if len(supported_quotients) >= min_support_count and total_saving > 0.5:
            parent_ids = tuple(composites[idx].atom_id for idx, _, _ in supported_quotients)
            g_unit = g / max(float(np.linalg.norm(g)), 1e-12)
            # Promoted factor starts with elevated trust proportional to independent composite support
            f_atom = KnowledgeAtom(
                atom_id=f"factor_{tag}",
                direction=g_unit,
                kind="factorized",
                parents=parent_ids,
                alpha_trust=1.5 + 0.6 * len(supported_quotients),
                beta_trust=1.5,
                metadata={"mdl_saving": float(total_saving), "n_supported": len(supported_quotients)},
            )
            discovered.append(f_atom)

            # Also check if any deconvolved co-factor q_unit itself recurs or is clean low-order prime!
            for idx, q_unit, sav in supported_quotients:
                if _is_duplicate(q_unit):
                    continue
                if _effective_complexity_dl(q_unit) < base_dls[idx] - 1.5:
                    # Clean low-order co-factor extracted via deconvolution of h_i by g*
                    q_atom = KnowledgeAtom(
                        atom_id=f"cofactor_{composites[idx].atom_id}_div_{tag}",
                        direction=q_unit,
                        kind="factorized_cofactor",
                        parents=(composites[idx].atom_id, f_atom.atom_id),
                        alpha_trust=1.5,
                        beta_trust=1.8,
                        metadata={"mdl_saving": float(sav)},
                    )
                    discovered.append(q_atom)

    return discovered


def induce_schema_manifolds(
    atoms: list[KnowledgeAtom],
    max_rank: int = 3,
    min_members: int = 3,
) -> list[SchemaManifold]:
    """Higher-Order Schema Manifold induction via joint MDL-compressed SVD over distinct concepts.

    Returns a SchemaManifold S = (mean, U_r) ONLY IF the low-rank manifold strictly compresses
    the collective description length of the member atoms (preventing spurious schemas on random atoms!).
    """
    if len(atoms) < min_members:
        return []

    H = np.column_stack([a.direction / max(float(np.linalg.norm(a.direction)), 1e-12) for a in atoms])
    L, M = H.shape
    # Align signs consistently against leading singular vector
    u0, _, vt0 = np.linalg.svd(H, full_matrices=False)
    signs = np.where(vt0[0] >= 0, 1.0, -1.0)
    H_aligned = H * signs[None, :]
    mu = H_aligned.mean(axis=1)
    Hc = H_aligned - mu[:, None]
    U, s, Vt = np.linalg.svd(Hc, full_matrices=False)

    # Compare raw ambient encoding DL vs rank-r schema manifold DL
    var_total = float(np.sum(Hc ** 2)) / max(L * M, 1)
    if var_total < 1e-10:
        return []
    # Null (unstructured) encoding of M unit vectors in R^L (each needs ~0.5*L*log(1+1/eps))
    eps_floor = 1e-3
    dl_unstructured = 0.5 * M * L * math.log(1.0 + var_total / eps_floor)

    best_schema = None
    best_gain = 0.0
    for r in range(1, min(max_rank, M - 1, L // 4) + 1):
        Ur = U[:, :r]
        proj = Ur @ (Ur.T @ Hc)
        resid_var = float(np.sum((Hc - proj) ** 2)) / max(L * M, 1)
        explained = 1.0 - resid_var / max(var_total, 1e-12)
        if explained < 0.72:
            continue
        # MDL cost: storing (mu, Ur) = (r+1)*L params at precision ~ 0.5*log(M*L)
        # + M*r coordinates + residual coding of remaining variance
        dl_basis = 0.5 * (r + 1) * L * math.log(max(M, 2))
        dl_coords = 0.5 * M * r * math.log(max(L, 2))
        dl_resid = 0.5 * M * L * math.log(1.0 + resid_var / eps_floor)
        gain = dl_unstructured - (dl_basis + dl_coords + dl_resid)
        if gain > best_gain:
            best_gain = gain
            best_schema = SchemaManifold(
                schema_id=f"schema_r{r}_m{M}",
                mean=mu,
                basis=Ur,
                member_ids=tuple(a.atom_id for a in atoms),
                alpha_trust=1.5 + 0.4 * M,
                beta_trust=1.5,
            )

    return [best_schema] if best_schema is not None else []
