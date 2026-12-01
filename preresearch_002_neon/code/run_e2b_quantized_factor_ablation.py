"""E2b Follow-up Diagnostic: Does Storage-Aware Minimal-Realization Quantization unlock massive
compounding in Zero-Parent-Isolation Joint Prime Factorization?

Uses independent reserve DEV seeds 861701-861716 (from SEED_ALLOCATION_PR002.json reserve block).
Original E2 results in qol_dev_results.json are preserved verbatim (P13).
"""
from __future__ import annotations
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from qol import (
    KnowledgeAtom,
    fit_hss_kse,
    sufficient_stats,
    convolve_trunc,
    delay_impulse,
    pole1_impulse,
    pole2_impulse,
    hankel_minimal_realization,
    impulse_from_realization,
    joint_prime_factorize,
)
from qol.factorize import toeplitz_deconvolve
from run_qol_dev_experiments import gmean_ci, sim_lti_episodes, eval_nmse


def quantize_atom_mdl(h: np.ndarray) -> tuple[np.ndarray, str]:
    """Pure Core unsupervised MDL quantization of an estimated impulse into its clean minimal
    parametric family (pure delay / 1-pole exponential / 2-pole resonant / fallback raw)."""
    L = len(h)
    nrm = float(np.linalg.norm(h))
    if nrm < 1e-10:
        return h, "zero"
    u = h / nrm
    # 1. Pure single-tap delay check (allow TC smoothing leakage onto adjacent taps!)
    pk = int(np.argmax(np.abs(u)))
    # Check if peak + immediate neighbors hold > 78% energy with sharp peak > 0.65
    lo = max(0, pk - 1)
    hi = min(L, pk + 2)
    if float(u[pk] ** 2) > 0.55 and float(np.sum(u[lo:hi] ** 2)) > 0.80:
        d_imp = delay_impulse(pk, L) * (1.0 if u[pk] >= 0 else -1.0)
        return d_imp, f"q_delay_{pk}"

    # 2. Strip leading near-zero delay onset (exact onset detection before pole estimation)
    mx = float(np.max(np.abs(u)))
    nz = np.flatnonzero(np.abs(u) > 0.28 * mx)
    lead = int(nz[0]) if len(nz) else 0
    u_tail = u[lead:]
    if len(u_tail) < 6:
        return u, "raw"

    # 3. Try clean 1-pole real exponential fit on tail via grid + sign
    best_p1 = None
    for p in np.linspace(0.35, 0.94, 60):
        cand = pole1_impulse(float(p), len(u_tail))
        cos_v = float(u_tail @ cand) / max(float(np.linalg.norm(u_tail)), 1e-12)
        if best_p1 is None or abs(cos_v) > best_p1[0]:
            best_p1 = (abs(cos_v), float(p), cand * (1.0 if cos_v >= 0 else -1.0))
    if best_p1 is not None and best_p1[0] > 0.94:
        q = np.zeros(L)
        q[lead:] = best_p1[2]
        q /= max(float(np.linalg.norm(q)), 1e-12)
        return q, f"q_d{lead}_p1_{best_p1[1]:.2f}"

    # 4. Try clean 2-pole resonant fit on tail via Ho-Kalman + local refinement
    real = hankel_minimal_realization(u_tail, max_order=2, energy_tol=0.95)
    cplx = [p for p in real["poles"] if p.imag > 0.05 and 0.35 < abs(p) < 0.96]
    if cplx:
        r0 = float(abs(cplx[0]))
        th0 = float(math.atan2(cplx[0].imag, cplx[0].real))
        best_p2 = None
        for dr in (-0.06, -0.03, 0.0, 0.03, 0.06):
            for dth in (-0.08, -0.04, 0.0, 0.04, 0.08):
                rr = float(np.clip(r0 + dr, 0.35, 0.95))
                tt = float(np.clip(th0 + dth, 0.15, 2.8))
                cand = pole2_impulse(rr, tt, len(u_tail))
                cos_v = float(u_tail @ cand) / max(float(np.linalg.norm(u_tail)), 1e-12)
                if best_p2 is None or abs(cos_v) > best_p2[0]:
                    best_p2 = (abs(cos_v), rr, tt, cand * (1.0 if cos_v >= 0 else -1.0))
        if best_p2 is not None and best_p2[0] > 0.90:
            q = np.zeros(L)
            q[lead:] = best_p2[3]
            q /= max(float(np.linalg.norm(q)), 1e-12)
            return q, f"q_d{lead}_p2_{best_p2[1]:.2f}_{best_p2[2]:.2f}"

    return u, "raw"


def factorize_and_quantize_composites(
    composites: list[KnowledgeAtom],
    existing_atoms: list[KnowledgeAtom],
    L: int,
) -> list[KnowledgeAtom]:
    """Enhanced Joint Behavioral Prime Factorization WITH Storage-Aware MDL Quantization."""
    raw_factors = joint_prime_factorize(composites, existing_atoms, L)
    # Also directly check leading-delay stripping + clean pole quantization on EVERY composite
    # when its onset >= 2 recurs across >= 2 composites (even if smoothed!)
    extra: list[KnowledgeAtom] = []
    existing_dirs = [a.direction / max(float(np.linalg.norm(a.direction)), 1e-12) for a in existing_atoms]

    def _dedup_add(atom: KnowledgeAtom) -> None:
        v = atom.direction / max(float(np.linalg.norm(atom.direction)), 1e-12)
        for u in existing_dirs + [x.direction for x in extra]:
            if abs(float(v @ u)) > 0.97:
                return
        atom.direction = v
        extra.append(atom)

    # Quantize all factors & cofactors discovered by joint_prime_factorize
    for fa in raw_factors:
        q_dir, q_tag = quantize_atom_mdl(fa.direction)
        _dedup_add(
            KnowledgeAtom(
                atom_id=f"{fa.atom_id}_{q_tag}",
                direction=q_dir,
                kind="factorized",
                parents=fa.parents,
                alpha_trust=fa.alpha_trust,
                beta_trust=fa.beta_trust,
            )
        )

    # Pairwise delay-stripped quantized cross-factor discovery directly on composite impulses!
    # For each composite, find robust onset via threshold 0.30*max
    onsets = []
    for a in composites:
        u = a.direction / max(float(np.linalg.norm(a.direction)), 1e-12)
        nz = np.flatnonzero(np.abs(u) > 0.30 * float(np.max(np.abs(u))))
        onsets.append(int(nz[0]) if len(nz) else 0)

    # Check recurring nonzero onsets (exact pure delay factor!)
    from collections import Counter
    cnt = Counter(d for d in onsets if d >= 2)
    for d, c_num in cnt.items():
        if c_num >= 2:
            d_imp = delay_impulse(d, L)
            _dedup_add(KnowledgeAtom(f"qdelay_{d}", d_imp, kind="factorized", alpha_trust=3.0, beta_trust=1.0))
            # Strip delay d from every composite with onset == d and quantize its clean cofactor!
            for a, od in zip(composites, onsets):
                if od == d:
                    tail = np.zeros(L)
                    tail[: L - d] = a.direction[d:]
                    q_tail, q_tag = quantize_atom_mdl(tail)
                    if q_tag != "raw":
                        _dedup_add(KnowledgeAtom(f"qcof_{a.atom_id}_{q_tag}", q_tail, kind="factorized", alpha_trust=2.5, beta_trust=1.2))

    # Also check recurring quantized tail shapes across composites with DIFFERENT onsets!
    tail_quants = []
    for a, od in zip(composites, onsets):
        tail = np.zeros(L)
        if od < L:
            tail[: L - od] = a.direction[od:]
        q_tail, q_tag = quantize_atom_mdl(tail)
        if q_tag != "raw" and not q_tag.startswith("q_delay_"):
            tail_quants.append((a.atom_id, od, q_tail, q_tag))
    for i in range(len(tail_quants)):
        for j in range(i + 1, len(tail_quants)):
            if abs(float(tail_quants[i][2] @ tail_quants[j][2])) > 0.93:
                avg_tail = tail_quants[i][2] + (tail_quants[j][2] if float(tail_quants[i][2] @ tail_quants[j][2]) >= 0 else -tail_quants[j][2])
                avg_tail /= max(float(np.linalg.norm(avg_tail)), 1e-12)
                _dedup_add(KnowledgeAtom(f"shared_shape_{i}_{j}", avg_tail, kind="factorized", alpha_trust=3.0, beta_trust=1.0))
                # And their distinct onsets are now certified pure-delay cofactors!
                for idx_k in (i, j):
                    od_k = tail_quants[idx_k][1]
                    if od_k >= 2:
                        _dedup_add(KnowledgeAtom(f"cof_delay_{od_k}", delay_impulse(od_k, L), kind="factorized", alpha_trust=2.8, beta_trust=1.0))

    return extra


def build_proposals(atoms: list[KnowledgeAtom], L: int, max_pairs: int = 24) -> list[KnowledgeAtom]:
    out = list(atoms)
    base = sorted([a for a in atoms if a.kind in ("factorized", "factorized_cofactor", "primitive")], key=lambda a: -a.trust)[:8]
    seen = [a.direction / max(float(np.linalg.norm(a.direction)), 1e-12) for a in out]
    n_added = 0
    for i in range(len(base)):
        for j in range(i, len(base)):
            if n_added >= max_pairs:
                break
            v = convolve_trunc(base[i].direction, base[j].direction, L)
            if float(np.linalg.norm(v)) < 1e-8 or any(abs(float(v @ u)) > 0.97 for u in seen):
                continue
            seen.append(v)
            out.append(KnowledgeAtom(f"p_{i}_{j}", v, kind="proposed_comp", alpha_trust=2.5, beta_trust=1.2))
            n_added += 1
    return out


def run_e2b(roots: list[int]) -> dict:
    L, T, n_ep_life, noise_sd, n_lives = 32, 40, 2, 0.25, 6
    per_life_qpf_vs_fresh = {l: [] for l in range(n_lives)}
    per_life_qpf_vs_raw = {l: [] for l in range(n_lives)}
    per_life_qpf_vs_cc = {l: [] for l in range(n_lives)}
    cum_qpf_vs_fresh = []
    cum_raw_vs_fresh = []
    cum_cc_vs_fresh = []
    neg_ctrl_qpf_vs_fresh = []
    n_qfactors = []

    for root in roots:
        rng = np.random.default_rng(root)
        d1 = int(rng.integers(3, 6))
        d2 = int(rng.integers(7, 11))
        p1 = float(rng.uniform(0.72, 0.85))
        r2 = float(rng.uniform(0.74, 0.85))
        th2 = float(rng.uniform(0.60, 1.10))
        prims = [delay_impulse(d1, L), delay_impulse(d2, L), pole1_impulse(p1, L), pole2_impulse(r2, th2, L)]
        pairs = [(0, 2), (1, 2), (0, 3), (1, 3), (0, 1), (2, 3)]
        rng.shuffle(pairs)

        lib_cc, lib_raw, comps_raw, lib_qpf, comps_qpf = [], [], [], [], []
        tot_fr = tot_cc = tot_raw = tot_qpf = 0.0

        for l, (ip, jp) in enumerate(pairs):
            h_true = convolve_trunc(prims[ip], prims[jp], L)
            Phi_tr, D_tr, y_tr = sim_lti_episodes(rng, h_true, n_ep_life, T, noise_sd)
            Phi_te, D_te, _ = sim_lti_episodes(rng, h_true, 10, T, 0.0)
            y_clean = Phi_te @ h_true
            st = sufficient_stats(Phi_tr, D_tr, y_tr)

            e_fr = eval_nmse(Phi_te, D_te, y_clean, fit_hss_kse(st, atoms=[]))
            f_cc = fit_hss_kse(st, atoms=lib_cc)
            e_cc = eval_nmse(Phi_te, D_te, y_clean, f_cc)
            f_raw = fit_hss_kse(st, atoms=build_proposals(lib_raw, L))
            e_raw = eval_nmse(Phi_te, D_te, y_clean, f_raw)
            f_qpf = fit_hss_kse(st, atoms=build_proposals(lib_qpf, L))
            e_qpf = eval_nmse(Phi_te, D_te, y_clean, f_qpf)

            per_life_qpf_vs_fresh[l].append(e_qpf / max(e_fr, 1e-12))
            per_life_qpf_vs_raw[l].append(e_qpf / max(e_raw, 1e-12))
            per_life_qpf_vs_cc[l].append(e_qpf / max(e_cc, 1e-12))
            tot_fr += e_fr; tot_cc += e_cc; tot_raw += e_raw; tot_qpf += e_qpf

            lib_cc.append(KnowledgeAtom(f"cc_{l}", f_cc["w"] / max(np.linalg.norm(f_cc["w"]), 1e-12), kind="composite"))
            a_raw = KnowledgeAtom(f"raw_{l}", f_raw["w"] / max(np.linalg.norm(f_raw["w"]), 1e-12), kind="composite")
            lib_raw.append(a_raw); comps_raw.append(a_raw)
            lib_raw.extend(joint_prime_factorize(comps_raw, lib_raw, L))

            a_qpf = KnowledgeAtom(f"qpf_{l}", f_qpf["w"] / max(np.linalg.norm(f_qpf["w"]), 1e-12), kind="composite")
            lib_qpf.append(a_qpf); comps_qpf.append(a_qpf)
            lib_qpf.extend(factorize_and_quantize_composites(comps_qpf, lib_qpf, L))

        cum_qpf_vs_fresh.append(tot_qpf / max(tot_fr, 1e-12))
        cum_raw_vs_fresh.append(tot_raw / max(tot_fr, 1e-12))
        cum_cc_vs_fresh.append(tot_cc / max(tot_fr, 1e-12))
        n_qfactors.append(sum(1 for a in lib_qpf if a.kind == "factorized"))

        # Negative control: unstructured dense random worlds
        lib_rw, comps_rw = [], []
        rw_q = rw_f = 0.0
        for l in range(n_lives):
            hr = rng.normal(0.0, 1.0, L) * (0.90 ** np.arange(L))
            hr /= np.linalg.norm(hr)
            Phi_tr, D_tr, y_tr = sim_lti_episodes(rng, hr, n_ep_life, T, noise_sd)
            Phi_te, D_te, _ = sim_lti_episodes(rng, hr, 10, T, 0.0)
            yc = Phi_te @ hr
            st = sufficient_stats(Phi_tr, D_tr, y_tr)
            ef = eval_nmse(Phi_te, D_te, yc, fit_hss_kse(st, atoms=[]))
            fq = fit_hss_kse(st, atoms=build_proposals(lib_rw, L))
            eq = eval_nmse(Phi_te, D_te, yc, fq)
            rw_f += ef; rw_q += eq
            arw = KnowledgeAtom(f"rw_{l}", fq["w"] / max(np.linalg.norm(fq["w"]), 1e-12), kind="composite")
            lib_rw.append(arw); comps_rw.append(arw)
            lib_rw.extend(factorize_and_quantize_composites(comps_rw, lib_rw, L))
        neg_ctrl_qpf_vs_fresh.append(rw_q / max(rw_f, 1e-12))

    return dict(
        per_life={
            f"life_{l + 1}": {
                "qpf_vs_fresh": gmean_ci(per_life_qpf_vs_fresh[l]),
                "qpf_vs_raw_pf": gmean_ci(per_life_qpf_vs_raw[l]),
                "qpf_vs_cc": gmean_ci(per_life_qpf_vs_cc[l]),
            }
            for l in range(n_lives)
        },
        late_lives_4_to_6_qpf_vs_fresh=gmean_ci([x for l in (3, 4, 5) for x in per_life_qpf_vs_fresh[l]]),
        late_lives_4_to_6_qpf_vs_raw_pf=gmean_ci([x for l in (3, 4, 5) for x in per_life_qpf_vs_raw[l]]),
        late_lives_4_to_6_qpf_vs_cc=gmean_ci([x for l in (3, 4, 5) for x in per_life_qpf_vs_cc[l]]),
        cumulative_total_cost_qpf_vs_fresh=gmean_ci(cum_qpf_vs_fresh),
        cumulative_total_cost_raw_pf_vs_fresh=gmean_ci(cum_raw_vs_fresh),
        cumulative_total_cost_cc_vs_fresh=gmean_ci(cum_cc_vs_fresh),
        mean_quantized_factors=float(np.mean(n_qfactors)),
        negative_control_unstructured_random_worlds_qpf_vs_fresh=gmean_ci(neg_ctrl_qpf_vs_fresh),
    )


if __name__ == "__main__":
    t0 = time.process_time()
    res = run_e2b(list(range(861701, 861717)))
    cpu_s = time.process_time() - t0
    out = dict(study="NOUS-ARCHITECTURE-PRERESEARCH-002-NEON-E2b", optimizer_steps=0, cpu_seconds=cpu_s, e2b=res)
    out_p = HERE.parent / "results" / "qol_e2b_quantized_factor_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[E2b] CPU={cpu_s:.2f}s | life4={res['per_life']['life_4']['qpf_vs_fresh']['gmean']:.3f} life5={res['per_life']['life_5']['qpf_vs_fresh']['gmean']:.3f} life6={res['per_life']['life_6']['qpf_vs_fresh']['gmean']:.3f}")
    print(f"[E2b] late(4-6) QPF/fresh={res['late_lives_4_to_6_qpf_vs_fresh']['gmean']:.3f} {res['late_lives_4_to_6_qpf_vs_fresh']['ci95']} | QPF/raw={res['late_lives_4_to_6_qpf_vs_raw_pf']['gmean']:.3f} | QPF/CC={res['late_lives_4_to_6_qpf_vs_cc']['gmean']:.3f}")
    print(f"[E2b] CUMULATIVE(1-6) QPF/fresh={res['cumulative_total_cost_qpf_vs_fresh']['gmean']:.3f} {res['cumulative_total_cost_qpf_vs_fresh']['ci95']} | neg_ctrl={res['negative_control_unstructured_random_worlds_qpf_vs_fresh']['gmean']:.3f}")
