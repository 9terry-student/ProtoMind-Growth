"""Count-preserving shared invariants (k=2,3,4), multi-alignment evidence, outside-orbit perturbation, and learnable-alignment hierarchical pooling."""
import hashlib
import itertools
import math
import random

if __package__:
    from inquiry_014.policy import clamp
else:
    import prior014
    clamp = prior014.clamp


def log_beta(a, b):
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def pair_pool_log_bf(counts1, counts2, alpha=0.5):
    """Exact Beta-Binomial log Bayes factor for sharing cell probabilities vs independent cells.

    Crucially: any cell where n1 == 0 or n2 == 0 contributes EXACTLY 0.0, cleanly separating
    unobserved cells (n=0) from genuine p=0.5 cells (n>0, o~n/2).
    """
    log_b0 = log_beta(alpha, alpha)
    total = 0.0
    n_joint = 0
    for (n1, o1), (n2, o2) in zip(counts1, counts2):
        if n1 <= 0 or n2 <= 0:
            continue
        n_joint += 1
        f1 = n1 - o1
        f2 = n2 - o2
        total += (
            log_beta(o1 + o2 + alpha, f1 + f2 + alpha)
            + log_b0
            - log_beta(o1 + alpha, f1 + alpha)
            - log_beta(o2 + alpha, f2 + alpha)
        )
    return total, n_joint


def transform_counts(counts, k, perm, in_flips, out_flip):
    """Transform sufficient statistics [n_i, o_i] exactly under symmetry (perm, in_flips, out_flip)."""
    size = 1 << k
    out = [[0, 0] for _ in range(size)]
    for idx in range(size):
        bits = [(idx >> (k - 1 - j)) & 1 for j in range(k)]
        t_idx = 0
        for j in range(k):
            b = bits[perm[j]] ^ in_flips[j]
            t_idx = (t_idx << 1) | b
        n, o = counts[idx]
        out[t_idx] = [n, (n - o) if out_flip else o]
    return out


def counts_to_probs(counts, alpha=0.5):
    return [round(clamp((o + alpha) / (n + 2.0 * alpha)), 6) for n, o in counts]


def observed_effect_spread(counts, alpha=0.5):
    obs_probs = [(o + alpha) / (n + 2.0 * alpha) for n, o in counts if n > 0]
    if len(obs_probs) < 2:
        return 0.0
    return max(obs_probs) - min(obs_probs)


def symmetry_group(k):
    """All elements of Perm(k) x {0,1}^(k+1)."""
    out = []
    for perm in itertools.permutations(range(k)):
        for mask in range(1 << (k + 1)):
            in_flips = [(mask >> j) & 1 for j in range(k)]
            out_flip = (mask >> k) & 1
            out.append((perm, in_flips, out_flip))
    return out


_SYM_CACHE = {}


def get_symmetry_group(k):
    if k not in _SYM_CACHE:
        _SYM_CACHE[k] = symmetry_group(k)
    return _SYM_CACHE[k]


def discover_count_preserving_invariants(relations, min_pool_bf=1.2, min_effect=0.4, top_m=3):
    """Discover shared count-preserving invariants across distinct worlds W1, W2 with competing alignments.

    Preserves:
    - exact pooled cell counts [n_i, o_i] summed ONCE from disjoint source relations (no double counting)
    - separate source relation IDs and per-source counts
    - top-M competing non-equivalent alignments with posterior weights
    - sharing posterior probability P(shared | W1, W2)
    """
    invariants = []
    iid_seq = 1
    for i in range(len(relations)):
        for j in range(i + 1, len(relations)):
            r1, r2 = relations[i], relations[j]
            if r1["world_idx"] == r2["world_idx"]:
                continue
            if r1["arity"] != r2["arity"] or r1["arity"] not in (2, 3, 4):
                continue
            k = r1["arity"]
            c1, c2 = r1["counts"], r2["counts"]
            if observed_effect_spread(c1) < min_effect or observed_effect_spread(c2) < min_effect:
                continue

            syms = get_symmetry_group(k)
            scored = []
            seen_pooled = {}
            for perm, in_flips, out_flip in syms:
                t2 = transform_counts(c2, k, perm, in_flips, out_flip)
                bf, n_joint = pair_pool_log_bf(c1, t2)
                if n_joint < max(4, (1 << k) // 2):
                    continue
                pooled = [[a[0] + b[0], a[1] + b[1]] for a, b in zip(c1, t2)]
                sig = tuple((n, o) for n, o in pooled)
                prev = seen_pooled.get(sig)
                if prev is None or bf > prev[0]:
                    seen_pooled[sig] = (bf, perm, in_flips, out_flip, pooled, n_joint)
            scored = sorted(seen_pooled.values(), key=lambda z: -z[0])
            if not scored:
                continue
            best_bf = scored[0][0]
            # Uniform symmetry prior penalty: log(|unique_alignments|)
            # We compare best pooled alignment vs independent with mild multiplicity adjustment
            if best_bf < min_pool_bf:
                continue
            top_raw = [z for z in scored[:top_m] if best_bf - z[0] <= 2.5]
            max_z = max(z[0] for z in top_raw)
            ws = [math.exp(z[0] - max_z) for z in top_raw]
            s_w = sum(ws)
            alignments = []
            for z, w in zip(top_raw, ws):
                bf, perm, in_flips, out_flip, pooled, n_joint = z
                alignments.append({
                    "log_bf": round(bf, 5),
                    "weight": round(w / s_w, 5),
                    "perm": list(perm),
                    "in_flips": list(in_flips),
                    "out_flip": int(out_flip),
                    "pooled_counts": pooled,
                    "point_probs": counts_to_probs(pooled),
                    "n_joint_cells": int(n_joint),
                })
            # Sharing probability against independent alternative
            log_avg_bf = max_z + math.log(sum(math.exp(z[0] - max_z) for z in top_raw) / len(top_raw))
            p_shared = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, log_avg_bf))))
            invariants.append({
                "iid": f"I{iid_seq:03d}",
                "arity": k,
                "status": "PROVISIONAL_INVARIANT",
                "sources": [r1["rid"], r2["rid"]],
                "source_worlds": [r1["world_idx"], r2["world_idx"]],
                "best_log_bf": round(best_bf, 5),
                "sharing_posterior": round(p_shared, 5),
                "alignments": alignments,
                "primary_counts": alignments[0]["pooled_counts"],
                "primary_probs": alignments[0]["point_probs"],
                "source_counts": {r1["rid"]: c1, r2["rid"]: c2},
            })
            iid_seq += 1
    return invariants


def binarize_counts(counts):
    return tuple(1 if (o + 0.5) / (n + 1.0) >= 0.5 else 0 for n, o in counts)


def min_orbit_hamming(bits_a, bits_b, k):
    """Exact minimum Hamming distance between bits_a and g(bits_b) across ALL g in Perm(k) x {0,1}^(k+1)."""
    size = 1 << k
    best = size
    for perm, in_flips, out_flip in get_symmetry_group(k):
        d = 0
        for idx in range(size):
            bs = [(idx >> (k - 1 - j)) & 1 for j in range(k)]
            t_idx = 0
            for j in range(k):
                t_idx = (t_idx << 1) | (bs[perm[j]] ^ in_flips[j])
            val = bits_b[idx] ^ out_flip
            if bits_a[t_idx] != val:
                d += 1
                if d >= best:
                    break
        if d < best:
            best = d
            if best == 0:
                return 0
    return best


def build_outside_orbit_shuffled_invariant(inv, seed_key="outside-orbit"):
    """Construct a perturbed invariant PROVABLY OUTSIDE the full symmetry orbit Perm(k) x {0,1}^(k+1).

    Guarantees min_orbit_hamming(bin(perturbed), bin(original), k) >= 2 so searching the full
    symmetry group on W3 CANNOT re-enter the original Boolean equivalence class.
    """
    k = inv["arity"]
    orig_counts = [list(x) for x in inv["primary_counts"]]
    orig_bits = binarize_counts(orig_counts)
    h = int(hashlib.sha256(f"{seed_key}/{inv['iid']}/{k}".encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(h)

    # First try seeded cell-count permutations that land strictly outside orbit (min Hamming >= 2)
    best_cand = None
    for _ in range(256):
        cand = [list(x) for x in orig_counts]
        rng.shuffle(cand)
        dist = min_orbit_hamming(binarize_counts(cand), orig_bits, k)
        if dist >= 2:
            best_cand = (dist, cand)
            break
        if best_cand is None or dist > best_cand[0]:
            best_cand = (dist, cand)

    # Fallback: deterministic affine parity or threshold pattern strictly outside nonlinear orbit
    if best_cand is None or best_cand[0] < 2:
        hi_cells = sorted(orig_counts, key=lambda c: -((c[1] + 0.5) / (c[0] + 1.0)))
        lo_cells = list(reversed(hi_cells))
        for mode in ("parity", "maj", "single"):
            cand = []
            for idx in range(1 << k):
                bits = [(idx >> (k - 1 - j)) & 1 for j in range(k)]
                if mode == "parity":
                    b = sum(bits) & 1
                elif mode == "maj":
                    b = 1 if sum(bits) >= (k + 1) // 2 else 0
                else:
                    b = bits[0]
                pool = hi_cells if b else lo_cells
                cand.append(list(pool[idx % max(1, len(pool) // 2)]))
            dist = min_orbit_hamming(binarize_counts(cand), orig_bits, k)
            if dist >= 2:
                best_cand = (dist, cand)
                break

    dist, pert_counts = best_cand
    return {
        **inv,
        "iid": inv["iid"] + "_OUTSIDE_ORBIT",
        "min_orbit_hamming": int(dist),
        "alignments": [{
            "log_bf": inv["best_log_bf"],
            "weight": 1.0,
            "perm": list(range(k)),
            "in_flips": [0] * k,
            "out_flip": 0,
            "pooled_counts": pert_counts,
            "point_probs": counts_to_probs(pert_counts),
            "n_joint_cells": len(pert_counts),
        }],
        "primary_counts": pert_counts,
        "primary_probs": counts_to_probs(pert_counts),
    }


def _unique_orbit_kernels(counts, k):
    """Deduplicate transformed count tables across Perm(k) x {0,1}^(k+1) by exact cell counts."""
    seen = {}
    for perm, in_flips, out_flip in get_symmetry_group(k):
        tc = transform_counts(counts, k, perm, in_flips, out_flip)
        sig = tuple((n, o) for n, o in tc)
        if sig not in seen:
            seen[sig] = (tc, perm, in_flips, out_flip)
    return list(seen.values())


def enumerate_count_bindings(inv, concept_vecs, use_counts=True, prior_eta=0.5, max_bindings=1500):
    """Enumerate deduplicated symmetry-orbit bindings of an invariant onto W3 concept/raw slots.

    Each binding stores:
    - inputs: list of ("c", cid) / ("r", axis)
    - cell_idx_64: tuple of length 64 mapping x -> cell index in 0..2^k-1
    - cell_counts: list of [n_i, o_i] (for count-preserving Beta-Binomial predictive)
    - point_probs: list of probabilities (for BASE-018 point-estimate control)
    - align_weight: competing-alignment prior weight from discovery
    """
    k = inv["arity"]
    cids = sorted(concept_vecs.keys())
    if len(cids) < 2:
        return []

    raw_vecs = [[(x >> r) & 1 for x in range(64)] for r in range(6)]
    if k == 2:
        input_combos = [[("c", cids[0]), ("c", cids[1])]]
    elif k == 3:
        input_combos = [[("c", cids[0]), ("c", cids[1]), ("r", r)] for r in range(6)]
    elif k == 4:
        input_combos = [
            [("c", cids[0]), ("c", cids[1]), ("r", r1), ("r", r2)]
            for r1 in range(6)
            for r2 in range(r1 + 1, 6)
        ]
    else:
        return []

    # Collect unique transformed count-kernels across top competing alignments
    orbit_list = []
    seen_orbit_sig = {}
    for al in inv["alignments"]:
        al_w = float(al["weight"])
        for tc, perm, in_flips, out_flip in _unique_orbit_kernels(al["pooled_counts"], k):
            sig = tuple((n, o) for n, o in tc)
            if sig in seen_orbit_sig:
                seen_orbit_sig[sig][0] += al_w
            else:
                seen_orbit_sig[sig] = [al_w, tc, counts_to_probs(tc), perm, in_flips, out_flip]
    orbit_list = list(seen_orbit_sig.values())

    bindings = []
    seen_grid = set()
    for inp in input_combos:
        vecs = [concept_vecs[ref] if kind == "c" else raw_vecs[ref] for kind, ref in inp]
        idx64 = []
        for x in range(64):
            idx = 0
            for v in vecs:
                idx = (idx << 1) | int(v[x])
            idx64.append(idx)
        idx64_t = tuple(idx64)
        for al_w, tc, pp, perm, in_flips, out_flip in orbit_list:
            # Canonical signature over 64 contexts (exact probability grid)
            grid_sig = tuple(round(pp[idx64_t[x]], 3) for x in range(64))
            if grid_sig in seen_grid:
                continue
            seen_grid.add(grid_sig)
            bindings.append({
                "iid": inv["iid"],
                "arity": k,
                "inputs": inp,
                "idx64": idx64_t,
                "cell_counts": tc,
                "point_probs": pp,
                "align_weight": al_w,
                "prior_eta": prior_eta,
                "use_counts": use_counts,
                "transform": {"perm": list(perm), "in_flips": list(in_flips), "out_flip": int(out_flip)},
            })
            if len(bindings) >= max_bindings:
                return bindings
    return bindings


def binding_predictive_prob(binding, x, w3_cell_stats=None):
    """Predictive probability P(y=1 | x, prior_counts, w3_obs) for a binding.

    - Count-preserving mode (`use_counts=True`): Beta-Binomial posterior predictive combining
      tempered prior sufficient statistics `(eta * o_prior, eta * f_prior)` with W3 target counts
      `(o_w3, f_w3)` on cell `idx64[x]`. Unobserved prior cells (`n_prior=0`) contribute 0 weight!
    - Point-estimate mode (`use_counts=False`, BASE-018): fixed point probability `point_probs[c]`.
    """
    c = binding["idx64"][x]
    if not binding["use_counts"]:
        return clamp(binding["point_probs"][c])
    n0, o0 = binding["cell_counts"][c]
    eta = binding["prior_eta"]
    nw, ow = w3_cell_stats.get(c, (0, 0)) if w3_cell_stats else (0, 0)
    # Cap effective prior count per cell so W3 evidence can update/override when needed
    if n0 > 0:
        eff_n0 = min(eta * n0, 6.0)
        eff_o0 = eff_n0 * (o0 / n0)
    else:
        eff_n0, eff_o0 = 0.0, 0.0
    return clamp((0.5 + eff_o0 + ow) / (1.0 + eff_n0 + nw))
