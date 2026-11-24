"""Experiment B: Autonomous shared-invariant discovery, alignment search, and scoped revision."""
import itertools as it
import math
from random import Random

if __package__:
    from inquiry_014.policy import clamp
else:
    import prior014
    clamp = prior014.clamp


def js_divergence_bernoulli(p, q):
    p, q = clamp(p), clamp(q)
    m = 0.5 * (p + q)
    def kl(a, b):
        return a * math.log(a / b) + (1.0 - a) * math.log((1.0 - a) / (1.0 - b))
    return 0.5 * (kl(p, m) + kl(q, m))


def kernel_js(k1, k2):
    return sum(js_divergence_bernoulli(a, b) for a, b in zip(k1, k2)) / len(k1)


def symmetry_group(arity):
    """All (arg_perm, in_flips, out_flip) algebraic symmetries for arity k."""
    syms = []
    for perm in it.permutations(range(arity)):
        for in_flips in it.product((0, 1), repeat=arity):
            for out_flip in (0, 1):
                syms.append((perm, in_flips, out_flip))
    return syms


SYMS_2 = symmetry_group(2)
SYMS_3 = symmetry_group(3)


def transform_kernel(kernel, arity, sym):
    """Apply symmetry (perm, in_flips, out_flip) to an abstract k-input probability kernel."""
    perm, in_flips, out_flip = sym
    out = [0.5] * (1 << arity)
    for idx in range(1 << arity):
        bits = [(idx >> (arity - 1 - i)) & 1 for i in range(arity)]
        src_idx = 0
        for i in range(arity):
            b = bits[perm[i]] ^ in_flips[i]
            src_idx = (src_idx << 1) | b
        p = kernel[src_idx]
        out[idx] = clamp(1.0 - p if out_flip else p)
    return out


def align_kernels(k1, k2, arity):
    """Find best algebraic alignment between two abstract k-input relational kernels."""
    syms = SYMS_2 if arity == 2 else SYMS_3
    best = None
    for sym in syms:
        t2 = transform_kernel(k2, arity, sym)
        div = kernel_js(k1, t2)
        if best is None or div < best[0]:
            best = (div, sym, t2)
    return best


def slice_kernel_3_to_2(k3, axis, val):
    """Extract a 2-input slice of a 3-input kernel by fixing one argument axis=val."""
    out = []
    for idx in range(8):
        bits = [(idx >> 2) & 1, (idx >> 1) & 1, idx & 1]
        if bits[axis] == val:
            out.append(k3[idx])
    return out


def discover_shared_invariants(relations, js_threshold=0.12, min_effect=0.4):
    """Autonomously compare relations from distinct worlds and induce shared higher-order invariants."""
    invariants = []
    # Pair relations from DISTINCT discovery worlds (e.g. W1 vs W2)
    n = len(relations)
    for i in range(n):
        for j in range(i + 1, n):
            r1, r2 = relations[i], relations[j]
            if r1["world_idx"] == r2["world_idx"]:
                continue
            k1, k2 = r1["kernel"], r2["kernel"]
            if (max(k1) - min(k1)) < min_effect or (max(k2) - min(k2)) < min_effect:
                continue
            a1, a2 = r1["arity"], r2["arity"]
            if a1 == a2 and a1 in (2, 3):
                div, sym, aligned_k2 = align_kernels(k1, k2, a1)
                if div <= js_threshold:
                    pooled = [round(clamp(0.5 * (u + v)), 6) for u, v in zip(k1, aligned_k2)]
                    invariants.append({
                        "iid": f"I{len(invariants)+1:03d}",
                        "kind": "full",
                        "arity": a1,
                        "kernel": pooled,
                        "sources": [r1["rid"], r2["rid"]],
                        "discovered_alignment": {"perm": list(sym[0]), "in_flips": list(sym[1]), "out_flip": sym[2]},
                        "alignment_js": round(div, 5),
                        "status": "PROVISIONAL_INVARIANT",
                    })
                    continue
            # Also check 2-input partial-slice shared sub-invariants when global match fails
            if a1 == 3 and a2 == 3:
                best_sub = None
                for ax1 in range(3):
                    for v1 in (0, 1):
                        s1 = slice_kernel_3_to_2(k1, ax1, v1)
                        if (max(s1) - min(s1)) < min_effect:
                            continue
                        for ax2 in range(3):
                            for v2 in (0, 1):
                                s2 = slice_kernel_3_to_2(k2, ax2, v2)
                                if (max(s2) - min(s2)) < min_effect:
                                    continue
                                div, sym, aligned_s2 = align_kernels(s1, s2, 2)
                                if div <= js_threshold and (best_sub is None or div < best_sub[0]):
                                    best_sub = (div, sym, s1, aligned_s2, (ax1, v1, ax2, v2))
                if best_sub is not None:
                    div, sym, s1, aligned_s2, slice_info = best_sub
                    pooled = [round(clamp(0.5 * (u + v)), 6) for u, v in zip(s1, aligned_s2)]
                    invariants.append({
                        "iid": f"I{len(invariants)+1:03d}",
                        "kind": "partial_slice",
                        "arity": 2,
                        "kernel": pooled,
                        "sources": [r1["rid"], r2["rid"]],
                        "slice_origin": list(slice_info),
                        "discovered_alignment": {"perm": list(sym[0]), "in_flips": list(sym[1]), "out_flip": sym[2]},
                        "alignment_js": round(div, 5),
                        "status": "PROVISIONAL_INVARIANT",
                    })
    # Deduplicate discovered invariants up to symmetry equivalence
    unique = []
    for inv in invariants:
        dup = False
        for ex in unique:
            if ex["arity"] == inv["arity"]:
                div, _, _ = align_kernels(ex["kernel"], inv["kernel"], inv["arity"])
                if div <= 0.03:
                    dup = True
                    break
        if not dup:
            unique.append(inv)
    return unique


def enumerate_invariant_bindings(invariant, concept_vecs, shuffle_seed=None):
    """Generate all candidate executable grids binding an abstract invariant to a new world's concepts.

    Deduplicates identical 64-context probability grids so redundant symmetries do not inflate prior mass.
    """
    arity = invariant["arity"]
    kernel = list(invariant["kernel"])
    if shuffle_seed is not None:
        # SHUFFLED_ALIGNMENT ablation: randomly permute kernel entries, destroying relational semantics
        Random(shuffle_seed).shuffle(kernel)
    syms = SYMS_2 if arity == 2 else SYMS_3
    raw_vecs = [[(x >> r) & 1 for x in range(64)] for r in range(6)]
    cids = sorted(concept_vecs.keys())

    # Candidate argument tuples from current world's acquired concepts (+ optional single raw bit for arity=3)
    arg_tuples = []
    if arity == 2:
        if len(cids) >= 2:
            arg_tuples.append((concept_vecs[cids[0]], concept_vecs[cids[1]], f"{cids[0]},{cids[1]}"))
        for cid in cids:
            for r in range(6):
                arg_tuples.append((concept_vecs[cid], raw_vecs[r], f"{cid},r{r}"))
    else:
        if len(cids) >= 2:
            for r in range(6):
                arg_tuples.append((concept_vecs[cids[0]], concept_vecs[cids[1]], raw_vecs[r], f"{cids[0]},{cids[1]},r{r}"))

    # Deduplicate distinct transformed kernels first (huge speedup: e.g. XOR has only 2 distinct symmetric images!)
    distinct_kernels = {}
    for sym in syms:
        tk = tuple(round(v, 5) for v in transform_kernel(kernel, arity, sym))
        if tk not in distinct_kernels:
            distinct_kernels[tk] = sym

    bindings = {}
    for at in arg_tuples:
        vecs = at[:-1]
        label = at[-1]
        for tk, sym in distinct_kernels.items():
            grid = []
            for x in range(64):
                idx = 0
                for v in vecs:
                    idx = (idx << 1) | int(v[x])
                grid.append(clamp(tk[idx]))
            key = f"{invariant['iid']}|{label}|{sym[0]}|{sym[1]}|{sym[2]}"
            bindings[key] = grid
    return bindings
