"""E1: Exact structural diagnosis of T3_000001022 vs NAND calibration."""
from collections import Counter
from itertools import product
from random import Random
import time
import numpy as np

from fkc001.core.instances import make_prims


def discover_carrier_law(table):
    """Recover the exact 1-line carrier law from a 3x3 table in 9 lookups."""
    t0 = time.perf_counter()
    reads = 0
    ok = True
    for a in range(len(table)):
        for b in range(len(table)):
            v = table[a][b]
            reads += 1
            expected = 0 if (a == 0 or b == 0 or (a == 1 and b == 1)) else a
            if v != expected:
                ok = False
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {"holds": ok, "table_reads": reads, "elapsed_ms": dt_ms}


def _pack_cg(head, vmask, loops, nl):
    # Canonicalize head to -1 whenever the head variable has a self-loop (forced to 2).
    ch = 0 if (loops >> head) & 1 else (head + 1)
    return ch | (vmask << 4) | (loops << 10) | (nl << 16)


def _unpack_cg(code):
    ch = code & 0xF
    vmask = (code >> 4) & 0x3F
    loops = (code >> 10) & 0x3F
    nl = code >> 16
    return ch - 1, vmask, loops, nl


def _eval_cg_vec(rank, code, pts):
    head, vmask, loops, nl = _unpack_cg(code)
    ok = np.ones(len(pts), dtype=bool)
    for v in range(rank):
        if (vmask >> v) & 1:
            ok &= pts[:, v] != 0
        if (loops >> v) & 1:
            ok &= pts[:, v] != 1
    for u in range(rank):
        for w in range(u + 1, rank):
            if (nl >> (u * rank + w)) & 1:
                ok &= ~((pts[:, u] == 1) & (pts[:, w] == 1))
    val = np.full(len(pts), 2, dtype=np.uint8) if head == -1 else pts[:, head]
    return np.where(ok, val, 0).astype(np.uint8).tobytes()


def analyze_murskii_rank(rank, table_np, verify_direct_vectors=True):
    """Compute exact min tree size, circuit depth, and canonical graph bijection."""
    t0 = time.perf_counter()
    pts = np.array(list(product(range(3), repeat=rank)), dtype=np.uint8)
    # Build incident-edge masks for fast loop pruning.
    inc_mask = [0] * rank
    for u in range(rank):
        for w in range(u + 1, rank):
            bit = 1 << (u * rank + w)
            inc_mask[u] |= bit
            inc_mask[w] |= bit

    prune_lut = [0] * (1 << rank)
    full_nl = (1 << (rank * rank)) - 1
    for lmask in range(1 << rank):
        drop = 0
        for u in range(rank):
            if (lmask >> u) & 1:
                drop |= inc_mask[u]
        prune_lut[lmask] = full_nl ^ drop

    pair_bit = [[0] * rank for _ in range(rank)]
    for u in range(rank):
        for w in range(rank):
            if u != w:
                a, b = (u, w) if u < w else (w, u)
                pair_bit[u][w] = 1 << (a * rank + b)

    # Track uncanonicalized head h separately for accurate parent-edge synthesis,
    # while indexing distinct semantic states by packed canonical code.
    seen_code = {}
    # Note: two looped states with different actual heads h1 != h2 have the SAME
    # truth table, yet combining (h1, r) vs (h2, r) adds edge (h1, h_r) vs (h2, h_r)
    # — both of which are pruned because h1 and h2 are looped!
    # Therefore canonicalized head = -1 IS a congruence for left AND right operand!
    # Wait: verify right operand (l, r) where r is looped: edge (h_l, h_r) is pruned
    # because h_r is looped! So canonicalization is an EXACT algebraic congruence!
    by_size = {0: []}
    rep_parents = {}
    for i in range(rank):
        code = _pack_cg(i, 1 << i, 0, 0)
        seen_code[code] = 0
        by_size[0].append((code, i, 1 << i, 0, 0))
        rep_parents[code] = None

    max_s = rank * (rank - 1) // 2 + rank + 2
    for s in range(1, max_s):
        cur = []
        for ls in range(s):
            rs = s - 1 - ls
            lefts = by_size.get(ls)
            rights = by_size.get(rs)
            if not lefts or not rights:
                continue
            for lc, lh, lv, ll, lnl in lefts:
                for rc, rh, rv, rl, rnl in rights:
                    vm = lv | rv
                    loops = ll | rl
                    nl = lnl | rnl
                    if lh != -1 and rh != -1:
                        if lh == rh:
                            loops |= 1 << lh
                        else:
                            nl |= pair_bit[lh][rh]
                    if loops:
                        nl &= prune_lut[loops]
                    nh = -1 if (lh == -1 or ((loops >> lh) & 1)) else lh
                    nc = (0 if nh == -1 else (nh + 1)) | (vm << 4) | (loops << 10) | (nl << 16)
                    if nc not in seen_code:
                        seen_code[nc] = s
                        cur.append((nc, nh, vm, loops, nl))
                        rep_parents[nc] = (lc, rc)
        if not cur:
            break
        by_size[s] = cur

    # Verify exact 1-to-1 bijection with actual truth tables via table_np.
    tt_map = {}
    mismatches = 0
    if verify_direct_vectors:
        root_vecs = {
            _pack_cg(i, 1 << i, 0, 0): pts[:, i].copy() for i in range(rank)
        }
        vec_cache = dict(root_vecs)
        for s in sorted(by_size):
            for entry in by_size[s]:
                code = entry[0]
                if code not in vec_cache:
                    lc, rc = rep_parents[code]
                    vec_cache[code] = table_np[vec_cache[lc], vec_cache[rc]]
                actual_b = vec_cache[code].tobytes()
                pred_b = _eval_cg_vec(rank, code, pts)
                if actual_b != pred_b:
                    mismatches += 1
                tt_map[actual_b] = code
    else:
        for code in seen_code:
            tt_map[_eval_cg_vec(rank, code, pts)] = code

    # Also compute exact circuit depth and check direct table closure match for rank <= 4.
    depth_dist = None
    direct_count = None
    if rank <= 4:
        roots = [pts[:, i].tobytes() for i in range(rank)]
        root_arr = {pts[:, i].tobytes(): pts[:, i] for i in range(rank)}
        depth = {r: 0 for r in roots}
        frontier = list(roots)
        known = list(roots)
        d = 0
        while frontier:
            d += 1
            nf = []
            for a in frontier:
                aa = root_arr[a]
                for b in known:
                    ba = root_arr[b]
                    for x, y in ((aa, ba), (ba, aa)):
                        vb = table_np[x, y].tobytes()
                        if vb not in depth:
                            depth[vb] = d
                            root_arr[vb] = table_np[x, y]
                            nf.append(vb)
            known.extend(nf)
            frontier = nf
        depth_dist = {str(k): v for k, v in sorted(Counter(depth.values()).items())}
        direct_count = len(depth)

    # Multi-term shared DAG compression over the complete corpus (honest boundary check):
    # Each non-leaf distinct canonical operation can be constructed with 1 new gate from
    # smaller already-constructed operations in rep_parents, so shared corpus DAG gates = ops - rank.
    sum_individual_trees = sum(seen_code.values())
    shared_corpus_gates = len(seen_code) - rank

    tree_dist = Counter(seen_code.values())
    max_tree = max(seen_code.values())
    formula_bound = max(2 * rank - 1, rank * (rank - 1) // 2)
    return {
        "rank": rank,
        "canonical_graphs": len(seen_code),
        "distinct_truth_tables": len(tt_map),
        "direct_closure_count": direct_count,
        "bijection_exact": len(seen_code) == len(tt_map) and (direct_count is None or direct_count == len(seen_code)),
        "theorem_mismatches": mismatches,
        "max_tree_size": max_tree,
        "formula_max_2n1_cn2": formula_bound,
        "poly_upper_cn2_plus_n": rank * (rank - 1) // 2 + rank,
        "tree_size_dist": {str(k): v for k, v in sorted(tree_dist.items())},
        "circuit_depth_dist": depth_dist,
        "sum_individual_min_trees": sum_individual_trees,
        "shared_corpus_dag_gates": shared_corpus_gates,
        "corpus_sharing_ratio": round(sum_individual_trees / shared_corpus_gates, 4) if shared_corpus_gates else 1.0,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }, seen_code


def unfold_dag_first_visit(nodes, root, rank):
    """Apply the constructive proof of Theorem 2: unfold a DAG keeping only the
    first visit to each internal gate g and replacing repeated visits with head(g).
    nodes: list of (left_idx, right_idx) for idx >= rank; leaves are 0..rank-1.
    Returns (tree_ast, gate_count).
    """
    heads = list(range(rank))
    for l_idx, r_idx in nodes:
        heads.append(heads[l_idx])

    visited = set()
    gates = 0

    def build(idx):
        nonlocal gates
        if idx < rank:
            return idx
        if idx in visited:
            return heads[idx]
        visited.add(idx)
        gates += 1
        l_idx, r_idx = nodes[idx - rank]
        return (build(l_idx), build(r_idx))

    return build(root), gates


def _eval_tree_np(tree, root_vecs, table_np):
    if isinstance(tree, int):
        return root_vecs[tree]
    return table_np[_eval_tree_np(tree[0], root_vecs, table_np), _eval_tree_np(tree[1], root_vecs, table_np)]


def verify_dag_unfolding(table_np, seed=29001, trials_per_rank=1500):
    """Test Theorem 2 constructively on random high-fanout DAGs across ranks 2-5."""
    rng = Random(seed)
    reports = []
    for rank in (2, 3, 4, 5):
        pts = np.array(list(product(range(3), repeat=rank)), dtype=np.uint8)
        root_vecs = [pts[:, i] for i in range(rank)]
        tested = 0
        with_reuse = 0
        max_unfolded_naive = 0
        mismatches = 0
        gate_increases = 0
        for _ in range(trials_per_rank):
            n_gates = rng.randint(2, 12)
            nodes = []
            vecs = list(root_vecs)
            naive_sizes = [0] * rank
            for _g in range(n_gates):
                cur_n = len(vecs)
                # Bias toward reusing recent internal gates to maximize fan-out.
                l_idx = rng.randrange(cur_n)
                r_idx = rng.randrange(cur_n)
                if cur_n > rank and rng.random() < 0.7:
                    l_idx = rng.randrange(rank, cur_n)
                if cur_n > rank and rng.random() < 0.7:
                    r_idx = rng.randrange(rank, cur_n)
                nodes.append((l_idx, r_idx))
                vecs.append(table_np[vecs[l_idx], vecs[r_idx]])
                naive_sizes.append(1 + naive_sizes[l_idx] + naive_sizes[r_idx])
            root = len(vecs) - 1
            # Count reachable internal gates in the DAG.
            reach = set()
            stack = [root]
            while stack:
                x = stack.pop()
                if x >= rank and x not in reach:
                    reach.add(x)
                    l_idx, r_idx = nodes[x - rank]
                    stack.append(l_idx)
                    stack.append(r_idx)
            if naive_sizes[root] > len(reach):
                with_reuse += 1
            if naive_sizes[root] > max_unfolded_naive:
                max_unfolded_naive = naive_sizes[root]
            tree, tree_gates = unfold_dag_first_visit(nodes, root, rank)
            if tree_gates != len(reach):
                gate_increases += 1
            tvec = _eval_tree_np(tree, root_vecs, table_np)
            if not np.array_equal(tvec, vecs[root]):
                mismatches += 1
            tested += 1
        reports.append({
            "rank": rank,
            "tested_dags": tested,
            "dags_with_internal_reuse": with_reuse,
            "max_naive_unfolded_tree_gates": max_unfolded_naive,
            "semantic_mismatches": mismatches,
            "gate_count_discrepancies": gate_increases,
        })
    return reports


def exhaustive_small_dag_check(table_np, rank, max_gates):
    """Exhaustively enumerate all reachable single-output DAGs up to max_gates
    for small rank and compare min_dag_size vs min_tree_size on every function.
    """
    pts = np.array(list(product(range(3), repeat=rank)), dtype=np.uint8)
    root_vecs = tuple(pts[:, i].tobytes() for i in range(rank))
    arr_of = {pts[:, i].tobytes(): pts[:, i] for i in range(rank)}
    op_cache = {}

    def mul(a, b):
        k = (a, b)
        r = op_cache.get(k)
        if r is None:
            v = table_np[arr_of[a], arr_of[b]]
            r = v.tobytes()
            arr_of[r] = v
            op_cache[k] = r
        return r

    # Exact min tree size
    by_s = {0: set(root_vecs)}
    min_tree = {r: 0 for r in root_vecs}
    for s in range(1, max_gates + 2):
        cur = set()
        for ls in range(s):
            for a in by_s[ls]:
                for b in by_s[s - 1 - ls]:
                    v = mul(a, b)
                    if v not in min_tree:
                        min_tree[v] = s
                        cur.add(v)
        by_s[s] = cur
        if not cur:
            break

    # Exact min DAG size via BFS over sorted frozensets of computed vectors (only rank 2)
    min_dag = {r: 0 for r in root_vecs}
    base = frozenset(root_vecs)
    layer = {base}
    seen_sets = {base}
    for g in range(1, max_gates + 1):
        nxt = set()
        for st in layer:
            items = tuple(st)
            for a in items:
                for b in items:
                    v = mul(a, b)
                    if v not in st:
                        if v not in min_dag:
                            min_dag[v] = g
                        if g < max_gates:
                            ns = st | {v}
                            if ns not in seen_sets:
                                seen_sets.add(ns)
                                nxt.add(ns)
        layer = nxt

    gaps = {v: min_tree[v] - min_dag[v] for v in min_dag}
    return {
        "rank": rank,
        "max_gates": max_gates,
        "functions_checked": len(min_dag),
        "total_clone_size": len(min_tree),
        "strict_dag_gaps": sum(1 for g in gaps.values() if g > 0),
        "max_gap": max(gaps.values()) if gaps else 0,
    }


def nand_calibration():
    """Positive control: verify strict single-term DAG-vs-tree gaps in NAND."""
    results = {}
    # Rank 2: exact min_tree_size vs known 4-gate XOR2 DAG
    pts2 = list(product(range(2), repeat=2))
    r2 = [tuple(p[i] for p in pts2) for i in range(2)]
    xor2 = tuple(p[0] ^ p[1] for p in pts2)
    by_s = {0: set(r2)}
    mt2 = {r: 0 for r in r2}
    for s in range(1, 7):
        cur = set()
        for ls in range(s):
            for a in by_s[ls]:
                for b in by_s[s - 1 - ls]:
                    v = tuple(1 - (x & y) for x, y in zip(a, b))
                    if v not in mt2:
                        mt2[v] = s
                        cur.add(v)
        by_s[s] = cur
    # Verify explicit 4-gate XOR2 DAG: g0=N(x0,x1), g1=N(x0,g0), g2=N(x1,g0), g3=N(g1,g2)
    nand = lambda a, b: tuple(1 - (x & y) for x, y in zip(a, b))
    g0 = nand(r2[0], r2[1])
    g1 = nand(r2[0], g0)
    g2 = nand(r2[1], g0)
    g3 = nand(g1, g2)
    assert g3 == xor2
    results["rank2_xor2"] = {
        "total_functions": len(mt2),
        "min_tree_size": mt2[xor2],
        "witness_dag_size": 4,
        "gap": mt2[xor2] - 4,
    }

    # Rank 3: exact min_tree_size through 13 vs explicit 8-gate XOR3 DAG and 9-gate XNOR3 DAG
    pts3 = list(product(range(2), repeat=3))
    r3 = [tuple(p[i] for p in pts3) for i in range(3)]
    xor3 = tuple(p[0] ^ p[1] ^ p[2] for p in pts3)
    xnor3 = tuple(1 - v for v in xor3)
    by_s3 = {0: set(r3)}
    mt3 = {r: 0 for r in r3}
    for s in range(1, 14):
        cur = set()
        for ls in range(s):
            for a in by_s3[ls]:
                for b in by_s3[s - 1 - ls]:
                    v = nand(a, b)
                    if v not in mt3:
                        mt3[v] = s
                        cur.add(v)
        by_s3[s] = cur
        if len(mt3) == 256:
            break
    # Explicit 8-gate XOR3 DAG (two chained 4-gate XOR2s)
    def xor_dag(a, b):
        t = nand(a, b)
        return nand(nand(a, t), nand(b, t))
    w_xor3 = xor_dag(xor_dag(r3[0], r3[1]), r3[2])
    w_xnor3 = nand(w_xor3, w_xor3)
    assert w_xor3 == xor3 and w_xnor3 == xnor3
    results["rank3_parity"] = {
        "found_through_tree_13": len(mt3),
        "xor3_min_tree_size": mt3.get(xor3, None),
        "xor3_min_tree_lower_bound": mt3[xor3] if xor3 in mt3 else 14,
        "xor3_witness_dag_size": 8,
        "xor3_gap_lower_bound": (mt3[xor3] if xor3 in mt3 else 14) - 8,
        "xnor3_min_tree_size": mt3[xnor3],
        "xnor3_witness_dag_size": 9,
        "xnor3_gap": mt3[xnor3] - 9,
    }
    return results


def run_e1():
    """Run the complete E1 structural diagnosis."""
    _, prims = make_prims("T3_000001022")
    table = prims[0][2]
    table_np = np.array(table, dtype=np.uint8)
    carrier = discover_carrier_law(table)
    ranks = []
    for r in (2, 3, 4, 5):
        summary, _ = analyze_murskii_rank(r, table_np, verify_direct_vectors=True)
        ranks.append(summary)
    unfold_checks = verify_dag_unfolding(table_np, seed=29001, trials_per_rank=1500)
    ex_rank2 = exhaustive_small_dag_check(table_np, rank=2, max_gates=3)
    nand = nand_calibration()

    h1a = (
        all(r["bijection_exact"] and r["theorem_mismatches"] == 0 for r in ranks)
        and [r["distinct_truth_tables"] for r in ranks] == [11, 64, 523, 7706]
    )
    h1b = (
        all(c["semantic_mismatches"] == 0 and c["gate_count_discrepancies"] == 0 for c in unfold_checks)
        and ex_rank2["strict_dag_gaps"] == 0
        and ex_rank2["functions_checked"] == 11
        and nand["rank2_xor2"]["gap"] >= 1
        and nand["rank3_parity"]["xor3_gap_lower_bound"] >= 5
    )
    h1c = (
        carrier["holds"]
        and carrier["table_reads"] == 9
        and carrier["elapsed_ms"] < 1.0
        and all(
            r["max_tree_size"] == r["formula_max_2n1_cn2"]
            and r["max_tree_size"] <= r["poly_upper_cn2_plus_n"]
            for r in ranks
        )
    )
    return {
        "world": "T3_000001022",
        "table": table,
        "carrier_recovery": carrier,
        "murskii_ranks": ranks,
        "dag_unfolding_checks": unfold_checks,
        "exhaustive_rank2_dag_check": ex_rank2,
        "nand_calibration": nand,
        "verdicts": {
            "H1a_exact_graph_bijection": "SUPPORTED" if h1a else "NOT_SUPPORTED",
            "H1b_zero_single_term_dag_gap": "SUPPORTED" if h1b else "NOT_SUPPORTED",
            "H1c_polynomial_ceiling_and_cheap_recovery": "SUPPORTED" if h1c else "NOT_SUPPORTED",
        },
    }
