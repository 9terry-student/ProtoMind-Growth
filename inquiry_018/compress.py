"""Experiment A: Executable relation compression calling parent concepts (lossless vs approximate DAG)."""
import json

if __package__:
    from inquiry_010.core import dag_value, encode_dag
    from inquiry_014.policy import clamp
else:
    import prior
    import prior014
    dag_value, encode_dag = prior.dag_value, prior.encode_dag
    clamp = prior014.clamp


def json_bytes(obj):
    return len(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def eval_input_vec(inp, concept_vecs):
    kind, ref = inp
    if kind == "c":
        return concept_vecs[ref]
    if kind == "r":
        return [(x >> int(ref)) & 1 for x in range(64)]
    raise ValueError(f"unknown input kind: {kind}")


def build_lossless_table_program(inputs, obs, concept_vecs):
    """Build exact lossless executable table program calling parent concepts/sensors."""
    vecs = [eval_input_vec(inp, concept_vecs) for inp in inputs]
    k = len(inputs)
    counts = [[0, 0] for _ in range(1 << k)]
    for x, y in obs:
        idx = 0
        for v in vecs:
            idx = (idx << 1) | int(v[x])
        counts[idx][0] += 1
        counts[idx][1] += int(y)
    probs = [round(clamp((o + 0.5) / (n + 1.0)), 6) for n, o in counts]
    return {
        "op": "table",
        "inputs": [[a, b] for a, b in inputs],
        "probs": probs,
    }


def build_approx_dag_program(lossless_prog):
    """Approximate 2-level quantized DAG compression over concept/sensor inputs."""
    probs = lossless_prog["probs"]
    hi_vals = [p for p in probs if p >= 0.5]
    lo_vals = [p for p in probs if p < 0.5]
    hi_p = round(sum(hi_vals) / len(hi_vals), 4) if hi_vals else 0.5
    lo_p = round(sum(lo_vals) / len(lo_vals), 4) if lo_vals else 0.5
    bits = [1 if p >= 0.5 else 0 for p in probs]
    # Encode k-input boolean kernel into a compact reduced ordered decision DAG
    dag = encode_dag(bits)
    dag = {"root": dag["root"], "nodes": [list(n) for n in dag["nodes"]]}
    return {
        "op": "approx_dag",
        "inputs": lossless_prog["inputs"],
        "dag": dag,
        "hi_p": hi_p,
        "lo_p": lo_p,
    }


def build_scoped_program(predicate, valid_prog, exc_prog):
    return {
        "op": "scoped",
        "predicate": predicate,
        "valid": valid_prog,
        "exc": exc_prog,
    }


def program_dependencies(prog):
    """Extract exact parent concept IDs actually called by an executable RelationProgram."""
    op = prog["op"]
    if op in ("table", "approx_dag"):
        return sorted({ref for kind, ref in prog["inputs"] if kind == "c"})
    if op == "scoped":
        return sorted(set(program_dependencies(prog["valid"])) | set(program_dependencies(prog["exc"])))
    if op == "neg":
        return program_dependencies(prog["child"])
    if op == "const":
        return []
    raise ValueError(f"unknown op: {op}")


def execute_program(prog, concept_vecs, pred_map=None):
    """Execute a compressed RelationProgram over all 64 contexts by calling parent concepts."""
    op = prog["op"]
    if op == "const":
        return [clamp(prog["p"])] * 64
    if op == "neg":
        child = execute_program(prog["child"], concept_vecs, pred_map)
        return [clamp(1.0 - p) for p in child]
    if op == "table":
        vecs = [eval_input_vec(tuple(inp), concept_vecs) for inp in prog["inputs"]]
        probs = prog["probs"]
        out = []
        for x in range(64):
            idx = 0
            for v in vecs:
                idx = (idx << 1) | int(v[x])
            out.append(clamp(probs[idx]))
        return out
    if op == "approx_dag":
        vecs = [eval_input_vec(tuple(inp), concept_vecs) for inp in prog["inputs"]]
        dag = prog["dag"]
        hi_p, lo_p = prog["hi_p"], prog["lo_p"]
        out = []
        for x in range(64):
            idx = 0
            for v in vecs:
                idx = (idx << 1) | int(v[x])
            # Re-index bits in MSB-first matching encode_dag ordering on 2^k entries
            b = dag_value(dag, idx)
            out.append(clamp(hi_p if b else lo_p))
        return out
    if op == "scoped":
        mask = pred_map[prog["predicate"]]
        g_val = execute_program(prog["valid"], concept_vecs, pred_map)
        g_exc = execute_program(prog["exc"], concept_vecs, pred_map)
        return [g_exc[x] if mask[x] else g_val[x] for x in range(64)]
    raise ValueError(f"unknown op: {op}")


def compression_audit(dense_grid, lossless_prog, approx_prog, concept_vecs):
    """Compare dense 64-float table vs lossless executable program vs approximate DAG."""
    g_lossless = execute_program(lossless_prog, concept_vecs)
    g_approx = execute_program(approx_prog, concept_vecs)
    dense_bytes = json_bytes({"grid": [round(float(p), 6) for p in dense_grid]})
    lossless_bytes = json_bytes(lossless_prog)
    approx_bytes = json_bytes(approx_prog)
    return {
        "dense_bytes": dense_bytes,
        "lossless_bytes": lossless_bytes,
        "approx_bytes": approx_bytes,
        "lossless_saving_ratio": 1.0 - (lossless_bytes / max(1, dense_bytes)),
        "approx_saving_ratio": 1.0 - (approx_bytes / max(1, dense_bytes)),
        "lossless_max_abs_diff": max(abs(a - b) for a, b in zip(dense_grid, g_lossless)),
        "approx_max_abs_diff": max(abs(a - b) for a, b in zip(dense_grid, g_approx)),
        "lossless_deps": program_dependencies(lossless_prog),
        "approx_deps": program_dependencies(approx_prog),
    }
