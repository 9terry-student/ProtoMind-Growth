"""Strict schemas and cryptographic bindings for Stage 0a A3 worker artifacts."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .common import FAMILIES, ROOTS, STEPS, K_NODES, K_CHECK, jdump, sha_file

CHECK_KEYS = ("future_y_shift_node_maxdiff", "parent_gauge_node_maxdiff")
CELLS = {(g, t) for g in (1, 2, 3) for t in STEPS}
CHECK_CELLS = {(2, 24), (3, 24)}
CANDS = ("mix", "k1", "k2", "k2only", "zero")
BASE = (3, 16, 32)
ROWS = (3, len(STEPS), 16, 32)
TOL = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path, raw=None):
    def unique(pairs):
        out = {}
        for key, value in pairs:
            require(key not in out, f"{path}: duplicate JSON key {key}")
            out[key] = value
        return out

    def invalid(value):
        raise ValueError(f"{path}: nonfinite JSON constant {value}")

    return json.loads(path.read_bytes() if raw is None else raw, object_pairs_hook=unique, parse_constant=invalid)


def scalar(value, name):
    require(type(value) in (int, float) and np.isfinite(value), f"{name}: nonfinite or invalid scalar")
    return value


def sha_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def manifest_source():
    path = Path(__file__).with_name("FROZEN_MANIFEST.json")
    recorded = read_json(path)
    actual = {p.name: sha_file(p) for p in sorted(path.parent.glob("*.py"))}
    require(actual == recorded["files"], "A3 source manifest mismatch")
    return {"manifest_sha256": sha_file(path), "files": actual}


def identities(scope):
    require(scope in {"canary", "full"}, "invalid collection scope")
    primary = (ROOTS[0],) if scope == "canary" else ROOTS
    return [(f, r, k) for k, roots in ((K_NODES, primary), (K_CHECK, (ROOTS[0],)))
            for f in FAMILIES for r in roots]


def identity(kind, f, r, k, context):
    require(kind in {"pred", "tgt"} and (f, r, k) in identities("full"), "invalid job identity")
    return dict(kind=kind, family=f, root=r, K=k, run_context_sha256=context)


def stem(kind, f, r, k):
    return f"{kind}_{f}_{r}_K{k}"


def write_worker(directory, ident, arrays, checks):
    name = stem(ident["kind"], ident["family"], ident["root"], ident["K"])
    npz = directory / f"{name}.npz"
    sidecar = directory / f"{name}.json"
    require(not npz.exists() and not sidecar.exists(), f"duplicate output {name}")
    tmp = npz.with_suffix(".npz.tmp")
    with tmp.open("xb") as file:
        np.savez_compressed(file, **arrays, identity_sha256=np.array(sha_json(ident)))
    tmp.replace(npz)
    jdump(sidecar, dict(identity=ident, npz_sha256=sha_file(npz), **checks))


def shapes(kind, k):
    if kind == "tgt":
        return dict(delta_real=BASE, delta_nodes=(*BASE, k), archived_target=BASE)
    return {**dict.fromkeys(("y_fact", "o_last", "a_fact", "A_real"), BASE),
            "alt_nodes": (BASE[-1], k), "pi_prefix": ROWS,
            **{c + suffix: shape for c in CANDS[:-1] for suffix, shape in (("_n", (*ROWS, k)), ("_r", ROWS))}}


def check_replay(rows, root):
    require(isinstance(rows, list) and len(rows) == len(CELLS), "expected 15 replay records")
    seen = set()
    for row in rows:
        g, t = row["g"], row["T"]
        key = (g, t)
        require(type(g) is int and type(t) is int and key in CELLS and key not in seen,
                f"invalid or duplicate replay cell {key}")
        seen.add(key)
        metrics = ("mix_vs_archived", "k2only_vs_archived")
        if root == ROOTS[0] and key in CHECK_CELLS:
            metrics += CHECK_KEYS
        require(set(row) == {"g", "T", *metrics}, f"wrong replay metric set for {key}")
        for name in metrics:
            require(scalar(row[name], name) >= 0, f"{name}: negative distance")
    require(seen == CELLS, "incomplete replay cells")


def read_worker(directory, ident, recorded=None):
    kind, f, r, k = (ident[key] for key in ("kind", "family", "root", "K"))
    name = stem(kind, f, r, k)
    npz = directory / f"{name}.npz"
    sidecar = directory / f"{name}.json"
    raw_json = sidecar.read_bytes()
    raw_npz = npz.read_bytes()
    meta = read_json(sidecar, raw_json)
    require(meta["identity"] == ident and sha_json(meta["identity"]) == sha_json(ident),
            f"{name}: incorrect identity")
    digests = dict(json_sha256=hashlib.sha256(raw_json).hexdigest(), npz_sha256=hashlib.sha256(raw_npz).hexdigest())
    require(digests["npz_sha256"] == meta["npz_sha256"], f"{name}: NPZ digest mismatch")
    require(recorded is None or recorded == digests, f"{name}: collection digest mismatch")
    require(scalar(meta["seconds"], "seconds") >= 0, f"{name}: negative time")
    if kind == "pred":
        require(set(meta) == {"identity", "npz_sha256", "seconds", "torch", "replay"}
                and isinstance(meta["torch"], str) and bool(meta["torch"]), f"{name}: prediction metadata schema")
        check_replay(meta["replay"], r)
    else:
        require(set(meta) == {"identity", "npz_sha256", "seconds", "replay_max_abs"},
                f"{name}: target metadata schema")
        require(scalar(meta["replay_max_abs"], "replay_max_abs") >= 0, f"{name}: negative distance")
    expected = shapes(kind, k)
    with np.load(io.BytesIO(raw_npz), allow_pickle=False) as file:
        require(len(file.files) == len(expected) + 1 and set(file.files) == {*expected, "identity_sha256"},
                f"{name}: unexpected or duplicate NPZ arrays")
        bound = file["identity_sha256"]
        require(bound.shape == () and bound.dtype.kind == "U" and bound.item() == sha_json(ident),
                f"{name}: incorrect embedded identity")
        arrays = {}
        for key, shape in expected.items():
            value = file[key]
            require(value.shape == shape and value.dtype == np.dtype("float64") and np.isfinite(value).all(),
                    f"{name}/{key}: shape, FP64 or finiteness failure")
            arrays[key] = value
    return arrays, meta, digests
