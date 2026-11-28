"""Collect and validate the complete Stage 0a evidence set before any scientific judge."""
import argparse
from pathlib import Path

import numpy as np

from .analyze import engineering_checks, per_root
from .common import FAMILIES, ROOTS, K_NODES, K_CHECK, RAW_SHA256, RAW_BYTES, SOURCE_MANIFEST_SHA256, jdump
from .integrity import CHECK_KEYS, identities, identity, manifest_source, read_json, read_worker, require, sha_json, stem

REPLAY_TOL = 1e-5
TARGET_TOL = 1e-10
QUAD_TOL = 1e-4


def collect(pred, tgt, context_path, scope, records=None):
    context = read_json(context_path)
    context_sha = sha_json(context)
    ver = context["verified_input"]
    require(ver["passed"] is True and ver["raw_sha256"] == RAW_SHA256 and ver["raw_bytes"] == RAW_BYTES
            and ver["source_manifest_sha256"] == SOURCE_MANIFEST_SHA256 and ver["source_files_verified"] == 28,
            "invalid raw verification record")
    require(context["a3_source"] == manifest_source(), "actual A3 source mismatch")
    jobs = identities(scope)
    hashes = {}
    replay = {K_NODES: [], K_CHECK: []}
    target_replay = []
    check_values = {k: {key: [] for key in CHECK_KEYS} for k in (K_NODES, K_CHECK)}
    anchor = {}
    for kind, directory in (("pred", pred), ("tgt", tgt)):
        names = {stem(kind, *job) + ext for job in jobs for ext in (".npz", ".json")}
        actual = {p.name for p in directory.iterdir()}
        require(actual == names, f"{kind}: missing {sorted(names - actual)}, unexpected {sorted(actual - names)}")
    for f, r, k in jobs:
        loaded = {}
        for kind, directory in (("pred", pred), ("tgt", tgt)):
            name = stem(kind, f, r, k)
            ident = identity(kind, f, r, k, context_sha)
            loaded[kind], info, hashes[name] = read_worker(directory, ident, None if records is None else records[name])
            if kind == "pred":
                require(info["torch"] == context["environment"]["torch"], f"{name}: torch runtime mismatch")
                for row in info["replay"]:
                    replay[k].extend((row["mix_vs_archived"], row["k2only_vs_archived"]))
                    for key in CHECK_KEYS:
                        if key in row:
                            check_values[k][key].append(row[key])
            else:
                target_replay.append(info["replay_max_abs"])
                err = float(np.abs(loaded[kind]["delta_real"] - loaded[kind]["archived_target"]).max())
                require(err == info["replay_max_abs"], f"{name}: target replay does not match arrays")
        if r == ROOTS[0]:
            anchor[f, k] = (loaded["pred"], loaded["tgt"])
    if records is not None:
        require(hashes == records, "artifact hash ledger does not match complete set")
    require(all(len(values) == 4 for group in check_values.values() for values in group.values()),
            "expected four records per check at each K")
    quad = []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for f in FAMILIES:
            a32 = per_root(*anchor[f, K_NODES])
            a48 = per_root(*anchor[f, K_CHECK])
            for c in ("mix", "k1", "k2", "k2only"):
                z2 = a32[c]["Z2"]["All"].mean(-1)
                for metric in ("S_rb", "E2", "Z2"):
                    diff = np.abs(a48[c][metric]["All"].mean(-1) - a32[c][metric]["All"].mean(-1))
                    quad.append(dict(family=f, cand=c, metric=metric,
                                     max_rel=float((diff / np.maximum(z2, 1e-300)).max())))
    rep_max = max(max(values) for values in replay.values())
    tgt_max = max(target_replay)
    integ = dict(passed=bool(rep_max <= REPLAY_TOL and tgt_max <= TARGET_TOL and
                            all(row["max_rel"] <= QUAD_TOL for row in quad)),
                 verify=ver, replay_effect_max=rep_max, replay_tol=REPLAY_TOL,
                 target_replay_max=tgt_max, target_tol=TARGET_TOL, quadrature=quad,
                 quadrature_tol=QUAD_TOL, missing=[],
                 K32_jobs=sum(k == K_NODES for _, _, k in jobs),
                 K48_jobs=sum(k == K_CHECK for _, _, k in jobs),
                 K32_replay_records=len(replay[K_NODES]) // 2, K48_replay_records=len(replay[K_CHECK]) // 2)
    result = dict(integrity=integ, scope=scope, run_context_sha256=context_sha, artifact_hashes=hashes,
                  future_y_node_maxdiff=check_values[K_NODES][CHECK_KEYS[0]],
                  parent_gauge_node_maxdiff=check_values[K_NODES][CHECK_KEYS[1]],
                  K48_diagnostic_checks=check_values[K_CHECK])
    eng = engineering_checks(*anchor["W2", K_NODES], result)
    result["engineering_checks"] = eng
    result["engineering_passed"] = bool(integ["passed"] and all(row["passed"] for row in eng.values()))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--tgt", type=Path, required=True)
    ap.add_argument("--context", type=Path, required=True)
    ap.add_argument("--scope", choices=("canary", "full"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    result = collect(a.pred, a.tgt, a.context, a.scope)
    jdump(a.out, result)
    print("engineering", result["engineering_passed"], result["integrity"])
    if not result["engineering_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
