"""A3 synthetic engineering failure injections. No archived input, checkpoints or DEV RNG."""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from stage0a.collect_meta import collect
from stage0a.common import (K_NODES, ROOTS, RAW_BYTES, RAW_SHA256, SOURCE_MANIFEST_SHA256,
                           jdump, sha_file, probe_node_grid)
from stage0a.integrity import (CELLS, CHECK_CELLS, CHECK_KEYS, identities, identity,
                              manifest_source, read_json, sha_json, shapes, stem, write_worker)
from stage0a.run_all import HOLD, NOT_EXECUTED, attempt, run_steps


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def fixture(base, fault=None):
    pred, tgt = base / "pred", base / "tgt"
    pred.mkdir()
    tgt.mkdir()
    env = dict(torch="synthetic", synthetic_only=True)
    ver = dict(passed=True, raw_sha256=RAW_SHA256, raw_bytes=RAW_BYTES,
               source_manifest_sha256=SOURCE_MANIFEST_SHA256, source_files_verified=28)
    context = dict(a3_source=manifest_source(), environment=env, verified_input=ver)
    ctx = base / "run_context.json"
    jdump(ctx, context)
    anchor = ("W1", ROOTS[0], K_NODES)
    for f, r, k in identities("full"):
        for kind, directory in (("pred", pred), ("tgt", tgt)):
            ident = identity(kind, f, r, k, sha_json(context))
            arrays = {key: np.ones(shape, dtype=np.float64) for key, shape in shapes(kind, k).items()}
            if kind == "pred":
                for c in ("mix", "k1", "k2", "k2only"):
                    arrays[c + "_n"][:] = -probe_node_grid(32, k)[0] + 0.5
                rows = []
                for g, t in sorted(CELLS):
                    row = dict(g=g, T=t, mix_vs_archived=0.0, k2only_vs_archived=0.0)
                    if r == ROOTS[0] and (g, t) in CHECK_CELLS:
                        row.update(dict.fromkeys(CHECK_KEYS, 0.0))
                    rows.append(row)
                fields = dict(seconds=1, torch="synthetic", replay=rows)
                if (f, r, k) == anchor:
                    if fault == "missing":
                        continue
                    if fault == "empty_replay":
                        rows.clear()
                    if fault == "duplicate_cell":
                        rows[-1] = rows[0]
                    if fault == "missing_check":
                        del rows[-1][CHECK_KEYS[0]]
                    if fault == "wrong_shape":
                        arrays["mix_n"] = arrays["mix_n"][..., :-1]
                    if fault == "nan_array":
                        arrays["mix_n"].flat[1] = np.nan
                    if fault == "inf_array":
                        arrays["y_fact"].flat[1] = np.inf
            else:
                fields = dict(seconds=1, replay_max_abs=0.0)
            write_worker(directory, ident, arrays, fields)
    path = pred / (stem("pred", *anchor) + ".json")
    if fault in {"wrong_root", "wrong_family", "duplicate_identity", "nan_json", "inf_check", "npz_digest"}:
        body = read_json(path)
        if fault == "wrong_root":
            body["identity"]["root"] = 125
        elif fault == "wrong_family":
            body["identity"]["family"] = "W3"
        elif fault == "duplicate_identity":
            body["identity"]["family"] = "W2"
        elif fault == "nan_json":
            body["replay"][0]["mix_vs_archived"] = float("nan")
        elif fault == "inf_check":
            # Standard JSON numeral that converts to inf on parsing.
            body["replay"][-1][CHECK_KEYS[1]] = 123456789.0
        else:
            body["npz_sha256"] = "0" * 64
        path.write_text(json.dumps(body).replace("123456789.0", "1e999"), encoding="utf-8")
    return pred, tgt, ctx


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--out", type=Path, required=True)
    args = options.parse_args()
    results = {}
    rules = {
        "missing": "missing ",
        "empty_replay": "15 replay",
        "wrong_root": "incorrect identity",
        "wrong_family": "incorrect identity",
        "duplicate_identity": "incorrect identity",
        "duplicate_cell": "duplicate replay cell",
        "wrong_shape": "shape, FP64",
        "nan_array": "finiteness failure",
        "inf_array": "finiteness failure",
        "nan_json": "nonfinite JSON",
        "inf_check": "nonfinite or invalid scalar",
        "missing_check": "wrong replay metric set",
        "npz_digest": "NPZ digest mismatch",
    }
    for fault, expected in [(None, ""), *rules.items()]:
        with tempfile.TemporaryDirectory() as work:
            paths = fixture(Path(work), fault)
            try:
                evidence = collect(*paths, "full")
                check(fault is None and evidence["engineering_passed"], f"accepted {fault}")
                check(evidence["integrity"]["K32_replay_records"] == 240
                      and evidence["integrity"]["K48_replay_records"] == 30, "bad replay counts")
                perm = evidence["engineering_checks"]["P8_gauge_permutation"]
                check(perm["actual_permuted_order"] == perm["candidate_order"][::-1] and perm["permutation_identical"],
                      "actual permutation failed")
                results["valid"] = dict(passed=True, counts=[240, 30], permutation=perm)
                meta = paths[0] / f"pred_W1_{ROOTS[0]}_K{K_NODES}.json"
                meta.write_bytes(meta.read_bytes() + b"\n")
                try:
                    collect(*paths, "full", records=evidence["artifact_hashes"])
                except ValueError as e:
                    check("collection digest mismatch" in str(e), str(e))
                    results["json_after_collection"] = dict(passed=True, reason=str(e))
                else:
                    raise AssertionError("judge accepted a modified JSON")
            except ValueError as e:
                check(fault is not None and expected in str(e), f"{fault}: {e}")
                results[fault] = dict(passed=True, reason=str(e))
    with tempfile.TemporaryDirectory() as work:
        base = Path(work)
        old = base / "old"
        old.mkdir()
        stale = old / "STAGE0A_VERDICT.json"
        jdump(stale, {"status": "STAGE0A_PASS"})
        old_sha = sha_file(stale)
        for stage in ("verify", "selftest", "remaining_predictions"):
            def injected(run, ledger):
                (run / "partial.json").write_text("{}", encoding="utf-8")
                run_steps(run, ledger, stage, [[sys.executable, "-c", "raise SystemExit(23)"]])
                raise AssertionError("pipeline continued after child failure")

            code, result, run = attempt(base, injected)
            check(code == 23 and result["status"] == HOLD and run != old, "child rc/status/fresh-run error")
            check(not (run / stale.name).exists() and sha_file(stale) == old_sha, "stale PASS was reused")
            with ZipFile(run / "R006_STAGE0A_A3_RESULTS.zip") as file:
                names = set(file.namelist())
                man = json.loads(file.read("RESULTS_MANIFEST.json"))
                check(names == set(man) | {"RESULTS_MANIFEST.json"}, "incorrect packaged manifest")
                check({"failure.txt", "partial.json", f"{stage}_0.log"} <= names, "failure package incomplete")
            results[f"forced_{stage}_failure"] = dict(passed=True, exit=code, status=result["status"], archived=sorted(names))
        code, result, run = attempt(base, lambda *_: {"status": NOT_EXECUTED, "canary_passed": True})
        check(code == 0 and result["status"] == NOT_EXECUTED and not result["full_scientific_verdict"], "canary status")
        results["fresh_with_stale_pass"] = dict(passed=True, prior_untouched=True, status=result["status"])
    jdump(args.out, {"synthetic_only": True, "all_passed": all(x["passed"] for x in results.values()), "cases": results})
    print(f"{len(results)} synthetic engineering checks passed")


if __name__ == "__main__":
    main()
