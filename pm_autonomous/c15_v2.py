"""Cycle 15 V2 synthetic diagnostic entry point. No official dispatch or seed API."""

import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import tracemalloc

from . import isolation
from .c15_fixture import WORLD_IDS, make_world
from .core import Ledger, atomic_write_json, canonical, digest, load_json, once_write_json, sha_file

T1_ARMS = ("00", "01", "10", "11", "fixed")
T2_ARMS = (*T1_ARMS[:4], "retirement", "purge")
WORKER = Path(__file__).with_name("c15_worker.py")
CONTRACT = Path(__file__).resolve().parents[1] / "docs/CYCLE15_V2_EXECUTION_KO.md"
WALL_LIMIT = 160
FILE_SCOPE = ("raw.json", "oracle.json", "predictions.json", "metrics.json")


def execute(mode, packet, sandbox, meter):
    remaining = WALL_LIMIT - (time.perf_counter() - meter["start"])
    if remaining <= 0:
        raise TimeoutError("bundle exceeded the wall watchdog")
    env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR") if key in os.environ}
    process = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(WORKER), mode],
        input=canonical(packet), capture_output=True, text=True, encoding="utf-8",
        cwd=sandbox, env=env, timeout=remaining, check=False,
    )
    if process.returncode:
        raise RuntimeError(f"{mode} worker exit {process.returncode}: {process.stderr[-2000:]}")
    result = json.loads(process.stdout)
    meter["child_cpu"] += result["cpu"]
    meter["peak_child_python_bytes"] = max(meter["peak_child_python_bytes"], result["peak_python_bytes"])
    meter["workers"][mode] = meter["workers"].get(mode, 0) + 1
    return result["data"]


def prepare_world(world, sandbox, meter):
    raw, truth = make_world(world)
    two = raw["two"]
    pre = execute("reference", {k: two[k] for k in ("pre", "graph_validation")}, sandbox, meter)

    def error(row):
        _, x, y = row
        weights = pre["weights"][0]
        return abs(weights[0] + weights[1]*x[0] + weights[2]*x[3] - y[0])

    two["archive"] = [row for row in two["archive_candidates"] if error(row) > 0.75]
    two["events"] = [row[0] for row in two["current"][:1] if error(row) > 0.75]
    if two["events"] and len(two["archive"]) < 8:
        raise ValueError("common archive cannot fill preregistered replay quota")
    return raw, truth, pre


def features(rows):
    return [row[-2] for row in rows]


def checkpoint(directory, name, value):
    path = directory / (name + ".json")
    once_write_json(path, value)
    return sha_file(path)


def read_checkpoint(directory, name, expected):
    path = directory / (name + ".json")
    if sha_file(path) != expected[name]:
        raise ValueError("checkpoint digest mismatch")
    return load_json(path)


def track2_packet(two, pre, arm):
    public = {key: two[key] for key in ("old", "current", "validation", "events", "priority")}
    if arm in ("10", "11"):
        public["archive"] = two["archive"]
    if arm in ("01", "11"):
        public["children"] = [1] if pre["parent"] == 0 else []
    return {"public": public, "pre": pre, "arm": arm}


def run_world(raw, pre, directory, sandbox, meter):
    one, two = raw["one"], raw["two"]
    directory.mkdir()
    hashes = {}
    public = {key: one[key] for key in ("phase1", "phase2")}
    for arm in T1_ARMS:
        frozen = execute("train-one", {"public": public, "arm": arm}, sandbox, meter)
        name = f"one-{arm}-frozen"
        hashes[name] = checkpoint(directory, name, frozen)
    for arm in T2_ARMS:
        trained = execute("train-two", track2_packet(two, pre, arm), sandbox, meter)
        hashes[f"two-{arm}"] = checkpoint(directory, f"two-{arm}", trained)
    frozen = {arm: read_checkpoint(directory, f"one-{arm}-frozen", hashes) for arm in T1_ARMS}
    adapted = execute("adapt", {"one": frozen, "support": one["support"]}, sandbox, meter)
    for arm, state in adapted.items():
        if {key: state[key] for key in ("w", "heads")} != frozen[arm]:
            raise ValueError("R4 representation or R1-R3 heads changed")
        hashes[f"one-{arm}-adapted"] = checkpoint(directory, f"one-{arm}-adapted", state)
    saved_one = {arm: read_checkpoint(directory, f"one-{arm}-adapted", hashes) for arm in T1_ARMS}
    full_two = {arm: read_checkpoint(directory, f"two-{arm}", hashes) for arm in T2_ARMS}
    saved_two = {arm: {key: full_two[arm][key] for key in ("pre", "post")} for arm in T2_ARMS}
    query = {
        "query1": features(one["query"]), "validation1": [features(rows) for rows in one["validation"]],
        "shuffle": one["shuffle"], "query2": features(two["query"]), "query_c": features(two["c_query"]),
    }
    predictions = execute("predict", {"one": saved_one, "two": saved_two, **query}, sandbox, meter)
    for arm, result in predictions["two"].items():
        trace = full_two[arm]["trace"]
        observed = two["query"]
        for moment in ("pre", "post"):
            state = saved_two[arm][moment]
            parent = state["parent"]
            weights = state["weights"][1]
            result[moment]["B_direct"] = [
                weights[0] + weights[1] * x[1] + (weights[2] * y[parent] if parent != -1 else 0)
                for _, x, y in observed
            ]
        result.update({key: trace[key] for key in ("selected", "validated", "changed", "replay", "parent", "c_retained")})
    atomic_write_json(directory / "CHECKPOINTS.json", hashes)
    return {"id": raw["id"], **predictions}, hashes


def r2(y, prediction):
    n = len(y)
    center = math.fsum(y) / n
    ss = math.fsum((v - center)**2 for v in y)
    error = math.fsum((v - p)**2 for v, p in zip(y, prediction, strict=True))
    return None if ss == 0 else 1 - error/ss


def support_condition(values):
    # SVD is evaluator-only. Set BLAS threads before loading NumPy.
    import numpy as np

    data = np.asarray(values)
    spread = float(data.std())
    if spread <= 1e-12:
        return None
    standardized = (data - data.mean()) / spread
    matrix = np.column_stack((np.ones(len(data)), standardized, standardized**2))
    singular = np.linalg.svd(matrix, compute_uv=False)
    return float(singular[0]/singular[-1]) if np.linalg.matrix_rank(matrix) == 3 else None


def losses_and_size(state, observed, predictions, n_vectors):
    error = math.fsum(
        (y-p)**2 for rows, pred in zip(observed, predictions, strict=True)
        for (_, y), p in zip(rows, pred, strict=True)
    )
    n = sum(map(len, observed))
    # Four i64 metadata fields and three i64 task routes, even for the fixed prior.
    structure = 8 * 7
    parameters = 8 * (n_vectors * len(state["w"][0]) + sum(map(len, state["heads"])))
    sigma = 0.25
    residual_bits = n * math.log2(sigma * math.sqrt(2*math.pi) / (2**-16))
    residual_bits += error / (2 * sigma**2 * math.log(2))
    return {"structure_bytes": structure, "parameter_bytes": parameters, "sse": error,
            "rmse": math.sqrt(error/n), "gaussian_quantized_cost_bits": 8*(structure+parameters)+residual_bits}


def score(raw, truth, prediction, directory, hashes):
    one, two = raw["one"], raw["two"]
    query1 = [y for _, y in one["query"]]
    condition = support_condition([math.fsum(a*b for a, b in zip(x, truth["axis"])) for x, _ in one["support"]])
    track1 = {}
    for arm, output in prediction["one"].items():
        state = read_checkpoint(directory, f"one-{arm}-adapted", hashes)
        hidden = [math.fsum(a*b for a, b in zip(x, state["w"][0])) for x, _ in one["support"]]
        learned_condition = support_condition(hidden)
        track1[arm] = {
            "support_condition": learned_condition,
            "representation_failed": learned_condition is None or learned_condition > 100,
            **{key: r2(query1, output[key]) for key in ("r4", "remove", "shuffle")},
            "validation": [r2([y for _, y in rows], pred) for rows, pred in
                           zip(one["validation"], output["validation"], strict=True)],
            "compression": losses_and_size(state, one["validation"], output["validation"],
                                           0 if arm == "fixed" else 1 if arm[1] == "1" else 3),
        }
    for arm in T1_ARMS:
        compression = track1[arm]["compression"]
        compression["vs_00_equal_error_within_0_02_rmse"] = (
            abs(compression["rmse"] - track1["00"]["compression"]["rmse"]) <= 0.02
        )
    q2 = {node: [y[i] for _, _, y in two["query"]] for i, node in enumerate(("A", "B"))}
    q2["B_direct"] = q2["B"]
    q2["C"] = [y[2] for _, _, y in two["c_query"]]
    track2 = {}
    for arm, output in prediction["two"].items():
        state = read_checkpoint(directory, f"two-{arm}", hashes)
        moments = {moment: {k: r2(y, output[moment][k]) for k, y in q2.items()}
                   for moment in ("pre", "post")}
        changes = {k: moments["post"][k] - moments["pre"][k] if None not in
                   (moments["post"][k], moments["pre"][k]) else None for k in q2}
        strata = {
            moment: {k: [r2(q2[k][i:i+30], output[moment][k][i:i+30]) for i in range(0, 120, 30)]
                     for k in ("A", "B")} for moment in ("pre", "post")
        }
        track2[arm] = {**moments, "change": changes, "strata": strata,
                       "b_revalidation_recall": int(1 in output["validated"]),
                       "c_preserved": int(output["c_retained"]),
                       "stale_A": int(0 not in output["changed"]),
                       "unneeded_C_refit": int(2 in output["selected"]),
                       "unneeded_C_update": int(2 in output["changed"]),
                       "unneeded_C_invalidation": int(any(d["node"] == 2 and d["invalidated"]
                                                          for d in state["trace"]["decisions"]))}
    return {"id": raw["id"], "one": track1, "two": track2,
            "truth_condition": condition, "event_detected": bool(two["events"])}


def paired(values):
    if any(values[k] is None for k in T1_ARMS[:4]):
        return None
    a, b, c, d = (values[k] for k in T1_ARMS[:4])
    return [c-a, d-b, b-a, d-c, d-b-c+a]


def summarize(worlds):
    keys = ("factor1_at_0", "factor1_at_1", "factor2_at_0", "factor2_at_1", "interaction")

    def effects(data):
        rows = {world["id"]: paired(values) for world, values in zip(worlds, data, strict=True)}
        mean = {k: math.fsum(row[i] for row in rows.values())/len(rows)
                for i, k in enumerate(keys)} if None not in rows.values() else None
        return {"worlds": rows, "mean": mean}

    def avg(fn):
        vals = [fn(world) for world in worlds]
        return math.fsum(vals)/len(vals) if None not in vals else None

    one = effects([{k: v["r4"] for k, v in w["one"].items()} for w in worlds])
    two = {
        key: effects([{arm: fn(v) for arm, v in w["two"].items()} for w in worlds])
        for key, fn in {
            "post_A": lambda v: v["post"]["A"], "post_B": lambda v: v["post"]["B"],
            "post_A_B_mean": lambda v: (v["post"]["A"] + v["post"]["B"])/2
            if None not in (v["post"]["A"], v["post"]["B"]) else None,
            "post_C": lambda v: v["post"]["C"], "B_revalidation": lambda v: v["b_revalidation_recall"],
            "C_preservation": lambda v: v["c_preserved"],
        }.items()
    }
    t1 = {"full_r4": avg(lambda w: w["one"]["11"]["r4"]),
          "reuse_at_I1": (one["mean"] or {}).get("factor1_at_1"),
          "full_minus_fixed": avg(lambda w: w["one"]["11"]["r4"]-w["one"]["fixed"]["r4"]
                                  if None not in (w["one"]["11"]["r4"], w["one"]["fixed"]["r4"]) else None)}
    t2 = {
        "M_at_S1": (two["post_A_B_mean"]["mean"] or {}).get("factor1_at_1"),
        "S_at_M1": (two["B_revalidation"]["mean"] or {}).get("factor2_at_1"),
        **{f"full_{moment}_{node}": avg(lambda w: w["two"]["11"][moment][node])
           for node in ("A", "B", "C") for moment in ("post", "change")},
        "C_preservation": avg(lambda w: w["two"]["11"]["c_preserved"]),
    }
    rules1 = {"full_r4": .75, "reuse_at_I1": .10}
    rules2 = {"M_at_S1": .15, "S_at_M1": .10, "full_post_A": .80, "full_post_B": .80,
              "full_change_A": .05, "full_change_B": .05, "C_preservation": .90,
              "full_post_C": .85, "full_change_C": -.02}

    def verdict(data, thresholds, eligible):
        if not eligible or any(data[k] is None for k in thresholds):
            return "INDETERMINATE", []
        failures = [k for k, threshold in thresholds.items() if data[k] < threshold]
        return ("REJECTED_OPERATIONAL_THRESHOLDS" if failures else "MET_OPERATIONAL_THRESHOLDS"), failures

    one_ok = all(w["truth_condition"] is not None and w["truth_condition"] <= 100 for w in worlds)
    one_verdict, one_failures = verdict(t1, rules1, one_ok)
    if one_verdict != "INDETERMINATE" and any(w["one"]["11"]["representation_failed"] for w in worlds):
        one_verdict = "REJECTED_OPERATIONAL_THRESHOLDS"
        one_failures.append("full_representation_support_degenerate")
    two_verdict, two_failures = verdict(t2, rules2, all(w["event_detected"] for w in worlds))
    return {"track1": {"metrics": t1, "thresholds": rules1, "effects": one, "verdict": one_verdict,
                       "misses": one_failures},
            "track2": {"metrics": t2, "thresholds": rules2, "effects": two, "verdict": two_verdict,
                       "misses": two_failures}}


def static_audit():
    import ast

    tree = ast.parse(WORKER.read_text(encoding="utf-8"))
    accepted = {"json", "math", "sys", "time", "tracemalloc"}
    imports = {alias.name for node in tree.body if isinstance(node, ast.Import) for alias in node.names}
    if imports != accepted or any(isinstance(node, ast.ImportFrom) for node in ast.walk(tree)):
        raise ValueError("worker import boundary changed")
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    isolation.inspect_source(ast.unparse(ast.Module(body=definitions, type_ignores=[])))
    if any(isinstance(node, ast.Name) and node.id in {"open", "input", "eval", "exec"}
           for node in ast.walk(tree)):
        raise ValueError("worker may not open a path or execute arbitrary code")


def receipt_for(path):
    final = path / "COMPLETE.json"
    if final.is_file():
        receipt = load_json(final)
        for name, expected in receipt["files"].items():
            item = (path / name).resolve()
            if not item.is_relative_to(path) or sha_file(item) != expected:
                raise ValueError(f"integrity failure in {name}")
        return receipt
    if (path / "FAILED.json").is_file():
        return load_json(path / "FAILED.json")
    raise RuntimeError("UNKNOWN_OUTCOME: inspect partial evidence before any retry")


def run_synthetic(path):
    path = Path(path).resolve()
    temp = Path(tempfile.gettempdir()).resolve()
    if path.parent != temp or not path.name.startswith("pm-c15-v2-"):
        raise ValueError("use a direct pm-c15-v2-* child of the system temporary directory")
    if path.exists():
        return receipt_for(path)
    static_audit()
    if "numpy" in sys.modules:
        raise RuntimeError("use a fresh process to set the evaluator BLAS thread budget")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    path.mkdir(exist_ok=False)
    intent = {
        "kind": "SYNTHETIC_ONLY", "worlds": WORLD_IDS, "official_seed_values_allocated": False,
        "source": {p.name: sha_file(p) for p in (Path(__file__), WORKER,
                   Path(__file__).with_name("c15_fixture.py"), CONTRACT)},
    }
    atomic_write_json(path / "INTENT.json", intent)
    meter = {"start": time.perf_counter(), "child_cpu": 0, "peak_child_python_bytes": 0, "workers": {}}
    start_cpu = time.process_time()
    tracemalloc.start()
    with closing(Ledger(path / "registry/events.sqlite")) as ledger:
        ledger.add("SYNTHETIC_INTENT", {"sha256": sha_file(path / "INTENT.json")})
        try:
            with tempfile.TemporaryDirectory(prefix="pm-c15-worker-") as workspace:
                sandbox = Path(workspace)
                inputs = [prepare_world(world, sandbox, meter) for world in WORLD_IDS]
                atomic_write_json(path / "raw.json", {"worlds": [raw for raw, _, _ in inputs]})
                atomic_write_json(path / "oracle.json", {raw["id"]: truth for raw, truth, _ in inputs})
                predictions, scores = [], []
                for raw, truth, pre in inputs:
                    world = path / raw["id"]
                    predicted, hashes = run_world(raw, pre, world, sandbox, meter)
                    predictions.append(predicted)
                    scores.append(score(raw, truth, predicted, world, hashes))
                    ledger.add("SYNTHETIC_WORLD_COMPLETE", {"id": raw["id"], "checkpoints": hashes})
                atomic_write_json(path / "predictions.json", {"worlds": predictions})
                atomic_write_json(path / "metrics.json", {"worlds": scores, "summary": summarize(scores)})
            names = ("INTENT.json", *FILE_SCOPE)
            files = {name: sha_file(path / name) for name in names}
            files.update({p.relative_to(path).as_posix(): sha_file(p)
                          for w in WORLD_IDS for p in sorted((path / w).glob("*.json"))})
            # Include generation through audited scoring and pre-receipt hashing in the CPU account.
            parent_cpu = time.process_time() - start_cpu
            elapsed = time.perf_counter() - meter["start"]
            if elapsed > WALL_LIMIT or parent_cpu + meter["child_cpu"] > WALL_LIMIT:
                raise TimeoutError("synthetic bundle exceeded its budget")
            resources = {
                "wall_seconds": elapsed, "cpu_seconds_parent_and_workers": parent_cpu + meter["child_cpu"],
                "peak_parent_python_bytes": tracemalloc.get_traced_memory()[1],
                "peak_worker_python_bytes": meter["peak_child_python_bytes"],
                "worker_invocations": meter["workers"], "python": platform.python_version(),
                "platform": platform.platform(), "processor": platform.processor(),
            }
            atomic_write_json(path / "resources.json", resources)
            files["resources.json"] = sha_file(path / "resources.json")
            head = ledger.add("SYNTHETIC_COMPLETE", {"files": files, "intent": digest(intent)})
            files["events_snapshot.jsonl"] = ledger.export_jsonl(path / "events_snapshot.jsonl")
            receipt = {"status": "SYNTHETIC_COMPLETE", "path": str(path), "files": files, "ledger_head": head,
                       "official_execution_authorized": False, "official_seed_runs": 0}
            atomic_write_json(path / "COMPLETE.json", receipt)
            return receipt
        except Exception as exc:
            failure = {"status": "SYNTHETIC_BUDGET_FAILURE" if isinstance(exc, TimeoutError)
                       or isinstance(exc, subprocess.TimeoutExpired) else "SYNTHETIC_EXECUTION_FAILURE",
                       "type": type(exc).__name__, "reason": str(exc)}
            ledger.add("SYNTHETIC_FAILURE", failure)
            ledger.export_jsonl(path / "events_snapshot.jsonl")
            atomic_write_json(path / "FAILED.json", failure)
            raise
        finally:
            tracemalloc.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipt = run_synthetic(args.output)
    print(json.dumps({key: value for key, value in receipt.items() if key != "files"}, ensure_ascii=False))
    return 0 if receipt["status"] == "SYNTHETIC_COMPLETE" else 1


if __name__ == "__main__":
    sys.exit(main())
