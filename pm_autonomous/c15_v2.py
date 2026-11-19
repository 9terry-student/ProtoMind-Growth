"""Cycle 15 V2 synthetic diagnostic entry point. No official dispatch or seed API."""

import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc

from . import isolation
from .c15_fixture import WORLD_IDS, make_world
from .c15_spec import SPEC, SPEC_PATH, SPEC_SHA256, load_spec
from .core import Ledger, atomic_write_json, canonical, digest, load_json, once_write_json, sha_file

T1 = SPEC["track1"]
T2 = SPEC["track2"]
T1_ARMS = tuple(T1["arms"])
T2_ARMS = tuple(T2["arms"])
PENALTY = SPEC["ridge"]["penalty"]
WORKER = Path(__file__).with_name("c15_worker.py")
CONTRACT = Path(__file__).resolve().parents[1] / "docs/CYCLE15_V2_EXECUTION_KO.md"
WALL_LIMIT = SPEC["cpu_seconds"]
INPUT_FILES = ("INTENT.json", "raw.json", "oracle.json", "references.json")
OUTPUT_FILES = ("predictions.json", "metrics.json", "resources.json")
CHECKPOINT_NAMES = (
    *(f"one-{arm}-{stage}" for arm in T1_ARMS for stage in ("frozen", "adapted")),
    *(f"two-{arm}{suffix}" for arm in T2_ARMS for suffix in ("", "-inference")),
)
WORKER_COUNTS = {"reference": 1, "train-one": len(T1_ARMS), "select-two": len(T2_ARMS),
                 "train-two": len(T2_ARMS), "adapt": 1, "predict": 1}


def child_cpu_reader():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        get_times = ctypes.WinDLL("kernel32", use_last_error=True).GetProcessTimes
        get_times.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        get_times.restype = wintypes.BOOL

        def windows_cpu(process):
            times = [wintypes.FILETIME() for _ in range(4)]
            if not get_times(int(process._handle), *(ctypes.byref(value) for value in times)):
                raise OSError(ctypes.get_last_error(), "GetProcessTimes failed")
            return sum((part.dwHighDateTime << 32) + part.dwLowDateTime for part in times[2:]) / 1e7

        return windows_cpu
    import resource

    def cpu():
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        return usage.ru_utime + usage.ru_stime

    initial = cpu()
    return lambda process: cpu() - initial


def execute(mode, packet, sandbox, meter):
    remaining = WALL_LIMIT - (time.perf_counter() - meter["start"])
    if remaining <= 0:
        raise TimeoutError("bundle exceeded the wall watchdog")
    env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR") if key in os.environ}
    read_cpu = child_cpu_reader()
    with subprocess.Popen(
        [sys.executable, "-I", "-S", "-B", str(WORKER), mode],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", cwd=sandbox, env=env,
    ) as process:
        try:
            stdout, stderr = process.communicate(canonical(packet), timeout=remaining)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise
        meter["child_cpu"] += read_cpu(process)
    if process.returncode:
        raise RuntimeError(f"{mode} worker exit {process.returncode}: {stderr[-2000:]}")
    result = json.loads(stdout)
    meter["peak_child_python_bytes"] = max(meter["peak_child_python_bytes"], result["peak_python_bytes"])
    meter["workers"][mode] = meter["workers"].get(mode, 0) + 1
    return result["data"]


def prepare_world(world, sandbox, meter):
    raw, truth = make_world(world)
    two = raw["two"]
    pre = execute("reference", {
        "public": {k: two[k] for k in ("pre", "graph_validation")},
        "cfg": {"penalty": PENALTY, "edge_penalty": T2["graph_edge_penalty"]},
    }, sandbox, meter)

    def detected(row):
        row_id, x, y = row
        weights = pre["weights"][0]
        prediction = weights[0] + weights[1]*x[0] + weights[2]*x[3]
        error = abs(prediction - y[0])
        return {"id": row_id, "observed_A": y[0], "predicted_A": prediction, "absolute_error": error}

    two["archive"] = [row for row in two["archive_candidates"]
                      if detected(row)["absolute_error"] > T2["event_threshold"]]
    event_index = T2["event_row_index"]
    two["events"] = [row[0] for row in two["current"][event_index:event_index+1]
                     if detected(row)["absolute_error"] > T2["event_threshold"]]
    if two["events"] and len(two["archive"]) < T2["replay_rows"]:
        raise ValueError("common archive cannot fill synthetic replay quota")
    groups = dict(zip(T2["log_order"], ("pre", "graph_validation", "archive_candidates", "old", "current"),
                      strict=True))
    if any(any(not row[0].startswith(f"{stage}/") for row in two[key]) for stage, key in groups.items()):
        raise ValueError("detector log phase namespace mismatch")
    sequence = {row[0]: i for i, row in enumerate(row for key in groups.values() for row in two[key])}
    if len(sequence) != sum(len(two[key]) for key in groups.values()):
        raise ValueError("duplicate detector log row")
    pre = {**pre, "detector_sha256": digest(pre), "archive_cutoff": sequence[two["current"][0][0]],
           "detector_events": [{**detected(row), "sequence": sequence[row[0]]}
                               for row in two["current"] if row[0] in two["events"]]}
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


def selector_packet(two, arm, *, graph_child=None):
    candidates = {
        "retirement": [],
        "purge": [0, 1, 2],
    }.get(arm, [0, *two["priority"]])
    if arm in ("01", "11") and graph_child is not None:
        candidates = [0, graph_child]
    return {"event_detected": bool(two["events"]), "ordered_candidates": candidates,
            "target_limit": 3 if arm == "purge" else T2["max_targets"]}


def track2_packet(two, pre, arm, selected):
    public = {key: two[key] for key in ("old", "current", "validation", "events")}
    if arm in ("10", "11"):
        public["archive"] = two["archive"]
    cfg = {k: T2[k] for k in ("replay_rows", "recent_old_rows", "validation_margin")}
    return {"public": public, "pre": {k: pre[k] for k in ("parent", "weights")},
            "arm": arm, "selected": selected, "cfg": {**cfg, "penalty": PENALTY}}


def verify_arm_budgets(two, traces):
    rows = T2["recent_old_rows"] + T2["current_rows"]
    for arm in T2_ARMS[:4]:
        trace = traces[arm]
        targets = T2["max_targets"] if two["events"] else 0
        common = (targets, targets, rows if targets else 0, 3)
        actual = (len(trace["selected"]), len(trace["validated"]), trace["fit_rows_per_target"],
                  trace["fit_feature_columns"])
        if actual != common:
            raise ValueError(f"Track 2 matched budget violation in {arm}")
        expected_replay = T2["replay_rows"] if targets and arm[0] == "1" else 0
        if len(trace["replay"]) != expected_replay:
            raise ValueError(f"Track 2 replay quota violation in {arm}")
        replay = two["archive"][-expected_replay:] if expected_replay else []
        n_old = T2["recent_old_rows"] - expected_replay
        permitted = two["old"][-n_old:] + replay + two["current"] if targets else []
        if trace["fit_ids"] != [row[0] for row in permitted]:
            raise ValueError(f"Track 2 fit row identity violation in {arm}")


def independent_predict(directory, sandbox, hashes, query, meter):
    names = [f"one-{arm}-adapted" for arm in T1_ARMS] + [f"two-{arm}-inference" for arm in T2_ARMS]
    with tempfile.TemporaryDirectory(prefix="predict-", dir=sandbox) as staged:
        isolated = Path(staged)
        for name in names:
            filename = f"{name}.json"
            shutil.copyfile(directory / filename, isolated / filename)
        return execute("predict", {"checkpoints": {f"{n}.json": hashes[n] for n in names},
                                   "width": T1["width"], **query}, isolated, meter)


def run_world(raw, pre, directory, sandbox, meter):
    one, two = raw["one"], raw["two"]
    directory.mkdir()
    hashes = {}
    public = {key: one[key] for key in ("phase1", "phase2")}
    sizes = (len(public["phase1"]), [len(rows) for rows in public["phase2"]], len(one["support"]))
    if sizes != (T1["phase1_rows"], [T1["phase2_rows_per_task"]] * 3, T1["support_rows"]):
        raise ValueError("Track 1 observation budget mismatch")
    cfg = {"penalty": PENALTY, "steps": T1["phase2_steps"], "step_size": T1["phase2_step_size"],
           "head_initial": T1["head_initial"]}
    for arm in T1_ARMS:
        frozen = execute("train-one", {"public": public, "arm": arm, "cfg": cfg}, sandbox, meter)
        name = f"one-{arm}-frozen"
        hashes[name] = checkpoint(directory, name, frozen)
    traces = {}
    for arm in T2_ARMS:
        selector = (selector_packet(two, arm, graph_child=1 if pre["parent"] == 0 else None)
                    if arm in ("01", "11") else selector_packet(two, arm))
        selected = execute("select-two", selector, sandbox, meter)
        trained = execute("train-two", track2_packet(two, pre, arm, selected), sandbox, meter)
        trace = trained["trace"]
        trace.update({"detector_events": pre["detector_events"], "selector_packet": selector,
                      "detector_sha256": pre["detector_sha256"], "archive_cutoff": pre["archive_cutoff"],
                      "available_archive_ids": [row[0] for row in two["archive"]] if arm in ("10", "11") else [],
                      "learned_edges": [] if pre["parent"] == -1 else [[pre["parent"], 1]],
                      "invalidated": [d["node"] for d in trace["decisions"] if d["invalidated"]]})
        traces[arm] = trace
        hashes[f"two-{arm}-inference"] = checkpoint(directory, f"two-{arm}-inference",
                                                  {key: trained[key] for key in ("pre", "post")})
        trace["inference_checkpoint_sha256"] = hashes[f"two-{arm}-inference"]
        hashes[f"two-{arm}"] = checkpoint(directory, f"two-{arm}", trained)
    verify_arm_budgets(two, traces)
    frozen = {arm: read_checkpoint(directory, f"one-{arm}-frozen", hashes) for arm in T1_ARMS}
    adapted = execute("adapt", {"one": frozen, "support": one["support"], "penalty": PENALTY}, sandbox, meter)
    if adapted.keys() != frozen.keys():
        raise ValueError("missing or unexpected Track 1 adapted arm")
    for arm, state in adapted.items():
        if {key: state[key] for key in ("w", "heads")} != frozen[arm]:
            raise ValueError("R4 representation or R1-R3 heads changed")
        hashes[f"one-{arm}-adapted"] = checkpoint(directory, f"one-{arm}-adapted", state)
    saved_two = {arm: read_checkpoint(directory, f"two-{arm}-inference", hashes) for arm in T2_ARMS}
    query = {
        "query1": features(one["query"]), "validation1": [features(rows) for rows in one["validation"]],
        "shuffle": one["shuffle"], "query2": features(two["query"]), "query_c": features(two["c_query"]),
    }
    predictions = independent_predict(directory, sandbox, hashes, query, meter)
    if set(predictions["one"]) != set(T1_ARMS) or set(predictions["two"]) != set(T2_ARMS):
        raise ValueError("missing or unexpected prediction arm")
    for arm, result in predictions["two"].items():
        trace = traces[arm]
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

    data = np.asarray(values, dtype=np.float64)
    spread = float(data.std())
    if spread <= T1["standard_deviation_floor"]:
        return None
    standardized = (data - data.mean()) / spread
    matrix = np.column_stack((np.ones(len(data)), standardized, standardized**2))
    singular = np.linalg.svd(matrix, compute_uv=False)
    tolerance = float(singular[0]) * max(matrix.shape) * np.finfo(matrix.dtype).eps
    return float(singular[0]/singular[-1]) if len(singular) == 3 and singular[-1] > tolerance else None


def losses_and_size(state, observed, predictions, n_vectors):
    error = math.fsum(
        (y-p)**2 for rows, pred in zip(observed, predictions, strict=True)
        for (_, y), p in zip(rows, pred, strict=True)
    )
    n = sum(map(len, observed))
    # Four i64 metadata fields and three i64 task routes, even for the fixed prior.
    structure = 8 * 7
    parameters = 8 * (n_vectors * len(state["w"][0]) + sum(map(len, state["heads"])))
    sigma = T1["compression_residual_sigma"]
    residual_bits = n * math.log2(sigma * math.sqrt(2*math.pi) / T1["compression_quantization"])
    residual_bits += error / (2 * sigma**2 * math.log(2))
    return {"structure_bytes": structure, "parameter_bytes": parameters, "sse": error,
            "rmse": math.sqrt(error/n), "gaussian_quantized_cost_bits": 8*(structure+parameters)+residual_bits}


def score(raw, truth, prediction, directory, hashes):
    one, two = raw["one"], raw["two"]
    query1 = [y for _, y in one["query"]]
    if (len(query1), len(two["query"]), len(two["c_query"])) != (
        T1["query_rows"], T2["query_rows"], T2["independent_c_rows"]
    ):
        raise ValueError("query observation budget mismatch")
    condition = support_condition([math.fsum(a*b for a, b in zip(x, truth["axis"])) for x, _ in one["support"]])
    track1 = {}
    for arm, output in prediction["one"].items():
        state = read_checkpoint(directory, f"one-{arm}-adapted", hashes)
        hidden = [math.fsum(a*b for a, b in zip(x, state["w"][0])) for x, _ in one["support"]]
        learned_condition = support_condition(hidden)
        track1[arm] = {
            "support_condition": learned_condition,
            "representation_failed": learned_condition is None or learned_condition > T1["max_condition"],
            **{key: r2(query1, output[key]) for key in ("r4", "remove", "shuffle")},
            "validation": [r2([y for _, y in rows], pred) for rows, pred in
                           zip(one["validation"], output["validation"], strict=True)],
            "compression": losses_and_size(state, one["validation"], output["validation"],
                                           0 if arm == "fixed" else 1 if arm[1] == "1" else 3),
        }
    for arm in T1_ARMS:
        compression = track1[arm]["compression"]
        compression["vs_00_equal_error_within_0_02_rmse"] = (
            abs(compression["rmse"] - track1["00"]["compression"]["rmse"]) <= T1["compression_rmse_tolerance"]
        )
    q2 = {node: [y[i] for _, _, y in two["query"]] for i, node in enumerate(("A", "B"))}
    q2["B_direct"] = q2["B"]
    q2["C"] = [y[2] for _, _, y in two["c_query"]]
    track2 = {}
    stratum_size = T2["query_rows"] // T2["query_strata"]
    for arm, output in prediction["two"].items():
        state = read_checkpoint(directory, f"two-{arm}", hashes)
        moments = {moment: {k: r2(y, output[moment][k]) for k, y in q2.items()}
                   for moment in ("pre", "post")}
        changes = {k: moments["post"][k] - moments["pre"][k] if None not in
                   (moments["post"][k], moments["pre"][k]) else None for k in q2}
        strata = {
            moment: {k: [r2(q2[k][i:i+stratum_size], output[moment][k][i:i+stratum_size])
                         for i in range(0, T2["query_rows"], stratum_size)]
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
    a, b, c, d = (values[k] for k in T1_ARMS[:4])
    difference = lambda after, before: None if None in (after, before) else after-before
    first_at_0 = difference(c, a)
    first_at_1 = difference(d, b)
    return [first_at_0, first_at_1, difference(b, a), difference(d, c),
            difference(first_at_1, first_at_0)]


def summarize(worlds):
    keys = ("factor1_at_0", "factor1_at_1", "factor2_at_0", "factor2_at_1", "interaction")

    def effects(data):
        rows = {world["id"]: paired(values) for world, values in zip(worlds, data, strict=True)}
        mean = {}
        for index, key in enumerate(keys):
            values = [row[index] for row in rows.values()]
            mean[key] = math.fsum(values) / len(values) if None not in values else None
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
          "reuse_at_I1": one["mean"]["factor1_at_1"],
          "full_minus_fixed": avg(lambda w: w["one"]["11"]["r4"]-w["one"]["fixed"]["r4"]
                                  if None not in (w["one"]["11"]["r4"], w["one"]["fixed"]["r4"]) else None)}
    t2 = {
        "M_at_S1": two["post_A_B_mean"]["mean"]["factor1_at_1"],
        "S_at_M1": two["B_revalidation"]["mean"]["factor2_at_1"],
        **{f"full_{moment}_{node}": avg(lambda w: w["two"]["11"][moment][node])
           for node in ("A", "B", "C") for moment in ("post", "change")},
        "C_preservation": avg(lambda w: w["two"]["11"]["c_preserved"]),
    }
    rules1 = T1["thresholds"]
    rules2 = T2["thresholds"]

    def verdict(data, thresholds, eligible):
        if not eligible or any(data[k] is None for k in thresholds):
            return "INDETERMINATE", []
        failures = [k for k, threshold in thresholds.items() if data[k] < threshold]
        return ("REJECTED_OPERATIONAL_THRESHOLDS" if failures else "MET_OPERATIONAL_THRESHOLDS"), failures

    one_ok = all(w["truth_condition"] is not None and w["truth_condition"] <= T1["max_condition"]
                 for w in worlds)
    one_verdict, one_failures = verdict(t1, rules1, one_ok)
    if one_verdict != "INDETERMINATE":
        for arm in ("11", "01"):
            if any(w["one"][arm]["representation_failed"] for w in worlds):
                one_verdict = "REJECTED_OPERATIONAL_THRESHOLDS"
                one_failures.append(f"required_{arm}_representation_support_degenerate")
    two_verdict, two_failures = verdict(t2, rules2, all(w["event_detected"] for w in worlds))
    return {"track1": {"metrics": t1, "thresholds": rules1, "effects": one, "verdict": one_verdict,
                       "misses": one_failures},
            "track2": {"metrics": t2, "thresholds": rules2, "effects": two, "verdict": two_verdict,
                       "misses": two_failures}}


def static_audit():
    import ast

    tree = ast.parse(WORKER.read_text(encoding="utf-8"))
    accepted = {"hashlib", "json", "math", "sys", "tracemalloc"}
    imports = {alias.name for node in tree.body if isinstance(node, ast.Import) for alias in node.names}
    if imports != accepted or any(isinstance(node, ast.ImportFrom) for node in ast.walk(tree)):
        raise ValueError("worker import boundary changed")
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    isolation.inspect_source(ast.unparse(ast.Module(body=definitions, type_ignores=[])))
    opens = [node for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == "open"]
    loader = next(node for node in definitions if node.name == "load_prediction_checkpoints")
    if len(opens) != 1 or opens[0] not in set(ast.walk(loader)):
        raise ValueError("worker file access must be confined to checkpoint reload")
    if any(isinstance(node, ast.Name) and node.id in {"input", "eval", "exec"} for node in ast.walk(tree)):
        raise ValueError("worker may not execute arbitrary code")


def verify_files(path, files, names):
    if set(files) != set(names):
        raise ValueError("integrity failure: incomplete artifact manifest")
    for name, expected in files.items():
        item = (path / name).resolve()
        if not item.is_relative_to(path) or not item.is_file() or sha_file(item) != expected:
            raise ValueError(f"integrity failure in {name}")


def world_files(world):
    return [f"{world}/{name}.json" for name in (*CHECKPOINT_NAMES, "CHECKPOINTS", "UNIT")]


def completed_names(worlds):
    return [*INPUT_FILES, *(name for world in worlds for name in world_files(world))]


def verified_export(path):
    previous = "0" * 64
    events = []
    for line in (path / "events_snapshot.jsonl").read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        seq = len(events) + 1
        expected = digest([seq, event["kind"], canonical(event["payload"]), previous])
        if (event["seq"], event["previous"], event["hash"]) != (seq, previous, expected):
            raise ValueError("integrity failure: synthetic ledger export")
        events.append(event)
        previous = expected
    return events


def receipt_for(path):
    final = path / "COMPLETE.json"
    if final.is_file():
        receipt = load_json(final)
        files = receipt["files"]
        verify_files(path, files, [*completed_names(WORLD_IDS), *OUTPUT_FILES, "events_snapshot.jsonl"])
        events = verified_export(path)
        terminal_files = {name: value for name, value in files.items() if name != "events_snapshot.jsonl"}
        if (not events or events[-1]["kind"] != "SYNTHETIC_COMPLETE"
                or events[-1]["hash"] != receipt["ledger_head"]
                or events[-1]["payload"]["files"] != terminal_files
                or events[0]["payload"]["sha256"] != files["INTENT.json"]
                or receipt["status"] != "SYNTHETIC_COMPLETE"
                or receipt["official_execution_authorized"] is not False or receipt["official_seed_runs"] != 0):
            raise ValueError("integrity failure: unbound completion receipt")
        return receipt
    if (path / "FAILED.json").is_file():
        return load_json(path / "FAILED.json")
    if (path / "PAUSED.json").is_file() and not (path / "RESUME.json").exists():
        paused = load_json(path / "PAUSED.json")
        verify_files(path, paused["files"], completed_names(WORLD_IDS[:paused["worlds_complete"]]))
        return paused
    raise RuntimeError("UNKNOWN_OUTCOME: inspect partial evidence before any retry")


def run_synthetic(path, *, pause_after_world=None, resume=False):
    start_cpu = time.process_time()
    start = time.perf_counter()
    load_spec()
    path = Path(path).resolve()
    temp = Path(tempfile.gettempdir()).resolve()
    official_root = Path("C:/pm-ag-workspace/research").resolve()
    if (path.parent != temp or not path.name.startswith("pm-c15-v2-")
            or path.is_relative_to(official_root)):
        raise ValueError("use a direct pm-c15-v2-* child of the system temporary directory")
    if pause_after_world is not None and (resume or not 0 < pause_after_world < len(WORLD_IDS)):
        raise ValueError("pause requires a fresh run and a non-final world boundary")
    if resume and not path.exists():
        raise ValueError("resume requires an existing paused run")
    if path.exists() and not resume:
        return receipt_for(path)
    static_audit()
    if "numpy" in sys.modules:
        raise RuntimeError("use a fresh process to set the evaluator BLAS thread budget")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    intent = {
        "kind": "SYNTHETIC_ONLY", "worlds": WORLD_IDS, "official_seed_values_allocated": False,
        "source": {p.name: sha_file(p) for p in (Path(__file__), WORKER,
                   Path(__file__).with_name("c15_fixture.py"), SPEC_PATH,
                   Path(__file__).with_name("c15_spec.py"), CONTRACT)},
        "spec_sha256": SPEC_SHA256,
    }
    paused = None
    if resume:
        paused = receipt_for(path)
        if paused["status"] != "SYNTHETIC_PAUSED":
            return paused
        if load_json(path / "INTENT.json") != json.loads(canonical(intent)):
            raise ValueError("integrity failure: resume specification or source changed")
        with (path / "RESUME.json").open("x", encoding="utf-8", newline="\n") as claim:
            claim.write(canonical({"pause_sha256": sha_file(path / "PAUSED.json")}) + "\n")
            claim.flush()
            os.fsync(claim.fileno())
    else:
        path.mkdir(exist_ok=False)
        once_write_json(path / "INTENT.json", intent)

    prior_resources = paused["resources"] if paused else {}
    meter = {"start": start - prior_resources.get("wall_seconds", 0),
             "child_cpu": prior_resources.get("worker_cpu_seconds", 0),
             "peak_child_python_bytes": prior_resources.get("peak_worker_python_bytes", 0),
             "workers": prior_resources.get("worker_invocations", {}).copy()}
    tracemalloc.start()
    with closing(Ledger(path / "registry/events.sqlite")) as ledger:
        try:
            if paused:
                if (ledger.verify() != paused["ledger_head"]
                        or ledger.records("SYNTHETIC_PAUSED") != [
                            {k: v for k, v in paused.items() if k != "ledger_head"}
                        ]):
                    raise ValueError("integrity failure: pause receipt ledger binding")
                ledger.add("SYNTHETIC_RESUME", {"sha256": sha_file(path / "RESUME.json")})
            else:
                ledger.add("SYNTHETIC_INTENT", {"sha256": sha_file(path / "INTENT.json")})

            def measured():
                parent_cpu = time.process_time() - start_cpu + prior_resources.get("parent_cpu_seconds", 0)
                elapsed = time.perf_counter() - meter["start"]
                total_cpu = parent_cpu + meter["child_cpu"]
                if elapsed > WALL_LIMIT or total_cpu > WALL_LIMIT:
                    raise TimeoutError("synthetic bundle exceeded its budget")
                return {
                    "wall_seconds": elapsed, "cpu_seconds_parent_and_workers": total_cpu,
                    "parent_cpu_seconds": parent_cpu, "worker_cpu_seconds": meter["child_cpu"],
                    "peak_parent_python_bytes": max(tracemalloc.get_traced_memory()[1],
                                                    prior_resources.get("peak_parent_python_bytes", 0)),
                    "peak_worker_python_bytes": meter["peak_child_python_bytes"],
                    "worker_invocations": meter["workers"], "python": platform.python_version(),
                    "platform": platform.platform(), "processor": platform.processor(),
                    "cpu_meter": "GetProcessTimes" if os.name == "nt" else "RUSAGE_CHILDREN",
                }

            with tempfile.TemporaryDirectory(prefix="pm-c15-worker-") as workspace:
                sandbox = Path(workspace)
                if paused:
                    raws = load_json(path / "raw.json")["worlds"]
                    truths, references = (load_json(path / name) for name in ("oracle.json", "references.json"))
                    inputs = [(raw, truths[raw["id"]], references[raw["id"]]) for raw in raws]
                else:
                    inputs = [prepare_world(world, sandbox, meter) for world in WORLD_IDS]
                    once_write_json(path / "raw.json", {"worlds": [raw for raw, _, _ in inputs]})
                    once_write_json(path / "oracle.json", {raw["id"]: truth for raw, truth, _ in inputs})
                    once_write_json(path / "references.json", {raw["id"]: pre for raw, _, pre in inputs})
                if tuple(raw["id"] for raw, _, _ in inputs) != WORLD_IDS:
                    raise ValueError("integrity failure: unexpected fixture world order")
                predictions, scores = [], []
                for index, (raw, truth, pre) in enumerate(inputs):
                    world = path / raw["id"]
                    if paused and index < paused["worlds_complete"]:
                        unit = load_json(world / "UNIT.json")
                    else:
                        predicted, hashes = run_world(raw, pre, world, sandbox, meter)
                        unit = {"predictions": predicted, "metrics": score(raw, truth, predicted, world, hashes)}
                        once_write_json(world / "UNIT.json", unit)
                        ledger.add("SYNTHETIC_WORLD_COMPLETE", {
                            "id": raw["id"], "checkpoints": hashes, "unit_sha256": sha_file(world / "UNIT.json"),
                        })
                    predictions.append(unit["predictions"])
                    scores.append(unit["metrics"])
                    if index + 1 == pause_after_world:
                        names = completed_names(WORLD_IDS[:index + 1])
                        pause = {"status": "SYNTHETIC_PAUSED", "worlds_complete": index + 1,
                                 "files": {name: sha_file(path / name) for name in names},
                                 "resources": measured()}
                        head = ledger.add("SYNTHETIC_PAUSED", pause)
                        once_write_json(path / "PAUSED.json", {**pause, "ledger_head": head})
                        return {**pause, "ledger_head": head}
                atomic_write_json(path / "predictions.json", {"worlds": predictions})
                atomic_write_json(path / "metrics.json", {"worlds": scores, "summary": summarize(scores)})
            names = (*completed_names(WORLD_IDS), "predictions.json", "metrics.json")
            files = {name: sha_file(path / name) for name in names}
            if meter["workers"] != {mode: count * len(WORLD_IDS) for mode, count in WORKER_COUNTS.items()}:
                raise ValueError("integrity failure: worker invocation count")
            resources = measured()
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
    parser.add_argument("--pause-after-world", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    receipt = run_synthetic(args.output, pause_after_world=args.pause_after_world, resume=args.resume)
    print(canonical({key: value for key, value in receipt.items() if key != "files"}))
    return 0 if receipt["status"] in {"SYNTHETIC_COMPLETE", "SYNTHETIC_PAUSED"} else 1


if __name__ == "__main__":
    sys.exit(main())
