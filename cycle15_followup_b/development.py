"""Evaluator for a fresh exploratory synthetic domain. Never sends query labels to Core."""
import argparse
from hashlib import sha256
import json
from math import fsum
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from pm_autonomous.c15_spec import SPEC
from pm_autonomous.c15_v2 import PENALTY, child_cpu_reader
from pm_autonomous.c15_worker import common_two, dot

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("full", "compose", "scope", "joint", "retirement", "purge")
FAMILIES = ("observable_upper", "observable_lower", "uninformative", "proxy_shift")
NODES = ("A", "B_composed", "C", "B_direct")


def make_fixture(family, index):
    world = f"t2-scope-compose-dev-01/{family}/{index}"
    def stream(name):
        return random.Random(sha256(f"{world}/{name}".encode()).digest())
    coeff = stream("mechanism")
    a_old, a_new = coeff.uniform(1.2, 1.5), coeff.uniform(-1.6, -1.25)
    b_old, b_new = coeff.uniform(.55, .85), coeff.uniform(-1.1, -.72)
    boundary = coeff.uniform(-.24, .24)

    def rows(segment, n, new, *, test=False):
        rng = stream(segment)
        out = []
        for i in range(n):
            side = new
            if family == "observable_lower" or (family == "proxy_shift" and test):
                side = not side
            context = (rng.uniform(-1, 1) if family == "uninformative" else
                       rng.uniform(boundary, 1) if side else rng.uniform(-1, boundary))
            x = [rng.choice((-1, 1))*rng.uniform(.55, 1.35), rng.uniform(-1, 1),
                 context, rng.uniform(-1, 1)]
            a = (a_new if new else a_old)*x[0] + .18*x[3]
            b = (b_new if new else b_old)*a + .41*x[1]
            c = .97*x[2] + .23*x[3]
            noise = 0 if test else .025
            out.append([f"{segment}/{i:03}", x, [value+rng.gauss(0, noise) for value in (a, b, c)]])
        return out

    pre_args = {"pre": rows("reference", 48, False), "graph_validation": rows("graph-gate", 24, False)}
    public = {"old": rows("recent", 24, False), "current": rows("current", 8, True),
              "validation": rows("validation", 12, True),
              "archive": rows("archive", 12, True)}
    queries = {"prior": rows("prior-query", 80, False, test=True),
               "current": rows("post-query", 80, True, test=True)}
    return world, pre_args, public, queries


def one_worker(directory, packet):
    script = directory / "core.py"
    read_cpu = child_cpu_reader()
    started = time.perf_counter()
    with subprocess.Popen([sys.executable, "-I", "-S", "-B", str(script)], cwd=directory,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, encoding="utf-8", env={k: os.environ[k] for k in
                              ("SYSTEMROOT", "WINDIR") if k in os.environ}) as child:
        try:
            out, err = child.communicate(json.dumps(packet), timeout=30)
        except subprocess.TimeoutExpired:
            child.kill()
            child.communicate()
            raise
        cpu = read_cpu(child)
        if child.returncode:
            raise RuntimeError(err)
    return json.loads(out), {"whole_worker_cpu_seconds": cpu, "worker_wall_seconds": time.perf_counter()-started}


def predicted(model, row):
    _, x, y = row
    scope = model["scope"]
    fallback = bool(scope and ((x[2] > scope["boundary"]) != scope["upper"]))
    weights = (model["fallback"] if fallback else model["state"])["weights"]
    parent = model["state"]["parent"]
    a = dot(weights[0], [1, x[0], x[3]])
    c = dot(weights[2], [1, x[2], x[3]])
    direct_parent = 0 if parent == -1 else y[parent]
    composed_parent = 0 if parent == -1 else (a if parent == 0 else c)
    return (a, dot(weights[1], [1, x[1], composed_parent]), c,
            dot(weights[1], [1, x[1], direct_parent]))


def score(model, rows):
    predictions = [predicted(model, r) for r in rows]
    scores = {}
    for i, name in enumerate(NODES):
        targets = [r[2][1 if i == 3 else i] for r in rows]
        mean = fsum(targets)/len(targets)
        residuals = fsum((y-p[i])**2 for y, p in zip(targets, predictions, strict=True))
        sst = fsum((y-mean)**2 for y in targets)
        scores[name] = 1 - residuals/sst
    return scores


def metrics(before, after, queries):
    r = {}
    for group, rows in queries.items():
        pre, post = score(before, rows), score(after, rows)
        r[group] = {"pre": pre, "post": post, "delta": {k: post[k]-pre[k] for k in pre},
                    "post_direct_minus_composed": post["B_direct"]-post["B_composed"]}
    scope = after["scope"]
    error = sum(
        (after["fallback"] is None or ((x[2] > scope["boundary"]) == scope["upper"])) != (group == "current")
        for group, rows in queries.items() for _, x, _ in rows
    )
    r["scope_error"] = error/sum(map(len, queries.values()))
    r["C_preserved"] = (before["state"]["weights"][2] == after["state"]["weights"][2]
                        and (after["fallback"] is None or
                             before["state"]["weights"][2] == after["fallback"]["weights"][2]))
    return r


def write(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(obj, out, allow_nan=False, separators=(",", ":"))
        out.write("\n")


def run(output):
    output.mkdir()
    cfg = SPEC["track2"]
    worker_cfg = {"penalty": PENALTY, **{key: cfg[key] for key in
                  ("replay_rows", "recent_old_rows", "validation_margin")}}
    files = {"core.py": ROOT / "cycle15_followup_b/core.py", **{
        name: ROOT / "pm_autonomous" / name for name in ("c15_worker.py", "c15_lock_worker.py")}}
    records = {}
    with TemporaryDirectory(prefix="pm-t2-expl-worker-") as scratch:
        staged = Path(scratch)
        for name, source in files.items():
            shutil.copyfile(source, staged / name)
        for family in FAMILIES:
            for index in range(3):
                world, initial_rows, public, queries = make_fixture(family, index)
                started = time.process_time()
                pre = common_two(initial_rows, {"penalty": PENALTY, "edge_penalty": cfg["graph_edge_penalty"]})
                reference_cpu = time.process_time()-started
                assert pre["parent"] == 0, "fixture pre-graph did not yield the A parent"

                def event(row):
                    _, x, y = row
                    return abs(dot(pre["weights"][0], [1, x[0], x[3]]) - y[0]) > cfg["event_threshold"]

                public["archive"] = [row for row in public["archive"] if event(row)]
                public["events"] = [public["current"][0][0]] if event(public["current"][0]) else []
                assert public["events"] and len(public["archive"]) >= cfg["replay_rows"]
                folder = output / world.replace("/", "_")
                folder.mkdir()
                write(folder / "queries.json", queries)
                result = {}
                for arm in ARMS:
                    packet = {"pre": pre, "public": public, "cfg": worker_cfg, "scope_error": cfg["event_threshold"],
                              "event": bool(public["events"]), "arm": arm}
                    state, usage = one_worker(staged, packet)
                    checkpoint = {"world": world, "arm": arm, "pre": state["pre"], "post": state["post"]}
                    write(folder / f"{arm}.json", checkpoint)
                    model_bytes = len(json.dumps(state["post"], separators=(",", ":")).encode())
                    result[arm] = {**metrics(state["pre"], state["post"], queries), "trace": state["trace"],
                                   "resource": {**usage, "mechanism_cpu_seconds": state["worker_mechanism_cpu_seconds"],
                                                "model_json_bytes": model_bytes,
                                                "deployed_coefficients": 9 + 6*bool(state["post"]["scope"]),
                                                "serialized_coefficients": 9 + 9*bool(state["post"]["scope"]),
                                                "scope_boundary_scalars": int(bool(state["post"]["scope"])),
                                                "scope_direction_bits": int(bool(state["post"]["scope"]))}}
                records[world] = {"family": family, "common_prefit_cpu_seconds": reference_cpu, "arms": result}
        if set(p.name for p in staged.iterdir()) != set(files):
            raise ValueError("Core staging roster changed")
    write(output / "RESULTS.json", {"scope": "EXPLORATORY_DEVELOPMENT_ONLY",
          "fixture_domain": "t2-scope-compose-dev-01", "worlds": records,
          "worker_files": {name: sha256(source.read_bytes()).hexdigest() for name, source in files.items()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
