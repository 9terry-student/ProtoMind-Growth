import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from pm_autonomous import c15_spec, c15_v2, c15_worker
from pm_autonomous.c15_fixture import WORLD_IDS, make_world
from pm_autonomous.core import sha_file


ROOT = Path(__file__).resolve().parents[2]


def test_fixture_split_and_treatment_packets():
    c15_v2.static_audit()
    assert len(WORLD_IDS) == len(set(WORLD_IDS)) == 5
    with pytest.raises(ValueError):
        make_world("foreign")
    for world in WORLD_IDS:
        raw, truth = make_world(world)
        assert (raw, truth) == make_world(world)
        one, two = raw["one"], raw["two"]
        assert len(one["support"]) == 24
        assert len(one["query"]) == 120
        assert all(max(map(abs, x)) <= 1 for x, _ in one["support"])
        assert all(max(map(abs, x)) > 1 for x, _ in one["query"])
        assert len(two["query"]) == 120 and len(two["c_query"]) == 60
        two["events"] = ["current/000"]
        two["archive"] = two["archive_candidates"]
        ids = {row[0] for row in two["old"] + two["current"] + two["validation"] + two["archive"]}
        assert len(ids) == 56
        pre = {"parent": 0, "weights": []}
        for arm in c15_v2.T2_ARMS[:4]:
            selector = c15_v2.selector_packet(two, arm, graph_child=1)
            assert selector.keys() == {"event_detected", "ordered_candidates", "target_limit"}
            if arm[1] == "0":
                assert selector == c15_v2.selector_packet(two, arm, graph_child=2)
            selected = c15_worker.targets(selector)
            packet = c15_v2.track2_packet(two, pre, arm, selected)["public"]
            assert ("archive" in packet) == (arm[0] == "1")
            assert packet["current"] == two["current"]
            assert not packet.keys() & {"query", "c_query", "archive_candidates", "priority", "children"}


def test_factorial_sign_and_degenerate_support():
    assert c15_v2.paired({"00": 1, "01": 2, "10": 3, "11": 6}) == [2, 4, 1, 3, 2]
    assert c15_v2.paired({"00": None, "01": 2, "10": 3, "11": 6}) == [None, 4, None, 3, None]
    assert c15_v2.support_condition([1.0] * 24) is None
    assert c15_v2.support_condition([0.0, 1.0] * 12) is None
    assert c15_v2.support_condition(list(range(24))) < 100


def test_two_worlds_support_identifiability_and_learned_collapse():
    # Both worlds expose the same pre-R4 observations and share the same representation.
    frozen = {"w": [[1.0]] * 3, "heads": [[0.0, 1.0]] * 3}
    fixed_support = [[float(i)/12] for i in range(-12, 12)]
    query = [[-1.75], [1.75], [2.0]]
    one, two = (lambda z: 1 + z + z*z), (lambda z: 1 + 2*z + z*z)
    pre_r4 = [[x, x[0]] for x in fixed_support]
    worlds = [(pre_r4, [[x, f(x[0])] for x in fixed_support]) for f in (one, two)]
    assert worlds[0][0] == worlds[1][0] and worlds[0][1] != worlds[1][1]
    assert c15_v2.support_condition([x[0] for x in fixed_support]) < 100
    for (_, support), expected in zip(worlds, (one, two), strict=True):
        fitted = c15_worker.adapt_one(frozen, support, c15_v2.PENALTY)
        assert c15_worker.predict_one(fitted, query, [query]*3, [0, 1, 2])["r4"] == pytest.approx(
            [expected(x[0]) for x in query], abs=1e-7,
        )
    collapsed = {**frozen, "w": [[0.0]] * 3}
    fitted = c15_worker.adapt_one(collapsed, worlds[0][1], c15_v2.PENALTY)
    output = c15_worker.predict_one(fitted, query, [query]*3, [0, 1, 2])["r4"]
    assert c15_v2.support_condition([0.0] * 24) is None
    assert len(set(output)) == 1


def test_independent_reviewer_hand_calculated_vectors():
    truth = [0, 1, 2]
    samples = {"00": [1, 2, 2], "01": [1, 1, 3], "10": [0, 2, 2], "11": truth}
    assert c15_v2.paired({arm: c15_v2.r2(truth, output) for arm, output in samples.items()}) == [
        .5, 1, 0, .5, .5,
    ]
    support = [[[-1], 1], [[0], 0], [[1], 1]]
    queries = [[-2], [0], [2]]
    penalty = c15_v2.PENALTY
    determinant = 2 + 5*penalty + penalty**2
    center, outer = 2*penalty/determinant, (8+10*penalty)/determinant
    mean = 2/(3+penalty)
    for coefficient, expected in [(1, [outer, center, outer]), (0, [mean]*3)]:
        frozen = {"w": [[coefficient]]*3, "heads": [[0, 1]]*3}
        learned = c15_worker.adapt_one(frozen, support, penalty)
        result = c15_worker.predict_one(learned, queries, [queries]*3, [0, 1, 2])
        assert result["r4"] == pytest.approx(expected, abs=1e-12)


def test_spec_and_worker_reject_unscoped_inputs(tmp_path, monkeypatch):
    edited = tmp_path / "spec.json"
    edited.write_bytes(c15_spec.SPEC_PATH.read_bytes() + b" ")
    monkeypatch.setattr(c15_spec, "SPEC_PATH", edited)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        c15_spec.load_spec()
    with pytest.raises(ValueError, match="unsupported worker packet"):
        c15_worker.process("predict", {"oracle": True})
    with pytest.raises(ValueError, match="unsupported worker packet"):
        c15_worker.targets({"event_detected": True, "ordered_candidates": [0, 1],
                            "target_limit": 2, "learned_edges": [[0, 1]]})


def invoke(tmp, *args):
    env = {**os.environ, "TEMP": str(tmp), "TMP": str(tmp), "TMPDIR": str(tmp)}
    return subprocess.run(
        [sys.executable, "-B", *args], cwd=ROOT, env=env, capture_output=True,
        text=True, encoding="utf-8", timeout=170,
    )


def test_complete_receipt_recovers_and_detects_corruption(tmp_path):
    dest = tmp_path / "pm-c15-v2-complete"
    args = ("-m", "pm_autonomous.c15_v2", str(dest))
    first = invoke(tmp_path, *args)
    assert first.returncode == 0, first.stderr
    receipt = json.loads((dest / "COMPLETE.json").read_text(encoding="utf-8"))
    assert receipt["official_seed_runs"] == 0
    assert receipt["official_execution_authorized"] is False
    resources = json.loads((dest / "resources.json").read_text())
    assert 0 < resources["cpu_seconds_parent_and_workers"] < 160
    assert resources["worker_invocations"] == {
        "reference": 5, "train-one": 25, "select-two": 30, "train-two": 30, "adapt": 5, "predict": 5,
    }
    metrics = json.loads((dest / "metrics.json").read_text())
    worlds = metrics["worlds"]
    raw = json.loads((dest / "raw.json").read_text())["worlds"][0]
    directory = dest / raw["id"]
    checkpoints = json.loads((directory / "CHECKPOINTS.json").read_text())
    traces = {arm: json.loads((directory / f"two-{arm}.json").read_text())["trace"] for arm in c15_v2.T2_ARMS}
    detector_events = traces["00"]["detector_events"]
    assert detector_events and all(t["detector_events"] == detector_events for t in traces.values())
    assert all(not traces[arm]["replay"] for arm in ("00", "01"))
    assert traces["10"]["replay"] == traces["11"]["replay"]
    one, two = raw["one"], raw["two"]
    query = {
        "query1": c15_v2.features(one["query"]), "shuffle": one["shuffle"],
        "validation1": [c15_v2.features(rows) for rows in one["validation"]],
        "query2": c15_v2.features(two["query"]), "query_c": c15_v2.features(two["c_query"]),
    }
    staged = tmp_path / "isolated-reload"
    staged.mkdir()
    meter = {"start": time.perf_counter(), "child_cpu": 0, "peak_child_python_bytes": 0, "workers": {}}
    new = c15_v2.independent_predict(directory, staged, checkpoints, query, meter)
    cached = json.loads((dest / "predictions.json").read_text())["worlds"][0]
    assert new["one"] == cached["one"]
    assert all(new["two"][arm]["post"]["B"] == cached["two"][arm]["post"]["B"] for arm in c15_v2.T2_ARMS)
    assert c15_v2.independent_predict(directory, staged, checkpoints, query, meter) == new
    bad = {**checkpoints, "one-11-adapted": "0"*64}
    with pytest.raises(RuntimeError, match="prediction checkpoint SHA-256 mismatch"):
        c15_v2.independent_predict(directory, staged, bad, query, meter)
    worlds[0]["one"]["01"]["representation_failed"] = True
    assert c15_v2.summarize(worlds)["track1"]["verdict"] == "REJECTED_OPERATIONAL_THRESHOLDS"
    worlds[0]["one"]["11"].update(r4=None, representation_failed=True)
    assert c15_v2.summarize(worlds)["track1"]["verdict"] == "INDETERMINATE"
    events = dest / "events_snapshot.jsonl"
    old = sha_file(events)
    replay = invoke(tmp_path, *args)
    assert replay.returncode == 0, replay.stderr
    assert json.loads(first.stdout) == json.loads(replay.stdout)
    assert sha_file(events) == old
    reduced = {**receipt, "files": {k: v for k, v in receipt["files"].items() if k != "predictions.json"}}
    (dest / "COMPLETE.json").write_text(json.dumps(reduced), encoding="utf-8")
    omitted = invoke(tmp_path, *args)
    assert omitted.returncode != 0 and "incomplete artifact manifest" in omitted.stderr
    (dest / "COMPLETE.json").write_text(json.dumps(receipt), encoding="utf-8")
    (dest / "predictions.json").unlink()
    corrupted = invoke(tmp_path, *args)
    assert corrupted.returncode != 0
    assert "integrity failure" in corrupted.stderr


def test_world_boundary_pause_resumes_without_recomputing(tmp_path):
    dest = tmp_path / "pm-c15-v2-paused"
    args = ("-m", "pm_autonomous.c15_v2", str(dest))
    pause = invoke(tmp_path, *args, "--pause-after-world", "2")
    assert pause.returncode == 0, pause.stderr
    assert json.loads(pause.stdout)["worlds_complete"] == 2
    stat = {p: (sha_file(p), p.stat().st_mtime_ns) for world in WORLD_IDS[:2]
            for p in (dest / world).glob("*.json")}
    resumed = invoke(tmp_path, *args, "--resume")
    assert resumed.returncode == 0, resumed.stderr
    assert json.loads(resumed.stdout)["status"] == "SYNTHETIC_COMPLETE"
    assert all((sha_file(p), p.stat().st_mtime_ns) == stamp for p, stamp in stat.items())
    assert json.loads((dest / "resources.json").read_text())["worker_invocations"]["train-one"] == 25
    kinds = [json.loads(line)["kind"] for line in (dest / "events_snapshot.jsonl").read_text().splitlines()]
    assert kinds.count("SYNTHETIC_PAUSED") == kinds.count("SYNTHETIC_RESUME") == 1
    assert kinds.count("SYNTHETIC_WORLD_COMPLETE") == 5
    seen_again = invoke(tmp_path, *args, "--resume")
    assert seen_again.stdout == resumed.stdout


def test_real_process_death_is_unknown_outcome(tmp_path):
    dest = tmp_path / "pm-c15-v2-killed"
    code = f"""
import time
from pm_autonomous import c15_v2
c15_v2.prepare_world = lambda *args: time.sleep(60)
c15_v2.run_synthetic({str(dest)!r})
"""
    env = {**os.environ, "TEMP": str(tmp_path), "TMP": str(tmp_path), "TMPDIR": str(tmp_path)}
    with subprocess.Popen([sys.executable, "-B", "-c", code], cwd=ROOT, env=env) as child:
        try:
            deadline = time.monotonic() + 15
            while not (dest / "INTENT.json").exists() and child.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            assert child.poll() is None and (dest / "INTENT.json").is_file()
        finally:
            if child.poll() is None:
                child.kill()
            child.wait()
    assert child.returncode != 0
    outcome = invoke(tmp_path, "-m", "pm_autonomous.c15_v2", str(dest))
    assert outcome.returncode != 0 and "UNKNOWN_OUTCOME" in outcome.stderr


@pytest.mark.parametrize(
    ("error", "receipt", "expected"),
    [("RuntimeError", "FAILED.json", "SYNTHETIC_EXECUTION_FAILURE"),
     ("TimeoutError", "FAILED.json", "SYNTHETIC_BUDGET_FAILURE"),
     ("KeyboardInterrupt", "INTENT.json", "UNKNOWN_OUTCOME")],
)
def test_failed_or_interrupted_run_never_relaunches(tmp_path, error, receipt, expected):
    dest = tmp_path / "pm-c15-v2-interrupted"
    code = f"""
from pm_autonomous import c15_v2
def abort(*args):
    raise {error}("fixture stopped")
c15_v2.prepare_world = abort
c15_v2.run_synthetic({str(dest)!r})
"""
    initial = invoke(tmp_path, "-c", code)
    assert initial.returncode != 0
    saved = sha_file(dest / receipt)
    replay = invoke(tmp_path, "-m", "pm_autonomous.c15_v2", str(dest))
    assert replay.returncode != 0
    assert expected in replay.stdout + replay.stderr
    assert saved == sha_file(dest / receipt)
    assert not (dest / "COMPLETE.json").exists()
