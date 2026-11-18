import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from pm_autonomous import c15_v2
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
            packet = c15_v2.track2_packet(two, pre, arm)["public"]
            assert ("archive" in packet) == (arm[0] == "1")
            assert ("children" in packet) == (arm[1] == "1")
            assert packet["current"] == two["current"]
            assert not packet.keys() & {"query", "c_query", "archive_candidates"}


def test_factorial_sign_and_degenerate_support():
    assert c15_v2.paired({"00": 1, "01": 2, "10": 3, "11": 6}) == [2, 4, 1, 3, 2]
    assert c15_v2.support_condition([1.0] * 24) is None
    assert c15_v2.support_condition([0.0, 1.0] * 12) is None
    assert c15_v2.support_condition(list(range(24))) < 100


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
    assert json.loads((dest / "resources.json").read_text())["worker_invocations"] == {
        "reference": 5, "train-one": 25, "train-two": 30, "adapt": 5, "predict": 5,
    }
    metrics = json.loads((dest / "metrics.json").read_text())
    worlds = metrics["worlds"]
    worlds[0]["one"]["11"].update(r4=None, representation_failed=True)
    assert c15_v2.summarize(worlds)["track1"]["verdict"] == "INDETERMINATE"
    events = dest / "events_snapshot.jsonl"
    old = sha_file(events)
    replay = invoke(tmp_path, *args)
    assert replay.returncode == 0, replay.stderr
    assert json.loads(first.stdout) == json.loads(replay.stdout)
    assert sha_file(events) == old
    (dest / "predictions.json").write_text("{}", encoding="utf-8")
    corrupted = invoke(tmp_path, *args)
    assert corrupted.returncode != 0
    assert "integrity failure" in corrupted.stderr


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
