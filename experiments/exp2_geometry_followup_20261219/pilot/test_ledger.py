import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from ledger import Blocked, Ledger


def test_racing_submitters_and_lost_response(tmp_path):
    path = tmp_path / "state"
    l = Ledger(path)
    ready = Barrier(2)

    def submit(alias):
        db = Ledger(path)
        ready.wait()
        try:
            a = db.reserve("same", "timing", 900, 2, {"E": ["1", "2"]})
            db.begin(a)
            db.receipt(a, None)
            return a
        except Blocked:
            return None
        finally:
            db.db.close()

    with ThreadPoolExecutor(2) as pool:
        assert set(pool.map(submit, ["cuda:0", "cuda:1"])) == {1, None}
    assert l.db.execute("SELECT status,charge FROM attempts").fetchall() == [("UNKNOWN", 1800)]
    with pytest.raises(Blocked):
        l.begin(1)
    with pytest.raises(Blocked):
        l.reserve("other", "F1", 1, 1, {"x": ["3"]})


def test_cost_and_watchdog_loss(tmp_path):
    l = Ledger(tmp_path / "state")
    for lane, wall in (("timing", 900), ("F1", 3150), ("F2", 3150)):
        with pytest.raises(Blocked, match="budget"):
            l.reserve(lane, lane, wall + 1, 2, {"x": ["a"]})
        a = l.reserve(lane, lane, wall, 2, {"x": ["a"]})
        l.begin(a)
        l.receipt(a, "v1")
        l.admit(a, 2, 5, 6)
        for devices, remaining in ((1, 6), (2, 0), (2, 4)):
            with pytest.raises(Blocked):
                l.admit(a, devices, 5, remaining)
        with pytest.raises(Blocked):
            l.settle(a, "latest", 1, False)
        l.settle(a, "v1", wall * 2, False)
    assert l.db.execute("SELECT sum(charge) FROM attempts").fetchone() == (14400,)
    with pytest.raises(Blocked, match="budget"):
        l.reserve("retry", "F2", 1, 1, {"x": ["a"]})


def test_interruption_checksum_and_resume(tmp_path):
    path = tmp_path / "state"
    l = Ledger(path)
    a = l.reserve("r", "cpu", 100, 0, {"E": ["a", "b"], "F": ["a"]})
    l.begin(a)
    l.receipt(a, "cpu")
    with pytest.raises(Blocked):
        l.checkpoint(a, "E", ["a"], {})
    l.checkpoint(a, "E", ["a", "b"], {"pred": [1, 2]})
    p = subprocess.run([sys.executable, "-c", """
import os, sqlite3, sys
c=sqlite3.connect(sys.argv[1])
c.execute("INSERT INTO checkpoints VALUES(1,'F',x'01','invalid')")
os._exit(17)
""", str(path)])
    assert p.returncode == 17
    with pytest.raises(Blocked):
        l.settle(a, "cpu", 1, True)
    l.settle(a, "cpu", 1, False)
    db = Ledger(path)
    assert list(db.recovered("r")) == ["E"]
    with pytest.raises(Blocked, match="overlapping"):
        db.reserve("r", "cpu", 10, 0, {"E": ["b", "c"]})
    db.reserve("r", "cpu", 10, 0, {"F": ["a"]})
    db.db.execute("UPDATE checkpoints SET payload=x'00'")
    with pytest.raises(Blocked, match="corrupt"):
        db.recovered("r")


def test_deadline_and_lane_isolation(tmp_path):
    l = Ledger(tmp_path / "state")
    g = l.reserve("gpu", "timing", 100, 2, {"x": ["a"]})
    l.begin(g)
    l.receipt(g, None)
    a = l.reserve("r", "cpu", 5, 0, {"E": ["a"]})
    l.begin(a)
    l.receipt(a, "cpu")
    with pytest.raises(Blocked, match="unresolved"):
        l.reserve("other", "F1", 1, 1, {"y": ["b"]})
    l.db.execute("UPDATE attempts SET started=started-10 WHERE id=?", (a,))
    with pytest.raises(Blocked, match="deadline"):
        l.checkpoint(a, "E", ["a"], {})
    with pytest.raises(Blocked):
        l.admit(a, 0, 1, 100)


def test_gpu_collection_release_and_hold(tmp_path):
    l = Ledger(tmp_path / "state")
    r = l.reserve("g", "F1", 100, 2, {"x": ["a"]})
    l.release(r)
    with pytest.raises(Blocked):
        l.release(r)
    assert l.db.execute("SELECT status,charge FROM attempts WHERE id=?", (r,)).fetchone() == ("STOPPED", 0)
    a = l.reserve("g", "F1", 100, 2, {"x": ["a"], "y": ["a"]})
    l.begin(a)
    with pytest.raises(Blocked):
        l.release(a)
    l.receipt(a, "v1")
    l.db.execute("UPDATE attempts SET started=started-3600 WHERE id=?", (a,))
    l.checkpoint(a, "x", ["a"], {})
    with pytest.raises(Blocked):
        l.hold(a, "other", "OVERRUN")
    l.hold(a, "v1", "HALTED")
    with pytest.raises(Blocked):
        l.settle(a, "v1", 1, False)
    with pytest.raises(Blocked, match="unresolved"):
        l.reserve("h", "F2", 1, 1, {"z": ["b"]})
    with pytest.raises(Blocked, match="reopen"):
        l.reopen(a, "v1")
    l.db.execute("UPDATE attempts SET status='OVERRUN' WHERE id=?", (a,))
    with pytest.raises(Blocked, match="reopen"):
        l.reopen(a, "other")
    l.reopen(a, "v1")
    l.settle(a, "v1", 200, False)
    assert l.db.execute("SELECT status,charge FROM attempts WHERE id=?", (a,)).fetchone() == ("STOPPED", 200)


def test_abandon_only_halted_without_checkpoints(tmp_path):
    l = Ledger(tmp_path / "state")
    a = l.reserve("g", "F2", 100, 2, {"x": ["a"]})
    l.begin(a)
    l.receipt(a, "v1")
    with pytest.raises(Blocked, match="abandon"):
        l.abandon(a, "v1")
    l.hold(a, "v1", "HALTED")
    with pytest.raises(Blocked, match="abandon"):
        l.abandon(a, "other")
    l.abandon(a, "v1")
    assert l.db.execute("SELECT status,charge FROM attempts WHERE id=?", (a,)).fetchone() == ("STOPPED", 200)
    assert not l.db.execute("SELECT 1 FROM units WHERE attempt=?", (a,)).fetchone()
    b = l.reserve("h", "F1", 100, 2, {"x": ["a"]})
    l.begin(b)
    l.receipt(b, "v2")
    l.checkpoint(b, "x", ["a"], {})
    l.hold(b, "v2", "HALTED")
    with pytest.raises(Blocked, match="abandon"):
        l.abandon(b, "v2")
    l.db.execute("DELETE FROM checkpoints WHERE attempt=?", (b,))
    l.abandon(b, "v2")
    c = l.reserve("u", "F2", 50, 2, {"y": ["a"]})
    l.begin(c)
    l.receipt(c, None)
    with pytest.raises(Blocked, match="abandon"):
        l.abandon(c, "v3")
    l.abandon(c, None)
    assert l.db.execute("SELECT status,charge FROM attempts WHERE id=?", (c,)).fetchone() == ("STOPPED", 100)
