"""Single-host pilot ledger; per PREREG 부록 A it is also the only ledger for this host's Kaggle sessions."""
import hashlib
import json
import sqlite3
import time
from contextlib import contextmanager


LIMITS = {"timing": 1800, "F1": 6300, "F2": 6300}
CPU_LIMIT = 3600


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Blocked(RuntimeError):
    pass


class Ledger:
    def __init__(self, path):
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS attempts(
          id INTEGER PRIMARY KEY, run TEXT, lane TEXT, seconds INTEGER, devices INTEGER,
          started REAL, status TEXT, charge INTEGER, receipt TEXT);
        CREATE TABLE IF NOT EXISTS units(
          run TEXT, arm TEXT, item TEXT, attempt INTEGER, PRIMARY KEY(run,arm,item));
        CREATE TABLE IF NOT EXISTS checkpoints(
          attempt INTEGER, arm TEXT, payload BLOB, sha TEXT, PRIMARY KEY(attempt,arm));
        CREATE TABLE IF NOT EXISTS holds(attempt INTEGER, status TEXT, at REAL);
        """)

    @contextmanager
    def write(self):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            yield

    def reserve(self, run, lane, seconds, devices, units):
        if (type(seconds) != int or seconds <= 0 or type(devices) != int or
                (devices != 0 if lane == "cpu" else lane not in LIMITS or devices not in (1, 2))):
            raise Blocked("invalid reservation")
        with self.write():
            used = {k: v for k, v in self.db.execute(
                "SELECT lane,sum(charge) FROM attempts GROUP BY lane")}
            if self.db.execute("SELECT 1 FROM attempts WHERE status NOT IN ('COMPLETE','STOPPED') "
                               "AND (lane='cpu')=?", (lane == "cpu",)).fetchone():
                raise Blocked("unresolved reservation")
            charge = seconds * max(devices, 1)
            cap = CPU_LIMIT if lane == "cpu" else LIMITS[lane]
            if used.get(lane, 0) + charge > cap or (
                    devices and sum(used.get(k, 0) for k in LIMITS) + charge > 14400):
                raise Blocked("budget")
            if not units or not all(units.values()):
                raise Blocked("empty scope")
            a = self.db.execute("INSERT INTO attempts VALUES(NULL,?,?,?,?,?,'RESERVED',?,NULL)",
                                (run, lane, seconds, devices, time.time(), charge)).lastrowid
            try:
                self.db.executemany("INSERT INTO units VALUES(?,?,?,?)",
                                    ((run, arm, i, a) for arm, ids in units.items() for i in ids))
            except sqlite3.IntegrityError as e:
                raise Blocked("overlapping work") from e
            return a

    def begin(self, a):
        with self.write():
            if self.db.execute("UPDATE attempts SET status='SUBMITTING' WHERE id=? AND status='RESERVED'",
                               (a,)).rowcount != 1:
                raise Blocked("already attempted")

    def receipt(self, a, ref):
        with self.write():
            state = "RUNNING" if ref else "UNKNOWN"
            if self.db.execute("UPDATE attempts SET status=?,receipt=? WHERE id=? AND status='SUBMITTING'",
                               (state, ref, a)).rowcount != 1:
                raise Blocked("invalid receipt")

    def admit(self, a, devices, needed, remaining):
        seconds, n, start, status = self.db.execute(
            "SELECT seconds,devices,started,status FROM attempts WHERE id=?", (a,)).fetchone()
        if not (status == "RUNNING" and devices == n and 0 < needed <= remaining
                and needed <= start + seconds - time.time()):
            raise Blocked("deadline, devices or state")

    def items(self, a, arm):
        return [r[0] for r in self.db.execute(
            "SELECT item FROM units WHERE attempt=? AND arm=? ORDER BY rowid", (a, arm))]

    def verify(self, a, arm):
        row = self.db.execute("SELECT payload,sha FROM checkpoints WHERE attempt=? AND arm=?", (a, arm)).fetchone()
        if not row or digest(row[0]) != row[1]:
            raise Blocked("missing or corrupt checkpoint")
        result = json.loads(row[0])
        if result["attempt"] != a or result["arm"] != arm or result["ids"] != self.items(a, arm):
            raise Blocked("scope mismatch")
        return result

    def checkpoint(self, a, arm, ids, result):
        """CPU checkpoints must land before the reservation deadline; GPU results are collected after the
        provider session ends, so their time bound is the in-kernel elapsed checked by the collector."""
        data = encode(dict(attempt=a, arm=arm, ids=ids, result=result))
        with self.write():
            if not ids or not self.db.execute(
                    "SELECT 1 FROM attempts WHERE id=? AND status='RUNNING' AND (lane!='cpu' OR started+seconds>=?)",
                    (a, time.time())).fetchone():
                raise Blocked("no running reservation or past deadline")
            self.db.execute("INSERT INTO checkpoints VALUES(?,?,?,?)", (a, arm, data, digest(data)))
            self.verify(a, arm)

    def release(self, a):
        """Withdraw a reservation that was never submitted."""
        with self.write():
            if self.db.execute("UPDATE attempts SET status='STOPPED',charge=0 WHERE id=? AND status='RESERVED'",
                               (a,)).rowcount != 1:
                raise Blocked("only an unsubmitted reservation can be released")
            self.db.execute("DELETE FROM units WHERE attempt=?", (a,))

    def hold(self, a, ref, status):
        """Leave a submitted reservation unsettled; any held attempt blocks later GPU reservations."""
        if status not in ("OVERRUN", "HALTED"):
            raise Blocked("invalid hold")
        with self.write():
            if self.db.execute("UPDATE attempts SET status=? WHERE id=? AND status='RUNNING' AND receipt=?",
                               (status, a, ref)).rowcount != 1:
                raise Blocked("invalid hold")
            self.db.execute("INSERT INTO holds VALUES(?,?,?)", (a, status, time.time()))

    def held(self, a, status):
        """Whether the attempt was ever put on this hold; survives reopen."""
        return self.db.execute("SELECT 1 FROM holds WHERE attempt=? AND status=?", (a, status)).fetchone() is not None

    def reopen(self, a, ref):
        """OVERRUN -> RUNNING once provider evidence shows the session ended within its reservation;
        the caller must then settle at the full reservation."""
        with self.write():
            if self.db.execute("UPDATE attempts SET status='RUNNING' WHERE id=? AND status='OVERRUN' AND receipt=?",
                               (a, ref)).rowcount != 1:
                raise Blocked("invalid reopen")

    def abandon(self, a, ref):
        """HALTED (receipt ref) or UNKNOWN (no receipt) -> STOPPED at the full reserved charge; nothing accepted."""
        with self.write():
            if self.db.execute("SELECT 1 FROM checkpoints WHERE attempt=?", (a,)).fetchone() or self.db.execute(
                    "UPDATE attempts SET status='STOPPED' WHERE id=? AND receipt IS ? AND ((status='HALTED' AND "
                    "receipt IS NOT NULL) OR (status='UNKNOWN' AND receipt IS NULL))", (a, ref)).rowcount != 1:
                raise Blocked("invalid abandon")
            self.db.execute("DELETE FROM units WHERE attempt=?", (a,))

    def recovered(self, run):
        return {arm: self.verify(a, arm) for a, arm in self.db.execute(
            "SELECT c.attempt,c.arm FROM checkpoints c JOIN attempts t ON c.attempt=t.id WHERE t.run=?",
            (run,))}

    def settle(self, a, ref, charged, complete):
        with self.write():
            status, receipt, budget = self.db.execute(
                "SELECT status,receipt,charge FROM attempts WHERE id=?", (a,)).fetchone()
            if (status != "RUNNING" or not ref or receipt != ref or type(charged) != int
                    or not 0 < charged <= budget):
                raise Blocked("unverified settlement")
            for arm, in self.db.execute("SELECT DISTINCT arm FROM units WHERE attempt=?", (a,)):
                if complete or self.db.execute("SELECT 1 FROM checkpoints WHERE attempt=? AND arm=?",
                                               (a, arm)).fetchone():
                    self.verify(a, arm)
                else:
                    self.db.execute("DELETE FROM units WHERE attempt=? AND arm=?", (a, arm))
            self.db.execute("UPDATE attempts SET status=?,charge=? WHERE id=?",
                            ("COMPLETE" if complete else "STOPPED", charged, a))
