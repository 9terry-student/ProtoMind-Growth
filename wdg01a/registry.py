"""Development prediction registry, held by the independent custodian."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hmac
import json
import re
import secrets
import sqlite3

from .boundary import LANES, bit
from .common import check, digest, encode

RULE = "FALSIFIED_IF_ANY_HELDOUT_FINAL_OBSERVATION_DIFFERS"
HEX = re.compile(r"[0-9a-f]{64}")
ZERO = "0" * 64
FIELDS = {"theory_id", "revision", "previous_lock", "origin", "initial_knowledge",
          "internal_trace", "observations_sha256", "predictions", "scope", "interventions",
          "falsifier", "decision_rule", "budget", "world_seal", "evaluator_sha256", "ingress_audit",
          "challenge_commitments"}


def event_time():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def validate(plan):
    check(set(plan) == FIELDS, "incomplete prediction contract")
    check(plan["origin"] in {"EXTERNAL_RESEARCH_AGENT", "HUMAN_SPECIFIED_PRIOR"},
          "Core attribution unavailable without trusted runtime attestation")
    check(plan["internal_trace"] is None, "external prediction may not claim a Core trace")
    check(plan["initial_knowledge"] in {"COLD_START", "ACCUMULATED_KNOWLEDGE",
                                        "EXTERNALLY_INITIALIZED", "NO_CORE_EXECUTION"}, "initial knowledge")
    check(all(type(plan[k]) is str and plan[k].strip() for k in ("theory_id", "scope", "falsifier")),
          "missing theory, scope or falsifier")
    check(type(plan["revision"]) is int and plan["revision"] >= 1, "invalid revision")
    check(type(plan["budget"]) is int and 1 <= plan["budget"] <= 128, "invalid intervention budget")
    check(all(isinstance(plan[k], str) and HEX.fullmatch(plan[k])
              for k in ("observations_sha256", "world_seal", "evaluator_sha256")), "invalid binding")
    check(set(plan["ingress_audit"]) == set(LANES) and
          plan["ingress_audit"]["data"] == "TYPED_PUBLIC_ONLY" and
          all(plan["ingress_audit"][k] == "DISABLED" for k in LANES if k != "data"), "failed ingress audit")
    cases = plan["interventions"]
    check(type(cases) is list and bool(cases) and all(type(c) is str and c for c in cases)
          and len(cases) == len(set(cases)), "invalid intervention cases")
    commitments = plan["challenge_commitments"]
    check(type(commitments) is dict and set(commitments) == set(cases)
          and all(isinstance(value, str) and HEX.fullmatch(value) for value in commitments.values())
          and len(set(commitments.values())) == len(cases), "invalid challenge commitments")
    forecasts = plan["predictions"]
    check(isinstance(forecasts, dict) and len(forecasts) >= 2, "competing predictions required")
    check(all(rival and isinstance(cells, dict) and set(cells) == set(cases) and
              all(type(value) is list and 1 <= len(value) <= 2 and all(map(bit, value))
                  for value in cells.values()) for rival, cells in forecasts.items()), "invalid forecasts")
    check(len({digest(value) for value in forecasts.values()}) == len(forecasts),
          "rivals require distinct predictions")
    check(plan["decision_rule"] == RULE, "unknown decision rule")


class Registry:
    def __init__(self, path, receipt_key):
        self.path = path
        self.receipt_key = receipt_key
        with self.transaction() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS journal (
                    seq INTEGER PRIMARY KEY, previous TEXT NOT NULL, sha TEXT UNIQUE NOT NULL,
                    body BLOB NOT NULL
                );
                CREATE TRIGGER IF NOT EXISTS no_updates BEFORE UPDATE ON journal
                    BEGIN SELECT RAISE(ABORT, 'sealed journal'); END;
                CREATE TRIGGER IF NOT EXISTS no_deletes BEFORE DELETE ON journal
                    BEGIN SELECT RAISE(ABORT, 'sealed journal'); END;
            """)

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path, isolation_level=None)
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        finally:
            db.close()

    def _verified(self, db):
        check(db.execute("PRAGMA quick_check").fetchone() == ("ok",), "corrupt registry")
        history = []
        previous = ZERO
        for seq, parent, sha, body in db.execute("SELECT * FROM journal ORDER BY seq"):
            event = json.loads(body)
            check(seq == len(history) + 1 and parent == previous and encode(event) == body
                  and digest([seq, parent, event]) == sha, "journal chain mismatch")
            history.append({"seq": seq, "sha": sha, **event})
            previous = sha
        return history

    def history(self, expected_head=None):
        with self.transaction() as db:
            history = self._verified(db)
        if expected_head is not None:
            check(history and history[-1]["sha"] == expected_head, "external journal anchor mismatch")
        return history

    def _append(self, db, history, kind, payload):
        seq = len(history) + 1
        previous = history[-1]["sha"] if history else ZERO
        body = {"kind": kind, "time": event_time(), "payload": payload}
        sha = digest([seq, previous, body])
        db.execute("INSERT INTO journal VALUES (?, ?, ?, ?)", (seq, previous, sha, encode(body)))
        return body

    def lock(self, plan, transcripts):
        validate(plan)
        check(plan["observations_sha256"] == digest(transcripts), "actual transcript mismatch")
        with self.transaction() as db:
            history = self._verified(db)
            previous = [row["payload"] for row in history if row["kind"] == "LOCK"
                        and row["payload"]["lock"]["prediction"]["theory_id"] == plan["theory_id"]]
            check(plan["revision"] == len(previous) + 1, "theory revision already sealed or skipped")
            prior_seal = previous[-1]["lock_sha256"] if previous else None
            check(plan["previous_lock"] == prior_seal, "revision predecessor mismatch")
            used = {case for row in previous for case in row["lock"]["prediction"]["interventions"]}
            check(used.isdisjoint(plan["interventions"]), "revision requires fresh opaque case IDs")
            if previous:
                check(previous[-1]["lock"]["prediction"]["world_seal"] == plan["world_seal"],
                      "revision must use the original blind evaluation bundle")
            used_challenges = {challenge for row in previous for challenge in
                               row["lock"]["prediction"]["challenge_commitments"].values()}
            check(used_challenges.isdisjoint(plan["challenge_commitments"].values()),
                  "revision reuses an earlier held-out challenge")
            lock = {"fixed_at": event_time(), "prediction": plan}
            sealed = {"lock": lock, "lock_sha256": digest(lock)}
            self._append(db, history, "LOCK", sealed)
            return sealed

    def begin(self, sealed_sha):
        with self.transaction() as db:
            history = self._verified(db)
            locks = [e["payload"] for e in history if e["kind"] == "LOCK"
                     and e["payload"]["lock_sha256"] == sealed_sha]
            check(len(locks) == 1, "unknown prediction lock")
            lifecycle = [e for e in history if e["kind"] != "LOCK"
                         and e["payload"]["lock_sha256"] == sealed_sha]
            check(not lifecycle or lifecycle[-1]["kind"] in {"ABANDONED", "FAILED"},
                  "open or completed evaluation attempt")
            attempt = secrets.token_hex(16)
            self._append(db, history, "STARTED", {"lock_sha256": sealed_sha, "attempt": attempt})
            return {"operation": "score", **locks[0],
                    "world_seal": locks[0]["lock"]["prediction"]["world_seal"], "attempt": attempt}

    def _end(self, request, kind, detail):
        payload = {k: request[k] for k in ("lock_sha256", "attempt")}
        with self.transaction() as db:
            history = self._verified(db)
            lifecycle = [row for row in history if row["kind"] != "LOCK"
                         and row["payload"]["lock_sha256"] == request["lock_sha256"]]
            check(lifecycle and lifecycle[-1]["kind"] == "STARTED"
                  and lifecycle[-1]["payload"] == payload, "attempt is stale or closed")
            self._append(db, history, kind, {**payload, "detail": detail})

    def abandon(self, request, reason):
        self._end(request, "ABANDONED", reason)

    def failure(self, request, detail):
        self._end(request, "FAILED", detail)

    def accept(self, request, receipt):
        result = receipt["result"]
        claimed = receipt["mac"]
        expect = hmac.digest(self.receipt_key, encode(result), "sha256").hex()
        check(isinstance(claimed, str) and hmac.compare_digest(expect, claimed),
              "receipt authentication failed")
        # Take the expected binding from the stored seal. Never trust a caller-supplied binding.
        history = self.history()
        locks = [row["payload"]["lock"] for row in history if row["kind"] == "LOCK"
                 and row["payload"]["lock_sha256"] == request["lock_sha256"]]
        check(len(locks) == 1, "unregistered prediction")
        plan = locks[0]["prediction"]
        for key, expected in {"lock_sha256": request["lock_sha256"], "attempt": request["attempt"],
                              "world_seal": plan["world_seal"],
                              "evaluator_sha256": plan["evaluator_sha256"]}.items():
            check(result.get(key) == expected, f"receipt {key} mismatch")
        self._end(request, "RESULT", receipt)
        return result
