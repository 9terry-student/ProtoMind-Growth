"""Validate WDG-01a without executing or editing its archived experiment."""
import hashlib
import hmac
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile

from wdg01a.boundary import LANES
from wdg01a.common import check, digest, encode
from wdg01a.sandbox import run_role
from wdg01a.validation import compare, inspect

ROOT = Path("wdg01a")
BASE = "374dfaba9385448d93839b694869df664943c04c"


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def archived_run(reference):
    root = Path(reference["local_archive"])
    private = read(root / "private/bundle.json")
    key = (root / "private/key").read_bytes()
    journal = read(root / "evidence/journal_export.json")
    results = read(root / "evidence/development_results.json")
    observations = read(root / "evidence/observations.json")
    check(reference["world_seal"] == private["seal"] == digest(private["material"]), "public/private seal")
    check(reference["journal_head"] == journal["head"] == results["journal_head"], "journal head")
    with sqlite3.connect((root / "predictions.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        check(db.execute("PRAGMA integrity_check").fetchone() == ("ok",), "archive SQLite")
        raw = db.execute("SELECT seq,previous,sha,body FROM journal ORDER BY seq").fetchall()
    previous = "0" * 64
    seals, attempts, authenticated = {}, set(), set()
    check(len(raw) == len(journal["events"]), "SQLite / journal count")
    for (seq, prior, claimed, body), expected in zip(raw, journal["events"]):
        event = json.loads(body)
        check(prior == previous and digest([seq, prior, event]) == claimed and
              {"seq": seq, "sha": claimed, **event} == expected, "journal chain")
        previous = claimed
        payload = event["payload"]
        if event["kind"] == "LOCK":
            lock = payload["lock"]
            check(digest(lock) == payload["lock_sha256"] and
                  lock["prediction"]["origin"] == "EXTERNAL_RESEARCH_AGENT" and
                  lock["prediction"]["observations_sha256"] == digest(observations), "sealed provenance")
            seals[payload["lock_sha256"]] = lock["fixed_at"]
        elif event["kind"] == "STARTED":
            check(seals[payload["lock_sha256"]] <= event["time"], "evaluation before seal")
            attempts.add((payload["lock_sha256"], payload["attempt"]))
        elif event["kind"] == "RESULT":
            receipt = payload["detail"]
            result = receipt["result"]
            check((result["lock_sha256"], result["attempt"]) in attempts and
                  result["world_seal"] == private["seal"] and
                  hmac.compare_digest(receipt["mac"], hmac.digest(key, encode(result), "sha256").hex()),
                  "bad result identity or MAC")
            authenticated.add(digest(result))
    check(previous == journal["head"], "archive anchor")
    check(authenticated == {digest(value) for value in results["results"].values()}, "result completeness")
    return root, private, results, observations


def audit():
    repro = read(ROOT / "evidence/development_reproduction.json")
    before = archived_run(repro["runs"][0])
    replay = archived_run(repro["runs"][1])
    evidence = ROOT / "evidence/development"
    for name, expected in repro["first_run_evidence_sha256"].items():
        path = evidence / name
        committed = subprocess.check_output(["git", "show", f"{BASE}:{path.as_posix()}"])
        check(sha(path.read_bytes()) == sha(committed) == expected, f"Git/evidence SHA {name}")
        check(read(path) == read(before[0] / "evidence" / name), f"archived {name}")
    worlds = before[1]["material"]["worlds"]
    computed = {name: inspect(world) for name, world in worlds.items()}
    structural = {v["structural_sha256"] for v in computed.values()}
    check(len(worlds) == 8 and len(structural) == 5, "structural grouping")
    check(compare(worlds["split"], worlds["split_seed"]) == "DUPLICATE_DYNAMICS_AND_SENSOR", "seed duplicate")
    check(compare(worlds["split"], worlds["sensor_swap"]) == "LATENT_AND_SENSOR_EQUIVALENT_FOR_SUITE", "sensor equivalence")
    def scientific(rows):
        return {name: (value["results"], value["verdicts"]) for name, value in rows["results"].items()}
    check(before[3] == replay[3] and scientific(before[2]) == scientific(replay[2]), "archive replay differs")
    check(before[2]["core"] == "NOT_IMPLEMENTED" and before[2]["independent_confirmation_units"] == 0,
          "misattributed discovery")
    check(all(row["verdict"] == "FALSIFIED" for name, rival in (("E", "instant_toggle"),
          ("F", "both_toggle_both_channels")) for row in [before[2]["results"][name]["verdicts"][rival]]),
          "negative results absent")
    old_boundary = read(evidence / "isolation.json")
    rejected = [entry["channel"] for entry in old_boundary["rejected"]]
    check(len(rejected) == 10 and set(LANES) <= set(rejected) and
          all(old_boundary["probe"]["absent"].values()), "prior ingress or isolation proof")
    with tempfile.TemporaryDirectory(prefix="wdg-audit-probe-") as directory:
        canary = Path(directory) / "canary"
        canary.write_text("sealed canary")
        mounts = {Path(__file__).with_name("boundary_probe.py"): "/wdg/main.py", canary: "/wdg/canary"}
        restricted = [run_role(mounts, {}) for _ in ("generator", "learner")]
        check(all(not any(result["visible"].values()) and not result["wrote_host_canary"] and
                  result["interfaces"] == ["lo"] for result in restricted), "restricted mount control failed")
        check(restricted[0]["mount_ns"] != restricted[1]["mount_ns"] and
              restricted[0]["pid_ns"] != restricted[1]["pid_ns"] and
              canary.read_text() == "sealed canary", "namespace or canary")
        try:
            run_role({**mounts, canary.with_name("absent"): "/vault/key"}, {})
        except FileNotFoundError:
            fail_closed = True
        else:
            raise ValueError("failed mount proceeded")
    return {"verdict": "WDG01A_EVIDENCE_VERIFIED", "baseline_commit": BASE,
            "files": repro["first_run_evidence_sha256"], "worlds": len(worlds),
            "dependency_structures": len(structural), "authenticated_archive_runs": 2,
            "wrong_route_rejections": rejected, "failed_mount_closed": fail_closed,
            "read_only_canary_controls": restricted, "initial_failed_runs": repro["initial_failed_runs"],
            "separate_process_evidence": old_boundary["probe"],
            "limitations": ["trusted host and mounted runtime", "explicit routes only",
                            "no independent Core scientific discovery"]}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
