from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess

import pytest

import collector as c
import run

NOW = datetime(2026, 11, 22, 0, 10, tzinfo=timezone.utc)
SETTINGS = c.json_object((Path(__file__).parent / run.SETTINGS).read_bytes())
E0 = "antigravity_official_e0"
CPU = "codex_continuous_cpu"


def state(value, timestamp, freshness="FRESH"):
    return {"status": value, "integrity": "VERIFIED", "freshness": freshness,
            "source_updated_utc": timestamp, "collected_utc": c.at(NOW), "sources": []}


def streams():
    return {sid: state("UNVERIFIED", c.at(NOW)) for sid in SETTINGS["streams"]} | {
        CPU: state("RUNNING_REPORTED", "2026-11-22T00:05:00+00:00"),
        E0: state("SCIENTIFIC_HOLD", "2026-11-19T08:25:57+00:00", "HISTORICAL_HOLD"),
    }


def test_seven_status_files_bound_by_parent_and_id():
    source = SETTINGS["streams"][E0]
    wrong = [{"id": f"decoy-{i}", "name": "STATUS.md", "parents": [f"other-{i}"],
              "modifiedTime": "2026-11-22T00:09:00Z"} for i in range(6)]
    official = {"id": source["drive_status_id"], "name": "STATUS.md", "parents": [source["drive_folder_id"]],
                "modifiedTime": "2026-11-19T08:26:54Z"}
    assert c.bound_drive([*wrong, official], source)["drive_status_id"] is official
    with pytest.raises(ValueError):
        c.bound_drive([*wrong, official | {"parents": ["other"]}], source)
    with pytest.raises(ValueError):
        c.bound_drive(wrong, source)


def test_hold_and_cpu_running_coexist():
    data, idx = run.prepare(SETTINGS, streams(), [], NOW, None, [], [])
    assert idx["streams"][CPU]["status"] == "RUNNING_REPORTED"
    assert idx["streams"][E0]["status"] == "SCIENTIFIC_HOLD"
    human = data[run.LATEST].decode()
    assert "2026-11-19T08:25:57" in human and "2026-11-22T00:05:00" in human


def test_stale_cpu_mirror_and_same_clock_conflict():
    local = ({"status": "RUNNING"}, {}, NOW, 165)
    stale = ({"status": "WAIT_RESOURCE"}, {}, NOW - timedelta(days=2), 164)
    assert c.reconcile_cpu(local, stale)[:2] == (local, "STALE")
    conflict = ({"status": "WAIT_RESOURCE"}, {}, NOW, 165)
    assert c.reconcile_cpu(local, conflict)[:2] == (local, "CONFLICT")


def test_running_without_heartbeat_is_reported(tmp_path):
    assert c.cpu_process(tmp_path, {"status": "RUNNING"}, NOW, NOW, SETTINGS, True)[:2] == (
        "RUNNING_REPORTED", "UNOBSERVED")


@pytest.mark.parametrize("bad", ["2026-11-22", "2026-11-22T00:00:00", "not-a-clock", "2099-01-01T00:00:00Z"])
def test_invalid_timestamps_fail_closed(bad):
    with pytest.raises(ValueError):
        c.stamp(bad, NOW)


@pytest.mark.parametrize("bad", [b'{"schema":', b'{"a":1,"a":2}', b'{"x":NaN}', b'{"x":1e999}', b'[{}]'])
def test_bad_json_fails_closed(bad):
    with pytest.raises(ValueError):
        c.json_object(bad)


def test_published_timestamp_does_not_regress(monkeypatch, tmp_path):
    sid = "p18_core"
    default = SETTINGS["streams"][sid]["branch"]
    def adapter(_g, _b, _sha, *_args):
        return state("COMPLETED", c.at(NOW - timedelta(days=1))), []
    monkeypatch.setitem(c.ADAPTERS, sid, adapter)
    old = state("COMPLETED", c.at(NOW)) | {"validity": "FROZEN_CONFIRMATION"}
    result, _ = c.collect(FakeSource(), {default: "a"*40}, SETTINGS, tmp_path, tmp_path, NOW, {sid: old})
    assert result[sid]["source_updated_utc"] == c.at(NOW)
    assert result[sid]["freshness"] == "UNVERIFIED"
    assert result[sid]["validity"] == "FROZEN_CONFIRMATION"


class FakeSource:
    def bind(self, _branch, sha):
        return sha


def test_followup_head_and_safe_fallback(monkeypatch, tmp_path):
    sid = "p18_core"
    original = SETTINGS["streams"][sid]["branch"]
    new = "research/ag-p18-core-v9"
    def adapter(_git, branch, sha, *_args):
        if sha == "b"*40:
            raise ValueError("new branch does not have a confirmation report")
        return state("COMPLETED", c.at(NOW)) | {
            "verified_commit": sha, "git_branch": branch, "validity": "FROZEN_CONFIRMATION",
        }, []
    monkeypatch.setitem(c.ADAPTERS, sid, adapter)
    def collect(heads, old):
        return c.collect(FakeSource(), heads, SETTINGS, tmp_path, tmp_path, NOW, old)[0]
    pending = collect({original: "a"*40, new: "b"*40}, {})
    assert pending[sid]["verified_commit"] == "a"*40
    assert pending[sid]["freshness"] == "UNVERIFIED_NEWER_CANDIDATE"
    finished = collect({original: "a"*40, new: "c"*40}, pending)
    assert finished[sid]["verified_commit"] == "c"*40
    assert finished[sid]["git_branch"] == new
    moved = collect({original: "a"*40, new: "d"*40}, finished)
    assert moved[sid]["verified_commit"] == "d"*40


def test_drive_outage_preserves_scientific_evidence(tmp_path):
    source = streams()
    p18 = "p18_core"
    old_evidence = c.outcome(assessment="SUPPORTED", basis="FROZEN_CONFIRMATION",
                             group="frozen-repeat", key="one", metrics={}, tags=["relation"], sources=[])
    old_evidence["stream_id"] = p18
    before, prior = run.prepare(SETTINGS, source, [old_evidence], NOW, None, [], [])
    source[p18] |= {"integrity": "UNVERIFIED", "freshness": "UNVERIFIED"}
    newer, after = run.prepare(SETTINGS, source, [], NOW, prior, [old_evidence], [])
    assert newer[run.LEDGER] == before[run.LEDGER]
    assert after["current_evidence_ids"] == prior["current_evidence_ids"]
    with pytest.raises(ValueError):
        run.publish_drive(tmp_path / "unmounted", newer)
    assert not (tmp_path / "unmounted").exists()


def test_metadata_projection_excludes_answers_seeds_and_memory():
    cycle = "cc-" + "a"*12
    record = {"cycle_id": cycle, "assessment": "SUPPORTED", "protocol_fingerprint": "a"*64,
              "hypothesis_id": "T-1", "controls_passed": True,
              "comparison": {k: 1 for k in ("treatment_mean","control_mean","delta","wins","ties","losses")},
              "summary": "SECRET_RULE_SENTINEL", "dev_seeds": ["PRIVATE_SEED"], "memory": {"answer": "HIDDEN_ANSWER"}}
    data = run.json_bytes(record)
    row = c.cpu_evidence({"cycle_id": cycle, "assessment": "SUPPORTED", "research_topic": "C"},
                         {"assessment": "SUPPORTED", "record_sha256": c.sha(data)}, lambda _: data,
                         {"label": "raw", "url": "https://example.invalid/record"})
    row["stream_id"] = CPU
    files, _ = run.prepare(SETTINGS, streams(), [row], NOW, None, [], [])
    assert all(word not in b"".join(files.values()) for word in (
        b"SECRET_RULE_SENTINEL", b"PRIVATE_SEED", b"HIDDEN_ANSWER"))
    assert row["basis"] == "DEV"


def test_repeat_skips_history_evidence_and_drive_upload(tmp_path):
    source = streams()
    files, idx = run.prepare(SETTINGS, source, [], NOW, None, [], [])
    source[CPU]["collected_utc"] = c.at(NOW + timedelta(seconds=3))
    assert run.prepare(SETTINGS, source, [], NOW, idx, [], []) is None
    receipt = run.publish_drive(tmp_path, files)
    assert run.publish_drive(tmp_path, files) == receipt
    assert sorted(p.name for p in (tmp_path / "ProjectResearchStatus").iterdir()) == sorted(run.OUTPUT)


class LocalGit(c.Git):
    def __init__(self, folder):
        self.root = folder


def test_git_readback_and_repeat_no_duplicate(tmp_path):
    remote = tmp_path / "remote"
    checkout = tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    branch = SETTINGS["publication_branch"]
    subprocess.run(["git", "init", "-q", "-b", branch, str(checkout)], check=True)
    git = LocalGit(checkout)
    git.run("config", "user.name", "fixture")
    git.run("config", "user.email", "fixture@example.invalid")
    (checkout / "README.md").write_text("navigation", encoding="utf-8")
    git.run("add", "README.md")
    git.run("commit", "-qm", "add navigation")
    git.run("remote", "add", "origin", str(remote))
    git.run("push", "origin", branch)
    files, _ = run.prepare(SETTINGS, streams(), [], NOW, None, [], [])
    initial = git.heads()
    a = run.publish_git(git, initial, SETTINGS, files)
    b = run.publish_git(git, git.heads(), SETTINGS, files)
    assert a == b and a["all_sha256_verified"]
    assert git.blob(a["verified_commit"], "README.md") == b"navigation"
    assert not (checkout / run.INDEX).exists()
    with pytest.raises(ValueError, match="head moved"):
        run.publish_git(git, initial, SETTINGS, files)


def test_writer_lock_is_exclusive(tmp_path):
    path = tmp_path / "writer.lock"
    with run.writer(path):
        with pytest.raises(OSError):
            with run.writer(path):
                pytest.fail("two instances acquired the lock")
    with run.writer(path):
        assert path.is_file()


def test_drive_bad_hash_rejected(tmp_path):
    files, idx = run.prepare(SETTINGS, streams(), [], NOW, None, [], [])
    run.save_generation(tmp_path, files, idx)
    target = tmp_path / "snapshots" / idx["snapshot_id"] / run.LATEST
    target.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="manifest"):
        run.current(tmp_path)


def test_exact_or_windows_hash_only():
    raw = b"content\n"
    assert c.checkout_hash(raw, c.sha(raw), "test.json") == "GIT_BYTES"
    assert c.checkout_hash(raw, c.sha(b"content\r\n"), "test.py") == "WINDOWS_CRLF"
    with pytest.raises(ValueError):
        c.checkout_hash(raw, c.sha(b"tampered\n"), "test.py")
