"""Read-only source adapters. Source data is never executed or exported verbatim."""
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path, PurePosixPath
import re
import sqlite3
import subprocess
from zipfile import ZipFile

UTC = timezone.utc
SHA = re.compile(r"[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{40}")
CYCLE = re.compile(r"cc-[0-9a-f]{12}")
LABEL = re.compile(r"[A-Za-z0-9_.-]{1,120}")
BRANCH = re.compile(r"[A-Za-z0-9_./-]+")
ARCHIVE = re.compile(r"continuous-cpu-r(\d{6,})-[0-9a-f]{16}\.zip")
ASSESSMENTS = {"SUPPORTED", "PARTIALLY_SUPPORTED", "FALSIFIED", "INCONCLUSIVE"}
CPU_STATES = {
    "RUNNING", "CYCLE_COMPLETED", "COMPLETE", "WAIT_RESET", "WAIT_RESOURCE", "STOPPED",
    "UNKNOWN_OUTCOME", "INTEGRITY_FAILURE", "TECHNICAL_FAILURE_LIMIT", "ENVIRONMENT_MISMATCH",
    "CODEX_QUOTA", "TRANSIENT_FAILURE", "ORDINARY_USAGE_DENIED", "PAID_GATE_BLOCKED",
    "FORBIDDEN_OPERATION", "ALREADY_RUNNING",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checkout_hash(raw, declared, path):
    if sha(raw) == declared:
        return "GIT_BYTES"
    # Published Windows freezes sometimes hashed CRLF working-copy text.
    require(path.endswith((".py", ".json")) and b"\r" not in raw
            and sha(raw.replace(b"\n", b"\r\n")) == declared, "frozen content digest mismatch")
    return "WINDOWS_CRLF"


def digest(value):
    return sha(canonical(value).encode())


def json_object(data):
    def reject_duplicate(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate JSON key")
        return result

    def reject_constant(_value):
        raise ValueError("nonfinite JSON constant")

    output = json.loads(data, object_pairs_hook=reject_duplicate, parse_constant=reject_constant,
                        parse_float=lambda raw: safe_num(float(raw)))
    require(isinstance(output, dict), "expected a JSON object")
    return output


def stamp(value, now=None):
    require(isinstance(value, str) and "T" in value, "invalid timestamp")
    dt = datetime.fromisoformat(value)
    require(dt.utcoffset() is not None, "timestamp missing UTC offset")
    result = dt.astimezone(UTC)
    require(now is None or result <= now + timedelta(minutes=2), "timestamp is in the future")
    return result


def at(dt):
    return dt.astimezone(UTC).isoformat(timespec="microseconds")


def clean_path(value):
    p = PurePosixPath(value)
    require(not p.is_absolute() and p.as_posix() == value and ".." not in p.parts
            and "\\" not in value and ":" not in value, "invalid evidence path")
    return value


def safe_num(value):
    require(type(value) in (int, float) and math.isfinite(value), "invalid numeric evidence")
    return value


def uint(value):
    require(type(value) is int and value >= 0, "invalid count")
    return value


def bound_drive(items, source):
    """Bind provider metadata by exact ID and parent, independently of ordering and title."""
    roles = {"drive_status_id": "STATUS.md" if source.get("drive_role") else "STATUS.json",
             "drive_memory_id": "MEMORY_LATEST.json"}
    matched = {}
    for field, filename in roles.items():
        if field not in source:
            continue
        hits = [item for item in items if item["id"] == source[field]]
        require(len(hits) == 1, f"missing or duplicate {field}")
        item = hits[0]
        require(item.get("name") == filename and source["drive_folder_id"] in item.get("parents", []),
                f"Drive ID/parent mismatch: {field}")
        matched[field] = item
    return matched


class Git:
    def __init__(self, root, repository):
        self.root = root
        self.web = f"https://github.com/{repository}"
        require(self.run("remote", "get-url", "origin").decode().strip().removesuffix(".git") == self.web,
                "Git origin fetch URL mismatch")
        require(self.run("remote", "get-url", "--push", "origin").decode().strip().removesuffix(".git") == self.web,
                "Git origin push URL mismatch")

    def run(self, *args, data=None, timeout=45):
        process = subprocess.run(["git", "-C", str(self.root), *args], input=data, capture_output=True,
                                 timeout=timeout, check=False)
        if process.returncode:
            raise ValueError(f"Git {args[0]} exit {process.returncode}")
        return process.stdout

    def heads(self):
        refs = {}
        for line in self.run("ls-remote", "--heads", "origin").decode().splitlines():
            commit, ref = line.split("\t")
            require(COMMIT.fullmatch(commit) and ref.startswith("refs/heads/"), "invalid remote head response")
            refs[ref.removeprefix("refs/heads/")] = commit
        return refs

    def bind(self, branch, commit):
        require(BRANCH.fullmatch(branch) and COMMIT.fullmatch(commit), "invalid source ref")
        try:
            self.run("cat-file", "-e", f"{commit}^{{commit}}")
        except ValueError:
            self.run("fetch", "--quiet", "--no-tags", "--depth=1", "--filter=blob:none",
                     "origin", f"refs/heads/{branch}", timeout=120)
            require(self.run("rev-parse", "FETCH_HEAD").decode().strip() == commit, "source head changed during fetch")
        return commit

    def blob(self, commit, name):
        require(COMMIT.fullmatch(commit), "invalid commit")
        return self.run("show", f"{commit}:{clean_path(name)}", timeout=90)

    def time(self, commit, name=None):
        # Use an evidence timestamp if one exists in the schema. This fallback is explicitly a Git publication clock.
        return self.run("show", "-s", "--format=%cI", commit).decode().strip()

    def paths(self, commit):
        return self.run("ls-tree", "-r", "--name-only", commit).decode().splitlines()

    def link(self, commit, path):
        return f"{self.web}/blob/{commit}/{clean_path(path)}"


def artifact(git, commit, path, raw, label):
    return {"label": label, "url": git.link(commit, path), "sha256": sha(raw)}


def drive_reference(source, field, label):
    return {"label": label, "url": f"https://drive.google.com/open?id={source[field]}"}


def provenance(branch, commit, source):
    return {
        "source_id": source["source_id"], "git_branch": branch, "verified_commit": commit,
        "drive_ids": {k: v for k, v in source.items() if k.startswith("drive_") and k.endswith("_id")},
    }


def report_mirror(drive, source, filename, raw):
    folder = drive.parent / "ProtoMind-Archive" / clean_path(source["drive_archive_docs_path"])
    try:
        path = folder / PurePosixPath(filename).name
        mirror = path.read_bytes()
        same = mirror.replace(b"\r\n", b"\n") == raw.replace(b"\r\n", b"\n")
        return {"status": "MATCHED" if same else "CONFLICT",
                "mount_updated_utc": at(datetime.fromtimestamp(path.stat().st_mtime, UTC)),
                "sha256": sha(mirror)}
    except OSError:
        return {"status": "UNVERIFIED"}


def outcome(*, assessment, basis, group, key, metrics, tags, sources):
    # All scalar values come from explicitly selected schema fields. No raw prompt,
    # seeds, rules, memory, world payloads, model state or counterexample examples leave this boundary.
    require(assessment in ASSESSMENTS | {"CONTRACT_ONLY", "TECHNICAL_INVALID"}, "invalid verdict")
    require(basis in {"DEV", "FROZEN_CONFIRMATION", "CONTRACT_ONLY"}, "invalid evidence basis")
    require(all(LABEL.fullmatch(s) for s in (group, key, *metrics, *tags)), "unsafe evidence identifier")
    for value in metrics.values():
        if type(value) is not bool:
            safe_num(value)
    return {
        "id": f"{group}:{key}", "evaluation_group": group, "assessment": assessment, "basis": basis,
        "metrics": metrics, "tags": tags, "sources": sources,
        "independence": "CONTRASTS_SHARE_GROUP; INDEPENDENT_REPLICATION_NOT_INFERRED",
        "scope": {"DEV": "DEVELOPMENT_ENVIRONMENTS_ONLY",
                  "FROZEN_CONFIRMATION": "PUBLISHED_PREREGISTERED_ENVIRONMENTS_ONLY",
                  "CONTRACT_ONLY": "DESIGN_WITHOUT_FROZEN_OUTCOME"}[basis],
    }


def ledger_rows(rows):
    expected = "0" * 64
    completed = []
    failures = []
    for index, r in enumerate(rows, 1):
        require(set(r) == {"seq", "kind", "payload", "previous", "hash"}, "invalid ledger row")
        require(r["seq"] == index and r["previous"] == expected, "ledger ordering/hash chain mismatch")
        # SQLite stores the canonical JSON string. JSONL exports the object.
        payload = r["payload"]
        require(r["hash"] == digest([index, r["kind"], canonical(payload), expected]), "ledger digest mismatch")
        expected = r["hash"]
        if r["kind"] in ("CYCLE_COMPLETED", "TECHNICAL_FAILURE"):
            require(CYCLE.fullmatch(payload["cycle_id"]), "invalid cycle ID")
            if r["kind"] == "CYCLE_COMPLETED":
                require(SHA.fullmatch(payload["record_sha256"]), "invalid cycle record digest")
                completed.append(payload)
            else:
                failures.append(payload)
    require(len({row["cycle_id"] for row in completed + failures}) == len(completed) + len(failures),
            "duplicate terminal cycle in ledger")
    return expected, completed, failures


def local_ledger(root):
    path = root / "registry/events.sqlite"
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=4) as c:
        c.execute("PRAGMA query_only=ON")
        rows = [dict(seq=seq, kind=kind, payload=json_object(payload), previous=prev, hash=hash_)
                for seq, kind, payload, prev, hash_ in c.execute(
                    "SELECT seq,kind,payload,previous,hash FROM events ORDER BY seq")]
    return ledger_rows(rows)


def checked_cpu_pair(status, memory, now):
    require(status["schema"] == "pm_continuous_cpu_status_v1"
            and memory["schema"] == "pm_continuous_cpu_memory_v1", "wrong CPU schema")
    require(status["authority_id"] == "PM-USER-20261116-CONTINUOUS-AUTONOMOUS"
            and status["official_e0_hold_preserved"] is True, "CPU authority binding mismatch")
    require(status["status"] in CPU_STATES, "unknown CPU state")
    source_time = stamp(status["updated_at"], now)
    memory_time = stamp(memory["updated_at"], now)
    entries = memory["completed_cycles"]
    revision = uint(memory["revision"])
    require(revision == uint(status["memory_revision"]) == uint(status["completed_cycles"]) == len(entries),
            "torn status/memory update")
    require(memory_time <= source_time, "CPU memory is newer than its status")
    for entry in entries:
        require(CYCLE.fullmatch(entry["cycle_id"]) and entry["assessment"] in ASSESSMENTS
                and stamp(entry["completed_at"], now) <= memory_time, "invalid completed CPU entry")
    if entries:
        require(status["last_hypothesis_id"] == entries[-1]["hypothesis_id"]
                and status["last_assessment"] == entries[-1]["assessment"], "CPU summary diverges from memory")
    cycle = status.get("current_cycle")
    if cycle is not None:
        require(isinstance(cycle, str) and CYCLE.fullmatch(re.split(r"[/\\]", cycle)[-1]), "invalid pending CPU cycle")
    return source_time, revision


def reconcile_cpu(local, mirror):
    if local is None:
        return mirror, "DRIVE_ONLY", "로컬 상태를 검증할 수 없음"
    if mirror is None:
        return local, "UNVERIFIED", "Drive 사본을 검증할 수 없음"
    ls, lm, lt, lr = local
    ds, dm, dt, dr = mirror
    if lt == dt and (ls != ds or lm != dm):
        return local, "CONFLICT", "같은 시각의 로컬과 Drive 상태가 다름"
    if dt > lt or dr > lr:
        return local, "CONFLICT", "Drive 상태가 로컬보다 앞서며 일관된 원장을 확인해야 함"
    if dt < lt or dr < lr:
        return local, "STALE", "Drive 사본이 로컬보다 오래됨"
    return local, "MATCHED", None


def cpu_process(root, status, source_time, now, settings, local):
    state = status["status"]
    if not local:
        return ("RUNNING_REPORTED" if state == "RUNNING" else state), "UNOBSERVED", "로컬 프로세스 확인 불가"
    if state != "RUNNING":
        return state, "NO_RUNNING_ASSERTION", None
    try:
        heartbeat = json_object((root / "state/HEARTBEAT.json").read_bytes())
        beat = stamp(heartbeat["updated_at"], now)
        owner, worker = uint(status["pid"]), uint(heartbeat["pid"])
        require(owner and worker and heartbeat["status"] == "RUNNING" and beat >= source_time
                and now - beat <= timedelta(seconds=settings["heartbeat_max_age_seconds"]),
                "no current worker heartbeat")
        script = (
            f"$a=Get-CimInstance Win32_Process -Filter 'ProcessId={owner}';"
            f"$b=Get-CimInstance Win32_Process -Filter 'ProcessId={worker}';"
            "if($a -and $b){[pscustomobject]@{parent=[int]$b.ParentProcessId;"
            "command=$a.CommandLine;born=$a.CreationDate.ToUniversalTime().ToString('o')}|ConvertTo-Json -Compress}"
        )
        details = json_object(subprocess.check_output(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script], timeout=8
        ))
        require(details["parent"] == owner and "pm_autonomous.codex_orchestrator" in details["command"]
                and stamp(details["born"], now) <= source_time, "orchestrator/worker identity mismatch")
        return state, "PID_AND_HEARTBEAT_VERIFIED", None
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError):
        return "RUNNING_REPORTED", "UNOBSERVED", "현재 PID·Heartbeat 조합을 검증하지 못함"


TOPICS = {
    "A": ["question", "knowledge"], "B": ["composition", "relation"], "C": ["intervention", "validation"],
    "D": ["representation"], "E": ["retention", "revision"], "F": ["relation", "representation"],
    "G": ["revision", "validation"], "legacy_covariance_scorer": ["validation"],
}
WAIT_REASONS = {
    "UNKNOWN_OUTCOME": "실행기가 완료 여부를 검증하지 못함",
    "WAIT_RESOURCE": "기존 실행기의 자원 기준 충족을 기다림",
    "WAIT_RESET": "기존 실행기의 공급자 한도 리셋을 기다림",
    "STOPPED": "실행기가 중지 상태를 보고함",
    "INTEGRITY_FAILURE": "실행기가 무결성 실패를 보고함",
    "TECHNICAL_FAILURE_LIMIT": "실행기가 기술 재시도 한도 도달을 보고함",
}


def cpu_evidence(summary, ledger, read_record, source):
    cycle = summary["cycle_id"]
    row = read_record(cycle)
    require(sha(row) == ledger["record_sha256"], "CPU record digest mismatch")
    detail = json_object(row)
    require(detail["cycle_id"] == cycle and detail["assessment"] == ledger["assessment"] == summary["assessment"],
            "CPU record verdict mismatch")
    topic = summary.get("research_topic", "legacy_covariance_scorer")
    require(topic in TOPICS, "unrecognized CPU topic")
    fingerprint = detail["protocol_fingerprint"]
    require(SHA.fullmatch(fingerprint), "invalid CPU protocol fingerprint")
    verdict = detail["assessment"]
    controls = detail["controls_passed"]
    require(type(controls) is bool, "untyped CPU controls")
    # Nonvalidated placeholder numbers are omitted.
    metrics = {"controls_passed": controls}
    if controls and verdict != "INCONCLUSIVE":
        comp = detail["comparison"]
        for key in ("treatment_mean", "control_mean", "delta", "wins", "ties", "losses"):
            metrics[key] = safe_num(comp[key])
    hypothesis = detail["hypothesis_id"]
    require(LABEL.fullmatch(hypothesis), "invalid hypothesis identifier")
    item = outcome(assessment=verdict, basis="DEV", group=f"cpu-{fingerprint}", key=cycle,
                   metrics=metrics, tags=TOPICS[topic], sources=[source])
    return item | {"cycle_id": cycle, "hypothesis_id": hypothesis, "topic": topic,
                   "record_sha256": ledger["record_sha256"]}


def cpu_archive(git, commit):
    names = [(int(m[1]), path) for path in git.paths(commit) if (m := ARCHIVE.fullmatch(path))]
    require(bool(names), "CPU Git archive missing")
    revision, path = max(names)
    raw = git.blob(commit, path)
    with ZipFile(BytesIO(raw)) as zip_:
        def get(name):
            require(zip_.getinfo(name).file_size <= 24_000_000, "CPU archive member too large")
            return zip_.read(name)
        manifest = json_object(get("MANIFEST.json"))
        require(manifest["schema"] == "pm_continuous_cpu_archive_v1" and manifest["memory_revision"] == revision,
                "CPU archive manifest mismatch")
        rows = [json_object(line) for line in get("events_snapshot.jsonl").splitlines()]
        tip, completed, failures = ledger_rows(rows)
        require(tip == manifest["ledger_tip"] and len(completed) == revision, "CPU Git archive ledger mismatch")
        by_cycle = {e["cycle_id"]: e for e in completed + failures}
        for e in manifest["cycles"]:
            require(by_cycle[e["cycle_id"]] == e, "CPU archive cycle binding mismatch")
            if "record_sha256" in e:
                require(sha(get(f"cycles/{e['cycle_id']}/EXPERIMENT_RECORD.json")) == e["record_sha256"],
                        "CPU archived record SHA mismatch")
        memory = json_object(get("MEMORY_LATEST.json"))
    return revision, artifact(git, commit, path, raw, "Git CPU 전체 해시 원장 및 최근 원시 기록"), (tip, completed, failures), memory


def collect_cpu(git, branch, commit, source, runtime, drive, now, settings):
    root = runtime / "continuous_cpu"
    ar_revision, archive_source, archived, archive_mem = cpu_archive(git, commit)
    drive_root = drive / clean_path(source["drive_path"])
    observations = []
    for folder, spell in ((root, ("state/STATUS.json", "memory/LATEST.json")),
                          (drive_root, ("STATUS.json", "MEMORY_LATEST.json"))):
        try:
            status, memory = [json_object((folder / name).read_bytes()) for name in spell]
            observed, revision = checked_cpu_pair(status, memory, now)
            observations.append((status, memory, observed, revision))
        except (ValueError, OSError, KeyError, TypeError):
            observations.append(None)
    local, mirror = observations
    chosen, copy_state, copy_reason = reconcile_cpu(local, mirror)
    require(chosen is not None, "neither bound CPU status source is verifiable")
    status, memory, observed, revision = chosen
    scope_reason = None
    if local is not None:
        current = local_ledger(root)
        require(len(current[1]) == revision and ar_revision <= revision, "CPU revisions disagree with ledger")
    else:
        require(revision == ar_revision and memory == archive_mem, "Drive CPU memory lacks matching archived revision")
        current = archived
        scope_reason = "로컬 기록을 읽을 수 없어 이전 검증 증거만 유지"
    require(current[1][:ar_revision] == archived[1], "CPU archived and local ledger prefixes differ")
    require([e["cycle_id"] for e in current[1]] == [e["cycle_id"] for e in memory["completed_cycles"]],
            "CPU memory order differs from ledger")
    by_id = {e["cycle_id"]: e for e in current[1]}
    sources = [archive_source, drive_reference(source, "drive_status_id", "Drive CPU 상태"),
               drive_reference(source, "drive_memory_id", "Drive CPU 메모리")]
    evidence = []
    if local is not None:
        for entry in memory["completed_cycles"]:
            evidence.append(cpu_evidence(entry, by_id[entry["cycle_id"]],
                            lambda c: (root / "cycles" / c / "EXPERIMENT_RECORD.json").read_bytes(), archive_source))
    counts = Counter(e.get("research_topic", "legacy_covariance_scorer") for e in memory["completed_cycles"])
    out = {name: counts[name] for name in TOPICS}
    gap = max(0, revision - settings["baseline"]["revision"])
    since = Counter(e.get("research_topic", "legacy_covariance_scorer")
                    for e in memory["completed_cycles"][settings["baseline"]["revision"]:])
    reported, process, process_reason = cpu_process(root, status, observed, now, settings, local is not None)
    freshness = "FRESH" if now - observed <= timedelta(seconds=settings["running_max_age_seconds"]) else "STALE"
    if copy_state == "CONFLICT":
        freshness = "CONFLICT"
    pending = status.get("current_cycle")
    return provenance(branch, commit, source) | {
        "status": reported, "reported_status": status["status"], "process_observation": process,
        "source_updated_utc": at(observed), "source_status_sha256": digest(status), "revision": revision,
        "cycle": re.split(r"[/\\]", pending)[-1] if pending else None,
        "last_independent_verification": "LOCAL_LEDGER_AND_GIT_ARCHIVE_HASHES" if local is not None else "GIT_ARCHIVE_HASHES",
        "integrity": "VERIFIED" if copy_state != "CONFLICT" else "CONFLICT",
        "freshness": freshness, "drive_consistency": copy_state, "validity": "DEV",
        "reason": copy_reason or process_reason or scope_reason or
                  ("저장 상태가 신선도 기준을 넘음" if freshness == "STALE" else
                   WAIT_REASONS.get(status["status"])),
        "quota_reset_utc": at(stamp(status["auto_resume"]["reset_at_utc"])) if status.get("auto_resume") else None,
        "process_gate": status["status"] if status["status"] != "RUNNING" else None,
        "completed_assessment_counts": dict(Counter(e["assessment"] for e in current[1])),
        "technical_failures": len(current[2]), "published_revision": ar_revision,
        "topic_counts": out, "since_baseline": {"total": gap, "counts": {k: since[k] for k in TOPICS}},
        "sources": sources,
    }, evidence


def collect_e0(git, branch, commit, source, runtime, drive, now, _settings):
    path = source["status_path"]
    raw = git.blob(commit, path)
    git_status = json_object(raw)
    require(git_status["git_branch"] == branch and git_status["agent_id"] == "antigravity"
            and git_status["hypothesis_id"] == "H-P18-E0-DIAGNOSTIC-QUESTION-CAUSAL-REUSE-V1"
            and "ag-1acbffce20092ea8" in git_status["cycle_path"], "E0 source binding failed")
    stamp(git_status["updated_at"], now)
    local_state = "UNOBSERVED"
    conflict = False
    try:
        local = json_object((runtime / "state/STATUS.json").read_bytes())
        stamp(local["updated_at"], now)
        conflict = local != git_status
        local_state = "MATCHED" if not conflict else "CONFLICT"
    except (ValueError, OSError, KeyError, TypeError):
        pass
    historical = "UNAVAILABLE"
    try:
        mirror = (drive / clean_path(source["drive_path"])).read_text(encoding="utf-8-sig")
        if "SCIENTIFIC_HOLD" in mirror and "ag-1acbffce20092ea8" in mirror:
            historical = "MATCHED_HISTORICAL"
    except (ValueError, OSError):
        pass
    state = git_status["status"]
    require(state in CPU_STATES | {"SCIENTIFIC_HOLD", "WAIT_PROTOCOL", "AWAITING_AGENT_TURN"}, "unknown E0 state")
    return provenance(branch, commit, source) | {
        "status": "RUNNING_REPORTED" if state == "RUNNING" else state, "reported_status": state,
        "process_observation": "UNOBSERVED", "revision": uint(git_status["completed_cycles"]),
        "cycle": "ag-1acbffce20092ea8", "source_updated_utc": at(stamp(git_status["updated_at"])),
        "source_status_sha256": digest(git_status),
        "last_independent_verification": f"GIT_SNAPSHOT_HASH; LOCAL_{local_state}; DRIVE_{historical}",
        "integrity": "CONFLICT" if conflict else "VERIFIED_SNAPSHOT",
        "freshness": "CONFLICT" if conflict else "HISTORICAL_HOLD",
        "validity": "HOLD_NO_E0_CONFIRMATION" if state == "SCIENTIFIC_HOLD" else "UNVERIFIED",
        "reason": "로컬 E0와 Git 스냅샷 충돌" if conflict else
                  "공식 E0는 기존 측정 계약이 Core 생성 질문과 독립 검증을 계측하지 못해 보류",
        "sources": [artifact(git, commit, path, raw, "공식 E0 상태"),
                    drive_reference(source, "drive_status_id", "과거 Drive E0 보류 문서")],
    }, []


def collect_p18(git, branch, commit, source, _runtime, drive, now, _settings):
    version = int(re.fullmatch(source["branch_pattern"], branch)[1])
    folder = f"p18_v{version}/artifacts"
    prefix = f"pm_p18_v{version}_confirmation_"
    names = {
        "freeze": f"{folder}/CONFIRMATION_FREEZE_V{version}.json",
        "result": f"{folder}/CONFIRMATION_RESULT_V{version}.json",
        "ipc": f"{folder}/SUBPROCESS_IPC_AUDIT_V{version}.json",
        "report": f"docs/P18_V{version}_SELF_INQUIRY_REPORT_KO.md",
    }
    f, r, ipc, report = [git.blob(commit, name) for name in names.values()]
    freeze, result, audit = map(json_object, (f, r, ipc))
    require(freeze["schema"] == prefix + "freeze_v1" and result["schema"] == prefix + "result_v1",
            "P18 confirmation schema does not match the registered release")
    binding = freeze["freeze_manifest_sha256"]
    require(SHA.fullmatch(binding) and binding == result["freeze_manifest_sha256"]
            and binding.encode() in report, "P18 freeze/result/report binding mismatch")
    require(freeze["code_sha256"] == result["code_sha256"] and bool(freeze["code_sha256"]),
            "P18 frozen code manifest mismatch")
    code_modes = Counter(checkout_hash(git.blob(commit, path), expected, path)
                         for path, expected in freeze["code_sha256"].items())
    require(all(audit[k] is True and result["subprocess_ipc_audit"][k] is True
                for k in ("all_bit_exact", "all_isolated", "all_oracle_wire_rejected")),
            "P18 IPC audit mismatch")
    executed = stamp(result["executed_utc"], now)
    require(stamp(freeze["created_utc"], now) <= executed, "P18 run predates freeze")
    stats = result["main_64_worlds"]["statistics"]
    ret = result["continuity_v7_strict_retention_metric"]
    null = result["null_300_worlds"]
    adv = result["adversarial_null_120_worlds"]
    gates = result["gates"]
    passed = uint(result["gates_passed_count"])
    total = uint(result["gates_total_count"])
    require(len(gates) == total and all(type(x) is bool for x in gates.values())
            and passed == sum(gates.values()) and set(gates) == set(freeze["preregistered_gates"]),
            "P18 gate summary mismatch")
    references = [artifact(git, commit, name, raw, label) for name, raw, label in zip(
        names.values(), (f, r, ipc, report), ("P18 동결 매니페스트", "P18 원시 집계", "P18 독립 IPC 감사", "P18 보고서"),
        strict=True,
    )]
    if version == source["drive_version"]:
        references.append(drive_reference(source, "drive_report_id", "Drive P18 보고서"))
    group = f"p18-{binding}"
    evidence = [outcome(
        assessment="SUPPORTED" if passed == total else "PARTIALLY_SUPPORTED",
        basis="FROZEN_CONFIRMATION", group=group, key="retention-inquiry-reuse",
        metrics={
            "gates_passed": passed, "gates_total": total,
            "holm_passed": uint(stats["primary_passed_holm_count"]), "holm_total": uint(stats["n_primary_contrasts"]),
            "retention_evaluable_worlds": uint(ret["n_unaff_known"]),
            "functional_retention": safe_num(ret["p2_functional_retention_rate"]),
            "strict_retention": safe_num(ret["p2_unaffected_retention_rate_strict_v7"]),
            "unnecessary_revision": safe_num(ret["p2_unnecessary_revision_rate"]),
            "functional_damage": safe_num(ret["p2_functional_damage_rate"]),
            "standard_null_worlds": uint(null["n_null_worlds"]),
            "standard_null_any_fp": uint(null["worlds_with_any_false_positive"]),
            "standard_null_upper95": safe_num(null["clopper_pearson_one_sided_95_upper"]),
            "adversarial_null_worlds": uint(adv["n_total_worlds"]),
            "adversarial_null_any_fp": uint(adv["total_fp_worlds"]),
            "adversarial_null_upper95": safe_num(adv["clopper_pearson_one_sided_95_upper"]),
        }, tags=["question", "retention", "revision", "knowledge"], sources=references[:4],
    )]
    contract_name = "docs/P18_E2_REPRESENTATION_CONTRACT_KO.md"
    if contract_name in git.paths(commit):
        contract = git.blob(commit, contract_name)
        if b"CONTRACT_AND_DEV_ONLY_NOT_FROZEN_CONFIRMATION" in contract:
            contract_ref = artifact(git, commit, contract_name, contract, "P18 E2 표현 생성 계약")
            references.append(contract_ref)
            if version == source["drive_version"]:
                references.append(drive_reference(source, "drive_contract_id", "Drive E2 계약"))
            evidence.append(outcome(assessment="CONTRACT_ONLY", basis="CONTRACT_ONLY",
                                    group=f"p18-e2-{sha(contract)}", key="representation-contract",
                                    metrics={}, tags=["representation", "validation"], sources=[contract_ref]))
    if version == 8:
        ablation_name = f"{folder}/exp_b1_retention_stabilization.json"
        ablation = git.blob(commit, ablation_name)
        checkout_hash(ablation, freeze["phase_b1_ablation_sha256"], ablation_name)
        require(json_object(ablation)["schema"] == "pm_p18_v8_exp_b1_stabilization_v1",
                "P18 development ablation provenance mismatch")
        evidence.append(outcome(
            assessment="FALSIFIED", basis="DEV", group=f"p18-dev-{sha(ablation)}", key="margin-guard",
            metrics={}, tags=["revision", "retention"],
            sources=[artifact(git, commit, ablation_name, ablation, "P18 개발 마진 가드 반례"), references[3]],
        ))
    return provenance(branch, commit, source) | {
        "status": "COMPLETED" if passed == total else "COMPLETED_WITH_FAILED_GATES",
        "reported_status": "CONFIRMATION_FINISHED", "process_observation": "UNOBSERVED",
        "cycle": f"v{version}", "revision": version, "source_updated_utc": at(executed),
        "last_independent_verification": "FROZEN_CODE_AND_PUBLISHED_IPC_AUDIT_HASH_CHECK",
        "frozen_code_hash_modes": dict(code_modes),
        "drive_report_observation": report_mirror(drive, source, names["report"], report)
                                    if version == source["drive_version"] else {"status": "UNREGISTERED_VERSION"},
        "integrity": "VERIFIED", "freshness": "PUBLISHED_CONFIRMED",
        "validity": "FROZEN_CONFIRMATION", "reason": "프로세스 생존은 원격 게시물로 관측할 수 없음",
        "sources": references,
    }, evidence


def collect_track(git, branch, commit, source, _runtime, drive, now, _settings):
    version = int(re.fullmatch(source["branch_pattern"], branch)[1])
    v = f"v10{version}"
    freeze_path = f"docs/{v}_confirmation_freeze.json"
    ledger_path = f"docs/{v}_experiment_ledger.json"
    report_path = f"docs/TRACK_B_V0_10_{version}_REPORT_KO.md"
    f, l, report = [git.blob(commit, path) for path in (freeze_path, ledger_path, report_path)]
    freeze, ledger = map(json_object, (f, l))
    require(freeze["version"] == ledger["version"] and ledger["version"].startswith(f"v0.10.{version}-")
            and ledger["branch"] == branch and ledger["frozen_code_sha256"] == freeze["code_sha256"],
            "Track B freeze/ledger mismatch")
    freeze_mode = checkout_hash(f, ledger["freeze_sha256"], freeze_path)
    published = stamp(git.time(commit, ledger_path), now)
    require(stamp(freeze["utc"], now) <= published, "Track B commit predates freeze")
    references = [artifact(git, commit, path, raw, label) for path, raw, label in (
        (freeze_path, f, "Track B 동결 매니페스트"), (ledger_path, l, "Track B 실험 원장"),
        (report_path, report, "Track B 최종 보고서"),
    )]
    base_refs = references.copy()
    if version == source["drive_version"]:
        references.append(drive_reference(source, "drive_report_id", "Drive Track B 보고서"))
    validated = {}
    for study, data in ledger["confirmation_studies"].items():
        require(LABEL.fullmatch(study) and clean_path(data["directory"]).startswith(f"results/{v}_confirmation_"),
                "unregistered Track B study path")
        path = f"{data['directory']}/integrity.json"
        raw = git.blob(commit, path)
        audit = json_object(raw)
        require(data["verified"] is True and audit["verified"] is True and audit["confirmation"] is True
                and audit["environment_units"] == data["n_envs"] and audit["runs"] == data["runs"]
                and audit["code_sha256"] == freeze["code_sha256"]
                and audit["fit_hold_disjoint"] is True and audit["zero_self_transitions_verified"] is True,
                "Track B integrity receipt mismatch")
        entry = artifact(git, commit, path, raw, "Track B 독립 무결성 영수증")
        references.append(entry)
        validated[study] = data, entry
    require(set(validated) >= {"study_a_ctrl", "study_b_onpolicy", "study_d2"}, "Track B study coverage missing")
    a, aref = validated["study_a_ctrl"]
    b, bref = validated["study_b_onpolicy"]
    d2, dref = validated["study_d2"]
    verdicts = ledger["pre_registered_verdicts"]
    require(set(verdicts) == set(freeze["pre_registered_hypotheses"]), "Track B preregistered verdict coverage differs")

    def verdict(n, subcriterion=None):
        original = next(val["verdict"] for key, val in verdicts.items() if key.startswith(f"H{n}_"))
        if subcriterion and original.startswith("PARTIAL") and subcriterion in original:
            return subcriterion
        first = original.split()[0]
        first = "PARTIALLY_SUPPORTED" if first == "PARTIAL" else first
        require(first in ASSESSMENTS, "unrecognized Track B verdict")
        return first

    def item(key, study, data, ref, assessment, metrics, tags):
        return outcome(assessment=assessment, basis="FROZEN_CONFIRMATION",
                       group=f"trackb-{sha(f)}-{study}", key=key,
                       metrics={"environment_units": uint(data["n_envs"]), **metrics}, tags=tags,
                       sources=[*base_refs, ref])

    plans = a["study_c_planning"]["zs_112"]
    a1 = a["key_metrics"]["A1_blind_recent_fit"]
    evidence = [
        item("H1-context-recovery", "A", a, aref, verdict(1),
             {"old_regime_mse": a1["old_mse_144_mean"], "false_activation": a1["fa_old"],
              "false_deactivation": a1["fd_abc"]}, ["relation", "revision"]),
        item("H2-abc-noninferiority", "A", a, aref, verdict(2, "FALSIFIED"), {}, ["retention", "relation"]),
        item("H3-revisit-causal-control", "A", a, aref, verdict(3),
             {"revisit_zero_training": a["study_c_planning"]["old_zero_learn_128"]["always_on"],
              "revisit_removed_memory": a["causal_controls"]["A0_and_A1_old_remove_old_144"]},
             ["retention", "knowledge"]),
        item("H5-planning-gate", "A", a, aref, verdict(5),
             {"planning_zs_baseline": plans["always_on"], "planning_zs_nonplanning_gate": plans["apply_nonplan_gate"],
              "planning_zs_reachability": plans["reachability_fallback"]}, ["composition", "relation"]),
        item("H4-onpolicy-probe-direct", "B", b, bref, verdict(4, "INCONCLUSIVE"), {}, ["intervention", "validation"]),
        item("H6-experience-efficiency", "D2", d2, dref, verdict(6),
             {"zero_shot_delta": d2["key_metrics"]["paired_r_zs_ni"]["mean_diff"],
              "noninferiority_p": d2["key_metrics"]["paired_r_zs_ni"]["ni_perm_p"]}, ["composition"]),
    ]
    return provenance(branch, commit, source) | {
        "status": "COMPLETED_WITH_MIXED_VERDICTS", "reported_status": "CONFIRMATION_FINISHED",
        "process_observation": "UNOBSERVED", "cycle": f"v0.10.{version}", "revision": version,
        "source_updated_utc": at(published), "source_clock": "GIT_PUBLICATION",
        "last_independent_verification": "FROZEN_MANIFEST_AND_PUBLISHED_INTEGRITY_RECEIPTS",
        "freeze_hash_mode": freeze_mode,
        "drive_report_observation": report_mirror(drive, source, report_path, report)
                                    if version == source["drive_version"] else {"status": "UNREGISTERED_VERSION"},
        "integrity": "VERIFIED", "freshness": "PUBLISHED_CONFIRMED",
        "validity": "FROZEN_CONFIRMATION", "reason": "프로세스 생존은 원격 게시물로 관측할 수 없음",
        "sources": references,
    }, evidence


ADAPTERS = {
    "codex_continuous_cpu": collect_cpu, "antigravity_official_e0": collect_e0,
    "p18_core": collect_p18, "track_b_v010": collect_track,
}
SOURCE_ERRORS = (ValueError, OSError, KeyError, TypeError, IndexError, StopIteration,
                 sqlite3.Error, subprocess.SubprocessError)


def candidates(source, heads):
    branch = source["branch"]
    pattern = source.get("branch_pattern")
    if pattern is None:
        return [branch] if branch in heads else []
    minimum = int(re.fullmatch(pattern, branch)[1])
    versions = [(int(m[1]), ref) for ref in heads if (m := re.fullmatch(pattern, ref)) and int(m[1]) >= minimum]
    return [ref for _, ref in sorted(versions, reverse=True)]


def collect(git, heads, settings, runtime, drive, now, previous):
    streams, evidence = {}, []
    for stream, source in settings["streams"].items():
        failed_candidates = []
        eligible = candidates(source, heads)
        old = previous.get(stream)
        for branch in eligible:
            try:
                commit = git.bind(branch, heads[branch])
                result, items = ADAPTERS[stream](git, branch, commit, source, runtime, drive, now, settings)
                if old and old.get("source_updated_utc"):
                    require(stamp(result["source_updated_utc"]) >= stamp(old["source_updated_utc"]),
                            "source regressed relative to previously verified content")
                    if type(old.get("revision")) is int and type(result.get("revision")) is int:
                        require(result["revision"] >= old["revision"], "source revision regressed")
                    if (result["source_updated_utc"] == old["source_updated_utc"]
                            and old.get("source_status_sha256") and result.get("source_status_sha256")
                            and result["source_status_sha256"] != old["source_status_sha256"]):
                        result.update(integrity="CONFLICT", freshness="CONFLICT",
                                      reason="동일 원천 갱신 시각의 상태 내용이 바뀜")
                if failed_candidates:
                    result["latest_candidate"] = failed_candidates[0]
                    result["freshness"] = "UNVERIFIED_NEWER_CANDIDATE"
                    result["reason"] = "더 높은 버전의 후보가 있으나 동결 증거와 스키마를 검증하지 못함"
                for item in items:
                    item["stream_id"] = stream
                streams[stream] = result
                evidence.extend(items)
                break
            except SOURCE_ERRORS as error:
                failed_candidates.append({"branch": branch, "sha": heads[branch], "error_type": type(error).__name__})
        else:
            retained = old or provenance(source["branch"], None, source) | {"sources": []}
            streams[stream] = retained | {
                "status": "RUNNING_REPORTED" if retained.get("status") == "RUNNING" else retained.get("status", "UNVERIFIED"),
                "integrity": "UNVERIFIED", "freshness": "UNVERIFIED", "process_observation": "UNOBSERVED",
                "reason": "공식 원천을 확인할 수 없어 마지막 검증 기록을 표시" if old else "검증 가능한 공식 원천이 없음",
                "latest_candidate": failed_candidates[0] if failed_candidates else None,
            }
        streams[stream]["collected_utc"] = at(now)
    return streams, evidence
