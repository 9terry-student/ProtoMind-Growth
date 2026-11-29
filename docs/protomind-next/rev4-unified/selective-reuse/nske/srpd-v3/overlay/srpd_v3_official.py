"""OFFICIAL entry point. Kaggle CPU, fail closed through all gates."""
import argparse
import hashlib
import json
import os
import resource as os_resource
import shutil
import signal
import sys
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath

import srpd_kaggle_runner as V2
import srpd_runtime as RT
import srpd_v3_budget as B
import srpd_v3_execution as X
import srpd_v3_gate as G
from srpd_v3_inputs import Inventory, discover

APPROVAL = "SRPD_OFFICIAL_APPROVAL.json"
INHERITANCE = "QUALIFICATION_INHERITANCE_RECORD.json"
AUDIT = "SRPD_V3_INDEPENDENT_AUDIT.json"
RESULTS = "SRPD_OFFICIAL_RESULTS.zip"
PRIVATE = "SRPD_OFFICIAL_CHECKPOINT_KEYS.zip"


def eligible_paths(inv, approval_sha):
    approval = inv.pinned(APPROVAL, approval_sha)
    fields = G.pinned_json(approval, approval_sha)
    # Reject an invalid reveal before scanning larger input candidates.
    G.check_nonce(fields.get("root_nonce"))
    return dict(approval=approval, inheritance=inv.pinned(INHERITANCE, fields.get("qualification_inheritance_sha256")),
                audit=inv.pinned(AUDIT, fields.get("independent_audit_sha256")),
                qualify_approval=inv.pinned("SRPD_QUALIFY_APPROVAL.json", G.QAPP))


def counters(work):
    root = work / "ENV_ROOTS.json"
    nroot = 0 if not root.exists() else sum(map(len, json.loads(root.read_bytes())["body"]["roots"].values()))
    started = list((work / "envs").glob("*/STARTED_ENV.json"))
    complete = list((work / "envs").glob("*/VERIFIED_ENV.json"))
    issued = 0
    for journal in (work / "envs").glob("*/world_journal.jsonl"):
        with journal.open("rb") as f:
            for line in f:
                if line.endswith(b"\n") and b'"t": "issue"' in line:
                    issued += 1
    return dict(environment_roots_in_manifest=nroot, environments_started=len(started), environments_verified=len(complete),
                journaled_unique_probe_issues=issued, journaled_probe_transitions=5 * issued,
                unique_probe_slots_reserved=6144 * len(started), unique_transition_reservation=V2.planned_experience(len(started)),
                training=0, optimizer_steps=0, independent_confirmation_access=0)


def public_file(p):
    return p.is_file() and not p.is_symlink() and p.name != "ledger.key" and not p.name.endswith(".lock") and not p.name.startswith(".")


def archive(work, dest, private=False, allow=None, deadline=None):
    tmp = dest.with_suffix(".tmp")
    mode = zipfile.ZIP_STORED
    files = sorted(work.rglob("*"))
    try:
        with zipfile.ZipFile(tmp, "w", compression=mode, allowZip64=True) as z:
            if private:
                tmp.chmod(0o600)
            for p in files:
                G.require(deadline is None or time.monotonic() < deadline, "FINALIZATION_DEADLINE_HOLD")
                if allow is not None and p.relative_to(work).as_posix() not in allow:
                    continue
                if (p.name == "ledger.key" and p.is_file()) if private else public_file(p):
                    z.write(p, p.relative_to(work).as_posix())
        hasher = hashlib.sha256()
        with tmp.open("rb") as source:
            for chunk in iter(lambda: source.read(1 << 22), b""):
                G.require(deadline is None or time.monotonic() < deadline, "FINALIZATION_DEADLINE_HOLD")
                hasher.update(chunk)
        sha = hasher.hexdigest()
        os.replace(tmp, dest)
        RT.atomic_bytes(dest.with_suffix(dest.suffix + ".sha256"), f"{sha}  {dest.name}\n".encode())
        return sha
    finally:
        tmp.unlink(missing_ok=True)


def restore(work, results, keys, results_sha, keys_sha, binding):
    G.require(not any(work.iterdir()), "restore destination already has session state")
    G.require(V2.sha_file(results) == results_sha and V2.sha_file(keys) == keys_sha, "checkpoint bundle SHA mismatch")
    with zipfile.ZipFile(results) as z, zipfile.ZipFile(keys) as k:
        record = json.loads(z.read("RUN_RECORD.json"))
        G.require(record["binding"] == binding, "checkpoint approval, package, or runtime mismatch")
        used = set()
        for bundle, private in ((z, False), (k, True)):
            for entry in bundle.infolist():
                name = entry.filename
                p = PurePosixPath(name)
                G.require(not p.is_absolute() and not ({"..", "."} & set(p.parts)) and "\\" not in name
                          and name not in used and not entry.is_dir() and (p.name == "ledger.key") == private
                          and (not private or (len(p.parts) == 3 and p.parts[0] == "envs" and entry.file_size == 32)),
                          "checkpoint bundle member is unsafe or duplicate")
                used.add(name)
        G.require(sum(e.file_size for bundle in (z, k) for e in bundle.infolist()) < B.STORAGE_CAP // 2,
                  "checkpoint bundle exceeds restore storage budget")
        with tempfile.TemporaryDirectory(prefix=".srpd-v3-restore-", dir=work.parent) as t:
            temp = Path(t)
            z.extractall(temp)
            k.extractall(temp)
            for p in temp.rglob("ledger.key"):
                p.chmod(0o600)
            os.replace(temp, work)


def report_only(folder, rec):
    folder.mkdir(parents=True, exist_ok=True)
    X.atomic_json(folder / "RUN_RECORD.json", rec)
    archive(folder, folder.parent / RESULTS, allow={"RUN_RECORD.json", "RUNTIME_FINGERPRINT.json"})
    print(rec["status"], rec.get("reason", ""), flush=True)
    return 0 if rec["status"] == "VERIFIED_PACKAGE_AND_INPUTS" else 2


def main(args):
    setup_wall = time.monotonic()
    setup_cpu = process_cpu()
    evidence = Path(args.scratch)
    work = Path(args.work)
    evidence.mkdir(parents=True, exist_ok=True)
    rec = dict(stage=args.stage, runner_version=G.VERSION, started=time.time(),
               counters=dict(environment_roots_in_manifest=0, environments_started=0, environments_verified=0,
                             new_probes=0, training=0, optimizer_steps=0, independent_confirmation_access=0))
    try:
        manifest = G.verify_package(args.package_sha256)
        rec["package_sha256_of_files"] = manifest["package_sha256_of_files"]
        print("Package SHA verified", flush=True)
        if args.stage == "OFFICIAL":
            G.require(args.approval_sha256, "NOT_APPROVED: OFFICIAL approval SHA is unset")
        try:
            # The unchanged V2 isolated subprocess may write CPython bytecode.
            with tempfile.TemporaryDirectory(prefix="fp-", dir=evidence) as fpdir:
                dep = Path(fpdir) / "deps/golden"
                dep.mkdir(parents=True)
                shutil.copyfile(V2.PKG / "deps/golden/fingerprint.py", dep / "fingerprint.py")
                fp = RT.worker_fingerprint(fpdir)
            rec["worker_identity_sha256"] = fp["identity_sha256"]
            rec["runtime"] = "MATCH" if fp["identity_sha256"] == G.FP else "RUNTIME_MISMATCH_HOLD"
            X.atomic_json(evidence / "RUNTIME_FINGERPRINT.json", fp)
        except RT.FingerprintError:
            rec["runtime"] = "RUNTIME_MISMATCH_HOLD"
        print(rec["runtime"], flush=True)
        if args.stage == "OFFICIAL":
            G.require(rec["runtime"] == "MATCH", "RUNTIME_MISMATCH_HOLD")
        print("Discovering inputs", flush=True)
        inv = Inventory([Path(p) for p in args.roots], exclusions=(evidence, work))
        approval = None
        if args.stage == "OFFICIAL":
            approval = G.authorize(eligible_paths(inv, args.approval_sha256), args.approval_sha256, manifest,
                                   rec["worker_identity_sha256"])
        r41, body, input_report = discover(inv, evidence)
        r41_identity = X.file_identity(r41)
        G.require(V2.verify_input(r41, V2.R4_1_ZIP)["passed"] and X.file_identity(r41) == r41_identity,
                  "R41 changed during input validation")
        rec["inputs"] = input_report
        print("R41 verified | TAU 48/48 | Qualification 11/11", flush=True)
        if args.stage == "VERIFY":
            rec["status"] = "VERIFIED_PACKAGE_AND_INPUTS" if rec["runtime"] == "MATCH" else rec["runtime"]
            return report_only(evidence, rec)
        resource = B.plan(args.workers)
        rec["resource_plan"] = resource
        estimate = 2 * 64 * 100 * 2**20
        G.require(shutil.disk_usage(work.parent).free >= max(2 * 2**30, estimate - RT.tree_size(work)),
                  "RESOURCE_PLAN_HOLD: insufficient space for outputs and result archive")
        binding = dict(approval_sha256=args.approval_sha256, worker_identity_sha256=G.FP,
                       package_sha256_of_files=args.package_sha256, qualification_sha256=G.QFILE,
                       inheritance_sha256=approval["qualification_inheritance_sha256"],
                       independent_audit_sha256=approval["independent_audit_sha256"])
        nonce = approval.pop("root_nonce")
    except Exception as e:
        rec["reason"] = str(e)
        rec["status"] = ("RUNTIME_MISMATCH_HOLD" if rec["reason"] == "RUNTIME_MISMATCH_HOLD" else
                         "NOT_APPROVED" if rec["reason"].startswith("NOT_APPROVED") else "ENGINEERING_HOLD")
        # Keep the previous official archive and checkpoints intact after an early failure.
        return report_only(evidence, rec)

    work.mkdir(parents=True, exist_ok=True)
    try:
        with RT.exclusive(work.parent / ".supervisor.lock", "OFFICIAL supervisor"):
            setup = (process_cpu() - setup_cpu, time.monotonic() - setup_wall)
            return execute(args, work, evidence, rec, resource, binding, nonce, body, r41, r41_identity, setup)
    except (RT.LockBusy, G.Hold, OSError, ValueError, KeyError) as e:
        rec.update(status="ENGINEERING_HOLD", reason=str(e))
        return report_only(evidence, rec)


def process_cpu():
    children = os_resource.getrusage(os_resource.RUSAGE_CHILDREN)
    return time.process_time() + children.ru_utime + children.ru_stime


def execute(args, work, evidence, rec, resource, binding, nonce, body, r41, r41_identity, setup):
    if args.resume:
        results, keys, results_sha, keys_sha = args.resume
        restore(work, results, keys, results_sha, keys_sha, binding)
    n = resource["workers"]
    plan = dict(workers=n, shard_rule="linear_index % workers", binding=binding)
    plan_path = work / "SHARD_PLAN.json"
    G.require(not (work / "ENV_ROOTS.json").exists() or plan_path.is_file(),
              "root manifest exists without the frozen shard plan")
    RT.create_once(plan_path, G.json_bytes(plan))
    session = B.Session(work, binding, resource)
    session.cpu += setup[0]
    session.wall += setup[1]
    remaining = min(B.CPU_CAP - B.PACK_CPU - session.cpu, B.WALL_CAP - B.PACK_WALL - session.wall)
    G.require(remaining > 0, "cumulative budget exhausted")
    G.require((work / "ENV_ROOTS.json").exists() or not (work / "envs").exists(),
              "environment data without its root manifest")
    rec["binding"] = binding
    session.save()
    roots = X.official_roots(work / "ENV_ROOTS.json", binding, nonce, body)
    del nonce
    jobs = [(f, r) for f in V2.DESIGN["families"] for r in roots[f]]
    assigned = [[job for i, job in enumerate(jobs) if i % n == k] for k in range(n)]
    deadline = time.monotonic() + B.WALL_CAP - B.PACK_WALL - session.wall
    reason = None
    rc = 2
    try:
        def interrupt(sig, frame):
            raise KeyboardInterrupt

        previous = signal.signal(signal.SIGTERM, interrupt)
        try:
            for shard, subset in enumerate(assigned):
                def shard_worker():
                    os.sched_setaffinity(0, {resource["affinity"][shard]})
                    return X.run_shard(shard, subset, work, r41, r41_identity, binding["approval_sha256"], deadline)
                session.start(f"shard-{shard}", shard_worker)
            reason = session.wait(evidence)
            if not reason and any(x["rc"] != 0 for x in session.groups.values()):
                reason = "SHARD_FAILURE_OR_DEADLINE"
            if not reason:
                print("Checking complete environment evidence and running final aggregation", flush=True)
                session.start("analysis", lambda: X.analyse(jobs, work, binding["approval_sha256"]))
                reason = session.wait(evidence)
                if not reason and any(x["rc"] != 0 for x in session.groups.values()):
                    reason = "INTEGRITY_OR_ANALYSIS_HOLD"
            if not reason:
                rc = 0
        finally:
            signal.signal(signal.SIGTERM, previous)
    except KeyboardInterrupt:
        reason = "SESSION_INTERRUPTED"
    except Exception as e:
        reason = f"SUPERVISOR_ERROR: {type(e).__name__}: {e}"
    finally:
        session.stop_groups()
        session.sample(evidence)
        session.history.append(dict(kind="SESSION_FINISHED", reason=reason, epoch=time.time()))
        integrity = work / "OFFICIAL_INTEGRITY.json"
        science = "ANALYSIS_COMMITTED" if rc == 0 else "NOT_EVALUATED"
        if rc and reason == "INTEGRITY_OR_ANALYSIS_HOLD" and integrity.is_file():
            science = json.loads(integrity.read_bytes())["status"]
        rec.update(status="OFFICIAL_COMPLETE" if rc == 0 else "ENGINEERING_HOLD", reason=reason,
                   scientific_status=science, finished=time.time(), counters=counters(work),
                   budget=session.save(active=False, reserve_pack=True))
        for name in ("RUNTIME_FINGERPRINT.json",):
            shutil.copy2(evidence / name, work / name)
        X.atomic_json(work / "RUN_RECORD.json", rec)
        # Reconcile both archives after the last process group exits.
        finalization_deadline = session.started + B.WALL_CAP - session.wall
        public_sha = archive(work, work.parent / RESULTS, deadline=finalization_deadline)
        private_sha = archive(work, work.parent / PRIVATE, private=True, deadline=finalization_deadline)
        X.atomic_json(work.parent / "SRPD_OFFICIAL_EXPORT.json", dict(results_sha256=public_sha, private_keys_sha256=private_sha,
                                                                     status=rec["status"]))
        print(rec["status"], reason or "", RESULTS, flush=True)
    return rc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("VERIFY", "OFFICIAL"), default="VERIFY")
    parser.add_argument("--package-sha256", required=True)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--roots", nargs="+", required=True)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--resume", nargs=4, metavar=("RESULTS", "KEYS", "RESULTS_SHA", "KEYS_SHA"))
    sys.exit(main(parser.parse_args()))
