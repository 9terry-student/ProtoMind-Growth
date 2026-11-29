"""Authorized environment execution and final analysis using the frozen V2 science."""
import hashlib
import hmac
import json
import math
import os
import time
import traceback
import zipfile
from pathlib import Path

import srpd_kaggle_runner as V2
import srpd_runtime as RT
from srpd_v3_gate import AFROZEN, QFILE, check_nonce, json_bytes, require


def atomic_json(path, obj):
    RT.atomic_bytes(path, json_bytes(obj))


def manifest_once(path, binding, key, derive, families, n, domain, expected_roots=None):
    """Persist one root set, authenticate the existing set on resume."""
    def mac(body):
        return hmac.new(key, domain + json_bytes(body), hashlib.sha256).hexdigest()

    if not path.exists():
        body = dict(binding=binding, roots=derive())
        RT.create_once(path, json_bytes(dict(body=body, mac=mac(body))))
        parent = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    record = json.loads(path.read_bytes())
    body = record["body"]
    require(hmac.compare_digest(mac(body), record["mac"]) and body["binding"] == binding,
            "root manifest authentication or approval binding mismatch")
    roots = body["roots"]
    require(expected_roots is None or roots == expected_roots, "root manifest differs from the committed derivation")
    require(set(roots) == set(families) and all(len(roots[f]) == n for f in families), "root manifest design mismatch")
    flat = [r for f in families for r in roots[f]]
    require(len(set(flat)) == len(flat) and all(type(r) is int and 400000 <= r <= 999999 for r in flat),
            "invalid or duplicate environment roots")
    return roots


def official_roots(path, binding, validated_nonce, body):
    check_nonce(validated_nonce)

    def derive():
        # Preserve V2 domain, digest inputs, collision rule and W1/W2 order exactly.
        # Use the frozen V2 derivation in this parent only. Its CLI stays locked.
        V2.OFFICIAL_ENABLED = True
        try:
            return V2.derive_roots(body["package"]["package_sha256_of_files"], QFILE,
                                   validated_nonce, body["approval"]["root_nonce_commitment_sha256"])
        finally:
            V2.OFFICIAL_ENABLED = False

    # A nonce holder can compute the MAC. Verify the deterministic root list too.
    expected = derive()
    return manifest_once(path, binding, validated_nonce.encode(), lambda: expected, V2.DESIGN["families"],
                         V2.DESIGN["envs_per_family"], b"SRPD-V3-ROOT-MANIFEST|", expected_roots=expected)


def job_tag(job):
    return f"SRPD-{job[0]}-{job[1]}"


def config(job, store, approval_sha):
    import srpd_common as C

    f, root = job
    d = V2.DESIGN
    return dict(contract="SRPD-FINAL official", family=f, root=root, env_tag=job_tag(job),
                gs=list(d["gs"]), laws=list(d["laws"]), ranges={k: list(v) for k, v in d["ranges"].items()},
                models=list(C.MODEL_ROOTS), store_path=str(store), store_sha256=C.sha_file(store),
                tau_z=C.COMMON_TAU_Z, world_key_seed=QFILE + "|" + approval_sha,
                observed_dev_only=False, approval=approval_sha, labels=dict(tier="OFFICIAL_LIVE"))


def verify_complete(wd, cfg):
    import srpd_driver as D
    import srpd_store as S
    from sr_online2 import Ledger

    require(S.store_ok(wd / "store.npz") and (wd / "oracle_access.jsonl").is_file(),
            "required store or oracle access evidence missing")
    ok, why, summary = D.verify_env(wd, cfg)
    require(ok, "verify_env failed: " + "; ".join(why))
    content = json.loads((wd / "ENV_RESULT.json").read_bytes())["body"]
    require(content["a_frozen_sha256"] == AFROZEN and content["worker_import_origins"] ==
            {k: {} for k in ("evaluator", "oracle", "orchestrator", "selector", "world")},
            "A frozen or worker import origin evidence mismatch")
    records = Ledger(wd / "ledger.jsonl", b"offline-verify").events
    expected = {}
    facts = {}
    for record in records:
        event = record["body"]
        if event["type"] == "commit":
            payload = event["payload"]
            expected[payload["token"]] = payload["prediction"]["qh"]
        elif event["type"] == "fact":
            payload = event["payload"]
            facts[payload["token"]] = payload["fact"]
    access = dict(json.loads(x) for x in (wd / "oracle_access.jsonl").read_text().splitlines())
    require(access == expected, "oracle token/query binding mismatch")
    with (wd / "world_journal.jsonl").open() as journal:
        header = json.loads(next(journal))
        require(header["env_tag"] == cfg["env_tag"], "world journal namespace mismatch")
        events = [json.loads(line) for line in journal]
    issued = {e["tok"]: e["ep"]["qh"] for e in events if e["t"] == "issue"}
    revealed = {e["tok"]: e["fact"] for e in events if e["t"] == "reveal"}
    require(issued == expected and revealed == facts, "world journal issue/reveal binding mismatch")
    summary["checkpoint_sha256"] = V2.sha_file(wd / "ENV_RESULT.json")
    RT.create_once(wd / "VERIFIED_ENV.json", json_bytes(summary))
    return content


def file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def environment(job, work, r41, r41_identity, approval_sha):
    import numpy as np
    import srpd_common as C
    import srpd_driver as D
    import srpd_exec as X
    import srpd_store as S
    import unified as u
    import eval_r41 as ev

    f, root = job
    wd = work / "envs" / job_tag(job)
    wd.mkdir(parents=True, exist_ok=True)
    with RT.exclusive(wd / ".lock", job_tag(job)):
        sp = wd / "store.npz"
        ck = wd / "ENV_RESULT.json"
        started = wd / "STARTED_ENV.json"
        require(started.exists() or not any((wd / name).exists() for name in
                ("ENV_RESULT.json", "VERIFIED_ENV.json", "store.npz", "ledger.jsonl", "world_journal.jsonl")),
                "environment evidence exists without its original transition reservation")
        C.require_unlocked(approval_sha)
        RT.create_once(started, json_bytes(dict(env_tag=job_tag(job), approval_sha256=approval_sha,
                                                unique_probe_slots_reserved=6144)))
        if ck.exists() or (wd / "VERIFIED_ENV.json").exists():
            verify_complete(wd, config(job, sp, approval_sha))
            return
        if not S.store_ok(sp):
            require(not any((wd / n).exists() for n in ("ledger.jsonl", "world_journal.jsonl", "oracle_access.jsonl")),
                    "store altered or missing beside an existing environment journal")
            require(file_identity(r41) == r41_identity, "verified R41 changed before store inference")
            with zipfile.ZipFile(r41) as z:
                levels = {model: S.live_node_levels(z, u, ev, f, model, root, P=128)[0] for model in C.MODEL_ROOTS}
            require(file_identity(r41) == r41_identity, "verified R41 changed during store inference")
            coefs = {m: dict(np.load(Path(os.environ["SRPD_BL1"]) / f"bl1_{f}_{m}.npz", allow_pickle=False))
                     for m in C.MODEL_ROOTS}
            S.assemble(f, root, list(C.MODEL_ROOTS), list(V2.DESIGN["gs"]), list(V2.DESIGN["laws"]), list(range(128)),
                       levels, coefs, sp, dict(tier="LIVE masked queries (official)", env_tag=job_tag(job)))
        cfg = config(job, sp, approval_sha)
        af = X.AFrozen(str(V2.PKG / "data/afrozen/A_FROZEN_FULLFIT_STATE.json"), AFROZEN)
        D.run_env(cfg, wd, D.ledger_key(wd), af)
        verify_complete(wd, cfg)


def worker_setup():
    for k in tuple(os.environ):
        if k.startswith(("SRPD_", "R006_")) and k != "SRPD_OFFICIAL_APPROVAL_EXPECTED_SHA256":
            del os.environ[k]
    V2.env_setup()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def run_shard(shard, jobs, work, r41, r41_identity, approval_sha, deadline):
    with RT.exclusive(work / "locks" / f"shard{shard}.lock", f"shard {shard}"):
        worker_setup()
        os.environ["SRPD_OFFICIAL_APPROVAL_EXPECTED_SHA256"] = hashlib.sha256(approval_sha.encode()).hexdigest()
        for job in jobs:
            if time.monotonic() >= deadline:
                return 2
            tag = job_tag(job)
            progress = work / f"shard{shard}.json"
            atomic_json(progress, dict(pid=os.getpid(), environment=tag, stage="RUNNING"))
            try:
                environment(job, work, r41, r41_identity, approval_sha)
            except Exception:
                wd = work / "envs" / tag
                wd.mkdir(parents=True, exist_ok=True)
                (wd / f"FAILURE_{time.time_ns()}.txt").write_text(traceback.format_exc(), encoding="utf-8")
                atomic_json(progress, dict(pid=os.getpid(), environment=tag, stage="HOLD"))
                return 1
            atomic_json(progress, dict(pid=os.getpid(), environment=tag, stage="VERIFIED"))
    return 0


def analyse(jobs, work, approval_sha):
    worker_setup()
    import srpd_stats as stats

    bodies = []
    errors = {}
    for job in jobs:
        tag = job_tag(job)
        wd = work / "envs" / tag
        if not (wd / "ENV_RESULT.json").exists():
            errors[tag] = "MISSING_ENVIRONMENT"
            continue
        try:
            bodies.append(verify_complete(wd, config(job, wd / "store.npz", approval_sha)))
        except Exception as e:
            errors[tag] = f"{type(e).__name__}: {e}"
    expected = {family: V2.DESIGN["envs_per_family"] for family in V2.DESIGN["families"]}
    complete = stats.completeness(bodies, expected)
    if errors or not complete["complete"]:
        state = "ENGINEERING_HOLD" if any(e != "MISSING_ENVIRONMENT" for e in errors.values()) else "HOLD_MISSING_ARM_OR_ENVIRONMENT"
        atomic_json(work / "OFFICIAL_INTEGRITY.json", dict(status=state, environments=len(bodies), errors=errors, completeness=complete))
        return 1
    result = stats.analyse(bodies, integrity_ok=True, expected=expected, binding="AMD1")
    result["AMD1_BINDING_CLASSIFICATION"] = result["classification"]
    result["GR04_LEGACY_CLASSIFICATION"] = stats.classify(result["PD_H123"], result["PD_H4_GR04"], True)
    result["GR04_UPDATE_VALUE_CLAIM"] = stats.update_value_claim(result["PD_H123"], result["PD_H4_GR04"],
                                                                result["SHAM_USEFUL_ACCEPT_AUX"])
    result["AMD1_GR04_DIFFERENCES"] = {
        k: dict(legacy=g["state"], binding=a["state"], reason=a.get("reason"), contributing_envs=a["contributing_envs"])
        for k, a in result["PD_H4_AMD1"]["sub"].items()
        if a["state"] != (g := result["PD_H4_GR04"]["sub"][k])["state"]
    }
    # Represent degenerate bounds as explicit labels in portable JSON.
    def portable(value):
        if isinstance(value, dict):
            return {k: portable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [portable(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return value

    atomic_json(work / "SRPD_OFFICIAL_ANALYSIS.json", portable(result))
    atomic_json(work / "OFFICIAL_INTEGRITY.json", dict(status="PASS", environments=len(bodies), errors={}, completeness=complete))
    return 0
