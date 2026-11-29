"""Synthetic engineering regressions, plus archived evidence checks.
Never calls official root derivation, a model, a fresh world or a new probe.
"""
import json
import hmac
import os
import shutil
import signal
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import srpd_kaggle_runner as V2
import srpd_runtime as RT
import srpd_v3_budget as B
import srpd_v3_execution as E
import srpd_v3_gate as G
import srpd_v3_inputs as I
import srpd_v3_official as O

SOURCE = Path(os.environ["SRPD_REGRESSION_EVIDENCE"])
RELEASE = Path(os.environ["SRPD_REGRESSION_RELEASE"])


@pytest.fixture
def md():
    return json.loads((RELEASE / "V3_PACKAGE_IDENTITIES.json").read_bytes())


@pytest.fixture(autouse=True)
def no_science(monkeypatch):
    proof = []

    def forbidden(*_args, **_kwargs):
        proof.append("official_called")
        pytest.fail("A synthetic regression reached the live engine")

    monkeypatch.setattr(E, "official_roots", forbidden)
    monkeypatch.setattr(E, "environment", forbidden)
    monkeypatch.setattr(V2, "derive_roots", forbidden)
    yield
    assert not proof


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else G.json_bytes(data))
    return path


@pytest.mark.parametrize("fault", ["missing", "approval_sha", "nonce", "package", "audit", "inheritance", "amd1", "scope", "fingerprint"])
def test_official_approval_transport(fault, tmp_path, monkeypatch, md):
    nonce = "synthetic-only-approval-nonce"
    q_approval = dict(approval=V2.QUALIFY_STATEMENT, stage="QUALIFY", runner_version=V2.RUNNER_VERSION,
                      package_zip_sha256=G.V2ZIP, package_sha256_of_files=G.V2DIGEST,
                      golden_replay=V2.GOLDEN_TOKEN, root_nonce_commitment_sha256=G.digest(nonce.encode()))
    qp = put(tmp_path / "SRPD_QUALIFY_APPROVAL.json", q_approval)
    monkeypatch.setattr(G, "NONCE", q_approval["root_nonce_commitment_sha256"])
    monkeypatch.setattr(G, "QAPP", V2.sha_file(qp))
    # Use real manifest identity and equivalent fixture inheritance for the synthetic commitments.
    m = G.verify_package(md["package_sha256_of_files"])
    ip = put(tmp_path / "inheritance.json", G.inheritance_fields(m))
    ish = V2.sha_file(ip)
    ap = put(tmp_path / "audit.json", dict(G.audit_fields(m["package_sha256_of_files"], ish), reference="fixture auditor"))
    ash = V2.sha_file(ap)
    a = G.approval_fields(m["package_sha256_of_files"], ish, ash, "fixture auditor") | dict(root_nonce=nonce)
    expected = {
        "missing": "missing or malformed", "approval_sha": "SHA-256 mismatch", "nonce": "nonce commitment",
        "package": "scope or identity mismatch", "audit": "SHA-256 mismatch", "inheritance": "SHA-256 mismatch",
        "amd1": "scope or identity mismatch", "scope": "scope or identity mismatch", "fingerprint": "RUNTIME_MISMATCH_HOLD"
    }[fault]
    if fault == "nonce":
        a["root_nonce"] = "wrong"
    if fault == "package":
        a["package_sha256_of_files"] = "0" * 64
    if fault == "audit":
        put(ap, {"audit": "tampered"})
    if fault == "inheritance":
        put(ip, {"inheritance": "tampered"})
    if fault == "amd1":
        a["amd1_decision"] = "NOT_ADOPTED"
    if fault == "scope":
        a["scope"] = "UNRELATED"
    approval = put(tmp_path / "approval.json", a)
    sha = None if fault == "missing" else "0" * 64 if fault == "approval_sha" else V2.sha_file(approval)
    fingerprint = "0" * 64 if fault == "fingerprint" else G.FP
    paths = dict(approval=approval, inheritance=ip, audit=ap, qualify_approval=qp)
    with pytest.raises(G.Hold, match=expected):
        G.authorize(paths, sha, m, fingerprint)
    assert not list(tmp_path.rglob("ENV_ROOTS.json"))
    assert not list(tmp_path.rglob("world_journal.jsonl"))


@pytest.mark.parametrize("change", ["pass", "tamper", "missing"])
def test_qualification_checks(change, monkeypatch):
    path = SOURCE / G.QPATH
    original = path.read_bytes()
    assert G.digest(original) == G.QFILE
    record = json.loads(original)
    if change == "pass":
        assert G.validate_q_body(record)["status"] == G.STATUS
    elif change == "tamper":
        with pytest.raises(G.Hold, match="Original Qualification"):
            G.validate_qualify(lambda n: original + b" " if n == G.QPATH else (SOURCE / n).read_bytes())
    else:
        del record["body"]["checks"]["Q6_preflight_target_runtime"]
        record["body_sha256"] = V2.canon_sha(record["body"])
        monkeypatch.setattr(G, "QBODY", record["body_sha256"])
        with pytest.raises(G.Hold, match="exactly 11"):
            G.validate_q_body(record)


@pytest.mark.parametrize("kind", ["working-dataset", "dataset-only", "zip-and-bin", "split"])
def test_inventory_locations(kind, tmp_path):
    working, data = tmp_path / "working", tmp_path / "input"
    raw = b"synthetic-R41"
    sim_tau = b"synthetic-frozen-active-TAU"
    appr = put(data / "approval/SRPD_OFFICIAL_APPROVAL.json", b"synthetic")
    data.mkdir(exist_ok=True)
    working.mkdir(exist_ok=True)
    if kind == "split":
        put(data / "archive.bin.part01", raw[:4])
        put(data / "archive.bin.part02", raw[4:])
    else:
        where = working if kind == "working-dataset" else data
        put(where / ("R41.bin" if kind == "zip-and-bin" else "R41.zip"), raw)
    put(data / "tau.zip", sim_tau)
    inv = I.Inventory((data, working))
    r, mode = inv.archive(dict(bytes=len(raw), sha256=G.digest(raw)), tmp_path / "R41.zip")
    t, _ = inv.archive(dict(bytes=len(sim_tau), sha256=G.digest(sim_tau)), tmp_path / "tau.zip")
    assert (r.read_bytes(), t.read_bytes()) == (raw, sim_tau)
    assert mode == ("VERIFIED_PARTS" if kind == "split" else "ORIGINAL_BYTES")
    assert inv.pinned(appr.name, V2.sha_file(appr)) == appr
    assert inv.archive(dict(bytes=42, sha256="0" * 64), tmp_path / "missing")[0] is None


@pytest.mark.parametrize("fault", ["valid", "duplicate_identical", "missing", "tamper", "conflict"])
def test_extracted_tau(fault, tmp_path):
    source = tmp_path / "input"
    expected = {f"lev_W{i % 2 + 1}_m276001_e{276000 + i}.npz": G.digest(str(i).encode()) for i in range(48)}
    for i, (name, _) in enumerate(expected.items()):
        if i != 47 or fault != "missing":
            put(source / name, b"bad" if i == 47 and fault == "tamper" else str(i).encode())
    first = next(iter(expected))
    if fault.startswith("duplicate") or fault == "conflict":
        put(source / "dupe" / first, b"0" if fault == "duplicate_identical" else b"conflict")
    dest = tmp_path / "result.zip"
    if fault in ("valid", "duplicate_identical"):
        assert I.extracted_tau(I.Inventory([source]), expected, dest) == V2.sha_file(dest)
        with zipfile.ZipFile(dest) as z:
            assert z.testzip() is None and len(z.namelist()) == 48
    else:
        with pytest.raises(G.Hold, match={"missing": "missing", "tamper": "SHA mismatch", "conflict": "duplicate conflict"}[fault]):
            I.extracted_tau(I.Inventory([source]), expected, dest)
        assert not dest.exists()


@pytest.mark.parametrize("layout", ["extracted", "changed", "input_missing"])
def test_extracted_qualification(layout, tmp_path, monkeypatch):
    if layout != "extracted":
        fake = tmp_path / "qual"
        if layout == "changed":
            put(fake / G.QPATH, (SOURCE / G.QPATH).read_bytes())
            put(fake / G.RPATH, (SOURCE / G.RPATH).read_bytes())
            put(fake / G.APATH, b"modified")
        else:
            fake.mkdir()
        with pytest.raises(G.Hold):
            I.qualification(I.Inventory((fake,)), tmp_path)
        return
    body, status = I.qualification(I.Inventory((SOURCE,)), tmp_path)
    assert status == dict(mode="EXTRACTED_QUALIFICATION", original_result_zip_verified=False)
    assert len(body["checks"]) == 11


def load_stats():
    V2.env_setup()
    import srpd_stats
    return srpd_stats


def cell(e, criterion, good):
    accept = criterion == "b" or (criterion == "c" and good)
    return dict(env=e["env_tag"], family=e["family"], scorable=True,
                decision="ACCEPT" if accept else "DEFER", info_sufficient=criterion == "c",
                reuse="K1", jstar="K1", theta={"K1": -0.1 if good else 0.1}, label="FIXTURE")


@pytest.mark.parametrize("criterion", ["b", "c", "d"])
@pytest.mark.parametrize("counts", [(0, 32), (1, 32), (3, 32), (4, 32), (32, 3), (3, 3), (4, 4)])
def test_amd1_boundary(criterion, counts, monkeypatch):
    st = load_stats()
    envs = [{"env_tag": f"{f}-{i}", "family": f, "i": i} for f in ("W1", "W2") for i in range(32)]
    cap = dict(zip(("W1", "W2"), counts))
    monkeypatch.setattr(st, "cells", lambda e: [cell(e, criterion, True)] if e["i"] < cap[e["family"]] else [])
    a = st.pd_h4(envs, "AMD1")["sub"][criterion]
    assert tuple(a["contributing_envs"].values()) == counts
    assert (a["state"] == "NOT_EVALUABLE") == (min(counts) < 4)


@pytest.mark.parametrize("good,legacy", [(True, "PASS"), (False, "FAIL_REFUTED")])
def test_amd1_withholds_both_inference_directions(good, legacy, monkeypatch):
    st = load_stats()
    envs = [{"env_tag": f"{f}-{i}", "family": f, "i": i} for f in ("W1", "W2") for i in range(32)]
    monkeypatch.setattr(st, "cells", lambda e: [cell(e, "b", good)] if e["family"] == "W2" or e["i"] < 3 else [])
    assert st.pd_h4(envs, "GR04")["sub"]["b"]["state"] == legacy
    assert st.pd_h4(envs, "AMD1")["sub"]["b"]["state"] == "NOT_EVALUABLE"


@pytest.mark.parametrize("h,b,c,d,ok,result", [
    (("SUPPORTED", "SUPPORTED", "NOT_DEMONSTRATED"), "PASS", "PASS", "PASS", True, "ADAPTIVE_REUSE_SUPPORTED"),
    (("SUPPORTED", "NOT_DEMONSTRATED", "SUPPORTED"), "PASS", "PASS", "PASS", True, "REUSE_PROCEDURE_ONLY"),
    (("SUPPORTED", "SUPPORTED", "SUPPORTED"), "PASS", "NOT_EVALUABLE", "PASS", True, "SAFE_ABSTENTION_ONLY"),
    (("SUPPORTED", "SUPPORTED", "SUPPORTED"), "FAIL_REFUTED", "PASS", "PASS", True, "CALIBRATION_FAILURE"),
    (("HOLD", "NOT_DEMONSTRATED", "NOT_DEMONSTRATED"), "NOT_EVALUABLE", "NOT_EVALUABLE", "NOT_EVALUABLE", True, "HOLD_MISSING_ARM_OR_ENVIRONMENT"),
    (("NOT_DEMONSTRATED", "REFUTED", "NOT_DEMONSTRATED"), "NOT_EVALUABLE", "NOT_EVALUABLE", "NOT_EVALUABLE", True, "TARGET_IMPROVEMENT_NOT_DEMONSTRATED + REFUTED_VS_Sham"),
    (("SUPPORTED", "SUPPORTED", "SUPPORTED"), "PASS", "PASS", "PASS", False, "ENGINEERING_HOLD")
])
def test_classifications(h, b, c, d, ok, result):
    st = load_stats()
    h123 = {f"PD-H{i}": dict(state=state, control=ctrl) for i, (state, ctrl) in enumerate(zip(h, ("A_frozen", "Sham", "Fixed")), 1)}
    h4 = dict(state="SUPPORTED" if b == c == d == "PASS" else "REFUTED" if "FAIL_REFUTED" in (b, c, d) else "NOT_DEMONSTRATED",
              sub={k: dict(state=v) for k, v in zip("bcd", (b, c, d))})
    assert st.classify(h123, h4, ok) == result
    for auxiliary in (True, False, None):
        result = st.update_value_claim(h123, h4, dict(sham_lower_than_B=auxiliary))
        assert (result["state"] == "SUPPORTED") == (h[1] == "SUPPORTED" and h4["state"] == "SUPPORTED" and auxiliary is True)


def test_missing_environment_arm():
    st = load_stats()
    e = dict(family="W1", env_tag="fixture", frozen={"B": 1}, sham={"some": 1},
             rows=[dict(stage="TEST", num={k: 1 for k in st.POLICIES if k != "Shadow"})])
    result = st.analyse([e], expected={"W1": 1, "W2": 1}, binding="AMD1")
    assert result["classification"] == "ENGINEERING_HOLD_INCOMPLETE"
    assert any("Shadow" in x for x in result["completeness"]["reasons"])
    assert "PD_H4" not in result


def test_synthetic_manifest_lock_tamper(tmp_path):
    fixture = dict(W1=[401001, 401002], W2=[401003, 401004])
    binding = {"evidence_tier": "SYNTHETIC_FIXTURE"}
    path = tmp_path / "synthetic_roots.json"

    def blocked():
        pytest.fail("resume derived roots a second time")

    mk = lambda f: E.manifest_once(path, binding, b"fixture-only", f, ("W1", "W2"), 2, b"fixture")
    assert mk(lambda: fixture) == mk(blocked) == fixture
    record = json.loads(path.read_bytes())
    record["body"]["roots"]["W1"][0] += 1
    put(path, record)
    with pytest.raises(G.Hold, match="authentication"):
        mk(blocked)


def test_synthetic_manifest_rejects_forged_set_with_valid_mac(tmp_path):
    path = tmp_path / "synthetic_roots.json"
    roots = {"W1": [401001], "W2": [401002]}
    binding = {"tier": "SYNTHETIC"}
    mac_key, domain = b"fixture-key", b"fixture-domain"
    modified = dict(binding=binding, roots={"W1": [401003], "W2": [401004]})
    put(path, dict(body=modified, mac=hmac.new(mac_key, domain + G.json_bytes(modified), "sha256").hexdigest()))
    with pytest.raises(G.Hold, match="committed derivation"):
        E.manifest_once(path, binding, mac_key, lambda: pytest.fail("already exists"), ("W1", "W2"), 1, domain,
                        expected_roots=roots)


def test_synthetic_resume_refuses_missing_cumulative_budget(tmp_path):
    put(tmp_path / "ENV_ROOTS.json", {"evidence_tier": "SYNTHETIC"})
    with pytest.raises(G.Hold, match="cumulative budget ledger"):
        B.Session(tmp_path, {}, {"workers": 2})


def test_parallel_shards_exit_accounting_stop_resume(tmp_path):
    plan = dict(workers=2)
    session = B.Session(tmp_path, {"scope": "synthetic"}, plan)

    def fixture_worker():
        with RT.exclusive(tmp_path / "shard0.lock"):
            open(tmp_path / "held", "w").close()
            pid = os.fork()
            if pid == 0:
                until = time.process_time() + 0.09
                while time.process_time() < until:
                    pass
                os._exit(0)
            os.waitpid(pid, 0)
            open(tmp_path / "child_waited", "w").close()
            time.sleep(10)
        return 0

    def other():
        with RT.exclusive(tmp_path / "shard1.lock"):
            open(tmp_path / "other_done", "w").close()
        return 0

    session.start("shard0", fixture_worker)
    session.start("shard1", other)
    end = time.monotonic() + 5
    try:
        while not (tmp_path / "child_waited").exists() and time.monotonic() < end:
            time.sleep(0.02)
        assert (tmp_path / "child_waited").exists()
        with pytest.raises(RT.LockBusy):
            with RT.exclusive(tmp_path / "shard0.lock"):
                pytest.fail("duplicate shard not refused")
    finally:
        session.stop_groups()
    saved = session.save(active=False)
    assert (tmp_path / "other_done").exists()
    assert saved["cpu_seconds"] >= 0.09
    assert any(g["rc"] == -signal.SIGKILL for g in saved["process_groups"])
    resumed = B.Session(tmp_path, {"scope": "synthetic"}, plan)
    assert resumed.cpu == saved["cpu_seconds"] and resumed.wall == saved["wall_seconds"]
    with RT.exclusive(tmp_path / "shard0.lock"):
        assert not resumed.running()


def test_archive_private_keys_checkpoint_restore(tmp_path):
    work = tmp_path / "work"
    binding = {"scope": "synthetic"}
    put(work / "RUN_RECORD.json", {"binding": binding})
    put(work / "envs/fixture/ledger.key", b"x" * 32)
    put(work / "envs/fixture/ENV_RESULT.json", {"body": "synthetic"})
    results, keys = tmp_path / O.RESULTS, tmp_path / O.PRIVATE
    rh, kh = O.archive(work, results), O.archive(work, keys, private=True)
    assert results.with_suffix(".zip.sha256").is_file()
    with zipfile.ZipFile(results) as z:
        assert not any(n.endswith("ledger.key") for n in z.namelist())
    restored = tmp_path / "restored"
    restored.mkdir()
    with pytest.raises(G.Hold, match="SHA mismatch"):
        O.restore(restored, results, keys, "0" * 64, kh, binding)
    O.restore(restored, results, keys, rh, kh, binding)
    assert (restored / "envs/fixture/ledger.key").read_bytes() == b"x" * 32
    assert (restored / "envs/fixture/ENV_RESULT.json").read_bytes() == (work / "envs/fixture/ENV_RESULT.json").read_bytes()


def test_official_missing_approval_and_runtime_refusal(tmp_path, monkeypatch, md):
    common = dict(stage="OFFICIAL", package_sha256=md["package_sha256_of_files"], roots=[],
                  work=str(tmp_path / "work"), workers=None, resume=None)
    for order, pin, status in ((0, None, "NOT_APPROVED"), (1, "0" * 64, "RUNTIME_MISMATCH_HOLD")):
        scratch = tmp_path / str(order) / "diagnostics"
        monkeypatch.setattr(RT, "worker_fingerprint", lambda _pkg: dict(identity_sha256="1" * 64))
        assert O.main(SimpleNamespace(**common, scratch=str(scratch), approval_sha256=pin)) == 2
        r = json.loads((scratch / "RUN_RECORD.json").read_bytes())
        assert r["status"] == status and r["counters"]["new_probes"] == 0
        assert (scratch.parent / O.RESULTS).exists()
        assert not (tmp_path / "work").exists()


def test_literal_package_digest_mismatch(md):
    with pytest.raises(G.Hold, match="V3 package digest mismatch"):
        G.verify_package("0" * 64)
    assert G.verify_package(md["package_sha256_of_files"])["package_sha256_of_files"] == md["package_sha256_of_files"]


@pytest.mark.parametrize("family", ["W1", "W2"])
def test_archived_checkpoint_cross_binding_not_model_execution(family, tmp_path):
    V2.env_setup()
    wd = tmp_path / family
    shutil.copytree(SOURCE / f"out/q5_{family}", wd)
    saved = json.loads((wd / "ENV_RESULT.json").read_bytes())["body"]
    cfg = dict(env_tag=saved["env_tag"], store_sha256=saved["store_sha256"], tau_z=saved["tau_z"],
               family=family, contract="SRPD qualification Q5", gs=list(V2.DESIGN["gs"]), laws=list(V2.DESIGN["laws"]),
               ranges=V2.Q5_RANGES)
    assert E.verify_complete(wd, cfg) == saved
    assert E.verify_complete(wd, cfg) == saved
    oracle = wd / "oracle_access.jsonl"
    lines = oracle.read_text().splitlines()
    token, _ = json.loads(lines[0])
    lines[0] = json.dumps([token, "0" * 64])
    oracle.write_text("\n".join(lines) + "\n")
    with pytest.raises(G.Hold, match="oracle token/query binding"):
        E.verify_complete(wd, cfg)
    ck = wd / "ENV_RESULT.json"
    ck.write_bytes(ck.read_bytes().replace(b'"test_state_constant": true', b'"test_state_constant": false'))
    with pytest.raises(G.Hold, match="ENV_RESULT self-hash"):
        E.verify_complete(wd, cfg)
