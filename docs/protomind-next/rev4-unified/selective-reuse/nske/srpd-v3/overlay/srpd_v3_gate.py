"""Research 006 OFFICIAL gate. No root or probe code is imported here."""
import hashlib
import json
import re
import zipfile
from pathlib import Path

import srpd_kaggle_runner as V2

VERSION = "SRPD-OFFICIAL-V3"
SCOPE = "PM-ASTRA Research 006 Q1 | 64 prospective DEV environments | W1 32, W2 32"
STATEMENT = "SRPD OFFICIAL APPROVED"
STATUS = "QUALIFIED_EXTRACTED_TAU_PENDING_AUDIT"
QZIP = "b9e350fef0d74e6b8ab2cc5d7106de3cd47ab52a39bee5622aa64bdd4a3b124b"
QFILE = "424fa02a708bb83865b153c2cb63951c240eb6ee52e92ed7ace206757ccb5299"
QBODY = "f2b7c9d38be67c561ca4440ecf56f05481e5eed46fd5170ebfadc89b4a965ebe"
QRUN = "435899432665430bc8042a44d474cb922b70a7d77069f89b7cd5516adacf8fc5"
FP = "b42baab84d910c408a13c42e799191922c3002dd8b504fb739b81cc49c2ee0c5"
QAPP = "39699f9bcec0db4520776c9fefb564683612c391aa0c72a93dfe59b3b95a45aa"
NONCE = "4c14491d6e0fb44522b8213d2e3b581fd2e3da4de1869d9b90ade3bfb6e0442e"
V2ZIP = "437f8bec223ac2318e5137450514e2d3a0a27794646eaea4dfc4c300723f6264"
V2DIGEST = "85dc6240ca85848b119cd3a871b04f21779b5fdce1b01b4f1b8de19918fc95f2"
V2MAN = "c578192ebc30cdf536677ab73b799bba1542fa776d340d03c1f9627e6455805d"
ADAPTER = "d43c1eaec9894f9fe1ed7c0c6fa9281f9f35a397d321f653a7f033a26581de0e"
FREEZE = "b59ad4bee644758450565af439db125482abf19881a9e98c30689998b9d04fa4"
TRANSPORT = "2302689f7ed90621bb6b70aee6fa6188d5b62f273d4253875209a01524e97f83"
AFROZEN = "de6efcecda09686c87ceb5bdf8f4062f93f5497048682cd4d48dd15255279c28"
MODE = "EXTRACTED_TAU_48_PINNED_NPZ"
EXPECTED = {"Q0_inputs_and_frozen_source", "Q1_golden_v1_2", "Q6_preflight_target_runtime"} | {
    f"{check}_{family}" for check in ("Q2_I0", "Q3_I1", "Q4_I2", "Q5_live_env") for family in ("W1", "W2")
}
QPATH = "out/QUALIFICATION_RECORD.json"
RPATH = "out/RUN_RECORD.json"
APATH = "srpd_extracted_tau_adapter.py"
RESEARCH = V2.PKG / "research"
ADOPTION = "SRPD_V3_AMD1_ADOPTION_RECORD.json"


class Hold(Exception):
    pass


def require(condition, reason):
    if not condition:
        raise Hold(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def pinned_json(path, sha):
    require(bool(sha and re.fullmatch("[0-9a-f]{64}", sha)), "missing or malformed pinned SHA-256")
    raw = Path(path).read_bytes()
    require(digest(raw) == sha, f"SHA-256 mismatch: {Path(path).name}")
    return json.loads(raw)


def changed_files(before, after):
    return {p: {"v2": before.get(p), "v3": after.get(p)} for p in sorted(before.keys() | after.keys())
            if before.get(p) != after.get(p)}


def verify_package(expected):
    require(bool(expected and re.fullmatch("[0-9a-f]{64}", expected)), "V3 package digest required")
    manifest = json.loads((V2.PKG / "PACKAGE_MANIFEST.json").read_bytes())
    paths = manifest["files"]
    actual = {p.relative_to(V2.PKG).as_posix(): p for p in V2.PKG.rglob("*")
              if p.is_file() and p.relative_to(V2.PKG).as_posix() != "PACKAGE_MANIFEST.json"}
    require(set(actual) == set(paths), "V3 package member set mismatch")
    require(all(not p.is_symlink() and V2.sha_file(p) == paths[name] for name, p in actual.items()),
            "V3 package source SHA mismatch")
    computed = digest(json.dumps(paths, sort_keys=True).encode())
    require(manifest["version"] == VERSION and computed == expected == manifest["package_sha256_of_files"],
            "V3 package digest mismatch")
    return manifest


def tau_frozen():
    freeze = pinned_json(V2.PKG / "data/tau/SRPD_COMMON_TAU_FREEZE.json", FREEZE)["source"]
    require(len(freeze["npz_sha256"]) == 48 and freeze["zip_sha256"] == V2.TAU_ZIP_SHA256,
            "TAU freeze scope mismatch")
    return freeze["npz_sha256"]


def tau_members():
    return {f"tauz/jobs/{n[4:-4]}/{n}": h for n, h in tau_frozen().items()}


def check_tau(path):
    size = Path(path).stat().st_size
    sha = V2.sha_file(path)
    original = dict(bytes=size, sha256=sha) == {k: V2.TAU_ZIP[k] for k in ("bytes", "sha256")}
    require(original or (size == 378553750 and sha == TRANSPORT), "TAU ZIP digest or size mismatch")
    members = tau_members()
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) and set(members) <= set(names), "TAU ZIP members missing or duplicated")
        require(original or set(names) == set(members), "canonical TAU transport member set mismatch")
        for name, wanted in members.items():
            require(digest(z.read(name)) == wanted, f"TAU NPZ SHA mismatch: {name}")
    return dict(sha256=sha, bytes=size, original_zip_verified=original, npz_verified=48, freeze_sha256=FREEZE,
                mode="ORIGINAL_ZIP" if original else MODE)


def validate_q_body(record):
    b = record["body"]
    require(record["body_sha256"] == V2.canon_sha(b) == QBODY, "Qualification canonical body SHA mismatch")
    checks = b["checks"]
    require(set(checks) == EXPECTED and all(x["passed"] is True for x in checks.values()),
            "Qualification requires exactly 11 passing checks")
    require(b["stage"] == "QUALIFY" and b["status"] == STATUS and b["runner_version"] == V2.RUNNER_VERSION,
            "Qualification status or version mismatch")
    require(b["package"] == dict(package_sha256_of_files=V2DIGEST, manifest_sha256=V2MAN), "V2 package mismatch")
    require(b["approval"] == dict(approval_file_sha256=QAPP, root_nonce_commitment_sha256=NONCE),
            "QUALIFY approval or nonce commitment mismatch")
    require(b["worker_fingerprint_identity_sha256"] == FP, "QUALIFY worker identity mismatch")
    require(b["original_tau_zip_verified"] is False and b["original_contract_qualification"] is False
            and b["input_transport_variant"] == MODE and b["transport_adapter_sha256"] == ADAPTER,
            "Qualification transport scope mismatch")
    require(b["inputs"]["r41"] == {k: V2.R4_1_ZIP[k] for k in ("bytes", "sha256")}
            and b["inputs"]["tau"] == dict(bytes=378553750, sha256=TRANSPORT), "Qualified input mismatch")
    q0 = checks["Q0_inputs_and_frozen_source"]
    tau = q0["inputs"]["tau"]
    require(tau["original_zip_verified"] is False and tau["npz_verified"] == 48
            and tau["freeze_sha256"] == FREEZE and tau["sha256"] == TRANSPORT
            and q0["r41_source"]["raw_manifest_sha256"] == V2.R41_SOURCE_MANIFEST_SHA256,
            "Qualification input/source evidence mismatch")
    g = checks["Q1_golden_v1_2"]
    require(g["internal_passed"] is True and g["external_passed"] is True
            and all(v is True for v in g["external_conditions"].values())
            and g["internal"]["verdict"] == "SINGLE_RUNTIME_QUALIFIED"
            and g["internal"]["scope"] == f"SINGLE_RUNTIME({FP})" and g["internal"]["worker_identities"] == [FP],
            "Golden dual verdict or runtime mismatch")
    require(checks["Q6_preflight_target_runtime"]["n_pass"] == checks["Q6_preflight_target_runtime"]["n_tests"] == 18,
            "Q6 test count mismatch")
    return b


def validate_qualify(reader, extracted=False):
    raw = reader(QPATH)
    require(digest(raw) == QFILE and digest(reader(RPATH)) == QRUN and digest(reader(APATH)) == ADAPTER,
            "Original Qualification, RUN_RECORD or adapter SHA mismatch")
    body = validate_q_body(json.loads(raw))
    run = json.loads(reader(RPATH))
    require(run["status"] == STATUS and run["package"]["digest_recomputed"] == V2DIGEST
            and run["fingerprint"]["identity_sha256"] == FP and run["original_tau_zip_verified"] is False,
            "Original RUN_RECORD binding mismatch")
    pins = json.loads((RESEARCH / "qualify_members.json").read_bytes())
    require(len(pins) == 228, "Qualification evidence member manifest mismatch")
    for name, sha in pins.items():
        if extracted and "__pycache__" in Path(name).parts:
            continue
        require(digest(reader(name)) == sha, f"Qualification evidence SHA mismatch: {name}")
    return body


def inheritance_fields(manifest):
    old = pinned_json(RESEARCH / "V2_PACKAGE_MANIFEST.json", V2MAN)
    require(old["package_sha256_of_files"] == V2DIGEST, "V2 digest mismatch")
    delta = changed_files(old["files"], manifest["files"])
    require(all(d["v2"] is None for d in delta.values()), "INHERITANCE_HOLD: frozen V2 source changed")
    audit_path = RESEARCH / "QUALIFICATION_EVIDENCE_RECHECK.json"
    audit = json.loads(audit_path.read_bytes())
    require(audit["status"] == "PASS" and audit["tau"]["npz_verified"] == 48
            and audit["tau"]["transport_sha256"] == TRANSPORT and audit["qualify"]["record_sha256"] == QFILE,
            "Independent source evidence recheck incomplete")
    adopt_path = RESEARCH / ADOPTION
    require(json.loads(adopt_path.read_bytes())["decision"] == "ADOPTED", "AMD-1 adoption missing")
    return dict(schema="SRPD-V3-INHERITANCE-1", v2_package_sha256_of_files=V2DIGEST,
                v3_package_sha256_of_files=manifest["package_sha256_of_files"], v2_zip_sha256=V2ZIP,
                qualification_record_sha256=QFILE, qualification_body_sha256=QBODY, qualification_status=STATUS,
                qualify_approval_sha256=QAPP, root_nonce_commitment_sha256=NONCE, worker_identity_sha256=FP,
                audit_evidence_sha256=V2.sha_file(audit_path), amd1_adoption_sha256=V2.sha_file(adopt_path),
                amd1_decision="ADOPTED", changes=delta, independent_qualify_audit_reference=
                "Research 006 user-supplied ChatGPT independent QUALIFY audit, 2026-11-30 KST",
                scientific_impact="Existing code and inputs byte-preserved. Official AMD1 binding uses frozen V2 implementation; GR04 computed in parallel.",
                transport=dict(mode=MODE, original_tau_zip_verified=False, expected_original_zip_sha256=V2.TAU_ZIP_SHA256,
                               transport_sha256=TRANSPORT, npz_count=48, freeze_sha256=FREEZE, adapter_sha256=ADAPTER))


def check_inheritance(path, sha, manifest):
    result = pinned_json(path, sha)
    require(result == inheritance_fields(manifest), "Qualification inheritance binding mismatch")
    return result


def audit_fields(package_sha, inheritance_sha):
    return dict(schema="SRPD-V3-INDEPENDENT-AUDIT-1", decision="PASS", scope=SCOPE,
                package_sha256_of_files=package_sha, qualification_inheritance_sha256=inheritance_sha,
                qualification_record_sha256=QFILE, qualification_body_sha256=QBODY, amd1_decision="ADOPTED")


def check_audit(path, sha, package_sha, inheritance_sha):
    audit = pinned_json(path, sha)
    expected = audit_fields(package_sha, inheritance_sha)
    require(all(audit.get(k) == v for k, v in expected.items())
            and isinstance(audit.get("reference"), str) and bool(audit["reference"].strip()),
            "V3 independent audit does not authorize this exact candidate")
    return audit


def approval_fields(package_sha, inheritance_sha, audit_sha, reference):
    return dict(schema="SRPD-V3-OFFICIAL-APPROVAL-1", stage="OFFICIAL", approval=STATEMENT, scope=SCOPE,
                runner_version=VERSION, package_sha256_of_files=package_sha, qualification_record_sha256=QFILE,
                qualification_body_sha256=QBODY, qualify_approval_sha256=QAPP, root_nonce_commitment_sha256=NONCE,
                qualification_inheritance_sha256=inheritance_sha, independent_audit_sha256=audit_sha,
                independent_audit_reference=reference, amd1_decision="ADOPTED", worker_identity_sha256=FP)


def check_nonce(nonce):
    require(isinstance(nonce, str) and digest(nonce.encode()) == NONCE, "nonce commitment mismatch")


def check_qualify_approval(path):
    a = pinned_json(path, QAPP)
    expected = dict(approval=V2.QUALIFY_STATEMENT, stage="QUALIFY", runner_version=V2.RUNNER_VERSION,
                    package_zip_sha256=V2ZIP, package_sha256_of_files=V2DIGEST,
                    golden_replay=V2.GOLDEN_TOKEN, root_nonce_commitment_sha256=NONCE)
    require(all(a.get(k) == v for k, v in expected.items()), "original QUALIFY approval evidence mismatch")


def authorize(paths, pinned_sha, manifest, worker_identity):
    approval = pinned_json(paths["approval"], pinned_sha)
    check_nonce(approval.get("root_nonce"))
    package_sha = manifest["package_sha256_of_files"]
    inheritance_sha = approval.get("qualification_inheritance_sha256")
    check_inheritance(paths["inheritance"], inheritance_sha, manifest)
    audit_sha = approval.get("independent_audit_sha256")
    audit = check_audit(paths["audit"], audit_sha, package_sha, inheritance_sha)
    expected = approval_fields(package_sha, inheritance_sha, audit_sha, audit["reference"])
    require({k: v for k, v in approval.items() if k != "root_nonce"} == expected, "OFFICIAL approval scope or identity mismatch")
    require(worker_identity == FP, "RUNTIME_MISMATCH_HOLD")
    check_qualify_approval(paths["qualify_approval"])
    return approval
