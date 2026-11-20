import json
import os
import shutil
import sqlite3
import subprocess

import pytest

from cycle15_residual_a.test_contract import envelope
from cycle15_residual_a.trust import canonical, digest
from .infrastructure import SIGNING_NAMESPACE, broker_fixture, verify_and_stage


@pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="OpenSSH ssh-keygen required")
def test_separate_signer_policy_and_pin(envelope, tmp_path, record_property):
    source, world, name, manifest, contract = envelope
    producer = tmp_path/"producer"
    anchor = tmp_path/"verifier"
    producer.mkdir()
    anchor.mkdir()
    keys = [producer/"trusted", producer/"alternate"]
    for key in keys:
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)],
                       capture_output=True, check=True, timeout=10)
    allowed = anchor/"allowed_signers"
    principal = "fixture-supervisor"
    allowed.write_text(principal+" "+keys[0].with_suffix(".pub").read_text(), encoding="utf8")
    raw = canonical(manifest)
    pin = digest(raw)

    def sign(key, basename, namespace=SIGNING_NAMESPACE):
        message = producer/basename
        message.write_bytes(raw)
        subprocess.run(["ssh-keygen", "-Y", "sign", "-f", str(key), "-n", namespace, str(message)],
                       capture_output=True, check=True, timeout=10)
        return message.with_suffix(".sig")

    good = sign(keys[0], "correct")
    assert verify_and_stage(raw, good, allowed, principal, pin, contract, source, tmp_path/"staged", world, name)
    bad_key = sign(keys[1], "untrusted")
    bad_namespace = sign(keys[0], "wrong_scope", "unrelated-fixture")
    failures = [(raw+b" ", good, principal, pin), (raw, bad_key, principal, pin),
                (raw, bad_namespace, principal, pin), (raw, good, "different-principal", pin),
                (raw, good, principal, "0"*64)]
    for message, sig, selected, digest_pin in failures:
        with pytest.raises(ValueError):
            verify_and_stage(message, sig, allowed, selected, digest_pin, contract,
                             source, tmp_path/"denied", world, name)
    assert not (tmp_path/"denied").exists()
    record_property("signing_fixture", json.dumps({"valid": 1, "rejected": 5, "mode": "local_ephemeral_keys",
                                                    "external_identity_verified": False}))


@pytest.mark.skipif(os.name != "nt", reason="Windows nested Job Object required")
@pytest.mark.parametrize("kill_supervisor", [False, True])
def test_broker_bound_guardian_receipt(tmp_path, kill_supervisor, record_property):
    root = tmp_path/"broker-fixture"
    result = broker_fixture(root, kill_supervisor=kill_supervisor)
    assert result == json.loads((root/"GUARDIAN_METER.json").read_bytes())
    with sqlite3.connect((root/"broker.sqlite").as_uri()+"?mode=ro", uri=True) as conn:
        row = conn.execute("SELECT state,actual FROM leases WHERE id=?", (result["lease"],)).fetchone()
    assert row == ("RELEASED", result["accounted_cpu_until_sample"])
    assert result["job"]["active"] == 0 and result["job"]["processes"] >= 4
    assert result["accounted_cpu_until_sample"] >= result["job"]["cpu_seconds"] > 0
    assert result["status"] == ("UNKNOWN_OUTCOME" if kill_supervisor else "VALID_PASS")
    assert result["inner_exit"] == (125 if kill_supervisor else 0)
    assert result["inner_meter_exists"] is not kill_supervisor
    with pytest.raises(FileExistsError):
        broker_fixture(root, kill_supervisor=kill_supervisor)
    record_property("guardian_receipt", json.dumps(result, sort_keys=True))
