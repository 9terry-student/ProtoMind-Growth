
import base64
from hashlib import sha256
import json
import unittest

from pm_autonomous.research_runner import make_remote_cpu_diagnostic
from wdg_c6.recovery_probe import inspect_candidate


class RecoveryProbeTest(unittest.TestCase):
    def setUp(self):
        self.packet = {"input_sha256": "i", "source_sha256": "s", "harness_sha256": "h",
                       "runtime_b64": base64.b64encode(b"dev-only runtime").decode()}
        job = sha256(json.dumps(self.packet, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.intent = {"manifest": {"kernel_ref": "sandbox/already-existing", "job_sha256": job, "cpu_only": True},
                       "no_resubmit": True}
        self.ack = {"kernel_ref": "sandbox/already-existing", "version": 1, "accepted": True}
        self.host = {"kernel_ref": "sandbox/already-existing", "version": 1, "state": "COMPLETE"}
        self.job = job

    def validate(self, envelope):
        return inspect_candidate(packet=self.packet,intent=self.intent,ack=self.ack,host=self.host,envelope=envelope)

    def envelope(self, label):
        packet = {**self.packet,"job_sha256":self.job}
        detail = RuntimeError(f"TRANSIENT_FAILURE:{label}:synthetic only")
        return {"schema":"pm_remote_cpu_result_v2","job_sha256":self.job,"failure":"REMOTE_WORKER_DID_NOT_VERIFY",
                "diagnostic":make_remote_cpu_diagnostic(detail,packet)}

    def test_timeout_and_stall_hard_hold(self):
        for prefix in ("RESEARCH_UNIT_TIMEOUT","RESEARCH_STALLED","RESEARCH_RUNAWAY_LOOP","RESEARCH_TOTAL_WALL_CEILING"):
            with self.subTest(prefix=prefix):
                r = self.validate(self.envelope(prefix))
                self.assertEqual(r["classification"],"time_budget")
                self.assertEqual(r["status"],"HOLD_VERIFIED_FAILURE_ENVELOPE")
                self.assertFalse(r["release_authorized"])

    def test_mismatched_version_package_and_unknown_intent(self):
        e = self.envelope("RESEARCH_UNIT_TIMEOUT")
        self.host["version"] = 2
        self.assertEqual(self.validate(e)["status"],"HOLD_UNBOUND_VERSION_OR_PACKAGE")
        self.host["version"] = 1
        self.packet["input_sha256"] = "changed"
        self.assertEqual(self.validate(e)["status"],"HOLD_UNBOUND_VERSION_OR_PACKAGE")
        self.packet["input_sha256"] = "i"
        self.intent["no_resubmit"] = False
        self.assertEqual(self.validate(e)["status"],"HOLD_UNBOUND_VERSION_OR_PACKAGE")

    def test_host_complete_cannot_bypass_missing_result_or_hash(self):
        e = self.envelope("RESEARCH_STALLED")
        e["diagnostic"]["input_sha256"] = "changed"
        self.assertEqual(self.validate(e)["status"],"HOLD_UNVERIFIED_RESULT")
        self.assertEqual(self.validate({})["status"],"HOLD_UNVERIFIED_RESULT")
        self.host["state"] = "RUNNING"
        self.assertEqual(self.validate(e)["status"],"HOLD_EXISTING_EXECUTION_NOT_COMPLETE")


if __name__ == "__main__":
    unittest.main()
