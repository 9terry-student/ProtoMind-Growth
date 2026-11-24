"""Contract, mathematical-exactness, and zero-leakage tests for H-B-INQUIRY-007."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from inquiry_002.run import source_bytes
from inquiry_007.aux_long_horizon import counterfactual_continuation_at_stop, replay_and_extract_48slot_pairs
from inquiry_007.core_worker import ARMS, Worker
from inquiry_007.evaluate import evaluate_run
from inquiry_007.learner import FactoredActuation, StructuralSubsetLearner
from inquiry_007.run import collect, stage_files
from inquiry_007.world import CombinatorialWorld, bits_to_int, int_to_bits
from world_discovery_b.worlds import stream

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONTRACT = json.loads((HERE / "contract.json").read_text(encoding="utf-8"))


class TestInquiry007Contract(unittest.TestCase):
    def test_inherited_core_unchanged(self):
        sha = sha256(source_bytes(ROOT / "world_discovery_b/core.py")).hexdigest()
        self.assertEqual(sha, "203169c3c7b8260a269e3ecc18ee7e915b14523adab1451b49aba4f9ad41bed4")

    def test_all_regimes_and_families_generate_valid_worlds(self):
        for rname, rcfg in CONTRACT["regimes"].items():
            for fam in CONTRACT["families"]:
                w = CombinatorialWorld.generate(rname, rcfg, fam, f"fix-{rname}-{fam}-01")
                self.assertEqual(w.n_cells, rcfg["n_cells"])
                grid = w.true_prob_grid()
                self.assertEqual(len(grid), 1 << rcfg["n_sensors"])
                for row in grid:
                    self.assertEqual(len(row), 4)
                    for p in row:
                        self.assertGreaterEqual(p, 0.0)
                        self.assertLessEqual(p, 1.0)
                if fam == "iid_null":
                    self.assertEqual(w.discoverable_actions(), [])
                else:
                    self.assertGreaterEqual(len(w.discoverable_actions()), 3)

    def test_exact_voi_matches_bruteforce_clone(self):
        for k in (2, 4):
            learner = StructuralSubsetLearner(k, 4, CONTRACT["learner"])
            rng = stream(f"fix-voi-k{k}", "test")
            for _ in range(18):
                c = rng.randrange(1 << k)
                a = rng.randrange(4)
                y = rng.randrange(2)
                learner.observe(c, a, y)
            for a in range(4):
                fast_voi = learner.expected_voi_1(a)
                p_cur = learner.predict_action(a)
                for c in range(1 << k):
                    exp_sq = 0.0
                    for y in (0, 1):
                        py = p_cur[c] if y else (1.0 - p_cur[c])
                        cl = learner.clone()
                        cl.observe(c, a, y)
                        p_new = cl.predict_action(a)
                        exp_sq += py * float(np.sum((p_new - p_cur) ** 2)) / float(4 * (1 << k))
                    self.assertAlmostEqual(float(fast_voi[c]), exp_sq, places=11)

    def test_factored_actuation_learns_permutation_blindly(self):
        rcfg = CONTRACT["regimes"]["S64_B192"]
        w = CombinatorialWorld.generate("S64_B192", rcfg, "sparse_causal", "fix-act-01")
        act = FactoredActuation(w.n_sensors)
        rng = stream("fix-act-01", "setup")
        for step in range(16):
            cmd = w.warmup_commands(step)
            res = w.setup(cmd, rng)
            act.observe_events(res["events"])
        s2a = act.estimated_sensor_to_actuator()
        # Every actuator j should map to true sensor w.axes[j]
        for j, true_s in enumerate(w.axes):
            self.assertEqual(s2a[true_s], j)

    def test_placebo_matches_active_identically_and_fixed_uses_budget(self):
        rcfg = CONTRACT["regimes"]["S64_B192"]
        w = CombinatorialWorld.generate("S64_B192", rcfg, "competing_aliased", "fix-placebo-01")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            stage = tdp / "stage"
            stage.mkdir()
            stage_files(stage)
            out = tdp / "out"
            out.mkdir()
            r_act = collect(w, "A-STRUCT", CONTRACT, stage, out, stream_prefix="fix7")
            r_plc = collect(w, "Q-PLACEBO", CONTRACT, stage, out, stream_prefix="fix7")
            r_qf = collect(w, "Q-FIXED", CONTRACT, stage, out, stream_prefix="fix7")
            r_af = collect(w, "A-FIXED", CONTRACT, stage, out, stream_prefix="fix7")

            self.assertEqual(r_act["used_total_actions"], r_plc["used_total_actions"])
            self.assertEqual(r_act["used_probe_actions"], r_plc["used_probe_actions"])
            self.assertEqual(r_act["stopped_early"], r_plc["stopped_early"])

            # Verify forecasts are byte-for-byte identical between A-STRUCT and Q-PLACEBO
            def final_forecasts(arm):
                lines = (out / f"{w.ident}.{arm}.jsonl").read_text(encoding="utf-8").splitlines()
                for line in reversed(lines):
                    obj = json.loads(line)
                    if obj["kind"] == "final_readout":
                        return obj["payload"]["forecasts"]
                raise AssertionError("missing final_readout")

            self.assertEqual(final_forecasts("A-STRUCT"), final_forecasts("Q-PLACEBO"))
            # Verify Q-PLACEBO actually generated and logged placebo questions
            plc_lines = (out / f"{w.ident}.Q-PLACEBO.jsonl").read_text(encoding="utf-8").splitlines()
            pq_count = sum(
                1 for ln in plc_lines
                if json.loads(ln)["kind"] == "design_lock" and json.loads(ln)["payload"].get("placebo_question") is not None
            )
            self.assertGreater(pq_count, 0)

            # Fixed arms never stop early and exhaust budget within 1 probe cost
            self.assertFalse(r_qf["stopped_early"])
            self.assertFalse(r_af["stopped_early"])
            self.assertGreaterEqual(r_qf["used_total_actions"], w.max_actions - 1)
            self.assertGreaterEqual(r_af["used_total_actions"], w.max_actions - 1)

    def test_clone_isolation_and_counterfactual_audit(self):
        rcfg = CONTRACT["regimes"]["S16_B240"]
        w = CombinatorialWorld.generate("S16_B240", rcfg, "iid_null", "fix-cf-01")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            stage = tdp / "stage"
            stage.mkdir()
            stage_files(stage)
            out = tdp / "out"
            out.mkdir()
            r_q = collect(w, "Q-STRUCT", CONTRACT, stage, out, stream_prefix="fix7")
            r_af = collect(w, "A-FIXED", CONTRACT, stage, out, stream_prefix="fix7")
            # IID null should stop early on Q-STRUCT
            self.assertTrue(r_q["stopped_early"])
            cf = counterfactual_continuation_at_stop(
                w, "Q-STRUCT", out / f"{w.ident}.Q-STRUCT.jsonl", CONTRACT, horizon=48
            )
            self.assertIsNotNone(cf)
            self.assertGreater(cf["cf_probes_run"], 0)
            pairs = replay_and_extract_48slot_pairs(
                w, "A-FIXED", out / f"{w.ident}.A-FIXED.jsonl", CONTRACT, horizon=48
            )
            self.assertGreater(len(pairs), 0)

    def test_s1024_worker_fast_and_within_limits(self):
        rcfg = CONTRACT["regimes"]["S1024_B576"]
        w = CombinatorialWorld.generate("S1024_B576", rcfg, "sparse_causal", "fix-s1024-01")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            stage = tdp / "stage"
            stage.mkdir()
            stage_files(stage)
            out = tdp / "out"
            out.mkdir()
            r_q = collect(w, "Q-STRUCT", CONTRACT, stage, out, stream_prefix="fix7")
            r_a = collect(w, "A-STRUCT", CONTRACT, stage, out, stream_prefix="fix7")
            self.assertLess(r_q["worker_cpu_seconds"], CONTRACT["limits"]["worker_cpu_seconds"])
            self.assertLess(r_a["worker_cpu_seconds"], CONTRACT["limits"]["worker_cpu_seconds"])
            self.assertLess(r_q["worker_peak_rss_bytes"], CONTRACT["limits"]["worker_peak_rss_bytes"])


if __name__ == "__main__":
    unittest.main()
