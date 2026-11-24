"""Disposable fixtures verify 013 stratified sampling, weighting, and evaluator seal."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from inquiry_010.run import source_bytes
from .evaluate import audit
from .policy import gains_from_trial, plan
from .run import HERE, ROOT, collect_world


class CoverageWeightingContract(unittest.TestCase):
    def test_stratified_plan_and_weighting_separate_selection_from_estimation(self):
        c = {
            "screen": 4,
            "verify": 4,
            "strata_quotas": {"screen": [3, 1], "verify": [3, 1]},
        }
        # 8 live contexts: 0..3 have large rival gap, 4..7 have zero rival gap
        grids = {
            "RAW": [0.5] * 8,
            "ARCHIVE": [0.9, 0.9, 0.9, 0.9, 0.8, 0.8, 0.8, 0.8],
            "REMAP": [0.1, 0.1, 0.1, 0.1, 0.8, 0.8, 0.8, 0.8],
        }
        order = list(range(8))
        lottery = [7, 3, 6, 2, 5, 1, 4, 0]
        top_spec = plan(grids, "TOP_GAP", order, lottery, c)
        rand_spec = plan(grids, "RANDOM", order, lottery, c)
        strat_spec = plan(grids, "STRATIFIED", order, lottery, c)
        self.assertEqual(top_spec["conditions"]["screen"], [0, 1, 2, 3])
        self.assertEqual(top_spec["high_fraction"], None)
        self.assertEqual(rand_spec["conditions"]["screen"], [7, 3, 6, 2])
        self.assertEqual(strat_spec["high"], [0, 1, 2, 3])
        self.assertAlmostEqual(strat_spec["high_fraction"], 0.5)
        self.assertEqual(len(strat_spec["conditions"]["screen"]), 4)
        self.assertEqual(len(set(strat_spec["conditions"]["screen"]) & set(strat_spec["high"])), 3)
        self.assertEqual(len(set(strat_spec["conditions"]["screen"]) - set(strat_spec["high"])), 1)
        self.assertFalse(set(strat_spec["conditions"]["screen"]) & set(strat_spec["conditions"]["verify"]))

        # Verify weighted estimator reweights 3:1 oversampled high stratum back to 0.5:0.5 population
        observed = [(0, 1), (1, 1), (2, 1), (4, 0)]
        unw = gains_from_trial(grids, observed, set(), None)
        w = gains_from_trial(grids, observed, {0, 1, 2, 3}, 0.5)
        hi_gain = math.log(0.9) - math.log(0.5)
        lo_gain = math.log(0.2) - math.log(0.5)
        self.assertAlmostEqual(unw["ARCHIVE"], (3 * hi_gain + lo_gain) / 4, places=12)
        self.assertAlmostEqual(w["ARCHIVE"], 0.5 * hi_gain + 0.5 * lo_gain, places=12)

    def test_disposable_fixture_collect_and_audit(self):
        c = json.loads((HERE / "contract.json").read_bytes())
        with tempfile.TemporaryDirectory(prefix="fix13-") as work:
            output = Path(work)
            stage = output / "wire"
            stage.mkdir()
            for name, path in (
                ("core.py", HERE / "policy.py"),
                ("prior012.py", ROOT / "inquiry_012/policy.py"),
                ("prior_policy.py", ROOT / "inquiry_011/policy.py"),
                ("prior.py", ROOT / "inquiry_010/core.py"),
            ):
                (stage / name).write_bytes(source_bytes(path))
            for ident, family in (
                ("fix13-f", "target_follows"),
                ("fix13-r", "target_retains"),
                ("fix13-n", "iid_shift"),
            ):
                row = collect_world(output, stage, ident, family, c)
                self.assertEqual(row["guard_probes"], dict.fromkeys(c["samplers"], 48))
                replay = audit(output, ident, family, c, row)
                self.assertEqual(set(replay["targets"]), {2, 3})
                with self.assertRaisesRegex(ValueError, "world archive seal"):
                    audit(output, ident, family, c, {**row, "sha256": "bad"})


if __name__ == "__main__":
    unittest.main()
