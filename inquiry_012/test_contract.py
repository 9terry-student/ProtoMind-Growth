"""Disposable fixtures check the policy intervention and the evaluator wire."""
import json
from pathlib import Path
import tempfile
import unittest

from inquiry_010.run import source_bytes
from .evaluate import verify_world
from .policy import priorities
from .run import HERE, ROOT, collect_world


class InterventionContract(unittest.TestCase):
    def test_separation_is_between_structure_candidates(self):
        curves = {"RAW": [.05, .50, .50], "ARCHIVE": [.80, .15, .25], "REMAP": [.79, .80, .75]}
        order = [0, 1, 2]
        general = priorities(curves, "RAW_GAP", order)
        rivals = priorities(curves, "RIVAL_GAP", order)
        self.assertEqual(max(general, key=general.get), 0)
        self.assertEqual(max(rivals, key=rivals.get), 1)
        self.assertEqual(list(priorities(curves, "RANDOM", [2, 1, 0])), [2, 1, 0])

    def test_fixture_collect_and_independent_verification(self):
        c = json.loads((HERE / "contract.json").read_bytes())
        with tempfile.TemporaryDirectory(prefix="fix12-") as work:
            output = Path(work)
            stage = output / "wire"
            stage.mkdir()
            for name, path in (("core.py", HERE / "policy.py"), ("prior_policy.py", ROOT / "inquiry_011/policy.py"),
                               ("prior.py", ROOT / "inquiry_010/core.py")):
                (stage / name).write_bytes(source_bytes(path))
            for ident, family in (("fix12-x", "target_follows"), ("fix12-y", "target_retains"),
                                  ("fix12-z", "independent")):
                row = collect_world(output, stage, ident, family, c)
                self.assertEqual(row["guard_probes"], dict.fromkeys(c["samplers"], 48))
                replay = verify_world(output, ident, family, c, row)
                self.assertEqual(set(replay["targets"]), {2, 3})
                with self.assertRaisesRegex(ValueError, "raw file seal"):
                    verify_world(output, ident, family, c, {**row, "sha256": "bad"})


if __name__ == "__main__":
    unittest.main()
