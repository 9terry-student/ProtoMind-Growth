import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fkc045 import run


class CoverageReferenceTests(unittest.TestCase):
    def test_random_addition_checks_the_final_reducing_pool(self):
        rules = [{"lhs": [1, ["V", 0]], "rhs": 3}]
        relations = [([1, 2], 3)]
        candidate = {"lhs": [1, 2], "rhs": 3}
        core = SimpleNamespace(
            online_theory=SimpleNamespace(active_red=rules),
            _online_endo_state=SimpleNamespace(active_tier1_sorted=lambda: relations),
            cfg=SimpleNamespace(online_revision_rw_steps=6),
        )
        collector = SimpleNamespace(last_cycle={
            "base_keys": [],
            "expansion_pool_red": [],
            "experience": relations,
            "expansion": {"gate": {"experience_decisions": [candidate]}},
        })
        coverage_type = run.C._ExperienceCoverage

        class FaultyCoverage(coverage_type):
            def contributes_add(self, lhs, rhs, prio):
                if self.rules and (lhs, rhs) == ([1, 2], 3):
                    return {"incorrect": True}
                return super().contributes_add(lhs, rhs, prio)

        with patch.object(run.C, "_ExperienceCoverage", FaultyCoverage):
            observed = run._coverage_reference(core, collector, {"coverage_reference_random_add_probes": 1}, random.Random(1))
        self.assertEqual(observed["mismatches"], 1)
