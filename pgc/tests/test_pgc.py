import json
import unittest
from unittest import mock

from pgc import evaluate
from pgc.core import Core, CoreConfig, Substrate, church_term, _SUCC, _B
from pgc.evaluate import db_decode, db_numeral, db_of_sk, score_lifetime
from pgc.world import World, WorldInterface
from protomind_core.verifier import VerifyStatus, db_normalize

SMALL = dict(periods=2, allocs_per_period=1500000, probes_per_period=8)


class TableInterface:
    """Serves only recorded observations; holds no world object."""

    def __init__(self, n, arities, domains, answers):
        self.n = n
        self._ar = arities
        self._dom = domains
        self._ans = answers
        self.observations = 0

    def arity(self, pid):
        return self._ar[pid]

    def domain(self, pid):
        return self._dom[pid]

    def observe(self, pid, inp):
        self.observations += 1
        return self._ans[(pid, inp)]


class SubstrateTests(unittest.TestCase):
    def test_numerals_decode_to_their_value(self):
        sub = Substrate()
        for n in range(12):
            self.assertEqual(sub.decode(sub.numeral(n)), n)

    def test_successor_and_multiplication_compute_arithmetic(self):
        sub = Substrate()
        succ = sub.intern_term(_SUCC)
        mul = sub.intern_term(_B)
        for n in range(6):
            self.assertEqual(sub.decode(sub.apply(succ, sub.numeral(n), numeric=True)), n + 1)
            for m in range(4):
                r = sub.apply(sub.apply(mul, sub.numeral(n), numeric=True), sub.numeral(m), numeric=True)
                self.assertEqual(sub.decode(r), n * m)

    def test_fallback_counts_a_proved_non_numeral_as_a_mismatch(self):
        phen = next(p for p in World(4246).phenomena if p.arity == 1)
        with mock.patch.dict(evaluate.DB_LIMITS, max_steps=0):
            res = evaluate.check_explanation(phen, "K")
        self.assertGreater(res["fallback"], 0)
        self.assertGreater(res["mismatched"], 0)
        self.assertEqual(res["unresolved"], 0)

    def test_independent_normaliser_agrees_on_numerals(self):
        for n in range(8):
            st, nf = db_normalize(db_of_sk(church_term(n)))
            self.assertEqual(st, VerifyStatus.PROVED)
            self.assertEqual(db_decode(nf), n)
            self.assertEqual(db_decode(db_numeral(n)), n)


_I = (("S", "K"), "K")
_T = (("S", ("K", ("S", _I))), "K")
_C2 = (("S", _B), _I)
_ADD = ((_B, "S"), (_B, _B))


def _compose(f, g):
    return ((_B, f), g)


class ScreeningTests(unittest.TestCase):
    def _core(self, unary_probe):
        core = Core(WorldInterface(World(4244)), CoreConfig(seed=4244, **SMALL))
        core.battery = {1: [unary_probe, 3, 5], 2: [(2, 3), (1, 1), (3, 0)]}
        return core

    def test_binary_functions_are_binary_candidates_whatever_the_unary_probe(self):
        for probe in range(7):
            core = self._core(probe)
            sub = core.sub
            for term in (_ADD, _B, _I):
                e = sub.intern_term(term)
                core.screen(e)
                self.assertIn(e, core.binary_cap, (probe, term))

    def test_construction_limit_failure_does_not_mask_numeric_readout(self):
        core = self._core(2)
        sub = core.sub
        plus3 = _compose(_SUCC, _compose(_SUCC, _SUCC))
        e = sub.intern_term(_compose((_T, _C2), plus3))
        self.assertIsNone(core.out_u(e, 3, numeric=False))
        self.assertEqual(core.out_u(e, 3, numeric=True), 64)


class BoundaryTests(unittest.TestCase):
    def test_core_record_depends_only_on_observations(self):
        world = World(4242)
        real = WorldInterface(world)
        answers = {}
        for p in world.phenomena:
            for inp in real.domain(p.pid):
                answers[(p.pid, inp)] = real.observe(p.pid, inp)
        table = TableInterface(
            real.n, [real.arity(i) for i in range(real.n)], [real.domain(i) for i in range(real.n)], answers
        )
        rec_world = Core(WorldInterface(world), CoreConfig(seed=4242, **SMALL)).run()
        rec_table = Core(table, CoreConfig(seed=4242, **SMALL)).run()
        for rec in (rec_world, rec_table):
            for lg in rec["period_logs"]:
                lg.pop("cpu_sec")
        self.assertEqual(json.dumps(rec_world, sort_keys=True), json.dumps(rec_table, sort_keys=True))


class LifetimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = World(4243)
        cls.full = Core(WorldInterface(cls.world), CoreConfig(seed=4243, **SMALL)).run()

    def test_yoked_controls_promote_as_many_atoms_per_period(self):
        per_period = {}
        for p in self.full["promotions"]:
            per_period[p["period"]] = per_period.get(p["period"], 0) + 1
        for mode in ("intrinsic", "random"):
            rec = Core(WorldInterface(self.world),
                       CoreConfig(seed=4243, reuse=mode, yoke=self.full["promotions"], **SMALL)).run()
            got = {}
            for p in rec["promotions"]:
                got[p["period"]] = got.get(p["period"], 0) + 1
            self.assertEqual(got, per_period, mode)

    def test_acquired_parents_predate_first_construction(self):
        atoms = self.full["atoms"]
        explained = [m for m in atoms.values() if m["source"] == "explanation"]
        self.assertTrue(explained)
        for m in explained:
            self.assertLessEqual(m["first_period"], m["period"])
            for b in m["first_parents"]:
                self.assertLess(atoms[str(b)]["period"], m["first_period"])

    def test_first_construction_records_the_acquired_atom_it_used(self):
        core = Core(WorldInterface(self.world), CoreConfig(seed=4243, **SMALL))
        core.period = 1
        core.enumerate(400000)
        atom = max(core.size_now, key=lambda e: (core.size_now[e], e))
        core._add_atoms([(atom, {"source": "explanation", "pid": 0})])
        core.period = 2
        core.enumerate(core.sub.allocs + 200000)
        built_now = [x for x, (p, s, _m) in core.first.items() if p == 2 and s == 2]
        self.assertTrue(built_now)
        core._add_atoms([(built_now[0], {"source": "explanation", "pid": 1})])
        meta = core.atom_meta[built_now[0]]
        self.assertEqual(meta["first_parents"], [atom])
        self.assertEqual(meta["generation"], 2)

    def test_gen1_promotes_only_explanations_first_built_from_primitives(self):
        rec = Core(WorldInterface(self.world), CoreConfig(seed=4243, reuse="explain_gen1", **SMALL)).run()
        acquired = [m for m in rec["atoms"].values() if m["source"] != "primitive"]
        self.assertTrue(acquired)
        for m in acquired:
            self.assertEqual(m["first_parents"], [])
            self.assertEqual(m["generation"], 1)

    def test_no_reuse_keeps_only_primitives(self):
        rec = Core(WorldInterface(self.world), CoreConfig(seed=4243, reuse="none", **SMALL)).run()
        self.assertEqual(len(rec["library_order"]), 2)

    def test_established_explanations_match_their_observations(self):
        score = score_lifetime(self.world, self.full)
        self.assertGreater(score["n_establish_events"], 0)
        for p in self.full["phenomena"]:
            if p["status"] != "established":
                continue
            ph = self.world.phenomena[p["pid"]]
            for inp, y in p["observations"]:
                truth = ph.truth(inp) if ph.arity == 1 else ph.truth(*inp)
                self.assertEqual(truth, y)


if __name__ == "__main__":
    unittest.main()
