import json
import unittest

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

    def test_independent_normaliser_agrees_on_numerals(self):
        for n in range(8):
            st, nf = db_normalize(db_of_sk(church_term(n)))
            self.assertEqual(st, VerifyStatus.PROVED)
            self.assertEqual(db_decode(nf), n)
            self.assertEqual(db_decode(db_numeral(n)), n)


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
