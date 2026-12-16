import json
import os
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


def _strip_cpu(rec):
    for lg in rec["period_logs"]:
        lg.pop("cpu_sec")
        lg.pop("order_cpu_sec")
    return rec


class BoundaryTests(unittest.TestCase):
    def test_core_record_depends_only_on_observations(self):
        for family, order in (("flat", "size"), ("hier", "contrib")):
            world = World(4242, family=family)
            real = WorldInterface(world)
            answers = {}
            for p in world.phenomena:
                for inp in real.domain(p.pid):
                    answers[(p.pid, inp)] = real.observe(p.pid, inp)
            table = TableInterface(
                real.n, [real.arity(i) for i in range(real.n)], [real.domain(i) for i in range(real.n)], answers
            )
            rec_world = _strip_cpu(Core(WorldInterface(world), CoreConfig(seed=4242, order=order, **SMALL)).run())
            rec_table = _strip_cpu(Core(table, CoreConfig(seed=4242, order=order, **SMALL)).run())
            self.assertEqual(json.dumps(rec_world, sort_keys=True), json.dumps(rec_table, sort_keys=True), order)


class OrderTests(unittest.TestCase):
    def test_size_order_reproduces_the_pgc001_core(self):
        path = os.path.join(os.path.dirname(__file__), "..", "results", "engineering_smoke_v2c", "9004_full.json")
        with open(path, encoding="utf-8") as fh:
            ref = json.load(fh)["core"]
        cfg = dict(ref["config"])
        rec = Core(WorldInterface(World(9004)), CoreConfig(**cfg)).run()
        for lg in rec["period_logs"]:
            lg["full_size"] = lg.pop("full_cost")
            lg["started_size"] = lg.pop("started_cost")
            for k in ("max_size", "budget_stop", "visited", "order_cpu_sec", "cpu_sec"):
                lg.pop(k)
        for lg in ref["period_logs"]:
            lg.pop("cpu_sec")
        for k in ("order", "contrib_alpha", "cost_units_per_bit"):
            rec["config"].pop(k)
        self.assertEqual(json.dumps(rec, sort_keys=True), json.dumps(ref, sort_keys=True))

    def test_contribution_order_equals_size_order_before_any_explanation(self):
        world = World(4245, family="hier")
        recs = [Core(WorldInterface(world), CoreConfig(seed=4245, order=o, periods=1, allocs_per_period=1500000)).run()
                for o in ("size", "contrib")]
        size_log, contrib_log = (r["period_logs"][0] for r in recs)
        for k in ("seen", "visited", "evals", "allocs", "established", "max_size", "library"):
            self.assertEqual(size_log[k], contrib_log[k], k)
        self.assertEqual(recs[0]["events"], recs[1]["events"])

    def test_atoms_in_established_explanations_cost_less_until_retracted(self):
        core = Core(WorldInterface(World(4245, family="hier")), CoreConfig(seed=4245, order="contrib", **SMALL))
        K, S = core.sub.K, core.sub.S
        a, b = 1001, 1002
        lib = [K, S, a, b]
        core.expl_tree = {0: [[S, a], [a, K]], 1: [S, a]}
        leaf, app = core.leaf_costs(lib)
        self.assertGreater(app, 0)
        self.assertLess(leaf[a], leaf[b])
        self.assertLess(leaf[S], leaf[K])
        core.expl_tree = {}
        leaf, _ = core.leaf_costs(lib)
        self.assertEqual(len(set(leaf.values())), 1)

    def test_an_atom_reached_more_cheaply_is_used_at_the_cheaper_cost(self):
        core = Core(WorldInterface(World(4245, family="hier")), CoreConfig(seed=4245, order="contrib", **SMALL))
        sub = core.sub
        K, S = sub.K, sub.S
        sk = sub.intern_term(("S", "K"))
        identity = sub.intern_term(_I)
        core.library = [K, S, sk]
        core.expl_tree = {i: [[S, K], [S, K]] for i in range(100)}
        leaf, app = core.leaf_costs(core.library)
        cheapest = min(leaf[S], leaf[K])
        self.assertLess(leaf[S] + leaf[K] + app, leaf[sk])
        # identity reached only through the atom's own leaf would cost more than any 4-leaf construction
        self.assertGreater(leaf[sk] + cheapest + app, 4 * cheapest + 3 * app)
        screened = []
        real = core.screen

        def spy(e):
            screened.append((e, core.size_now[e]))
            real(e)

        core.screen = spy
        core.period = 1
        core.enumerate(sub.allocs + 3000000)
        order = [e for e, _ in screened]
        self.assertIn(identity, order)
        before = [s for _e, s in screened[: order.index(identity)]]
        self.assertTrue(all(s <= 3 for s in before), before)

    def test_contributions_come_only_from_currently_established_explanations(self):
        core = Core(WorldInterface(World(4243, family="hier")), CoreConfig(seed=4243, order="contrib", **SMALL))
        core.run()
        established = {pid for pid, s in enumerate(core.status) if s == "established"}
        self.assertTrue(established)
        self.assertEqual(set(core.expl_tree), established)
        last = {}
        for ev in core.events:
            if ev["type"] == "establish":
                last[ev["pid"]] = ev["tree"]
        for pid in established:
            self.assertEqual(core.expl_tree[pid], last[pid])


class AnalysisTests(unittest.TestCase):
    def test_generation_use_is_read_from_the_establishment_tree_not_the_promoted_atom(self):
        from pgc.analyze_order import n_correct_using_gen2
        atoms = {"0": {"source": "primitive"}, "1": {"source": "primitive"},
                 "5": {"source": "explanation", "generation": 1},
                 "7": {"source": "explanation", "generation": 2},
                 "9": {"source": "explanation", "generation": 2}}
        events = [{"type": "establish", "pid": 0, "tree": [[1, 5], [0, 5]]},
                  {"type": "establish", "pid": 1, "tree": [[1, 7], 0]},
                  {"type": "retract", "pid": 1},
                  {"type": "establish", "pid": 1, "tree": [5, 0]},
                  {"type": "establish", "pid": 2, "tree": [7, 0]}]
        doc = {"core": {"atoms": atoms, "events": events,
                        "phenomena": [{"pid": p, "explanation_tree": 9} for p in range(3)]},
               "evaluator": {"score": {"correct_final": [0, 1, 2]}}}
        self.assertEqual(n_correct_using_gen2(doc), 1)


class SteppingAnalysisTests(unittest.TestCase):
    def test_holm_fails_both_when_the_smaller_p_misses_half_alpha(self):
        from pgc.analyze_stepping import holm
        res = holm({"H1": {"p_one_sided": 0.03, "supported": True},
                    "H2": {"p_one_sided": 0.04, "supported": True}})
        self.assertEqual((res["H1"]["supported"], res["H2"]["supported"]), (False, False))
        res = holm({"H1": {"p_one_sided": 0.02, "supported": True},
                    "H2": {"p_one_sided": 0.04, "supported": True}})
        self.assertEqual((res["H1"]["supported"], res["H2"]["supported"]), (True, True))

    def test_ceiling_holds_at_exactly_ninety_percent(self):
        from pgc.analyze_stepping import at_ceiling
        self.assertTrue(at_ceiling(117, 130))
        self.assertFalse(at_ceiling(116, 130))

    def test_ceiling_is_read_before_the_hypotheses(self):
        from pgc.analyze_stepping import registered_reading
        self.assertTrue(registered_reading(True, True, True, True).startswith("inconclusive"))
        self.assertTrue(registered_reading(False, True, True, False).startswith("stepping stones did not"))
        self.assertTrue(registered_reading(False, True, True, True).startswith("stepping-stone dependent"))

    def test_swapped_world_directories_are_rejected(self):
        from pgc.analyze_stepping import check_families
        doc = {"world_family": "hier_ablate"}
        with self.assertRaises(ValueError):
            check_families({"hier": {(1, "full"): doc}, "ablate": {}})
        check_families({"hier": {}, "ablate": {(1, "full"): doc}})


class HierWorldTests(unittest.TestCase):
    def test_derived_phenomena_sit_one_step_above_their_parents(self):
        for seed in (4242, 4243):
            world = World(seed, family="hier")
            self.assertEqual(sorted(p.pid for p in world.phenomena), list(range(32)))
            roots = [p for p in world.phenomena if not p.parents]
            self.assertEqual(len(roots), 11)
            for p in world.phenomena:
                if p.parents:
                    self.assertEqual(p.depth, 1 + max(q.depth for q in p.parents))
                else:
                    self.assertEqual(p.depth, 0)
            self.assertEqual([d["expr"] for d in world.describe()],
                             [d["expr"] for d in World(seed, family="hier").describe()])

    def test_ablation_replaces_only_the_first_derived_rung(self):
        from pgc.world import ABLATED_DEPTH, expr_size
        for seed in (4242, 4243, 9351):
            hier, abl = World(seed, family="hier"), World(seed, family="hier_ablate")
            hier_tables = {p.obs_table for p in hier.phenomena}
            n_targets = 0
            for h, a in zip(hier.phenomena, abl.phenomena):
                self.assertEqual((h.pid, h.arity), (a.pid, a.arity))
                if h.depth != ABLATED_DEPTH:
                    n_targets += h.depth > ABLATED_DEPTH
                    self.assertEqual((a.expr, a.depth, a.filler), (h.expr, h.depth, False))
                    self.assertTrue(all(q.depth != ABLATED_DEPTH and not q.filler for q in a.parents))
                    self.assertEqual({q.pid for q in a.parents},
                                     {q.pid for q in h.parents if q.depth != ABLATED_DEPTH})
                else:
                    self.assertTrue(a.filler)
                    self.assertEqual((a.parents, a.depth), ((), 0))
                    self.assertNotIn(a.obs_table, hier_tables)
                    # no filler of these seeds needs a larger size than the phenomenon it replaces
                    self.assertEqual(expr_size(a.expr), expr_size(h.expr))
            self.assertGreater(n_targets, 0)
            self.assertEqual(len({p.obs_table for p in abl.phenomena}), 32)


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
