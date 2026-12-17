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


class ProbeLogTests(unittest.TestCase):
    def test_unresolved_predictions_separate_limit_failures_from_non_numerals(self):
        from pgc import core as core_module
        core = Core(WorldInterface(World(4245, family="hier")), CoreConfig(seed=4245, **SMALL))
        pid = next(p for p in range(core.n) if core.arity[p] == 1)
        x, x2 = core.domain[pid][2], core.domain[pid][3]
        core.sub.numeral(x)
        core.sub.numeral(x2)
        # K applied to a numeral terminates in a constant function, which is no numeral
        self.assertIsNone(core.predict(core.sub.K, pid, x))
        self.assertEqual(core.unresolved(core.sub.K, pid, x), "non_numeral")
        succ = core.sub.intern_term(_SUCC)
        self.assertEqual(core.predict(succ, pid, x), x + 1)
        with mock.patch.dict(core_module.NUMERIC_LIMITS, max_steps=1, max_allocs=1):
            self.assertIsNone(core.predict(succ, pid, x2))
        self.assertEqual(core.unresolved(succ, pid, x2), "limit")

    def test_each_probe_records_where_the_top_candidates_split_and_which_survived(self):
        world = World(4245, family="hier")
        rec = Core(WorldInterface(world), CoreConfig(seed=4245, periods=3, allocs_per_period=1500000)).run()
        probes = [ev for ev in rec["events"] if ev["type"] == "probe"]
        self.assertEqual(len(probes), sum(sum(lg["probes"].values()) for lg in rec["period_logs"]))
        self.assertIn("question", {ev["kind"] for ev in probes})
        plans = {ev["period"]: ev for ev in rec["events"] if ev["type"] == "probe_plan"}
        self.assertEqual(sorted(plans), [lg["period"] for lg in rec["period_logs"]])
        for period, plan in plans.items():
            self.assertEqual(plan["chosen"], [ev["pid"] for ev in probes if ev["period"] == period])
            split = {row[0]: row for row in plan["open_split"]}
            for ev in probes:
                if ev["period"] == period and ev["kind"] != "spot_check":
                    self.assertEqual(split[ev["pid"]][1:], [ev["kind"], ev["disagreement"]["max_distinct"],
                                                            ev["disagreement"]["inputs_split"]])
        for ev in probes:
            inp = ev["input"]
            truth = world.phenomena[ev["pid"]].truth(*inp) if isinstance(inp, list) else world.phenomena[ev["pid"]].truth(inp)
            self.assertEqual(ev["observed"], truth)
            survived = [e for e, y in zip(ev["top"], ev["top_predictions"]) if y == ev["observed"]]
            self.assertLessEqual(ev["candidates_after"], ev["candidates_before"])
            self.assertLessEqual(len(survived), ev["candidates_after"])
            if survived:
                # screening only removes candidates, so the first surviving top candidate leads
                self.assertEqual(ev["lead_after"], survived[0])
            self.assertEqual([k is None for k in ev["top_unresolved"]], [y is not None for y in ev["top_predictions"]])
            self.assertEqual(ev["top_sizes"], sorted(ev["top_sizes"]))
            self.assertLess(ev["n_obs"], len(world.phenomena[ev["pid"]].obs_table))
            if ev["kind"] == "question":
                self.assertEqual(len(set(ev["top_predictions"])), ev["disagreement"]["max_distinct"])
                self.assertGreaterEqual(ev["disagreement"]["inputs_split"], 1)


class OrderTests(unittest.TestCase):
    def test_size_order_reproduces_the_pgc001_core(self):
        path = os.path.join(os.path.dirname(__file__), "..", "results", "engineering_smoke_v2c", "9004_full.json")
        with open(path, encoding="utf-8") as fh:
            ref = json.load(fh)["core"]
        cfg = dict(ref["config"])
        rec = Core(WorldInterface(World(9004)), CoreConfig(**cfg)).run()
        rec["events"] = [ev for ev in rec["events"] if ev["type"] not in ("probe", "probe_plan")]
        for lg in rec["period_logs"]:
            lg["full_size"] = lg.pop("full_cost")
            lg["started_size"] = lg.pop("started_cost")
            for k in ("max_size", "budget_stop", "visited", "order_cpu_sec", "cpu_sec", "allocs_after_enumeration"):
                lg.pop(k)
        for lg in ref["period_logs"]:
            lg.pop("cpu_sec")
        for k in ("order", "contrib_alpha", "cost_units_per_bit", "fork_period", "withdraw"):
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


class WithdrawTests(unittest.TestCase):
    """End-to-end through pgc.run on a small budget: the arms share their history up to the
    fork, and withdrawn atoms and hypotheses built on them stay out of later search."""

    @classmethod
    def setUpClass(cls):
        import tempfile
        from pgc.run import run_one
        cls.dir = tempfile.mkdtemp()
        budget = dict(periods=4, allocs_per_period=1500000, probes_per_period=8)
        cls.docs = {}
        for cond in ("full", "full_keep", "full_control", "full_remove"):
            path, _ = run_one(4245, cond, cls.dir, budget, "hier", False)
            with open(path, encoding="utf-8") as fh:
                cls.docs[cond] = json.load(fh)

    def test_keep_arm_is_the_unchanged_full_core(self):
        full, keep = (_strip_cpu(self.docs[c]["core"]) for c in ("full", "full_keep"))
        for rec in (full, keep):
            for k in ("fork_period", "withdraw"):
                rec["config"].pop(k)
        self.assertEqual(json.dumps(full, sort_keys=True), json.dumps(keep, sort_keys=True))
        self.assertTrue(self.docs["full_keep"]["evaluator"]["intervention"]["parent_atoms"])

    def test_arms_share_the_history_up_to_the_fork(self):
        from pgc.analyze_withdraw import ARMS, history_identical
        docs = {(1, a): self.docs[a] for a in ARMS}
        self.assertTrue(history_identical(docs, 1))

    def test_withdrawn_atoms_and_hypotheses_built_on_them_stay_out_of_later_search(self):
        from pgc.analyze_withdraw import leaves
        keep_lib = self.docs["full_keep"]["core"]["library_order"]
        for cond in ("full_control", "full_remove"):
            core = self.docs[cond]["core"]
            parent = set(self.docs[cond]["evaluator"]["intervention"]["parent_atoms"])
            (wd,) = [ev for ev in core["events"] if ev["type"] == "withdraw"]
            self.assertEqual(set(wd["atoms"]), parent)
            self.assertFalse(parent & set(core["library_order"]))
            for ev in core["events"]:
                if ev["type"] == "establish" and ev["period"] > wd["period"] - 1:
                    self.assertFalse(parent & set(leaves(ev["tree"])), cond)
            self.assertFalse(parent & {p["eid"] for p in core["promotions"] if p["period"] >= wd["period"]})
            if cond == "full_control":
                controls = [int(a) for a, m in core["atoms"].items() if m["source"] == "control_matched_size"]
                self.assertEqual(sorted(controls), sorted(wd["controls"]))
                self.assertEqual(len(controls), len(parent))
                self.assertEqual(sorted(core["atoms"][str(c)]["size_at_promotion"] for c in controls),
                                 sorted(core["atoms"][str(a)]["size_at_promotion"] for a in parent))
            else:
                self.assertFalse(wd["controls"])
        self.assertTrue(parent <= set(keep_lib))

    def test_dropped_hypotheses_return_when_rebuilt_and_controls_carry_no_withdrawn_knowledge(self):
        from pgc.core import _flatten
        from pgc.evaluate import parent_atoms
        world = World(4245, family="hier")
        cfg = CoreConfig(seed=4245, periods=4, allocs_per_period=1500000, fork_period=2, withdraw="control")
        core = Core(WorldInterface(world), cfg, lambda c: parent_atoms(world, c)[1])
        seen = {}
        real = core.withdraw

        def spy(atoms):
            seen["before"] = {e for c in core.cands for e in c} | {e for e in core.expl if e is not None}
            real(atoms)
            seen["dropped"] = seen["before"] - {e for c in core.cands for e in c} - set(core.expl)
            seen["gone"] = set(core.withdrawn)

        core.withdraw = spy
        rec = core.run()
        self.assertTrue(seen["dropped"])
        rebuilt = [e for e in seen["dropped"] if e in core.screened]
        self.assertTrue(rebuilt)
        for e in rebuilt:
            for pid in range(core.n):
                if core.consistent(e, pid):
                    self.assertIn(e, core.cands[pid])
        controls = [int(a) for a, m in rec["atoms"].items() if m["source"] == "control_matched_size"]
        self.assertEqual(len(controls), len(seen["gone"]))
        for c in controls:
            meta = rec["atoms"][str(c)]
            self.assertNotIn(c, seen["before"])
            self.assertFalse(seen["gone"] & set(_flatten(meta["tree"])))
            self.assertFalse(seen["gone"] & set(meta["first_parents"]))

    def test_analysis_stops_when_a_world_lacks_an_arm(self):
        import tempfile
        from pgc.analyze_withdraw import ARMS, analyze
        d = tempfile.mkdtemp()
        for seed, arms in ((1, ARMS), (2, ARMS[:2])):
            for a in arms:
                doc = dict(self.docs[a], world_seed=seed)
                with open(os.path.join(d, f"{seed}_{a}.json"), "w", encoding="utf-8") as fh:
                    json.dump(doc, fh)
        out = analyze(d)
        self.assertEqual(out["incomplete_seeds"], [2])
        self.assertNotIn("H_keep_vs_control", out)

    def test_floor_and_ceiling_boundaries(self):
        from pgc.analyze_withdraw import at_ceiling, at_floor
        self.assertTrue(at_floor(9, 10))
        self.assertFalse(at_floor(10, 10))
        self.assertTrue(at_ceiling(117, 117, 130))
        self.assertFalse(at_ceiling(117, 116, 130))

    def test_reading_floor_comes_before_ceiling_and_the_primary_test(self):
        from pgc.analyze_withdraw import registered_reading
        self.assertTrue(registered_reading(True, True, True).startswith("inconclusive at floor"))
        self.assertTrue(registered_reading(False, True, True).startswith("inconclusive at ceiling"))
        self.assertTrue(registered_reading(False, False, True).startswith("parent knowledge needed"))


class SplitTests(unittest.TestCase):
    """PGC-005 end-to-end on a small budget: four arms share the history to the fork and the
    same split; each withdraws its own half."""

    @classmethod
    def setUpClass(cls):
        import tempfile
        from pgc.analyze_split import ARMS
        from pgc.run import run_one
        cls.dir = tempfile.mkdtemp()
        budget = dict(periods=4, allocs_per_period=1500000, probes_per_period=8)
        cls.docs = {}
        for arm in ARMS:
            path, _ = run_one(4245, arm, cls.dir, budget, "hier", False)
            with open(path, encoding="utf-8") as fh:
                cls.docs[arm] = json.load(fh)

    def test_arms_share_history_and_withdraw_their_own_half(self):
        from pgc.analyze_split import ARMS, HALF
        from pgc.analyze_withdraw import history_identical
        self.assertTrue(history_identical({(1, a): self.docs[a] for a in ARMS}, 1, ARMS))
        for arm in ARMS:
            core = self.docs[arm]["core"]
            sp = self.docs[arm]["evaluator"]["intervention"]
            (wd,) = [ev for ev in core["events"] if ev["type"] == "withdraw"]
            self.assertEqual(sorted(wd["atoms"]), sorted(sp[HALF[arm]]))
            other = "B" if HALF[arm] == "A" else "A"
            self.assertTrue(set(sp[other]) <= set(core["library_order"]))
            self.assertEqual(len(wd["controls"]), len(sp[HALF[arm]]) if arm.endswith("control") else 0)

    def test_split_groups_lie_inside_their_half_and_meet_the_tolerance(self):
        sp = self.docs["split_a_control"]["evaluator"]["intervention"]
        a, b, kept = set(sp["A"]), set(sp["B"]), set(sp["kept"])
        self.assertFalse(sp["no_split"])
        self.assertTrue(a and b and not a & b)
        self.assertEqual(a | b | kept, set(sp["parent_atoms"]))
        self.assertEqual(min(a | b), min(a))
        links = {int(p): set(v) for p, v in sp["parent_links"].items()}
        self.assertEqual(set(sp["targets_A"]), {p for p, s in links.items() if s <= a})
        self.assertEqual(set(sp["targets_B"]), {p for p, s in links.items() if s <= b})
        self.assertTrue(sp["fallback"] or max(sp["imbalance"].values()) <= sp["tolerance"])

    @staticmethod
    def _fork(sizes, children):
        """A fork state with established parents 1..k explained by acquired atoms 100+i of the
        given promotion sizes, open children with the given parent pids, and no candidates."""
        from types import SimpleNamespace
        from pgc.world import Phenomenon
        n = 20
        ph = [Phenomenon(i, 1, ("x",), (i,), 4, (), 0) for i in range(n)]
        for c, parents in children.items():
            ph[c].parents = tuple(ph[q] for q in parents)
            ph[c].depth = 1
        atoms = {100 + i: {"source": "explanation", "size_at_promotion": s} for i, s in enumerate(sizes, 1)}
        status = ["open"] * n
        expl = [None] * n
        for i in range(1, len(sizes) + 1):
            status[i], expl[i] = "established", 100 + i
        core = SimpleNamespace(library=[0, 1] + list(atoms), n=n, status=status, expl=expl, atom_meta=atoms,
                               cands=[[] for _ in range(n)])
        return SimpleNamespace(phenomena=ph), core

    def test_split_takes_the_most_targets_within_tolerance(self):
        from pgc.evaluate import parent_split
        world, core = self._fork([5, 5, 5, 5], {10: [1], 11: [2], 12: [3], 13: [4], 14: [1, 3]})
        sp = parent_split(world, core)
        # {101,103} vs {102,104}: targets 3 vs 2 (imbalance 1/3); any split covering child 14
        # needs 101 and 103 together, and a 3-vs-1 split of atoms has imbalance 2/3
        self.assertEqual((sp["A"], sp["B"]), ([101, 103], [102, 104]))
        self.assertEqual((sp["targets_A"], sp["targets_B"], sp["unscored"]), ([10, 12, 14], [11, 13], []))
        self.assertFalse(sp["fallback"])
        self.assertAlmostEqual(max(sp["imbalance"].values()), 1 / 3)

    def test_split_falls_back_or_reports_no_split(self):
        from pgc.evaluate import parent_split
        world, core = self._fork([1, 10], {10: [1], 11: [2]})
        sp = parent_split(world, core)
        self.assertTrue(sp["fallback"])
        self.assertAlmostEqual(sp["imbalance"]["atom_size"], 0.9)
        world, core = self._fork([5], {10: [1]})
        sp = parent_split(world, core)
        self.assertTrue(sp["no_split"])
        self.assertEqual((sp["A"], sp["B"], sp["targets_A"]), ([], [], []))

    def test_analysis_reads_specificity_from_the_arms(self):
        import copy
        import tempfile
        from pgc.analyze_split import ARMS, HALF, analyze
        from pgc.analyze_withdraw import final_trees
        sp = self.docs["split_a_control"]["evaluator"]["intervention"]
        ta, tb = set(sp["targets_A"]), set(sp["targets_B"])

        def write(identified):
            d = tempfile.mkdtemp()
            for seed in range(1, 11):
                for arm in ARMS:
                    doc = copy.deepcopy(self.docs[arm])
                    doc["world_seed"] = seed
                    got = sorted(identified(HALF[arm]))
                    established = final_trees(doc)
                    # a correct final explanation is an established one; add it after the fork
                    doc["core"]["events"] += [{"type": "establish", "period": 4, "pid": p, "eid": 0, "tree": 0}
                                              for p in got if p not in established]
                    doc["evaluator"]["score"]["correct_final"] = got
                    doc["evaluator"]["score"]["n_correct_final"] = len(got)
                    with open(os.path.join(d, f"{seed}_{arm}.json"), "w", encoding="utf-8") as fh:
                        json.dump(doc, fh)
            return analyze(d)

        # each arm identifies the targets of the half it kept: the loss falls only on the withdrawn half's children
        out = write(lambda half: tb if half == "A" else ta)
        self.assertEqual((out["H_specificity"]["wins"], out["H_specificity"]["mean_diff"]), (10, len(ta) + len(tb)))
        self.assertTrue(out["registered_reading"].startswith("specific"))
        # each arm identifies only the withdrawn half's children: nothing with its own parents kept
        out = write(lambda half: ta if half == "A" else tb)
        self.assertEqual(out["H_specificity"]["mean_diff"], -(len(ta) + len(tb)))
        self.assertTrue(out["registered_reading"].startswith("inconclusive at floor"))
        # both arms identify the same children: no difference
        out = write(lambda half: ta)
        self.assertEqual((out["H_specificity"]["ties"], out["floor"], out["ceiling"]), (10, False, False))
        self.assertTrue(out["registered_reading"].startswith("specificity not shown"))

    def test_specificity_contrast_counts_own_minus_other_withdrawal_loss(self):
        from pgc.analyze_split import target_difference

        def doc(correct):
            return {"evaluator": {"intervention": {"targets_A": [1, 2], "targets_B": [3, 4]},
                                  "score": {"correct_final": correct}}}
        # withdrawing A loses both A-targets; withdrawing B loses one B-target
        arm_a, arm_b = doc([3, 4]), doc([1, 2, 3])
        self.assertEqual(target_difference(arm_b) - target_difference(arm_a), (2 - 0) - (1 - 2))

    def test_analysis_stops_when_a_world_lacks_an_arm(self):
        import tempfile
        from pgc.analyze_split import ARMS, analyze
        d = tempfile.mkdtemp()
        for seed, arms in ((1, ARMS), (2, ARMS[:3])):
            for a in arms:
                with open(os.path.join(d, f"{seed}_{a}.json"), "w", encoding="utf-8") as fh:
                    json.dump(dict(self.docs[a], world_seed=seed), fh)
        out = analyze(d)
        self.assertEqual(out["incomplete_seeds"], [2])
        self.assertNotIn("H_specificity", out)

    def test_floor_then_ceiling_then_primary(self):
        from pgc.analyze_split import at_ceiling, at_floor, registered_reading
        self.assertTrue(at_floor(9, 10))
        self.assertFalse(at_floor(10, 10))
        self.assertTrue(at_ceiling(90, 90, 100))
        self.assertFalse(at_ceiling(90, 89, 100))
        self.assertTrue(registered_reading(True, True, True).startswith("inconclusive at floor"))
        self.assertTrue(registered_reading(False, True, True).startswith("inconclusive at ceiling"))
        self.assertTrue(registered_reading(False, False, True).startswith("specific"))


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


class WideWorldTests(unittest.TestCase):
    def test_itf_is_the_church_flip_iteration_the_core_computes(self):
        from pgc.sk_translate import abstract
        from pgc.world import evaluate as world_value
        flip = abstract("$n", (("$n", ("K", church_term(0))), church_term(1)))
        itf = abstract("$a", abstract("$b", (("$a", flip), "$b")))
        sub = Substrate()
        term = sub.intern_term(itf)
        for a in range(7):
            for b in range(5):
                r = sub.apply(sub.apply(term, sub.numeral(a), numeric=True), sub.numeral(b), numeric=True)
                self.assertEqual(sub.decode(r), world_value(("itf", ("x",), ("y",)), a, b))

    def test_iterflip_worlds_keep_only_admissible_tables_that_need_itf(self):
        from pgc.world import WIDE_DOMAIN, WIDE_EXTRA, iterflip_admissible, min_levels, table
        from pgc.world import ITERFLIP_FREE_OPS, ITERFLIP_MAX_SIZE
        for seed in (4242, 4243):
            world = World(seed, family="iterflip")
            self.assertEqual(sorted(p.arity for p in world.phenomena), [1] * 24 + [2] * 8)
            for p in world.phenomena:
                extra = table(p.expr, p.arity, WIDE_EXTRA[p.arity])
                self.assertTrue(iterflip_admissible(p.obs_table, extra, p.arity, frozenset()))
                free = min_levels(p.arity, ITERFLIP_MAX_SIZE[p.arity], ITERFLIP_FREE_OPS,
                                  WIDE_DOMAIN[p.arity])
                self.assertNotIn(p.obs_table, free)
            for arity in (1, 2):
                tables = [p.obs_table for p in world.phenomena if p.arity == arity]
                self.assertEqual(len(set(tables)), len(tables))

    def test_locked_inputs_are_neither_offered_nor_observable(self):
        from pgc.world import WIDE_DOMAIN, locked_inputs
        for family in ("iterflip", "parsel"):
            for seed in (4242, 4243):
                iface = WorldInterface(World(seed, family=family))
                for pid in range(iface.n):
                    arity = iface.arity(pid)
                    locked = locked_inputs(seed, arity)
                    self.assertEqual(set(iface.domain(pid)), set(WIDE_DOMAIN[arity]) - set(locked))
                    with self.assertRaises(ValueError):
                        iface.observe(pid, locked[0])
                self.assertEqual(iface.observations, 0)

    def test_sel_is_the_church_parity_selection_the_core_computes(self):
        from pgc.sk_translate import abstract
        from pgc.world import evaluate as world_value
        true, false = "K", ("K", (("S", "K"), "K"))
        neg = abstract("$b", (("$b", false), true))
        sel = abstract("$a", abstract("$p", abstract("$q", (((("$a", neg), true), "$p"), "$q"))))
        sub = Substrate()
        term = sub.intern_term(sel)
        for a in range(7):
            for p, q in ((0, 3), (5, 2), (4, 4)):
                r = sub.apply(sub.apply(sub.apply(term, sub.numeral(a), numeric=True), sub.numeral(p),
                                        numeric=True), sub.numeral(q), numeric=True)
                self.assertEqual(sub.decode(r), world_value(("sel", ("x",), ("c", p), ("c", q)), a))

    def test_holdout_scoring_separates_correct_wrong_and_open_and_counts_locked_observations(self):
        from pgc.inq_pilot import determined, score_wide
        from pgc.sk_translate import ADD, abstract
        from pgc.world import allowed_inputs, locked_inputs
        world = World(4242, family="parsel")
        unary = [p for p in world.phenomena if p.arity == 1][:3]
        true, false = "K", ("K", (("S", "K"), "K"))
        neg = abstract("$b", (("$b", false), true))

        def line(e):
            return ((ADD, ((_B, church_term(e[1][1][1])), "$x")), church_term(e[2][1]))

        def term(p, swap=False):
            even, odd = line(p.expr[2]), line(p.expr[3])
            if swap:
                even, odd = odd, even
            return abstract("$x", (((("$x", neg), true), even), odd))

        def tree(t):
            return {"K": 0, "S": 1}[t] if isinstance(t, str) else [tree(t[0]), tree(t[1])]

        allowed, locked = allowed_inputs(4242, 1), locked_inputs(4242, 1)

        def entry(p, status, sk, extra=()):
            return {"pid": p.pid, "status": status, "explanation_tree": tree(sk) if sk else None,
                    "observations": [[x, p.truth(x)] for x in allowed[:4] + tuple(extra)]}

        rec = {"atoms": {"0": {"source": "primitive", "label": "K"}, "1": {"source": "primitive", "label": "S"}},
               "events": [],
               "phenomena": [entry(unary[0], "established", term(unary[0])),
                             entry(unary[1], "established", term(unary[1], swap=True)),
                             entry(unary[2], "open", None, extra=(locked[0],))]}
        score = score_wide(world, rec)
        self.assertEqual([r["class"] for r in score["phenomena"]], ["C_lock", "F_lock", "U"])
        self.assertEqual(score["outside_allowed_observations"], 1)
        p = unary[0]
        self.assertTrue(determined("parsel", 1, {x: p.truth(x) for x in allowed}, locked))
        self.assertFalse(determined("parsel", 1, {}, locked))

    def test_parsel_draws_coefficients_in_the_registered_order(self):
        import random as _random
        from pgc.world import PARSEL_SELECTORS, parsel_draw
        line = lambda a, b: ("add", ("mul", ("c", a), ("x",)), ("c", b))
        plane = lambda a, c, b: ("add", ("add", ("mul", ("c", a), ("x",)), ("mul", ("c", c), ("y",))), ("c", b))
        for seed in range(20):
            spec = _random.Random(seed)
            ae, ao, be, bo = spec.randrange(4), spec.randrange(4), spec.randrange(12), spec.randrange(12)
            self.assertEqual(parsel_draw(_random.Random(seed), 1), ("sel", ("x",), line(ae, be), line(ao, bo)))
            spec = _random.Random(seed)
            s = spec.choice(PARSEL_SELECTORS[2])
            a1, c1, b1, a2, c2, b2 = (spec.randrange(n) for n in (2, 2, 8, 2, 2, 8))
            self.assertEqual(parsel_draw(_random.Random(seed), 2), ("sel", s, plane(a1, c1, b1), plane(a2, c2, b2)))

    def test_diagnostic_search_finds_a_table_that_a_small_term_computes(self):
        from pgc.inq_diagnose import Search
        from pgc.world import WIDE_DOMAIN, WIDE_EXTRA
        succ = {"key": ("t", 0), "arity": 1, "table": tuple(x + 1 for x in WIDE_DOMAIN[1]),
                "extra": tuple(x + 1 for x in WIDE_EXTRA[1])}
        search = Search([succ], cap_sec=600, max_size=6)
        search.search()
        found = search.found[("t", 0)]
        self.assertLessEqual(found["cost"], 5)
        self.assertTrue(found["exact_on_extra"])
        self.assertEqual([search.value(found["element"], 1, x) for x in WIDE_DOMAIN[1]], list(succ["table"]))

    def test_parsel_worlds_keep_only_tables_that_are_neither_affine_nor_periodic(self):
        from pgc.world import WIDE_DOMAIN, WIDE_EXTRA, affine, parsel_admissible, periodic, table
        for seed in (4242, 4243):
            world = World(seed, family="parsel")
            self.assertEqual(sorted(p.arity for p in world.phenomena), [1] * 24 + [2] * 8)
            for p in world.phenomena:
                dom = WIDE_DOMAIN[p.arity]
                extra = table(p.expr, p.arity, WIDE_EXTRA[p.arity])
                self.assertTrue(parsel_admissible(p.obs_table, extra, p.arity, frozenset()))
                self.assertFalse(affine(p.obs_table, p.arity, dom))
                self.assertFalse(periodic(p.obs_table, p.arity, dom))
            for arity in (1, 2):
                tables = [p.obs_table for p in world.phenomena if p.arity == arity]
                self.assertEqual(len(set(tables)), len(tables))

    def test_teacher_minimum_equals_exhaustive_search(self):
        import itertools
        import random as _random
        from pgc.inq_screen import _hits
        rng = _random.Random(7)
        for _ in range(200):
            n_inputs, n_tables = rng.randint(1, 6), rng.randint(1, 12)
            truth = tuple(rng.randrange(2) for _ in range(n_inputs))
            others = [tuple(rng.randrange(2) for _ in range(n_inputs)) for _ in range(n_tables)]
            members = [truth] + others
            eq = {j: {} for j in range(n_inputs)}
            for m, u in enumerate(members):
                for j in range(n_inputs):
                    eq[j][u[j]] = eq[j].get(u[j], 0) | 1 << m
            bad = sum(1 << m for m, u in enumerate(members) if u != truth)
            got = next((k for k in range(n_inputs + 1) if _hits(bad, k, range(n_inputs), eq, truth)), None)
            want = next((k for k in range(n_inputs + 1)
                         if any(all(any(u[j] != truth[j] for j in s) for u in members if u != truth)
                                for s in itertools.combinations(range(n_inputs), k))), None)
            self.assertEqual(got, want)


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
