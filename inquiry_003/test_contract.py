"""Open/locked execution and predeclared inference checks on disposable worlds."""
import copy
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from world_discovery_b.record import verified_records
from world_discovery_b.worlds import stream
from .core_worker import Actuation, Inquiry
from .evaluate import arm_score, panel
from .gate import assess, still_possible
from .run import CONTRACT, collect, stage_files, write_new
from .world import JOINT, CONDITIONS, World


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.c = json.loads(CONTRACT.read_bytes())
        self.alpha = self.c["alpha"]/(self.c["epochs"]*len(self.c["looks"]))

    def test_composed_setting_and_interlock(self):
        world = World("fixture", "parity", (0,1), (0,1,2,3),0)
        rng = Random(4)
        device = Actuation()
        for k in range(20):
            for command in (0,1,2):
                event=world.setup([command,0],"O",rng)["events"][0]
                device.observe(command,event["before"],event["after"])
        path, reach=device.routes()[3]
        self.assertEqual(set(path),{1,2})
        self.assertGreater(reach,0.5)
        opened=world.setup(path,"O",Random(5))
        locked=world.setup(path,"L",Random(5))
        self.assertEqual(tuple(opened["realized"]),JOINT)
        self.assertNotEqual(tuple(locked["realized"]),JOINT)
        self.assertEqual(locked["events"][-1]["status"],"INTERLOCK")

    def test_spending_never_accepts_two_matches(self):
        theory={"pair":[0,5],"pair_probabilities":[[0.5,0.5],[0.94,0.06]]}
        gate=self.c["gate"]
        self.assertEqual(assess(theory,[[1]*2,[0]*2],gate,self.alpha)["verdict"],"ABSTAIN")
        self.assertEqual(assess(theory,[[1]*4,[0]*4],gate,self.alpha)["verdict"],"ABSTAIN")
        self.assertEqual(assess(theory,[[1]*8,[0]*8],gate,self.alpha)["verdict"],"REVISE")
        self.assertFalse(still_possible([[1,0]*4,[1,0]*4],0,gate,self.alpha))
        self.assertTrue(still_possible([[1]*4,[0]*4],4,gate,self.alpha))

    def test_setup_tokens_can_fail_independently(self):
        world=World("fixture","joint",(0,1),(0,1,2,3),0)
        rng=stream("fixture","unit-pulse")
        rows=[world.setup([1,2],"O",rng) for _ in range(80)]
        self.assertTrue(any(tuple(r["realized"])==JOINT for r in rows))
        self.assertTrue(any(any(e["status"]=="PULSE_FAILURE" for e in r["events"]) for r in rows))

    def test_no_private_readout_before_completion(self):
        self.assertRaises(ValueError, Inquiry("Q",True,self.c).readout, [[1,1,1,1]])

    def test_world_capacity_and_unseen_sensor_grid(self):
        world=World("fixture","parity",(0,1),(0,1,2,3),0)
        self.assertTrue(all(tuple(x) not in CONDITIONS for x in world.score_grid()))
        self.assertEqual([world.probability(x,0)>0.5 for x in CONDITIONS],[False,True,True,False])

    def test_full_wire_replay_with_paid_actuation(self):
        c=copy.deepcopy(self.c)
        c.update(epochs=1,checkpoints=[0,24,48])
        world=World.generate("parity","disposable-fixture-di3")
        with TemporaryDirectory() as scratch:
            root=Path(scratch)
            folder=root/"stage"
            folder.mkdir()
            stage_files(folder)
            for name in ("Q-O-S","Q-L-F","A-O-S","R-O-S"):
                r=collect(world,name,c,folder,root)
                tag=f"{world.ident}.{name}"
                write_new(root/f"{tag}.resource.json",r)
                result=arm_score(root,world,name,c,{tag:r["journal_sha256"]},
                    panel(world,world.score_grid(),c,"fixture-shifted"),
                    panel(world,[list(x) for x in CONDITIONS],c,"fixture-original"))
                self.assertEqual(r["setup_actions"],144)
                self.assertEqual(r["probe_actions"],48)
                self.assertEqual(result["counts"]["scopes"],1)
                self.assertEqual(sum(x["kind"]=="prediction_lock"
                    for x in verified_records(root/f"{tag}.jsonl")),48)
