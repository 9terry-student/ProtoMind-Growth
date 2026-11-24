import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .core import Learner, encode_dag, dag_value, feature_vec
from .evaluate import inspect, phase_panel
from .run import collect
from .world import World


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.c=json.loads(Path(__file__).with_name("contract.json").read_bytes())

    def test_compile_exact_for_arbitrary_table(self):
        for pattern in ([0]*64, [x%2 for x in range(64)], [(x//4)%2^(x//8)%2 for x in range(64)]):
            graph=encode_dag(pattern)
            self.assertEqual([dag_value(graph,x) for x in range(64)],pattern)

    def test_stale_version_cannot_resolve(self):
        with self.assertRaisesRegex(ValueError,"stale"):
            feature_vec(("c",0,1),{0:{"version":2,"format":"table","value":[0]*64}})

    def test_sealed_replay_wire(self):
        world=World.generate("disposable-di10","transfer",20)
        self.c.update(train_source=8,validate_source=8,train_target=8,validate_target=8)
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"core.py").write_bytes(Path(__file__).with_name("core.py").read_bytes())
            for arm in ("TABLE-REUSE","DAG-REUSE","DAG-REWRITE"):
                path=root/f"{world.ident}.REPLAY.{arm}.resource.json"
                receipt=collect(world,arm,"REPLAY",self.c,root,root)
                path.write_text(json.dumps(receipt),encoding="utf-8")
                score=inspect(root,world,arm,"REPLAY",self.c,receipt["journal_sha256"],phase_panel(world,self.c))
                self.assertEqual(receipt["probes"],128)
                self.assertIn("final",score["scores"])

    def test_unapproved_source_is_not_program(self):
        model=Learner("DAG-REWRITE",list(range(44)),self.c["gates"])
        model.begin(0,0)
        model.batch(8,list(range(8))); model.observe([0]*8); model.freeze()
        model.batch(8,list(range(8)),True); model.observe([0]*8)
        answer=model.close()
        self.assertFalse(answer["approved"])
        self.assertFalse(model.registry)
