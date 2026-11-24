import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .policy import Session
from .run import one, ROOT
from .evaluate import audit


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.c=json.loads(Path(__file__).with_name("contract.json").read_bytes())

    def test_gate_abstains_when_screen_win_does_not_replicate(self):
        s=Session(list(range(64)),self.c)
        s.grids[2]={"RAW":[0.5]*64,"ARCHIVE":[0.8]*64}
        s.evidence[2]=[]
        q=s.receive(2,"screen",[0,1],[1,1])
        self.assertEqual(q["selected"],"ARCHIVE")
        a=s.receive(2,"verify",[2,3],[0,0])
        self.assertEqual(a["verdict"],"ABSTAIN")

    def test_wire_replay_never_trains_on_sealed_context(self):
        self.c.update(source_train=8,source_verify=8,target_train=8,target_verify=8)
        with TemporaryDirectory() as tmp:
            root=Path(tmp); stage=root/"stage"; stage.mkdir()
            (stage/"core.py").write_bytes(Path(__file__).with_name("policy.py").read_bytes())
            (stage/"prior.py").write_bytes((ROOT/"inquiry_010/core.py").read_bytes())
            receipt=one(root,stage,"disposable-di11","target_follows",self.c)
            result=audit(root,"disposable-di11","target_follows",self.c,receipt)
            self.assertEqual(receipt["probes"],144)
            self.assertEqual(set(result["targets"]),{2,3})
