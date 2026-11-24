
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wdg_c7.ops_budget import staged_run


class Clock:
    t=0.
    def __call__(self):
        return self.t
    def advance(self, duration):
        self.t+=duration
        return 7


class Fixtures(unittest.TestCase):
    def test_slow_preparation_never_calls_child(self):
        c=Clock()
        with TemporaryDirectory() as d:
            r=staged_run(d,{"total":9,"prepare_cap":2,"reserve":1,"units":[0]},
                         lambda:c.advance(3),lambda *_:self.fail("must not run"),c)
            self.assertEqual(r["status"],"WAIT_PREPARE_BUDGET")
            self.assertEqual(list(Path(d).iterdir()),[])

    def test_combined_timeout_reuses_verified_prefix(self):
        config={"total":9,"prepare_cap":3,"reserve":1,"units":[0,1]}
        c=Clock()
        with TemporaryDirectory() as d:
            r=staged_run(d,config,lambda:c.advance(2),lambda _,i,left:c.advance((2,5)[i]),c)
            self.assertEqual(r["status"],"WAIT_CHILD_BUDGET")
            self.assertEqual([x["unit"] for x in r["units"]],[0])
            before=(Path(d)/"unit-0.json").read_bytes()
            r=staged_run(d,config,lambda:c.advance(1),lambda _,i,left:c.advance(3) if i==1
                         else self.fail("duplicate work"),c)
            self.assertEqual(r["status"],"COMPLETED_SYNTHETIC_ONLY")
            self.assertEqual(r["units"][0]["source"],"VERIFIED_CHECKPOINT")
            self.assertEqual((Path(d)/"unit-0.json").read_bytes(),before)

    def test_checkpoint_tampering_fail_closed(self):
        c=Clock()
        config={"total":9,"prepare_cap":3,"reserve":1,"units":[0]}
        with TemporaryDirectory() as d:
            staged_run(d,config,lambda:c.advance(1),lambda *_:c.advance(2),c)
            p=Path(d)/"unit-0.json"
            x=json.loads(p.read_bytes())
            x["body"]["result"]+=1
            p.write_text(json.dumps(x),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"checkpoint damage"):
                staged_run(d,config,lambda:c.advance(1),lambda *_:self.fail("unsafe retry"),c)


if __name__=="__main__":
    unittest.main()
