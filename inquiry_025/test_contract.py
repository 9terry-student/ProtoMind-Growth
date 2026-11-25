from pathlib import Path
import tempfile
import unittest

from .evaluate import audit
from .run import collect_world, load_contract, stage_worker


class MatchingContract(unittest.TestCase):
    def test_fixture_two_guard_schedules_and_fresh_common_deployment(self):
        c = load_contract()
        c["synth_budget"].update(max_trans_cands_k2=10,max_trans_cands_k4=8,ssm_em_restarts=1,ssm_em_iters=4)
        with tempfile.TemporaryDirectory(prefix="fx25-") as tmp:
            folder = Path(tmp)
            isolated = folder/"worker"
            isolated.mkdir()
            stage_worker(isolated)
            for ident,family in (("fx25-a01","action_conditional_dynamics"),("fx25-i01","iid_null")):
                r = collect_world(folder,isolated,ident,family,c)
                self.assertEqual(sum(r["physical_interactions"].values()),200)
                outcome = audit(folder,ident,family,c,r)
                self.assertEqual(outcome["actions"]["MATCHED"],outcome["actions"]["deployment"])
                self.assertEqual(len(outcome["scores"]),7)
                self.assertTrue(all(abs(sum(x["soft"].values())-1.)<1e-12 for x in outcome["judgments"].values()))
                with self.assertRaisesRegex(ValueError,"raw journal seal"):
                    audit(folder,ident,family,c,{**r,"sha256":"invalid"})


if __name__=="__main__":
    unittest.main()
