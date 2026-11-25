from pathlib import Path
import tempfile
import unittest

from inquiry_023.policy import CORE, Predictor
from .evaluate import audit
from .policy import Session, marginalized
from .run import collect_world, load_contract, prior, stage_worker


class GuardContract(unittest.TestCase):
    def test_analytic_transitions_under_unobserved_sensors(self):
        from collections import Counter
        spec = {"kind":"latent","weights":[1.],"members":[{"K":2,"slip_eta":0.,
            "trans_asts":[["o",0]],"feat_name":"none","emit":[[.05],[.95]]}]}
        arm = Predictor(spec,Counter())
        forecasts = marginalized(arm,[0,0,0],[.1,.2,.3,.4])
        self.assertAlmostEqual(forecasts[0],.5)
        self.assertAlmostEqual(forecasts[1],.05*.4+.95*.6)
        self.assertAlmostEqual(forecasts[2],forecasts[1])

    def test_blind_wire_rejects_future_sensors_and_outcomes(self):
        c = load_contract()
        session = Session(prior.policy_inputs(c),c)
        with self.assertRaisesRegex(ValueError,"numerical actions"):
            session.action_only([{"o":0,"a":1,"y":1}]*c["action_only_steps"])
        with self.assertRaisesRegex(ValueError,"frozen deployment"):
            session.action_only([0]*c["action_only_steps"])

    def test_disposable_fixture_audits_all_arms(self):
        c = load_contract()
        c["synth_budget"].update(max_trans_cands_k2=10,max_trans_cands_k4=8,ssm_em_restarts=1,ssm_em_iters=4)
        with tempfile.TemporaryDirectory(prefix="fx24-") as raw:
            path = Path(raw)
            worker = path/"worker"
            worker.mkdir()
            stage_worker(worker)
            for name,fam in (("fx24-a01","partial_obs_sensory_aliasing"),("fx24-n01","iid_null")):
                p = collect_world(path,worker,name,fam,c)
                a = audit(path,name,fam,c,p)
                self.assertEqual(len(a["action_only"]),6)
                self.assertIn(CORE,a["validation_ll"])
                self.assertEqual(p["physical_interactions"],{"train":80,"prospective":72})
                with self.assertRaisesRegex(ValueError,"raw evidence seal"):
                    audit(path,name,fam,c,{**p,"sha256":"invalid"})


if __name__ == "__main__":
    unittest.main()
