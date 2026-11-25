import json
from pathlib import Path
import tempfile
import unittest

from inquiry_023.evaluate import audit_world, open_oracle, verify_interventions
from inquiry_023.policy import CORE, Predictor, Session
from inquiry_023.run import HERE, collect_world, policy_inputs, stage_worker
from inquiry_023.world import DynamicalWorld23, LiveChain


def config():
    return json.loads((HERE/"contract.json").read_bytes())


class DynamicsContract(unittest.TestCase):
    def test_memoryless_and_iid_ignore_previous_state_and_history(self):
        for fam in ("memoryless_nonlinear","iid_null"):
            w = DynamicalWorld23.generate("fx23-01",fam)
            for o in range(4):
                for a in range(4):
                    self.assertEqual(w.emit_prob(0,o,a),w.emit_prob(0,o,a,[(1,2),(0,3)]))
                    self.assertEqual(w.trans_probs(0,o,a),[1.])

    def test_observable_history_and_unidentifiable_history(self):
        remembered = DynamicalWorld23.generate("fx23-01","partial_obs_sensory_aliasing")
        null = DynamicalWorld23.generate("fx23-01","unidentifiable_hidden")
        path = [{"t":i,"o":0,"a":0,"y":1} for i in range(6)]
        self.assertGreater(open_oracle(remembered,path,6)[1],.8)
        self.assertEqual(open_oracle(null,path,6),[.5]*6)
        self.assertEqual(open_oracle(remembered,path,0),[.5]*6)

    def test_action_changes_the_real_state_without_reset(self):
        w = DynamicalWorld23.generate("fx23-01","long_horizon_latch_reset")
        chain = LiveChain(w,"target")
        chain.step(1)
        after_set = chain.step(0)
        after_hold = chain.step(2)
        after_reset = chain.step(0)
        self.assertEqual([after_set["true_z"],after_hold["true_z"],after_reset["true_z"]],[1,1,0])
        self.assertEqual([after_set["t"],after_hold["t"],after_reset["t"]],[1,2,3])

    def test_future_results_blocked_and_actual_state_restored(self):
        c = policy_inputs(config())
        session = Session(c)
        flip = ["if",["a",0],["not",["z",0]],["z",0]]
        member = {"trans_asts":[flip],"K":2,"slip_eta":0.,"feat_name":"none","emit":[[.1],[.9]]}
        spec = {"kind":"latent","members":[member],"weights":[1.]}
        session.specs = {CORE:spec}
        session.arms = {CORE:Predictor(spec,session.cost)}
        session.forecast(0,0)
        session.observe(1)
        checkpoint = session.checkpoint()
        path = [{"o":0,"a":int(i%4==0)} for i in range(30)]
        before = session.open(path)
        with self.assertRaisesRegex(ValueError,"wire schema"):
            session.open([{**path[0],"y":1}])
        with self.assertRaisesRegex(ValueError,"wire schema"):
            session.train([{"o":0,"a":0,"y":0,"true_z":1}],lottery=0)
        trace = json.loads(json.dumps(session.interventions(path)))
        audited = verify_interventions(checkpoint["checkpoint"]["arms"][CORE],path,trace,c)
        self.assertTrue(audited["reference"])
        self.assertGreater(audited["perturb_shift"],.08)
        self.assertLessEqual(audited["sham_restore_relabel_error"],1e-12)
        self.assertEqual(checkpoint,session.checkpoint())
        self.assertEqual(before,session.open(path))

    def test_fixture_collection_audit(self):
        c = config()
        c["synth_budget"].update(max_trans_cands_k2=10,max_trans_cands_k4=8,ssm_em_restarts=1,ssm_em_iters=4)
        with tempfile.TemporaryDirectory(prefix="fx23-") as raw:
            folder = Path(raw)
            stage = folder/"worker"
            stage.mkdir()
            stage_worker(stage)
            cases = (("fx23-x01","memoryless_nonlinear"),("fx23-y01","partial_obs_sensory_aliasing"),
                     ("fx23-z01","unidentifiable_hidden"),("fx23-w01","multistate_4state_dynamics"),
                     ("fx23-v01","iid_null"))
            for name,family in cases:
                r = collect_world(folder,stage,name,family,c)
                result = audit_world(folder,name,family,c,r)
                self.assertEqual(len(result["scores"]["primary"]["long"]),len(c["policies"])+2)
                with self.assertRaisesRegex(ValueError,"raw seal"):
                    audit_world(folder,name,family,c,{**r,"sha256":"broken"})
                if family == "partial_obs_sensory_aliasing":
                    self.assertIn("ACTIVE-STATE-IG",result["scores"])
                    self.assertIn("shift",result["scores"])


if __name__ == "__main__":
    unittest.main()
