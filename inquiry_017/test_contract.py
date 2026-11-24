"""Disposable fixtures verify 017 KnowledgeStore, duplicate detection, bit-exact checkpoint resume, and audit seal."""
import json
from pathlib import Path
import tempfile
import unittest

from inquiry_010.run import source_bytes
from .evaluate import audit_world
from .policy import ContinualAgent
from .run import HERE, ROOT, collect_world, sample_source_data
from .store import KnowledgeStore
from .world import World17


class Inquiry017ContractTests(unittest.TestCase):
    def test_store_detects_functional_duplicates_up_to_complement(self):
        st = KnowledgeStore()
        v1 = [((x >> 0) & 1) ^ ((x >> 1) & 1) for x in range(64)]
        v2 = [1 - b for b in v1]  # Complement is functionally equivalent!
        cid1, dup1 = st.register_concept(v1, "source", 1, 0)
        cid2, dup2 = st.register_concept(v2, "derived", 2, 2)
        self.assertFalse(dup1)
        self.assertTrue(dup2)
        self.assertEqual(cid1, cid2)
        self.assertEqual(st.active_duplicate_ratio(), 0.0)

    def test_checkpoint_resume_bit_exact_across_phases(self):
        c = json.loads((HERE / "contract.json").read_bytes())
        w = World17.generate("fix17-ckpt", "recurring_exceptions", c["nsealed"])
        ag_cont = ContinualAgent("CONTINUAL_FULL", w.live, c)
        ag_res = ContinualAgent("CONTINUAL_FULL", w.live, c)
        sealed = list(w.sealed)

        for phase in (1, 2, 3, 4):
            src, _ = sample_source_data(w, "fix17-ckpt", phase, c)
            sd = {int(k): v for k, v in src.items()}
            if phase == 3:
                # Pause, serialize JSON checkpoint, and restore into a brand-new ContinualAgent!
                blob = json.loads(json.dumps(ag_res.to_checkpoint()))
                ag_res = ContinualAgent.from_checkpoint(blob, c)
            ag_cont.start_phase(phase, sd)
            ag_res.start_phase(phase, sd)
            for a in (2, 3):
                xs_all = w.live[:32]
                for b in range(4):
                    xs = xs_all[b * 8 : (b + 1) * 8]
                    p1 = ag_cont.lock_predictions(a, xs)["mixture"]
                    p2 = ag_res.lock_predictions(a, xs)["mixture"]
                    self.assertEqual(p1, p2)
                    bits = [int(w.probability(x, a, phase) >= 0.5) for x in xs]
                    ag_cont.observe_batch(a, xs, bits)
                    ag_res.observe_batch(a, xs, bits)
            ro1 = ag_cont.finish_phase(phase, sealed)
            ro2 = ag_res.finish_phase(phase, sealed)
            self.assertEqual(ro1["2"]["mixture"], ro2["2"]["mixture"])
            self.assertEqual(ro1["3"]["mixture"], ro2["3"]["mixture"])
        self.assertEqual(ag_cont.store.to_dict(), ag_res.store.to_dict())

    def test_disposable_fixture_collect_and_audit(self):
        c = json.loads((HERE / "contract.json").read_bytes())
        with tempfile.TemporaryDirectory(prefix="fix17-") as work:
            output = Path(work)
            stage = output / "wire"
            stage.mkdir()
            for name, path in (
                ("core.py", HERE / "policy.py"),
                ("store.py", HERE / "store.py"),
                ("prior016.py", ROOT / "inquiry_016/policy.py"),
                ("prior015.py", ROOT / "inquiry_015/policy.py"),
                ("prior014.py", ROOT / "inquiry_014/policy.py"),
                ("prior.py", ROOT / "inquiry_010/core.py"),
            ):
                (stage / name).write_bytes(source_bytes(path))
            for ident, fam in (("fix17-e", "recurring_exceptions"), ("fix17-n", "shift_to_iid_null")):
                row = collect_world(output, stage, ident, fam, c)
                self.assertEqual(row["replay_probes"], 256)
                res = audit_world(output, ident, fam, c, row)
                self.assertEqual(set(res["phases"]), {"1", "2", "3", "4"})
                with self.assertRaisesRegex(ValueError, "world archive seal"):
                    audit_world(output, ident, fam, c, {**row, "sha256": "bad"})


if __name__ == "__main__":
    unittest.main()
