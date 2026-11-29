"""Fresh DEV test of future-use weighting without explanatory priors in acquisition."""
import argparse
import json
from pathlib import Path
from time import process_time_ns

from runner import digest, kst, write_json_new
import numpy as np
from scipy.stats import t

import linear
from core import Learner


class ContrastLearner(Learner):
    def scores(self, policy):
        if policy != "future_use":
            return super().scores(policy)
        ip = self.interface
        design = self.horizon * ip.features.T @ ((ip.use / ip.noise)[:, None] * ip.features)
        cov = np.linalg.inv(np.linalg.inv(self.cov[-1]) + design)
        cross = ip.features @ cov
        numerator = np.einsum("ai,ij,aj->a", cross, ip.gram, cross)
        return numerator / (ip.noise + np.sum(cross * ip.features, axis=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    here = Path(__file__).parent
    contract = here / "FOLLOWUP_DEV_CONTRACT.json"
    spec = json.loads(contract.read_text(encoding="utf8"))
    lo, hi = spec["roots"]
    a.output.mkdir(parents=True)
    write_json_new(a.output / "PROVENANCE.json", {"id": spec["id"], "at": kst(), "roots": spec["roots"],
                   "sha256": {n: digest(here / n) for n in (contract.name, "mechanism.py", "core.py", "linear.py", "runner.py")}})
    linear.Learner = ContrastLearner
    records, hashes = [], {}
    for root in range(lo, hi + 1):
        try:
            record = {}
            for w in spec["worlds"]:
                world = linear.World.make(root, w)
                record[w] = {}
                for name in spec["arms"]:
                    policy = name.removesuffix("_direct")
                    final = "direct" if name.endswith("_direct") else "decision"
                    knowledge = "real" if policy == "dki" else "none"
                    record[w][name] = linear.run_arm(world, policy, final, knowledge)
            name = a.output / f"root-{root}.json"
            write_json_new(name, record)
            records.append(record)
            hashes[root] = digest(name)
        except BaseException:
            import traceback
            (a.output / f"FAILURE-{root}.txt").write_text(traceback.format_exc(), encoding="utf8")
            raise
    tests = []
    relevant = ["separate", "small"]
    for a1, a0 in (("dki", "future_use"), ("dki", "info"), ("future_use", "info")):
        values = np.array([np.mean([r[w][a0]["risk"] - r[w][a1]["risk"] for w in relevant]) for r in records])
        err = t.ppf(1 - .05 / 6, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
        tests.append({"a": a1, "b": a0, "gain": [float(m) for m in (values.mean(), values.mean()-err, values.mean()+err)]})
    means = {w: {a: {m: float(np.mean([r[w][a][m] for r in records])) for m in ("risk", "cpu", "source_cpu", "offgrid")}
                 for a in spec["arms"]} for w in spec["worlds"]}
    write_json_new(a.output / "COMPLETE.json", {"id": spec["id"], "finished": kst(), "n": len(records),
                   "contrasts": tests, "means": means, "witness": hashes})


if __name__ == "__main__":
    main()
