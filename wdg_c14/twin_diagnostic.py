"""Compare existing predictions on the same null twin before and after calibration."""
from statistics import mean

import numpy as np

from wdg01a.common import encode
from wdg_c3.analyze import normalize_journal
from wdg_c14.learner import ADAPT
from wdg_c14.posthoc import OUT, rows


def main():
    data = {arm:{"zero": [], "adapted": []} for arm in ADAPT}
    for row in rows("interaction_null"):
        journal = normalize_journal(row["journal"])
        for index, stage in ((1,"zero"), (3,"adapted")):
            lock, receipt = journal[index]
            prediction = lock["predictions"]["inputs"]["predictions"]
            same_twin = [r for r in receipt["outcome"] if r["twin"] == -1]
            assert len(same_twin) == 16
            for arm in ADAPT:
                terminal = np.array(prediction[arm]["terminal"])
                truth = np.array([[t[-1] for t in r["witnesses"]] for r in same_twin])
                data[arm][stage].append({"mse":float(np.mean((truth-terminal)**2)),
                                         "regret":mean(r["actual"][arm]["regret"] for r in same_twin)})
    stats = {k:{t:{m:mean(r[m] for r in cases) for m in ("mse","regret")} for t,cases in v.items()}
             for k,v in data.items()}
    with (OUT/"descriptive_same_twin.json").open("xb") as f:
        f.write(encode(stats)+b"\n")
    print(encode(stats).decode())


if __name__ == "__main__":
    main()
