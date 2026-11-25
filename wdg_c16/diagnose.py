"""Relate single-action validation to held-out two-action costs without new trials."""
import gzip
import json
from pathlib import Path
from statistics import mean

from wdg01a.common import encode
from wdg_c16.world import FAMILIES


OUT = Path(__file__).resolve().parent/"evidence"


def main():
    result = {}
    for family in FAMILIES:
        rows = json.loads(gzip.decompress((OUT/f"{family}_primary.json.gz").read_bytes()))
        stages = {}
        for phase in ("few","more"):
            val, mse, regret, harmful = [], [], [], []
            for r in rows:
                scores = r["stages"][phase]
                gate = r["adaptations"][phase]
                v = gate["validation_mse"]
                val.append(v["dense"]-v["relation"])
                mse.append(scores["dense"]["mse"]-scores["relation"]["mse"])
                regret.append(scores["dense"]["regret"]-scores["relation"]["regret"])
                harmful.append(gate["use_transfer"] and regret[-1]<-1e-10)
            stages[phase] = {"single_validation_gain":mean(val),"two_step_mse_gain":mean(mse),
                             "two_step_regret_gain":mean(regret),"transfer_accepted_but_increased_regret":sum(harmful)}
        result[family] = stages
    with (OUT/"descriptive_validation_gap.json").open("xb") as f:
        f.write(encode(result)+b"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
