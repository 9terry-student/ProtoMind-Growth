import json, sys
from concurrent.futures import ProcessPoolExecutor
from replay_parity import compare
jobs = [("rslRank004", f, r, a) for f in ("SFK_delay_dev", "SFK_integrator_dev") for r in range(102701, 102709) for a in ("LateRank", "EarlyRankMatched")]
jobs += [("rslRep001", f, r, a) for f in ("SFK_integrator_dev", "RSL_hybrid_dev") for r in (102301, 102302) for a in ("RSL", "Window32", "MonoReplay")]
if __name__ == "__main__":
    with ProcessPoolExecutor(2) as p:
        res = list(p.map(compare, *zip(*jobs)))
    json.dump(res, open(sys.argv[1], "w"), indent=1)
