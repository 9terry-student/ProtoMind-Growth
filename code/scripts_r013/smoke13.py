"""smoke test of experiment code paths on dev roots (984013/984014; excluded from experiments)."""
import sys, json
sys.path.insert(0, "scripts_r013"); sys.path.insert(0, ".")
import numpy as np
import chain13, exp_t
from worlds13 import Universe13, hidden_tree
tasks = lambda root, g: [hidden_tree(np.random.default_rng([root, 20, g])) for _ in range(4)]
for arm in sys.argv[1].split(","):
    if arm.startswith("t:"):
        exp_t.NS = (1,); r = exp_t.run(dict(id="s", root=984014, arm=arm[2:]))
        print(arm, {n: round(c["nmse_y_geo"], 4) for n, c in r["children"].items()}, r["children"]["1"]["uses_parent"], r["parent"].get("consolidate"))
    else:
        r = chain13.run_chain(dict(id="s", root=984013, arm=arm), 3, tasks, lambda root, g: Universe13(root, delta_shift=2 if g == 2 else 0), inj_life=1)
        print(arm, [round(l["nmse_y_geo"], 4) for l in r["lives"]], [round(l["cpu_s"], 1) for l in r["lives"]],
              [l.get("injected_status") for l in r["lives"]], [l.get("injected_used") for l in r["lives"]])
        json.dumps(r, default=float)
