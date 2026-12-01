import sys
sys.path.insert(0, "scripts_r013"); sys.path.insert(0, ".")
import exp_x, exp_ff
exp_x.NS = (2,)
for arm in sys.argv[1].split(","):
    if arm.startswith("ff:"):
        exp_ff.NE = 3; r = exp_ff.run(dict(id="s", root=984015, arm=arm[3:])); print(arm, [round(s["nmse_next_geo"], 4) for s in r["steps"]], round(r["ff_code_nats"], 1))
    else:
        r = exp_x.run(dict(id="s", root=984016, arm=arm)); c = r["children"]["2"]
        print(arm, round(c["nmse_y_geo"], 4), {k: round(v, 3) for k, v in c["nmse"].items()}, round(c["cpu_s"], 1), c["structures"])
