"""DEV-only feasibility probe for KILL-REC (docs/05 rev 1) on the unsealed v4 main-run raw results.

p = 16 and the 0.5-bit margin were fixed before this probe ran. Non-binding; v4 world only.
"""
import json
import math
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "kill_rep_main_raw.json")
OUT = os.path.join(HERE, "dev_recovery_probe_v4_output.txt")
K16, K48 = 3, 6


def c(e, s):
    return math.log2(min(max(e / s, 1e-3), 2.0))


def f(v):
    v = sorted(v)
    return f"med {st.median(v):+.3f} q25 {v[len(v) // 4]:+.3f} min {v[0]:+.3f} max {v[-1]:+.3f} n {len(v)}"


recs = json.load(open(RAW, encoding="utf-8"))["records"]
lines = []
for kind in ("structured", "null"):
    own, gen16, ind, ops_own = [], [], [], []
    for r in recs:
        if r.get("kind") != kind:
            continue
        a, b, ci = [], [], []
        for op in r["ops"]:
            s, e = op["std"], op["err"]
            g48 = c(e["G-GEN"][K48], s)
            a.append(g48 - c(e["L-REP"][K16], s))
            b.append(g48 - c(e["G-GEN"][K16], s))
            if "CTRL-IND" in e:
                ci.append(c(e["CTRL-IND"][K16], s) - c(e["L-REP"][K16], s))
        ops_own += a
        own.append(st.mean(a))
        gen16.append(st.mean(b))
        if ci:
            ind.append(st.mean(ci))
    lines.append(f"{kind} OWN@16 - G@48 (lifetime mean): {f(own)}")
    lines.append(f"{kind} G@16 - G@48 (lifetime mean):   {f(gen16)}")
    if ind:
        lines.append(f"{kind} OWN@16 - IND@16 (lifetime mean): {f(ind)}")
    lines.append(f"{kind} ops with OWN@16 <= G@48 - 2 bits: {sum(x <= -2 for x in ops_own)} / {len(ops_own)}")
open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("probe_exit=0")
