import json, glob, collections, sys, os
import numpy as np
sys.path.insert(0, "scripts_r012")
from common12 import verdict, geo
R = {}
for f in glob.glob("../runs_r012/lrf/*.json") + glob.glob("../runs_r012/l/l_*.json"):
    if os.path.basename(f).count(".") > 1: continue
    r = json.load(open(f)); R[(r["arm"], r["root"])] = r
roots = sorted({k[1] for k in R if k[0] == "carry_rf"})
def m(arm, root, gs): return geo(R[(arm, root)]["lives"][g]["nmse_y_geo"] for g in gs)
def c(arm, root, gs): return sum(R[(arm, root)]["lives"][g]["cpu_s"] for g in gs)
out = {}
for a, b in (("carry_rf","fresh"),("carry_rf","carry"),("carry_real_rf","fresh"),("carry_real_rf","carry"),("carry_real_rf","carry_rf")):
    for gs, lab in (((1,2,3,4),"lives1-4"),((2,3,4),"lives2-4"),((4,),"life4")):
        v = verdict([np.log(m(a,r,gs)) - np.log(m(b,r,gs)) for r in roots]); out[f"{a}/{b} {lab}"] = v
        print(f"{a}/{b} {lab}: {v['ratio']:.3f} [{v['lo']:.3f},{v['hi']:.3f}] {v['wins']}/{v['n']} {v['label']}")
    v = verdict([np.log(c(a,r,(1,2,3,4))) - np.log(c(b,r,(1,2,3,4))) for r in roots]); out[f"{a}/{b} CPU lives1-4"] = v; print(f"   CPU {v['ratio']:.3f} [{v['lo']:.3f},{v['hi']:.3f}] {v['label']}")
prof = {}
for arm in ("carry_rf","carry_real_rf"):
    for g in range(5):
        L = [R[(arm, r)]["lives"][g] for r in roots]
        rec = dict(nmse=geo(l["nmse_y_geo"] for l in L), new_primitives=float(np.mean([len(l["new_primitives"]) for l in L])),
                   used_factor_ops=float(np.mean([l["used_factor_ops"] for l in L])), stored_lti=float(np.mean([l["audit"]["stored_lti"] for l in L])),
                   match=float(np.mean([l["audit"]["match"] for l in L])), exact=float(np.mean([l["audit"]["exact"] for l in L])),
                   hows=dict(collections.Counter(h for l in L for h in l["hows"] if h in ("compose","shift_edit","rational_pole_reuse","delay","factor"))))
        prof[f"{arm} life{g}"] = rec; print(arm, g, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()})
json.dump(dict(tables=out, profile=prof), open("../analysis_r012/R012_LRF_ANALYSIS.json", "w"), indent=1)
