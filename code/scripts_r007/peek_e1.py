"""Digest of one E1 result file: per life, mean prequential log MSE at horizons 1/3/10 per mode; lambda rules; NMSE@5/@20."""
import json, sys
import numpy as np
d = json.load(open(sys.argv[1], encoding="utf-8"))["result"]
for li, L in enumerate(d["lives"]):
    print(f"life {li} {L['world']}")
    for md, rows in L["prequential"].items():
        if rows:
            a = np.array(rows)[:, 1:]; print(f"   {md:18s} h1 {a[:,0].mean():7.3f} h3 {a[:,1].mean():7.3f} h10 {a[:,2].mean():7.3f}  NMSE@5 {L['ck']['5'].get(md,{}).get('mean',float('nan')):.4f} @20 {L['ck']['20'].get(md,{}).get('mean',float('nan')):.4f}")
    if "prior" in L["events"]:
        print("   lambda", [(h["n"], h["h1"], h["h10"], h["mh"], h["adapt"]) for h in L["events"]["prior"]["rule_hist"][::4]])
print("wall", round(d["wall"], 1))
