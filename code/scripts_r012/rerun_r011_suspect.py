"""R012 sec. 9: rerun ONE R011 AB job flagged by the raw-result screen (lw_mix_ne32_978202: y6 NMSE 0.0183 at ne32 vs 0.0009
at ne16) with the R011 verification source (AB snapshot + evaluator-token fix only). Writes OUT.json. Does not touch R011."""
import os, sys, json, time
SRC = r"C:/Users/Home1/NOUS_R011/repo/runs_r011/_verify_src/code"
sys.path.insert(0, os.path.join(SRC, "scripts_r011")); sys.path.insert(0, SRC)
import exp_ab
job = [j for j in exp_ab.jobs() if j["id"] == "lw_mix_ne32_978202"][0]
r = exp_ab.run(job); r["verification"] = "R012 rerun: AB snapshot + uid fix only (R011 _verify_src)"
json.dump(r, open(sys.argv[1], "w"), indent=1, default=float); print(r["nmse_y_geo"], {k: round(v, 4) for k, v in r["nmse"].items()})
