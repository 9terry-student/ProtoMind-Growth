"""Seed-range collision check for ARCHITECTURE-PRERESEARCH-001 exploratory seeds (rev1 range 971001-971999).
Scans registries of R004-R008 (read-only) and the Drive Authority folder for any
integer inside the exploratory range. Prints PASS/FAIL and writes a JSON record."""
import json, os, re, sys, glob, hashlib
LO, HI = 971001, 971999
roots = [r"C:/Users/Home1/NOUS_R007/ref/astra_r41", r"C:/Users/Home1/NOUS_R005/ref/omega_v42", r"C:/Users/Home1/NOUS_R008/repo", r"C:/Users/Home1/NOUS_R007/repo",
         r"G:/내 드라이브/ProtoMind-Research/Authority"]
pat = re.compile(r"(?<![0-9.])(97\d{4})(?![0-9])")
hits, scanned = [], 0
for r in roots:
    for f in glob.glob(os.path.join(r, "**", "*"), recursive=True):
        if os.path.isdir(f) or os.path.getsize(f) > 5_000_000: continue
        if not f.lower().endswith((".json", ".md", ".txt", ".py", ".csv")): continue
        if "runs_r0" in f.replace("\\", "/"): continue
        try: s = open(f, encoding="utf-8", errors="ignore").read()
        except Exception: continue
        scanned += 1
        for m in pat.finditer(s):
            v = int(m.group(1))
            if LO <= v <= HI: hits.append((f, v))
rec = {"range": [LO, HI], "files_scanned": scanned, "hits": hits[:50], "n_hits": len(hits),
       "verdict": "PASS" if not hits else "REVIEW"}
os.makedirs("results", exist_ok=True)
json.dump(rec, open("results/SEED_COLLISION_CHECK_REV1.json", "w"), indent=1, ensure_ascii=False)
print(rec["verdict"], scanned, len(hits))
