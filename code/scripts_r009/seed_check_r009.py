"""R009 seed-range collision check (972001-974999). Scans lineage repos, ASTRA/OMEGA refs, pre-research and the
Drive Authority folder for integers in range; hex-hash substrings are reported separately (not seeds)."""
import json, os, re, glob, sys
LO, HI = 972001, 974999
roots = [r"C:/Users/Home1/NOUS_R009/repo", r"C:/Users/Home1/NOUS_R007/ref/astra_r41", r"C:/Users/Home1/NOUS_R005/ref/omega_v42",
         r"C:/Users/Home1/NOUS_ARCHITECTURE_PRERESEARCH_001/repo", r"G:/내 드라이브/ProtoMind-Research/Authority"]
pat = re.compile(r"(?<![0-9A-Za-z.])(97[2-4]\d{3})(?![0-9A-Za-z])")
hexpat = re.compile(r"97[2-4]\d{3}")
hits, hexhits, scanned = [], 0, 0
for r in roots:
    for f in glob.glob(os.path.join(r, "**", "*"), recursive=True):
        if os.path.isdir(f) or os.path.getsize(f) > 5_000_000: continue
        if not f.lower().endswith((".json", ".md", ".txt", ".py", ".csv", ".sh")): continue
        if "runs_r0" in f.replace("\\", "/") or "scripts_r009" in f.replace("\\", "/"): continue
        try: s = open(f, encoding="utf-8", errors="ignore").read()
        except Exception: continue
        scanned += 1
        for m in pat.finditer(s):
            v = int(m.group(1))
            if LO <= v <= HI: hits.append((f.replace("\\", "/"), v))
        hexhits += sum(1 for m in hexpat.finditer(s) if LO <= int(m.group(0)) <= HI) - sum(1 for h in hits if h[0] == f.replace("\\", "/"))
rec = {"range": [LO, HI], "files_scanned": scanned, "decimal_hits": hits[:50], "n_decimal_hits": len(hits),
       "embedded_substring_hits_not_seeds": max(hexhits, 0), "verdict": "PASS" if not hits else "REVIEW"}
json.dump(rec, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(rec["verdict"], scanned, len(hits), rec["embedded_substring_hits_not_seeds"])
