"""F014 Track O seed-range collision check (988001-989999). Scans the NOUS lineage workspaces (R008-R013, PR001, PR003,
Neon PR002 incl. rev1/rev2), ASTRA/OMEGA refs, Drive Authority/AntigravityContinuous, Drive NOUS output folders, SRPD
Drive folders and the WSL SRPD tree for decimal integers in range. Alnum/hex-embedded substrings are excluded.
This study's own registry/code are excluded (they define the range)."""
import json, os, re, glob, sys
LO, HI = 988001, 989999
roots = [r"C:/Users/Home1/NOUS_R013/repo", r"C:/Users/Home1/NOUS_ARCH_PRE003_OPUS/repo", r"C:/Users/Home1/NOUS_ARCHITECTURE_PRERESEARCH_002_NEON/repo",
         r"C:/Users/Home1/NOUS_ARCHITECTURE_PRERESEARCH_001/repo", r"C:/Users/Home1/NOUS_R012/repo", r"C:/Users/Home1/NOUS_R011/repo",
         r"C:/Users/Home1/NOUS_R010/repo", r"C:/Users/Home1/NOUS_R009/repo", r"C:/Users/Home1/NOUS_R008/repo",
         r"C:/Users/Home1/NOUS_R007/ref/astra_r41", r"C:/Users/Home1/NOUS_R005/ref/omega_v42",
         r"G:/내 드라이브/ProtoMind-Research/Authority", r"G:/내 드라이브/ProtoMind-Research/AntigravityContinuous",
         r"G:/내 드라이브/Claude outputs", r"G:/내 드라이브/SRPD_SPLIT_INPUT", r"G:/내 드라이브/SRPD_SPLIT_OUTPUT",
         r"//wsl.localhost/Ubuntu/home/home1/srpd/repo"]
pat = re.compile(r"(?<![0-9A-Za-z.])(98[89]\d{3})(?![0-9A-Za-z])")
hits, scanned, missing = [], 0, []
for r in roots:
    if not os.path.isdir(r):
        missing.append(r); continue
    for f in glob.glob(os.path.join(r, "**", "*"), recursive=True):
        fs = f.replace("\\", "/")
        if "/.git/" in fs or "/runs_r0" in fs or "TRACK_O_LCN" in fs:
            continue
        try:
            if os.path.isdir(f) or os.path.getsize(f) > 5_000_000:
                continue
        except OSError:
            continue
        if not f.lower().endswith((".json", ".md", ".txt", ".py", ".csv", ".sh", ".yaml", ".yml", ".toml")):
            continue
        try:
            s = open(f, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        scanned += 1
        for m in pat.finditer(s):
            v = int(m.group(1))
            if LO <= v <= HI:
                hits.append((fs, v))
rec = {"range": [LO, HI], "roots": roots, "roots_missing": missing, "files_scanned": scanned, "n_decimal_hits": len(hits),
       "decimal_hits": hits[:100], "verdict": "PASS" if not hits else "REVIEW"}
json.dump(rec, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(rec["verdict"], scanned, len(hits), "missing:", missing)
