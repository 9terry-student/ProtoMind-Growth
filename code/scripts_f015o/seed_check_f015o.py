"""F015 Track O seed-range collision check. New block 990101-991999 (990001-990100 excluded: 990001 appears in ASTRA ref3.py) (studies A-D) and the F014-O reserve block used by the
registered gradient paths (G-PR3-1 988901-988912, G-PR3-2 988921-988930). Scans NOUS workspaces (R008-R013, PR001,
PR003, Neon PR002, F014 Track O incl. raw runs, F014 Track N read-only), ASTRA/OMEGA refs, Drive Authority / NOUS
outputs / SRPD folders, WSL SRPD tree. Alnum/hex-embedded substrings are excluded. F014-O registry text that DEFINES the
reserve range ("988901-989999") and this study's own registry/code are excluded."""
import json, os, re, glob, sys
RANGES = [(990101, 991999), (988901, 988999)]
roots = [r"C:/Users/Home1/NOUS_R013/repo", r"C:/Users/Home1/NOUS_ARCH_PRE003_OPUS/repo", r"C:/Users/Home1/NOUS_ARCHITECTURE_PRERESEARCH_002_NEON/repo",
         r"C:/Users/Home1/NOUS_ARCHITECTURE_PRERESEARCH_001/repo", r"C:/Users/Home1/NOUS_R012/repo", r"C:/Users/Home1/NOUS_R011/repo",
         r"C:/Users/Home1/NOUS_R010/repo", r"C:/Users/Home1/NOUS_R009/repo", r"C:/Users/Home1/NOUS_R008/repo",
         r"C:/Users/Home1/NOUS_F014_TRACK_O/repo", r"C:/Users/Home1/NOUS_F014_TRACK_N/repo",
         r"C:/Users/Home1/NOUS_R007/ref/astra_r41", r"C:/Users/Home1/NOUS_R005/ref/omega_v42",
         r"G:/내 드라이브/ProtoMind-Research/Authority", r"G:/내 드라이브/ProtoMind-Research/AntigravityContinuous",
         r"G:/내 드라이브/Claude outputs", r"G:/내 드라이브/SRPD_SPLIT_INPUT", r"G:/내 드라이브/SRPD_SPLIT_OUTPUT",
         r"//wsl.localhost/Ubuntu/home/home1/srpd/repo"]
pat = re.compile(r"(?<![0-9A-Za-z.])(9(?:88|9[01])\d{3})(?![0-9A-Za-z])")
range_spec = re.compile(r"988901\s*[-–]\s*98(?:8999|9999)")
hits, scanned, missing = [], 0, []
for r in roots:
    if not os.path.isdir(r):
        missing.append(r); continue
    for f in glob.glob(os.path.join(r, "**", "*"), recursive=True):
        fs = f.replace("\\", "/")
        if "/.git/" in fs or "/runs_r0" in fs or "FOUNDATION_015" in fs:
            continue
        try:
            if os.path.isdir(f) or os.path.getsize(f) > 5_000_000:
                continue
        except OSError:
            continue
        if not f.lower().endswith((".json", ".jsonl", ".md", ".txt", ".py", ".csv", ".sh", ".yaml", ".yml", ".toml", ".log")):
            continue
        try:
            s = open(f, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        scanned += 1
        s = range_spec.sub(" ", s)
        for m in pat.finditer(s):
            v = int(m.group(1))
            if any(lo <= v <= hi for lo, hi in RANGES):
                hits.append((fs, v))
rec = {"ranges": RANGES, "roots": roots, "roots_missing": missing, "files_scanned": scanned, "n_decimal_hits": len(hits),
       "decimal_hits": hits[:100], "verdict": "PASS" if not hits else "REVIEW"}
json.dump(rec, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(rec["verdict"], scanned, len(hits), "missing:", missing, hits[:5])
