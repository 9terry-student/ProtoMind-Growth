"""Package F015-O for Drive: python package_f015o.py OUT_DIR (refuses an existing non-empty OUT_DIR).
Copies docs, state, verdicts, registry, analysis; zips raw runs (without code snapshots); writes the git range bundle
6120655..HEAD (restores only on top of the F014-O chain: PR003 2c41a06 <- F014-O 6120655); SHA256SUMS.txt; verifies."""
import os, sys, json, glob, shutil, hashlib, zipfile, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); OUT = sys.argv[1]
if os.path.isdir(OUT) and os.listdir(OUT):
    sys.exit(f"refusing existing non-empty {OUT}")
os.makedirs(OUT, exist_ok=True)
files = sorted(glob.glob(os.path.join(REPO, "NOUS_JEPA_F015O_*.md"))) + [os.path.join(REPO, f) for f in ("F015O_RESUME_HANDOFF_KO.md", "F015O_EXECUTION_STATE.json", "F015O_HYPOTHESES_AND_VERDICTS.json")]
for f in files:
    shutil.copy2(f, OUT)
for d in ("registry_f015o", "analysis_f015o"):
    shutil.copytree(os.path.join(REPO, d), os.path.join(OUT, d))
zp = os.path.join(OUT, "F015O_runs.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(os.path.join(REPO, "runs_f015o", "**", "*"), recursive=True):
        rel = os.path.relpath(f, REPO).replace("\\", "/")
        if os.path.isfile(f) and "/_snap/" not in rel:
            z.write(f, rel)
head = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
bp = os.path.join(OUT, f"F015O_range_6120655_{head[:7]}.bundle")
subprocess.run(["git", "-C", REPO, "bundle", "create", bp, f"61206556f9c0dcc2ae688deacb23488d0467c2af..research/nous-jepa-f015-learner-cell"], check=True, capture_output=True)
open(os.path.join(OUT, "BUNDLE_README.txt"), "w", encoding="utf-8").write(
    f"Range bundle 6120655..{head} of research/nous-jepa-f015-learner-cell. It does NOT restore on its own: it needs the F014-O chain "
    "(F014-O 6120655 <- PR003 2c41a06 <- R013 ca06284 ...), e.g. a clone of the GitHub repo or the F014-O Drive bundles. "
    "git bundle verify must be run inside such a repository.\n")
sums = []
for f in sorted(glob.glob(os.path.join(OUT, "**", "*"), recursive=True)):
    if os.path.isfile(f) and not f.endswith("SHA256SUMS.txt"):
        sums.append(f"{hashlib.sha256(open(f, 'rb').read()).hexdigest()}  {os.path.relpath(f, OUT).replace(chr(92), '/')}")
open(os.path.join(OUT, "SHA256SUMS.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(sums) + "\n")   # LF: sha256sum -c
ver = subprocess.run(["git", "-C", REPO, "bundle", "verify", bp], capture_output=True, text=True)
print("files", len(sums), "bundle verify:", "OK" if ver.returncode == 0 else ver.stderr[-300:], "head", head)
