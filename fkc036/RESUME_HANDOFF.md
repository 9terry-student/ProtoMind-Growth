# FKC-036 Resume Handoff

## 1. Authoritative References

- **Repository root:** `C:\Users\Home1\.mixdog\data\userdata\workspace\unclassified\repo`
- **Branch:** `research/protomind-fkc-036-autonomous-expansion-core`
- **Parent (`FKC-035` final, untouched):** `83cbeb85bec653955a47a689f8d2f8d0055d8931` (`fkc035/results/run.zip` SHA-256 `3d87019c1ea3f6f0229a51a86d16c52b695065936630e3f3f9e89b1e9d6cf37b`, Drive mirror `protomind_fkc_035_83cbeb8`, Drive API checksum ID `16qdqXLNEtURtK_U928dz3-tBhnRqLlQn`)
- **Registration commit:** `ae55d5067530dba17d7454c24b12a5113221e1a5`
- **Frozen code commit:** `e4e2bc552078715b39c04dbb1981912ba2929449` (`code_or_registry_dirty: false`)
- **Standalone Core package:** `repo/protomind_core/` (`__version__ = "1.0.0"`, zero `fkc*` imports; `verifier.py` stdlib-only `enum`, `json`)
- **Confirmatory archive (`repo/fkc036/results/`):**
  - `run.zip` (`109,051` B) — SHA-256 `e4c76e6bbc584139d140b7e036cc41b305b426fc46356b6ad81023a29749a54d`
  - `summary.json` (`12,511` B) — SHA-256 `2febca0ae9e0ac415d122c8d990d9c3e48d7b361df806110cdd9964bcc377260`
  - `SHA256SUMS`
- **Official verdicts:** **`3 SUPPORTED`** (`H1a`, `H1b`, `H3a`) / **`3 NOT_SUPPORTED`** (`H2a`, `H2b`, `H2c`)
- **Blind review:** **`PASS_WITH_DISCLOSURES`** (`0` CRITICAL, `0` MAJOR, `6` MINOR, `8` DISCLOSURE — see `fkc036/REVIEW_RECORD.md`)
- **Ephemeral scratch artifacts (`C:\Users\Home1\.mixdog\data\scratch\s.2f5d0be08c5aeecd\`):**
  - `fkc036_full_raw\{e1,e2,e3,summary}.json` (unpacked confirmatory outputs)
  - `fkc036_doc_stats.json` (extracted tables & regression records)
  - `fkc036_pilot\pilot_36001.json` (excluded-seed `36001` pilot)
  - `fkc036_s1_pkg\`, `fkc036_s2_pkg\` (pre-freeze `--scale 0.05` dual smoke archives)

---

## 2. Exact Reproduction & Verification Commands

Run from `repo/`. **Environment note:** Prefer single direct `python -B -u ...` invocations with no PowerShell metacharacters (`;`, `|`, `$`, `@'`), and never use the `terminal` tool (hangs / `os_code: 26`).

```powershell
# Standalone Core v1.0.0 CLI (zero fkc* dependency)
python -B -u -m protomind_core --seed 1 --periods 4 --allocs-per-period 50000

# Independent verification of frozen FKC-036 archive (~32s, exits 0)
python -B -u -m fkc036.verify fkc036/results

# Full deterministic regeneration (~5.2 min, CPU only)
python -B -u -m fkc036.run --scale 1.0 --out-dir <fresh_out_dir> --package <fresh_pkg_dir>
python -B -u -m fkc036.verify fkc036/results --replay <fresh_pkg_dir>/run.zip

# Prior-phase regressions (fkc035 exits 1 solely on preserved M1; all others exit 0)
python -B -u -m fkc035.verify fkc035/results
python -B -u -m fkc034.verify
python -B -u -m fkc033.verify
python -B -u -m fkc032.verify
python -B -u -m fkc031.verify
python -B -u -m fkc030.verify
python -B -u -m fkc029.verify
python -B -u -m fkc028.verify
python -B -m pytest -q fkc002
```

---

## 3. Standing Non-Retroactive Rules & Preservation Policy

- Never modify `FKC-001` through `FKC-036` frozen registrations, code commits, `results/`, or official verdicts (including `FKC-035` `M1` `exit 1` and `FKC-036` `3 SUPPORTED / 3 NOT_SUPPORTED`).
- Any future Core changes bump `protomind_core.__version__` (e.g. `1.1.0`) on a new research branch (e.g. `research/protomind-fkc-037-...`) created from the final `FKC-036` commit.
- Standing user authorization: proceed directly with final commit, GitHub push, Google Drive mirror (`G:\내 드라이브\ProtoMind-Archive\protomind_fkc_<num>_<sha>`), Drive API checksum file (`FKC-<num>_FINAL_<sha>_SHA256SUMS.txt`, `qazwdx2929@gmail.com`), and re-read verification once confirmatory run, regressions, blind review, and docs are complete.

---

## 4. Recommended Next Research Directions (`FKC-037` / `protomind_core` v1.1.0)

1. **Test guided exploration as Core v1.1 default (within pure `{S, K}`):** `FKC-036` falsified `CORE_V1_UNIFORM` vs `NO_REUSE_LONG_MATCHED` (`med 10 vs 12`, `p = 0.547`) while showing `CORE_V1_HINDSIGHT` beat both uniform (`+7`, `7/7`, `p = 0.0078`) and no-reuse (`+7`, `7/7`, `p = 0.0078`) at identical `600k` allocs via `+26%` more unique normalizing evals. Disentangle goal-conditioned hindsight from simpler intrinsic termination/cost-avoiding policies (and test retaining vs resetting learned tables across periods).
2. **External transfer without action-space dilution:** `WITH_CORE_V1_TOOLS` (`28` tools, `horizon=7`) lost to `PRIM_ONLY_H15` (`med 3 vs 6`, `6/7` seeds). Test compact high-leverage subsets (e.g. `4–8` tools) or policy-guided transfer at matched budgets.
3. **Verifier hardening (`REVIEW_RECORD.md` `m1`–`m6`):** Wire `classify_law_weak_vs_ext` into `verify.py`, add optional equation re-check inside `verify_rewrite_trace`, split cycle vs dangling checks in control 8, enforce `type(bit) is int` on trace paths, test `eval_demand` equivalence with derived-tool `rules`, and decouple `verifier.py` import from `protomind_core/__init__.py`.
4. **Stay inside pure `{S, K}` unless authorized otherwise:** Keep `IPC(→)` strictly separate unless heterogeneous knowledge fusion is explicitly authorized.
