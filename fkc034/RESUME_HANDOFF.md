# FKC-034 Resume Handoff

## 1. Authoritative References

- **Repository root:** `C:\Users\Home1\.mixdog\data\userdata\workspace\unclassified\repo`
- **Branch:** `research/protomind-fkc-034-autonomous-knowledge-development`
- **Registration commit:** `c8e4f6ec428e218608fcfccaa7106e5cb16f83dd`
- **Frozen code commit:** `9b06f2cb45dacc36e9a9a651c44c97c80d50dfe9` (`code_or_registry_dirty: false`)
- **Parent `FKC-033` commit:** `a2822daa03894077be6eb3b048cf7089e2205b6a` (`fkc033/results/run.zip` SHA-256 `03e7be3655551d71afe9345382af69170bae8922c510f411cd4f90a246dbf7b4`, Drive API checksum ID `1b5fMG1mIYBInJrYMIxLXBMkDkwwrKQS_`)
- **Confirmatory archive (untracked, awaiting final commit approval):**
  - `fkc034/results/run.zip` (`167,544` B) — SHA-256 `be36b0185ff55458b9865c377f4629c56b668f56bf22f84dfb3d4ffbdeb195d0`
  - `fkc034/results/summary.json` (`7,814` B) — SHA-256 `c7212ff09fb98a4c36412816efc999710866bfaf91f80df7d4d66d670218ebb0`
  - `fkc034/results/SHA256SUMS`
- **Raw unpackaged output (scratch, ephemeral):** `C:\Users\Home1\.mixdog\data\scratch\s.2f5d0be08c5aeecd\fkc034_confirmatory_out`
- **Verdict summary:** `6 SUPPORTED` (`H1b`, `H2a`, `H2c`, `H2e` [see P2-1], `H3a`, `H3b`) / `4 NOT_SUPPORTED` (`H1a`, `H2b`, `H2d`, `H3c`) / `0 UNINFORMATIVE`
- **Blind review:** `PASS_WITH_DISCLOSURES` (P0 `0`, P1 `0`, P2 `5`, P3 `10` — see `fkc034/REVIEW_RECORD.md`)

---

## 2. Exact Reproduction & Verification Commands

Run from `repo/`:

```powershell
# Independent verification of frozen archive (no network, ~3s)
python -u -m fkc034.verify fkc034/results

# Full deterministic regeneration (~8 min, CPU only)
python -u -m fkc034.run <fresh_out_dir> --package <fresh_pkg_dir>
python -u -m fkc034.verify fkc034/results --replay <fresh_pkg_dir>/run.zip

# Prior-phase regressions
python -u -m fkc033.verify fkc033/results
python -u -m fkc032.verify fkc032/results
python -u -m fkc031.verify fkc031/results
python -u -m fkc030.verify
python -u -m fkc029.verify
python -u -m fkc028.verify
python -u -m pytest fkc002 -q
```

---

## 3. Standing Non-Retroactive Rules

- Do **not** modify `FKC-001` through `FKC-033` or frozen `FKC-034` commits (`c8e4f6e`, `9b06f2c`), results, verdicts, or disclosures.
- Do **not** edit `fkc034/results/summary.json` to remove bare `Infinity` (preserve frozen archive checksum `c7212ff0...`; fix via `allow_nan=False` starting in `FKC-035`).
- Always report `H2e` together with disclosure `P2-1` (unregistered `ctrl=0 & treat>0` rule; `NOT_SUPPORTED` under `H2b`'s `>= 15` threshold).
- Always report `H3a`/`H3b` together with disclosure `P2-3` (strict `d×d` gain is `0.3–0.7%`; `H3b` shares the `unseen_dups` denominator with `H3a`).

---

## 4. Immediate Next Actions

1. On user confirmation, finalize `FKC-034` preservation:
   - Commit `fkc034/results/` and `fkc034/{RESULTS,REVIEW_RECORD,EXECUTION_STATE,RESUME_HANDOFF}.md`.
   - Push `research/protomind-fkc-034-autonomous-knowledge-development` to `origin`.
   - Create & re-read-verify Google Drive mirror `G:\내 드라이브\ProtoMind-Archive\protomind_fkc_034_<sha>`.
   - Upload & re-fetch `FKC-034_FINAL_<sha>_SHA256SUMS.txt` via Google Drive API.
2. When branching `FKC-035` from the finalized `FKC-034` commit, address the verified `FKC-034` disclosures directly:
   - **Pre-register explicit zero-control rules** for every ratio metric and enforce `json.dumps(..., allow_nan=False)` (P2-1, P3-1).
   - **Archive full `T_min`** and verify against a truly **independent** de Bruijn `λβη` normalizer + bank-wide ground-substitution sampling (P2-2).
   - **Separate `d×d` law discovery from `K`/`S`-anchored laws** — target laws genuinely generalizing across `derived × derived` pairs where `FKC-034` reached only `+0.3–0.7%` (P2-3).
   - **Decouple simplification (`E3b`) from collision explanation (`E3a`)** by including novel compositions and full multi-step equivalence checking, plus lossless subsumption checks so `T_min` never drops below `DIRECT_ONLY` under the rewrite step budget (P2-3, P3-10).
   - **Match collision-stream volume** when comparing law breadth across bank organizations (P2-1: `DL` fed `2.3–2.6×` more unique collisions than `LAZY`) and expand sample size / inferential controls beyond 5 all-seed thresholds (P2-5).
   - **Explore multi-variable (`>= 3-var`) & higher-order laws** (`S`, `B`-associativity, `C`-involution, `W`-duplication) and **long-horizon / multi-lifetime transfer** to test whether theory construction can pay back its upfront certification cost beyond a single `W5–W6` window (`H3c` failure).
   - **Align minor implementation specs**: `max_steps=6` backward subsumption (P3-5), set-level tombstone BFS check (P3-4), full rewrite-attempt cost accounting in online skipping (P3-6), and separate wall-clock runs without inline verification evals.
