# FKC-035 Resume Handoff

## 1. Authoritative References

- **Repository root:** `C:\Users\Home1\.mixdog\data\userdata\workspace\unclassified\repo`
- **Branch:** `research/protomind-fkc-035-autonomous-knowledge-expansion`
- **Registration commit:** `b0355e7b616db162aaafd2710e4fdf18407834db`
- **Frozen code commit:** `6a26484f81026562682ab2de8e952c994f858476` (`code_or_registry_dirty: false`)
- **Parent `FKC-034` commit:** `46b2d16382e6f200e9437c6997111847cb4c1317` (`fkc034/results/run.zip` SHA-256 `be36b0185ff55458b9865c377f4629c56b668f56bf22f84dfb3d4ffbdeb195d0`, Drive mirror `protomind_fkc_034_46b2d16`, Drive API checksum ID `1Uyp6xYyCVKVKEvRgNXfRXIMussb_ejVr`)
- **Confirmatory archive:**
  - `fkc035/results/run.zip` (`143,663` B) — SHA-256 `3d87019c1ea3f6f0229a51a86d16c52b695065936630e3f3f9e89b1e9d6cf37b`
  - `fkc035/results/summary.json` (`17,338` B) — SHA-256 `1111de5e14186f90f36e8762424bbc3bbf67bd8c0ccf29ba0e4f753bcec4b8df`
  - `fkc035/results/SHA256SUMS`
- **Ephemeral scratch artifacts (`C:\Users\Home1\.mixdog\data\scratch\s.2f5d0be08c5aeecd\`):**
  - `fkc035_confirmatory_out\{e1,e2,e3,summary}.json` (raw unpackaged outputs)
  - `fkc035_doc_stats.json` (extracted doc tables & sample lemmas/laws)
  - `m2_posthoc_diag.json` (`M2` uncapped `SK_NO_REUSE_LONG` 7-seed diagnostic)
  - `verif.log`, `v35.log` (verifier outputs)
- **Verdict summary:** `4 SUPPORTED` (`H1a`, `H2a`, `H2b`, `H3b`) / `5 NOT_SUPPORTED` (`H1b`, `H1c`, `H2c`, `H3a`, `H3c`) / `0 UNINFORMATIVE`
- **Blind review:** `PASS_WITH_DISCLOSURES` (`0` CRITICAL, `2` MAJOR [`M1`, `M2`], `5` MINOR, `8` DISCLOSURES — see `fkc035/REVIEW_RECORD.md`)

---

## 2. Exact Reproduction & Verification Commands

Run from `repo/`:

```powershell
# Independent verification of frozen archive (exits 1 solely on M1: 2 E3c lhs_timeout pairs)
python -u -m fkc035.verify fkc035/results

# Full deterministic regeneration (~4.5 min, CPU only)
python -u -m fkc035.run <fresh_out_dir> --scale 1.0 --package <fresh_pkg_dir>
python -u -m fkc035.verify fkc035/results --replay <fresh_pkg_dir>/run.zip

# Prior-phase regressions (all exit 0)
python -u -m fkc034.verify fkc034/results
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

- Do **not** modify `FKC-001` through `FKC-034` or frozen `FKC-035` commits (`b0355e7`, `6a26484`), `fkc035/results/*`, verdicts, or disclosures.
- Do **not** silently patch `fkc035/verify.py` to mask `M1` (`exit 1` on the 2 non-normalizing `E3c` `lhs_timeout` cases). Always state that both applied laws are sound (`weak`) and verified, while the two random open expressions diverge.
- Always report `H2a` together with `M2` (frozen `SK_NO_REUSE_LONG` stopped at `2,500` ep/gen = `217k–271k` allocs; post-hoc uncapped run at `~599k` allocs yields `u_hard = [10, 9, 10, 8, 9, 9, 10]`, so `SK_COMPACT_REL` still leads `[9..15]`, `p = 0.0078125`).
- Always report `H1b`, `H1c`, `H2c`, `H3a`, and `H3c` honestly as `NOT_SUPPORTED`.

---

## 4. Immediate Next Actions

1. **On user confirmation, finalize `FKC-035` preservation:**
   - Stage & commit `fkc035/results/` and `fkc035/{RESULTS,REVIEW_RECORD,EXECUTION_STATE,RESUME_HANDOFF}.md`.
   - Push `research/protomind-fkc-035-autonomous-knowledge-expansion` to `origin` and verify via `git ls-remote`.
   - Create & re-read-verify Drive mirror `G:\내 드라이브\ProtoMind-Archive\protomind_fkc_035_<sha>` (`fkc035_<sha>_full.zip`, `MANIFEST.json`, `SHA256SUMS_ALL.txt`).
   - Upload & re-fetch `FKC-035_FINAL_<sha>_SHA256SUMS.txt` via Google Drive API (`qazwdx2929@gmail.com`).
2. **Candidate research priorities for `FKC-036` (still pure `{S, K}`):**
   - **Replace raw law count with non-degenerate quality metrics:** filter out variable-dropping laws (`all_vars_retained == true`) and reward algebraic structure (e.g., `B`-associativity, involutions, compositional laws) over `K`-padding collapses (`H3a` lesson).
   - **Structural single-step rewrite verification in untyped `{S, K}`:** certify each `E3c` step by checking `(verified law instance applied in context)` rather than requiring whole-expression normalizability (`M1` fix), and evaluate on realistic agent-generated composite terms instead of uniform random terms (`H3c` lesson).
   - **Remove episode-cap confounds & equalize compute directly:** drop `max_eps_per_gen` in favor of a pure `exec_allocs` cap (`M2` fix) and replace zero-by-construction baselines with nontrivial depth-matched controls.
   - **Investigate *why* extraction optimality flips across worlds (`H1c` vs `H2b`):** in `IPC(→)` high-reprovability beats low-reprovability (`5/7` seeds), whereas in untyped `{S, K}` compactness + relevance dominates (`19–24` vs `0–3`); test whether intrinsic compositional utility (reuse yield / reduction cost) unifies both regimes.
   - **Decouple goal-directed reprovability from exploratory novelty (`H1b`, `H2c`):** hindsight goal conditioning clearly doubles reprovability (`7/7` in both worlds) without reliably improving frontier expansion over shuffled-goal / random exploration; investigate policies that explicitly convert acquired knowledge into *new-structure* generation rather than re-proving seen goals.
   - **Strengthen negative controls & independent checks:** pass genuinely corrupted lemmas through `verify_ipc_lemma_library`, include intermediate bank nodes in ground substitution, and decouple `verify.py` from `run.py` helpers.
