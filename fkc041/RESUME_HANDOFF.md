# FKC-041 Resume & Handoff Guide

* **Status:** **FKC-041 FINALIZED** (blind review **`PASS_WITH_DISCLOSURES`**, `0 CRIT / 1 MAJ / 7 MIN`; strict registered-text tally **`9 SUPPORTED / 3 NOT_SUPPORTED`** with `H1a = NOT_SUPPORTED` per `MAJ-1`, `H3b_nonent = NOT_SUPPORTED`, `H4c = NOT_SUPPORTED`; archived coded-criterion tally **`10 SUPPORTED / 2 NOT_SUPPORTED`**)
* **Branch:** `research/protomind-fkc-041-cross-form-knowledge-dev`
* **Prospective Registration Lock Commit:** `39153bff54a771480884af682dc6bfc8feae9989` (`0` amendments)
* **Frozen Code Commit (Official Run, Zero Post-Run Drift):** `6394119a3961e1e5d4485d8c6daa52abcedbad80`
* **Parent FKC-040 Final Commit:** `f92be29b79b7196d36310511766d89d72fb6d6da` (`fkc040/results/run.zip` `0dc41e00504a9aa8ee25c54abc6a3e3ec0528f929b8f0888fa34004a779328c2`)
* **Cancelled FKC-039 Attempt 1 (Preserved by Reference):** `f26af9c41b172eb906528ec9c2eb647c69166e77` (cancelled in E4 after `3,355 s`; no archived telemetry in `repo/`)
* **Official Package:** `fkc041/results/{run.zip,summary.json,SHA256SUMS}` (`run.zip` `b560817ec1f06777f07bbd23a6d1118859a05723f2aad49b371fc472e088a363`, `3,380,256 B`; `summary.json` `7b8440b0ab561c4513aff60d81bd645693f64b88de1d1a283db1d2c3c37e6c9b`, `12,333 B`)
* **Preservation Targets:**
  * GitHub remote `origin` (`research/protomind-fkc-041-cross-form-knowledge-dev`)
  * Local Drive mirror: `G:\내 드라이브\ProtoMind-Archive\protomind_fkc_041_<short_sha>` (includes verified git bundle `f92be29..<final_sha>`)
  * Google Drive API checksum file: `FKC-041_FINAL_<short_sha>_SHA256SUMS.txt` (`qazwdx2929@gmail.com`)

## Reproduction & Verification Commands

Run inside `repo/` (PowerShell: avoid `;`, `|`, `$`, `@'`; never use `terminal`; on Windows pass `-c core.autocrlf=false` to `git archive` so LF SHA-256 hashes match stored blobs):

```powershell
# Verify preserved FKC-041 confirmatory archive strictly (no --allow-code-drift, ~34 s)
python -B -u fkc041/verify.py --zip fkc041/results/run.zip

# Verify prior FKC-040..FKC-036 packages from immutable detached snapshots
git -c core.autocrlf=false archive --format=zip --output=snap_f92be29.zip f92be29b79b7196d36310511766d89d72fb6d6da
git -c core.autocrlf=false archive --format=zip --output=snap_71c6ab8.zip 71c6ab8c4d5b24e4a03b311f8516f7404d9fabda
git -c core.autocrlf=false archive --format=zip --output=snap_3235e70.zip 3235e7079b00d3d09bc07f1f13456dfc8ab0447f
git -c core.autocrlf=false archive --format=zip --output=snap_16fb0ac.zip 16fb0ac0e3844e498e6f6345498c3d0fe6e8fd78
git -c core.autocrlf=false archive --format=zip --output=snap_a6c0866.zip a6c08666b40d57b974149c9fc6357300bc20cb90
```

## Key Verified Findings Entering FKC-042

1. **Core v1.5.0 restored experimental integrity (`M40-1`, `M40-2`, `m40-1`–`m40-4`, `m40-6`, `m40-7` FIXED):** Leaf-count eligibility brought direct-mult ground equations from `0` to `225–296` (`100%` on `14/14` runs); 3-valued original-seeded entailment with Birkhoff countermodels passed `7,905/7,905` variable-renamed BFS re-checks and `511/511` countermodel checks (incl. un-subsumed union); strict frozen `fkc041/verify.py` exited `0` with `0` code drift and `0` registry amendments; compact v2 reached `2.4833×` median compression (`survival` P20) with `0` support-count mismatches vs v1; dual-parent LGG active tracking and online rewrite-None fallback (`18/18`, `0` NF mismatches) are active and verified.
2. **Reducing concrete × universal overlap produces genuinely new equational theorems (`453/453 PROVED`), with certified abstract-theory independence on `5/7` `survival` and `5/7` `uniform` seeds (`H3b_new` SUPPORTED, `H3b_nonent` NOT_SUPPORTED):** Across `14` runs, `unified_gl_reduce` yielded `93` `ENTAILED_VERIFIED`, `56` `NOT_ENTAILED_ESTABLISHED` (`34` `sk_reinterp_shared_const` + `22` `sk_reinterp_fresh_const`, e.g. `(L5 (L5 x0)) = (L31 x0)` from Church-2-like `((L21 x0) x1) = (x0 (x0 x1))` and `(L21 L5) = L31`, countermodel `L31 -> L5` preserving `9` rules), and `271` `UNESTABLISHED_WITHIN_BUDGET`. Expanding overlap produced `3,840/3,840` `PROVED` `size_delta = +2` records (true by construction up to the `120`/round cap).
3. **Scoped knowledge separates finite validity from general conditional validity (`H3d` SUPPORTED, `0` refuted conjectures admitted):** Bounded finite-domain records (`19–23`/run with `>= 2` distinct proved tools), `79` image-guarded universal specializations (`68/79` already entailed by `LAW_ONLY_ITER`), and `102` verified `SINGLE_CTX_SUBST` conditional Horn wrapper-invariance theorems (`0` cross-conjecture; `11/102` strictly extending the parent's finite proved domain) coexist cleanly with formal scope labels.
4. **Prospective `P16 -> P24` utilization confirms compositional leverage of concrete Tier 1 + universal laws (`H4b` SUPPORTED, `H4c` NOT_SUPPORTED):** `T1_ONLY = 0` and `DM_ONLY = 0` on `14/14` runs; `T2ab + T1` adds `+22..+57` (`7/7`, `p = 0.007812`) over `T2ab` alone vs `+0..+6` for `LAW_ITER`. Without Tier 1 side-steps, `UNIFIED_FULL` vs `LAW_ITER` is `NOT_SUPPORTED` (`3/7` strictly higher, `p = 0.125`). Exploratory signals (not confirmatory): `UNIFIED_FULL_T1 > LAW_ITER_T1` on `6/7` `survival` seeds (`+1..+15`), and `UNIFIED_GL_REDUCE` anticipated more brand-new `P24` minimal laws than `LAW_ONLY_ITER` on `7/7` `survival` seeds (`98` vs `80`).
5. **Open engineering items (`MAJ-1`, `m-1`–`m-7`):** Add `accounting_boundary` to `extract_endogenous_knowledge`, `derive_knowledge_from_knowledge`, and `discover_laws` (`core.py:4098,4484,5731`); replace `literal_member`-shortcut-only self-check with variable-renamed BFS check; increment fallback counter inside the actual `_apply_ids` call branch; use live `update()` in E1 dual-parent probe; eliminate the `7` hard-coded placeholder zeros in `run.py`; tighten `verify.py` raw recomputation; rename `discover_laws_gs_eval_calls`; track full registration + derivation lineage for LOO; deduplicate `P24` targets by application edge with uniform seeded sampling; update stale `"v1.4.0"` docstrings at `core.py:1` and `:1458`.
6. **Immutability:** Never alter `fkc001/`–`fkc041/`, `protomind_core/sk_engine.py`, or any frozen verdict (`FKC-038 H3a`, `FKC-039 H2b`, `FKC-040 H3b/H4c`, `FKC-041 H1a` strict-text disclosure / `H3b_nonent` / `H4c`).
