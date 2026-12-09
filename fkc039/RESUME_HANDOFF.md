# FKC-039 Resume & Handoff Guide

* **Status:** **FKC-039 FINALIZED** (`10 SUPPORTED / 1 NOT_SUPPORTED`; blind review `PASS_WITH_DISCLOSURES`; ready to branch FKC-040 once directed by user)
* **Branch:** `research/protomind-fkc-039-continued-endogenous`
* **Re-Frozen Code Commit:** `826c0bff27aea7bc0b456d1137162bf0dac13636` (prior cancelled attempt 1: `f26af9c41b172eb906528ec9c2eb647c69166e77`)
* **Official Package:** `fkc039/results/{run.zip,summary.json,SHA256SUMS}` (`run.zip` `10a3a23d…393e`, `12,442,419 B`; `summary.json` `c69dd01f…b052`, `8,286 B`)
* **Preservation Targets:**
  * GitHub remote `origin` (`research/protomind-fkc-039-continued-endogenous`)
  * Local Drive mirror: `G:\내 드라이브\ProtoMind-Archive\protomind_fkc_039_<short_sha>` (includes verified git bundle `3235e70..<final_sha>`)
  * Google Drive API checksum file: `FKC-039_FINAL_<short_sha>_SHA256SUMS.txt` (`qazwdx2929@gmail.com`)

## Reproduction & Verification Commands

Run inside `repo/` (avoid PowerShell metacharacters `;`, `|`, `$`, `@'`; never use the `terminal` tool):

```powershell
# Verify preserved FKC-039 confirmatory archive (standalone strict mode, ~222 s)
python -B -u -m fkc039.verify --archive fkc039/results/run.zip

# Verify prior FKC-038, FKC-037, and FKC-036 packages from immutable detached snapshots
git archive --format=zip --output=snap_3235e70.zip 3235e7079b00d3d09bc07f1f13456dfc8ab0447f
git archive --format=zip --output=snap_16fb0ac.zip 16fb0ac0e3844e498e6f6345498c3d0fe6e8fd78
git archive --format=zip --output=snap_a6c0866.zip a6c08666b40d57b974149c9fc6357300bc20cb90
```

Note: on the live tree (`protomind_core` v1.3.0), `fkc038.verify` raises `TypeError` because the unsafe `_law_cache` keyword argument was removed by the `m-C` fix; verify `fkc038` from snapshot `3235e70`.

## Key Established Facts Entering FKC-040

1. **Incremental persistent propagation recovers retroactive knowledge (`H2c` SUPPORTED) and cuts verifier calls/wall clock (`H2a`, `H3d` SUPPORTED), but missed the locked `0.30` `db_ops` ratio (`H2b` NOT_SUPPORTED):** `SURVIVAL_RETAIN` matched `FULL_REBUILD` Tier 1 SHA-256 on `56/56` snapshots (`sk_eval_allocs = 0`), recovered `2,363` cumulative retroactive collisions (`602` during fixed-tool `P12→P16`; `+342` active Tier 1 vs `NAIVE_NEW_ONLY`), and cut pre-serialization wall clock by `52.0%` (`5.94 s → 2.84 s`). However, `db_ops_saved_ratio` reached `>= 0.30` on only `2/7` seeds (`0.2936 [0.2100..0.3206]`), `PERS` retains superseded-equation support (`1.24×` `FULL` law count), and serialized state reaches `6.7 MB` at P16 (`25.2–27.6 MB` at P64), offsetting much of the pre-serialization wall saving if written every refresh.
2. **Knowledge-from-knowledge (`K2`) creates genuine multi-variable laws via a mechanism × knowledge interaction (`H3a`, `H3b` SUPPORTED):** Deductive `crit_pair` produced `99.5%` (`3,368/3,385`) of admitted `SURV` `K2` laws with `0` `REFUTED`, lifting minimal multi-variable laws from `8 → 57` (`+49`, `p = 1/128`, e.g., `B x (B x y) = B (C2 x) y`), whereas the exact same operators produced **`0`** new multi-variable laws on `UNIFORM` (`3 → 0`). Inductive operators `erase_lift` and `law_lgg` were refuted `96.5%–100%` of the time.
3. **Bounded deductive explanation improves, mainly via `Tier 2b` (`H3c` SUPPORTED):** `R_T2a = 95 → R_T2ab = 99 → R_T2ab_K2 = 102` of `300` sampled `SURV` ground eqs (`+9`, `p = 1/128`; `K2` alone `+3 [0..6]`, `p = 1/64`; `2/3` remain unexplained).
4. **Online incremental law feedback still does not turn saved evaluations into wall-clock savings or `u_hard` discovery (`H3d` SUPPORTED with caveat):** `INCR_ENDO_LAW_FB` saves `524` evals at `theory_allocs = 0` and beats `FULL_ENDO_LAW_FB` on theory `db_ops` (`-154k`, `p = 1/128`) and wall time (`-0.93 s`, `p = 1/128`), yet remains `60%` slower overall than `BASE_NO_LAW` (`7.63 s` vs `4.78 s`) with null `u_hard` gain (`0` vs `BASE`, `p = 0.500`; `+3` vs `BATCH`, `p = 0.172`).
5. **64-period expansion stays active through `4.8M exec_allocs` (`H4a`, `H4b` SUPPORTED), with important baselines:** `FIXED36_H9_SURV` reached `u_hard = 57` (`P32→P64 +10 [3..14]`, `p = 1/128`) and `beyond_SK7 = 15,966` (`+6,732`, Jaccard `0.0263` vs `NO_REUSE_H21`), while `CONT68_H9_SURV` overtook `FIXED36` on `beyond_SK7` on `7/7` seeds at P64 (`17,786`, `+1,076`, `p = 1/128`). However, `FIXED36` block growth roughly halved (`3,153 → 1,556`), baseline arms also gained `u_hard` (`NO_REUSE +9`, `UNIF +5`), and persistent+`K2` state grew to `25–28 MB` + `5k–6k` `K2` rules.
6. **Immutability:** Never modify `fkc001/`–`fkc039/`, `protomind_core/sk_engine.py`, or any frozen historical verdict (including FKC-038 `H3a = NOT_SUPPORTED` and FKC-039 `H2b = NOT_SUPPORTED`).

## Recommended FKC-040 Candidates (Not Yet Authorized)

1. **Remediate `m39-A`–`m39-E` and snapshot compaction:** Clarify/harden `VerifyCache` lifecycle; keep registry prose strictly aligned with predicates (`m39-B`); compute all ratio/count checks directly in `verify.py` with consistent `law_max_ops = 500k` and primitive `K/S` checks on E4 `K2` laws (`m39-C`); unify verifier-ops (incl. tool-DAG calls), serialization-inclusive wall time, `endo_state_json_bytes`, and `unique_eval_calls` accounting (`m39-D`); use a direct `eval_demand` probe for `m-A` (`m39-E`); preserve `new_conjectures_invalid`/`unresolved` in E4 snapshots.
2. **State compaction & true incremental `db_ops` / wall savings:** Prune superseded-support history (decoupling `PERS` support from dead equations) and compress or delta-checkpoint `PersistentEndoState` (`6.7 MB` at P16 / `25–28 MB` at P64) so serialization-inclusive wall clock beats `FULL_REBUILD` and online `INCR` approaches or beats `BASE_NO_LAW`.
3. **Turning `Tier 2` + `K2` knowledge into genuine discovery and explanatory power:** Investigate why online cache-saving rewrites leave `u_hard` flat, and test whether multi-variable `K2` laws (`crit_pair`) enable stronger canonicalization, multi-step theorem/explanation search beyond `~1.07` steps (closing the `~66%` unexplained ground-collision gap), or compact law selection (curbing the `K2` P64 explosion of `4.8k–5.7k` rules and `20.9M db_ops`).
4. **Continued pure-`{S,K}` `CONT68` hypothesis or user-directed milestone:** Prospectively test the exploratory P64 finding that continued tool promotion (`CONT68`) slows `beyond_SK7` deceleration relative to `FIXED36` (`+1,076`, `7/7`), or proceed to whatever next direction the user authorizes.
