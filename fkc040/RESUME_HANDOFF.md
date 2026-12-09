# FKC-040 Resume & Handoff Guide

* **Status:** **FKC-040 FINALIZED** (`9 SUPPORTED / 2 NOT_SUPPORTED`: `H3b` not validly tested / inconclusive per `M40-1`, `H4c` null; blind review `PASS_WITH_DISCLOSURES`, `0 CRIT / 2 MAJ / 11 MIN`; ready to branch FKC-041 once directed by user)
* **Branch:** `research/protomind-fkc-040-acquired-knowledge-dev`
* **Frozen Code Commit (Official Run):** `b107d48e817f111efa6c597729241940ddd525a7` (initial registry lock: `38537fc94ba6eeffe13a3172b4acdbae17410691`; parent FKC-039: `71c6ab8c4d5b24e4a03b311f8516f7404d9fabda`)
* **Cancelled FKC-039 Attempt 1 (Preserved by Reference):** `f26af9c41b172eb906528ec9c2eb647c69166e77` (cancelled in E4 after `3,355 s`; no archived telemetry in `repo/`)
* **Official Package:** `fkc040/results/{run.zip,summary.json,SHA256SUMS}` (`run.zip` `0dc41e00504a9aa8ee25c54abc6a3e3ec0528f929b8f0888fa34004a779328c2`, `962,263 B`; `summary.json` `71169641dc5d2937d5bcc4174c44e0b0d53252985eebbaa502437ae4e72fb95f`, `3,128 B`)
* **Post-Run Verifier Amendment (`m40-1`):** `fkc040/verify.py:905-910` (`e603f890… → 79f9d6a2…`) fixes P20 replay flags. Always pass `--allow-code-drift` and confirm `code_drifted == ["fkc040/verify.py"]`. The frozen `b107d48` verifier exits `1` on `"replay E2 state_json_bytes mismatch at P20"`.
* **Preservation Targets:**
  * GitHub remote `origin` (`research/protomind-fkc-040-acquired-knowledge-dev`)
  * Local Drive mirror: `G:\내 드라이브\ProtoMind-Archive\protomind_fkc_040_<short_sha>` (includes verified git bundle `71c6ab8..<final_sha>`)
  * Google Drive API checksum file: `FKC-040_FINAL_<short_sha>_SHA256SUMS.txt` (`qazwdx2929@gmail.com`)

## Reproduction & Verification Commands

Run inside `repo/` (avoid PowerShell metacharacters `;`, `|`, `$`, `@'`; never use the `terminal` tool):

```powershell
# Verify preserved FKC-040 confirmatory archive using post-run amended verifier (~38 s)
python -B -u -m fkc040.verify --archive fkc040/results/run.zip --allow-code-drift

# Verify prior FKC-039..FKC-036 packages from immutable detached snapshots
git archive --format=zip --output=snap_71c6ab8.zip 71c6ab8c4d5b24e4a03b311f8516f7404d9fabda
git archive --format=zip --output=snap_3235e70.zip 3235e7079b00d3d09bc07f1f13456dfc8ab0447f
git archive --format=zip --output=snap_16fb0ac.zip 16fb0ac0e3844e498e6f6345498c3d0fe6e8fd78
git archive --format=zip --output=snap_a6c0866.zip a6c08666b40d57b974149c9fc6357300bc20cb90
```

## Key Established Facts Entering FKC-041

1. **Concrete Tier 1 ground relations — not law-from-law `crit_pair` — account for the measured explanation gap (`H3c` SUPPORTED):** On `300` sampled `survival` Tier 1 ground equations, `R_T2ab` covers `95.0 [93..117]`, adding `251–1,060` law-iterated rules yields `97.0 [94..118]` (`+0..+3`), whereas 1-step strict leave-one-out Tier 1 jumps to `154.0 [147..191]` (`+48..+76`, `p = 1/128`, `427/427` via `"bwd"` replacement). Non-proved high-support semantically `REFUTED` near-laws match `136.0 [127..154]`, pointing toward partial/conditional structure.
2. **Compact v2 serialization cuts P20 strict-JSON bytes by `59.7%` for key sets without wall-time speedup (`H2a`, `H2b` SUPPORTED; `m40-3`):** `survival` `v2/v1 = 0.4029 [0.4008..0.4043]` (`7/7 <= 0.60`, `p = 1/128`), with `70/70` Tier 1, `35/35` law/proved key-set, and `7/7` P12→P20 round-trip parity. However, median wall incl. serialize is `4.86 s` (`v2`) vs `4.78 s` (`v1`), `PERS_V2_PRUNE_STALE_SUP1` lost `55` proved laws, and `v2` inflates support counts on cross-source re-registration (`m40-3`).
3. **Cross-artifact ground-relation expansion was NOT validly tested in FKC-040 (`M40-1`, `M40-2`):** `ground_law_overlap` never fired (`ground_eqs_eligible = 0` on `14/14` runs: `_psize([f, a]) = 3 > 2`), so E3 `UNIFIED_ITER` and E4 `endogenous_unified` used only `refutation_spec` (`5` survival and `4` uniform laws literally absent as ordered pairs from `law_only_iter`). Separately, `bidir_equational_entailed` falsely flagged `948/957` literal `LAW_ONLY_ITER` rules as non-entailed due to forward-rewriting before seeding BFS (`M40-2`). Treat `H3b = NOT_SUPPORTED` strictly as inconclusive.
4. **Online uncached rewrite execution works accurately (`H4b` SUPPORTED) but shows null `beyond_sk7` gain and high wall overhead (`H4c` NOT_SUPPORTED):** `UNIFIED_REWRITE_EXEC` ran `19–131` uncached rewrites and `158–808` cached shortcuts (`8,058` verified traces, `0` failures, `0` NF mismatches), but `beyond_sk7 - BASE = [-216, -155, -134, 339, 572, 251, -928]` (`p = 15/32`) and median wall rose from `5.14 s → 13.16 s` (with `19.3M` `endo_verifier_db_ops` outside `exec_allocs`).
5. **Immutability:** Never modify `fkc001/`–`fkc040/`, `protomind_core/sk_engine.py`, or any frozen historical verdict (FKC-038 `H3a`, FKC-039 `H2b`, FKC-040 `H3b` & `H4c`).

## Recommended FKC-041 Candidates (Not Yet Authorized)

1. **Fix `M40-1` and `M40-2` with manipulation checks:** Use leaf count (or threshold `>= 3`) in `ground_law_overlap` with an `eligible > 0` pre-check, seed `bidir_equational_entailed` from the original `(lhs, rhs)` pair (plus a regression test that every rule in `rules_red`/`rules_bal` evaluates `True`), and run a clean prospective re-test of cross-artifact expansion.
2. **Remediate `m40-3`–`m40-11`:** Preserve separate `cand_sup`/`lgg_pair_sup` counts in compact v2 (`m40-3`); evict superseded LGG bucket partners (`m40-4`); remove tautological checks (`m40-5`); count `discover_laws` ground-sub evals in `unique_eval_calls` and test `ground_sub_samples > 0` (`m40-6`); fall back to direct evaluation when an uncached rewrite returns `None` (`m40-7`); tighten `verify.py` raw recomputation incl. LOO Tier-1 membership and exact replay smoke gate before freezing (`m40-1`, `m40-8`); embed allocation-cap boundary metadata in ledgers (`m40-9`); address single-round `pool_cap` saturation and round-1-only `refutation_spec` (`m40-10`).
3. **Investigate conditional/scoped laws or concrete-relation reuse:** Given `H3c`'s strong backward Tier-1 lift (`+48..+76`) and high-support near-law signal, study domain-restricted/guarded equivalences or structured concrete-relation reuse (pure `{S, K}`, no staged hierarchy) rather than raw global `crit_pair` growth.
