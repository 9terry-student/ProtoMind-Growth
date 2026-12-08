# FKC-031 execution state

Executed and verified on `2026-12-08 KST` on branch `research/protomind-fkc-031-developmental-value`, descended from preserved FKC-030 commit `6a5749618cb8ecfd3dc8dca50659f804f84a9aa3`. Prospective registrations (`fkc031/registry/*.json`, `REGISTRATION_SHA256SUMS`, `AGENTS.md`, `__init__.py`) were locked in local commit `d9f2fdc155300846da597dfab3d9bbd43eb8db27` prior to implementation. Implementation (`sk_core.py`, `sk_learner.py`, `run.py`, `verify.py`) was frozen in local commit `b971213f41505532e39fbf607283b77ee262d4ff` (`code_or_registry_dirty: false`) prior to confirmatory execution. `FKC-001` through `FKC-030` remain strictly untouched.

## Predecessor preservation (`FKC-030`, completed)

| Destination | Identifier / Path | Integrity check |
| --- | --- | --- |
| GitHub branch | `research/protomind-fkc-030-cumulative-construction` (`6a5749618cb8ecfd3dc8dca50659f804f84a9aa3`, 11 files added incl. `REVIEW_RECORD.md`) | Pushed & verified |
| Google Drive mirror | `G:\내 드라이브\ProtoMind-Archive\protomind_fkc_030_6a57496` (`18` files + `fkc030_6a57496_full.zip` `116,357` B, SHA-256 `63de56b9…05bb5` + `MANIFEST` `ffb6fc61…5873` + `SHA256SUMS_ALL.txt`) | Full re-read hash verification passed |
| Google Drive API | `FKC-030_FINAL_6a57496_SHA256SUMS.txt` (file id `1zI0vF5Dw2IHhO-v15VrvuCaa6Aroxa1w`) | Re-fetched & exact match |

## FKC-031 study status (single-process CPU, `0` GPU / `0` gradient)

| Study / artifact | Registration | Status | Wall (s) | Outcome |
| --- | --- | --- | ---: | --- |
| Panels + Theorem `T1` (`n=1..8`, `626` trees) | `registry/E1_CAUSAL_DEVELOPMENTAL_VALUE.json` | Completed & verified | `0.76` | `U_hard = 350` (`RawSK_{<=7} = 1,261`, `82` abstains); `T1`: `541` normalized, `0` violations, `0` `U_hard` hits. |
| E1. Baselines, admission filters & knockouts | `registry/E1_CAUSAL_DEVELOPMENTAL_VALUE.json` | Completed & verified | `328.55` | `H1a`, `H1d` **SUPPORTED** (`H1d` w/ P2-2 disclosure); `H1b`, `H1c` **NOT_SUPPORTED**. Baselines+filters `131.19 s`, knockouts `197.35 s`. |
| E2. Storage-charged & lazy `R=2` compilation | `registry/E2_ORGANIZATION_AND_OVERHEAD.json` | Completed & verified | `109.88` | `H2a`, `H2b` **SUPPORTED**. `LAZY` cuts retention `−71.1%` at `0` median `U_hard` loss; `LAZY_CHARGED = 32`. |
| E2b. Interleaved `2.0 s` wall-clock matching | `registry/E2_ORGANIZATION_AND_OVERHEAD.json` | Completed & verified | `40.30` | `H2c`, `H2d` **NOT_SUPPORTED** (`EXEC` `19`, `LAZY` `20` vs `LITERAL` `22`, `PRIM_BFS` `2`). |
| E3 & D1–D4. Predictors, novelty feedback, Stage-2 transfer | `registry/E3_PREDICTORS_AND_RECURSIVE_DEPTH.json` | Completed & verified | `97.31` | `H3a` **SUPPORTED** (`rho = +0.913`); `H3b` **NOT_SUPPORTED** (`14 < 24 < 33`); `H3c` **NOT_SUPPORTED** (P2-1 frontier-masked). |
| **Total confirmatory run** | All 3 registries | Completed & verified | **`579.83`** | `5` **SUPPORTED**, `6` **NOT_SUPPORTED**; zero budget overshoot across all `402` windows. |

## Failure, fix, regression, and review ledger

- **FKC-030 P2 improvements implemented:** pre-attempt strict alloc cap (`0` overshoot across all `402` windows); redundant `canon_rules` removed; `prim_steps` vs derived `macro_steps` separated; code frozen in Git before execution (`b971213`, `code_or_registry_dirty: false`); full `10 × 5 = 50`-cell `D2` matrix across `4` arms (`200` cells, `0` omitted).
- **Pre-freeze audit fixes (applied to `sk_learner.py` before commit `b971213`):**
  1. Path-based recursive chain depth (`beyond_sk7_chain_depth = max(0, bsk7_path_nodes - 1)`, `u_hard_chain_depth = max(0, uh_path_nodes - 1)`) matching the E3 preregistration parenthetical, with direct-edge depths (`max_beyond_sk7_direct_depth`, `max_u_hard_direct_depth`) logged alongside in `D3`.
  2. Self-application `(a, a)` deduplication in `_maybe_lazy_compile` so `use_count == attempts` strictly (`1,489/1,489` verified at `100k`).
  3. Non-circular `FILTER_DL_CAP10` panel hit recording: because `107/350` `U_hard` targets have `dl = 11 > 10` (arity 4), generated `U_hard` hits rejected from the pairing bank are credited to `u_hard` while `u_hard_dl_le10`, `filtered_u_hard`, and `admitted_u_hard` are tracked separately.
- **Pre-freeze smoke & determinism probes:**
  - `--scale 0.02 --skip-wall` (`14.56 s`) + `fkc031.verify` passed.
  - Patched `--scale 0.03` (with `E2b`, `21.84 s`) vs `--scale 0.03 --skip-wall` (`20.51 s`) + `fkc031.verify --replay`: **EXACT MATCH**.
  - Single-seed `EXEC 600k` (`1.82 s`): `U_hard = 20`, proof DAG `67` nodes, `replay_proof_dag` passed (`va = 580`).
- **Confirmatory run & verifier:** `python -m fkc031.run <scratch_out> --package fkc031/results` (`579.83 s`, exit `0`) followed by `python -m fkc031.verify` passed (`FKC-031 VERIFY OK | U_hard=350 (RawSK<=7 distinct=1261, abs=82) | T1=626/0viol | EXEC0 DAG=106 (va=1019) | LIT0 DAG=96 (va=950) | strict_budgets=OK | D2=4x50 | summary.json 100% exact match`).
- **Prior-phase regressions (all exit `0`):**
  - `python -m fkc030.verify` — `FKC-030 VERIFY OK` (all 12 frozen verdicts intact)
  - `python -m fkc029.verify` — `FKC-029 VERIFY OK`
  - `python -m fkc028.verify` — passed unchanged
  - `python -m pytest fkc002 -q` — `18 passed in 6.78s`
- **Independent blind review (`fkc031-blind-review`):** **PASS_WITH_DISCLOSURES** (`0` P0/P1, `2` P2, `9` P3). Recomputed all `11/11` verdicts, all hashes, strict alloc caps across `20,134` raw trees at caps `{1200, 300, 60, 17}`, loosened-limit rerun of the `82` `RawSK_{<=7}` abstains (`73/82` normalized, `0` in `U_hard`), Window-1 snapshot fidelity, and direct-dependent `H1d` rerun (`6/13 = 0.4615`). See [REVIEW_RECORD.md](REVIEW_RECORD.md).

## Pending external preservation actions (awaiting explicit user confirmation)

- Stage and commit untracked `fkc031/results/` and documentation (`RESULTS.md`, `EXECUTION_STATE.md`, `RESUME_HANDOFF.md`, `REVIEW_RECORD.md`) on `research/protomind-fkc-031-developmental-value`.
- Push branch `research/protomind-fkc-031-developmental-value` to GitHub.
- Back up FKC-031 archive and zipped bundle to `G:\내 드라이브\ProtoMind-Archive\protomind_fkc_031_<shortsha>` with SHA-256 verification and upload `FKC-031_FINAL_<shortsha>_SHA256SUMS.txt` via Google Drive API.

[Results](RESULTS.md) · [Review record](REVIEW_RECORD.md) · [Handoff](RESUME_HANDOFF.md) · [Checksums](results/SHA256SUMS) · [Registration hashes](registry/REGISTRATION_SHA256SUMS)
