# FKC-043 Resume & Handoff Guide

- **Current Phase:** `FKC-043` (`protomind_core` **v1.7.0**) — **COMPLETE & PRESERVED** on branch `research/protomind-fkc-043-autonomous-knowledge-rev`.
- **Immutable Anchors:**
  - Parent FKC-042 commit: `bbc00b99d4d6074dbce43a6f0b5b557f552fd8bf` (Core v1.6.0; `7/10` strict, `9/10` coded)
  - FKC-043 registration lock: `aff2420a6bd3151a07ceed90a114817b5e931781` (pre-run E2 amendment `be0e952`, inactive at scale `1.0`)
  - Core v1.7.0 freeze: `1f17b555b77c7a72bc1d927da4c0b2a71b7c2fa7`; official-run code: `e586c9a509518b4a514ac8c80b4d68e28c4c4acc` (`code_or_registry_dirty: false`)
  - Pinned unchanged primitives: `protomind_core/sk_engine.py` (`4782b826…`), `protomind_core/verifier.py` (`362b75c3…`)
  - Archived official `fkc043/results/run.zip` (`23,002,935 B`): `8a3463dcf81c9d58577d565683bf6bd0add9f6fc9b39f0cbbdb983ebecfc3143`; `summary.json`: `832552d1acfafb9c26fdb08d740614526da83c2a3f235742661ba4e37258b224`
- **Official Verdicts:** Strict registered text **`6 SUPPORTED / 4 NOT_SUPPORTED`** (`H1a`, `H2a`, `H3a` coverage/protocol; `H4b` empirical; `7/10` if `H3a` is read leniently) | Archived coded criteria **`9 SUPPORTED / 1 NOT_SUPPORTED`** (`H4b`; `8/10` under the frozen `1f17b55` evaluator).
- **Blind Review:** `blind-review-fkc043` → **`PASS_WITH_DISCLOSURES`** (`0 CRIT / 3 MAJ / 10 MIN`). See `fkc043/REVIEW_RECORD.md`.
- **Never Modify:** `fkc001/`–`fkc043/` directories, registrations, archived results, verdicts, reviews, `protomind_core/sk_engine.py`, `protomind_core/verifier.py`. Branch the next phase from the final FKC-043 commit.

## Reproduction & Verification Commands

Run from `repo/` (`CPU_ONLY_ZERO_GRADIENT`, Python `3.13.2`):

```bash
# Strictly verify the preserved FKC-043 archive (~792 s, includes live replay of ENDO_CARRY_REVISE seed 43019)
python -B -u -m fkc043.verify --results-dir fkc043/results --require-clean

# Re-run the full confirmatory suite (~3,519 s) into an alternate directory (never overwrite fkc043/results)
python -B -u -m fkc043.run --scale 1.0 --out-dir ../fkc043_repro
```

Historical phases `fkc042`–`fkc036`: export each frozen commit with `git -c core.autocrlf=false archive <sha>` into a fresh temporary directory and run that phase's standalone verifier (all `7/7` passed in `418.51 s` during FKC-043).

## Key Verified Findings Entering the Next Phase

1. **The Core now revises its own acquired knowledge with replayable proofs** for every maintain/delete/modify/deactivate/reactivate decision, keeps deleted laws out of its operational state, and never mislabels proven theorems (`H1b`, `H2a` coded, `H4a`). Across `42` online cycles: `276,066` deletions, `60,388` modifications, `144,728` maintains, `773` deactivations, `1` reactivation.
2. **Revision halves the active theory without losing prospective explanatory power, but does not add any** (E3: `461` vs `454` RAW vs `448` size-matched of `1,400` new P20 ground equations; `H3b` passes by `1`–`6` equations per seed).
3. **The strongest non-circular gain is reuse:** `REVISE` beats the size-yoked control on online law hits, derived-or-revised trace hits and evaluations saved (`7/7` each, `p = 1/128`).
4. **Falsified / not shown:** a guaranteed smaller explicit knowledge base over continuous operation (`H4b` `NOT_SUPPORTED`: P24 `p = 0.078`, seed `43049` grows `32,949` vs `22,923`); lower total cost (`1.36×` RAW verifier ops); higher discovery yield (all pairwise `p ≥ 0.109`); generality (multi-variable share falls `0.072 → 0.025`).
5. **Revision feeds back into expansion:** next-round amplification on `43019`/`43051` (`31,779` vs `16,614`; `22,222` vs `4,999` new minimal laws) and delete–re-derive churn (`31,288` re-derived deleted laws in E4); the Phase-2 budget leaves `191,698` law-cycle decisions unexamined; the dormant buffer is almost unused.
6. **`H2b` is circular by construction** (internal consistency only), and `H2c` is a sign count (generativity, not usefulness).

## Prioritized Remediation Backlog (from `REVIEW_RECORD.md`)

- **`MAJ-2`:** fix the scoped-revision key names (`bounded_domain`, `conditional_horn`) in the runner, archive all Horn certificates and verify them in `verify.py`.
- **`MAJ-1` governance:** never change a gated evaluator after observing a confirmatory result without registering the change first; include verdict flips in commit messages.
- **`MAJ-3`, `m43-8`, `m43-9`:** register non-circular primary tests (e.g. `REVISE` vs `YOKED` reuse; prospective explanation vs `RAW` with a non-inferiority margin) and avoid sign-count tests on non-negative counts.
- **`m43-3`, `m43-4`:** compute every gated criterion in `run.py`; register only what `verify.py` independently checks (online-refresh eval probe, lineage chain, raw P16 rep tree archive for leakage, subsumed modified-parent re-proofs, `mean_diff`, cycle count / scale / seeds, non-joins, no `--skip-replay` dependence).
- **`m43-5`:** deep-copy audit records so the archive cannot alias live law terms; make the E1 probe mutate audit contents.
- **`m43-6`, `m43-7`:** rename the 2-valued reactivation label, split base re-extraction from genuine re-derivation, remove wall-clock fields from checkpoint hashes, label the yoked control `EVALUATOR_ONLY` or move it out of the Core, and register every policy parameter.
- **Scientific direction:** make revision re-derivation-aware, replace the fixed Phase-2 budget with an evidence-driven schedule, and measure whether churn and `43049`-type growth disappear.

## Environment Notes

- `py-spy 0.4.4` was installed with `pip install --user` for read-only profiling (`C:\Users\Home1\AppData\Roaming\Python\Python313\Scripts\py-spy.exe`).
- On `2026-12-10` the auto-detected shell `C:\Users\Home1\AppData\Local\Microsoft\WindowsApps\pwsh.exe` stopped starting (spawn timeouts); the Mixdog system shell was set to `C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe` (PowerShell `5.1`). Reset to auto detection in Mixdog settings once `pwsh` works again.
- Long `--scale 1.0` runs are single-threaded; the dominant E4 cost is `ENDO_CARRY_REVISE` on seed `43019` (`723.5 s`), replayed once more inside `run.py` and once in `verify.py`.
