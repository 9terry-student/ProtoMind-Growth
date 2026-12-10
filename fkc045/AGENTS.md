# FKC-045 Local Working Rules — Autonomous Knowledge Retention and Accessibility

- **Objective:** Investigate when knowledge that is derivable from the acquired knowledge system should remain explicitly available, whether the Core can decide this from its own evidence, and what caused the FKC-044 reducing-law accessibility loss. Establish `protomind_core` **v1.9.0** on branch `research/protomind-fkc-045-knowledge-retention-accessibility` (parent: final FKC-044 commit `325dfeaa13510ad055cb1334150f73892be9f5e8`).
- **Design record:** `fkc045/DESIGN.md` (exploratory diagnosis, definitions, mechanism, propositions, counterexamples, open problems). The diagnosis is exploratory and post hoc and is never cited as confirmatory evidence.
- **Registry:** `fkc045/registry/PROTOCOL.json` and `fkc045/registry/HYPOTHESES.json`, locked by `fkc045/registry/REGISTRATION_SHA256SUMS`. Each category of information has one authoritative source; documents cite it instead of restating it.

## Immutability and historical preservation

- Never modify `fkc001/`–`fkc044/` (code, registrations, results, verdicts, cancelled attempts, deviations, negative findings, reviews). `fkc045/run.py` imports phase-independent helpers from the frozen `fkc044/run.py`; nothing is copied or edited there.
- Historical tallies are reported side by side and never pooled: FKC-043 strict **6/4**, frozen evaluator **8/2**, coded **9/1**; FKC-044 empirical **2 SUPPORTED / 1 NOT_SUPPORTED** (H3, H5 supported; H4 not supported).
- `protomind_core/sk_engine.py` (`4782b826…`) and `protomind_core/verifier.py` (`362b75c3…`) stay byte-identical. Core v1.8.0 is reproduced from `325dfea` with `git -c core.autocrlf=false archive`; the working package is upgraded in place to `1.9.0`.

## Operational knowledge versus scientific archive

- Operational knowledge is unchanged from FKC-044 (`fkc044/AGENTS.md`): `OnlineTheory` state, the latest refresh snapshot and the law hit counts, plus the upstream `PersistentEndoState`. ERE reads the endogenous state's active ground relations (`DESIGN.md` D1) and keeps no additional persistent metadata.
- Scientific archive: audits and results files, emitted as bytes to external sinks; never read by any Core. The exploratory diagnosis results, `loss_anatomy.json` and `verify_report.json` are archive, not knowledge.

## Governance

- Registration and the code freeze precede any execution of a confirmatory seed at any scale. Pilots use `seeds.pilot` and the E1 fixture seed only.
- Kinds (HYPOTHESES `kinds`): `INTEGRITY` (prerequisite: if H1 fails every other verdict is withheld, HYPOTHESES `prerequisite_policy`), `EMPIRICAL`, `ATTRIBUTION`; verdicts per kind, never pooled.
- Every gated criterion is computed by `fkc045/run.py` and recomputed by `fkc045/verify.py`, which neither imports nor reads `fkc045/run.py` and is written by a different agent from the runner. A registered criterion the verifier cannot check is fixed before the lock.
- A defect found after confirmatory results are observed does not change the official result; a corrected evaluation is a separately labelled investigation, disclosed with both outcomes.
- Every attempt (completed, cancelled, failed) and its compute are recorded in `fkc045/EXECUTION_STATE.md`.

## Provenance categories

As in `fkc044/AGENTS.md`, with `DESIGN.md` Section 9 for ERE. The Core applies an investigator-designed retention principle; autonomous discovery is claimed only for concrete laws, decisions and witnesses.

## Foundation and scope

- Pure untyped `{S, K}` combinatory logic. The finite-algebra and `IPC(->)` systems stay separate. No heterogeneous knowledge fusion.
- External mathematical knowledge, human training problems, desired discoveries, evaluator inventories, the identities of laws behind evaluator-observed failures and prospective evaluation information stay outside autonomous learning.
- Any `NOT_SUPPORTED` verdict, growth instead of contraction, and unresolved shares are legitimate results.

## Seeds

PROTOCOL `seeds` is authoritative (confirmatory `45119…45161`, pilot `45077, 45083`, E1 fixture `44987`, exploratory `44123, 45007, 45013, 45053, 45061`).

## Environment

- `CPU_ONLY_ZERO_GRADIENT`; no gradient-based learning.
- Never use the `terminal` tool. Prefer single `python -B -u <script>` calls in PowerShell 5.1 (empty string arguments are dropped there). Pass `-c core.autocrlf=false` to `git archive`. Runner and verifier write every results file as bytes with LF line endings.

## Standing preservation authorisation

At phase completion: commit, push to `origin`, create a verified incremental bundle `325dfea..<final_sha>`, mirror to `G:\내 드라이브\ProtoMind-Archive\protomind_fkc_045_<short_sha>`, upload `FKC-045_FINAL_<short_sha>_SHA256SUMS.txt` through the Google Drive API and re-read it byte-exactly.
