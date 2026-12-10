# FKC-044 Local Working Rules — Autonomous Knowledge Revision and Regulation of Knowledge Growth

- **Objective:** Investigate whether autonomous knowledge construction and revision can operate together without unnecessary cycles of accumulation, deletion and reconstruction. Establish `protomind_core` **v1.8.0** on branch `research/protomind-fkc-044-construction-revision-interaction` (parent: final FKC-043 commit `6a45e11dd0b381bdaa44145455f5c3be7504f84b`) and remediate every FKC-043 blind-review finding (`MAJ-1`, `MAJ-2`, `MAJ-3`, `m43-1`–`m43-10`).
- **Design record:** `fkc044/DESIGN.md` (exploratory diagnosis of v1.7.0, definitions, mechanism, propositions with proofs, counterexamples, open problems). The diagnosis is exploratory and post hoc; it is never cited as confirmatory evidence.
- **Registry:** `fkc044/registry/PROTOCOL.json` (seeds, schedule, every CoreConfig field, every relevant function default, arms, studies, measurement definitions, statistics, execution, archive layout) and `fkc044/registry/HYPOTHESES.json` (`H1`–`H5`); locked by `fkc044/registry/REGISTRATION_SHA256SUMS`. Each category of information has one authoritative source; documents cite it instead of restating it.

## Immutability and historical preservation

- Never modify `fkc001/`–`fkc043/` directories, registrations, results, verdicts, cancelled-attempt records, registration deviations, negative findings or reviews.
- FKC-043 is preserved at `6a45e11` with strict registered-text tally **`6 SUPPORTED / 4 NOT_SUPPORTED`**, original frozen-evaluator tally **`8 / 2`** and final archived coded tally **`9 / 1`**; all three are reported side by side wherever FKC-043 is cited.
- `protomind_core/sk_engine.py` (`4782b826…`) and `protomind_core/verifier.py` (`362b75c3…`) stay byte-identical. Core v1.7.0 remains reproducible from `6a45e11`; the working package is upgraded in place to `1.8.0` (single canonical package). Historical phases are reproduced from their own commits with `git -c core.autocrlf=false archive`.

## Operational knowledge versus scientific archive

- Operational knowledge = `OnlineTheory` state (active and dormant laws, tool prefix, coherent-mode metadata), the latest refresh snapshot (read by law feedback) and the law hit counts (read by revision). It is serialised in checkpoints and counted in `final_op_bytes` (PROTOCOL `measurement_definitions`).
- Scientific archive = cycle and revision audits, every refresh snapshot and each period's rewrite-trace records, emitted as strict-JSON bytes to an external sink, and the files of the results directory. The Core keeps no reference to them; checkpoints contain none of them; audit production cost is kept in a non-checkpointed `audit_ledger`. Archives are never read by the Core.
- In COHERENT no record of removed laws (blacklist, tombstone, hidden deleted-law store, usage counts) is read by any operational decision: hit counts are restricted to active and dormant laws after every refresh. Provenance fields of kept laws (`parent_laws`, `revision_parents`) can contain the terms of later-removed parents; they are write-only, bounded by the kept laws and counted in `final_op_bytes`. RAW and REVISE_V17 keep the v1.7.0 hit-count behaviour; this is disclosed and counted in E3 `final_op_bytes`.

## Governance (remediation of MAJ-1, m43-1, m43-2)

- Registration and the confirmatory code freeze happen before any confirmatory seed is executed at any scale. Pilots use only `seeds.pilot` and the E1 fixture seed; the runner refuses confirmatory seeds in pilot mode, and a non-pilot run executes exactly the registered seeds, studies and scale from a clean tree with a locked registry.
- Hypothesis kinds (HYPOTHESES `kinds`, `tally_policy`): H1 `INTEGRITY`, H2 `MECHANISM_CHECK` (direction predicted by DESIGN P2), H3–H5 `EMPIRICAL`. Verdicts are reported per kind; only empirical verdicts bear on sustainable development.
- Every gated criterion is computed in `fkc044/run.py` and independently recomputed by `fkc044/verify.py`, which does not import or read `fkc044/run.py`. A registered criterion that `verify.py` cannot check is a defect to be fixed before the lock, not a disclosure afterwards.
- Performance or evaluator changes after the freeze are not allowed before the confirmatory run. If a defect is found **after** confirmatory results have been observed, the original result stays the official result; the corrected evaluation is run as a separately labelled investigation, disclosed with both outcomes, and the commit message states any verdict that would change.
- Every attempt (completed, cancelled, failed) and its compute are recorded in `fkc044/EXECUTION_STATE.md`.

## Provenance categories

- `HUMAN_SPECIFIED_PRIOR`: `{K, S}`, binary application, normal-order reduction, compiled DAG tracking, the 4-valued semantic verifier (`PROVED`, `REFUTED`, `INVALID_EVIDENCE`, `UNRESOLVED`). `VerifyCache` is not claimed to be tamper-resistant against in-process reflection.
- `EXTERNAL_RESEARCH_AGENT`: exploration loop and policies, `PersistentEndoState`, `expand_equational_knowledge` (including semi-naive restriction), `AccessibilityGate`, `revise_knowledge_state` (including the unexamined-first schedule), `OnlineTheory`, `discover_scoped_knowledge`, all budgets and schedules.
- `PROTOMIND_CORE_GENERATED`: concrete laws, admission and non-materialisation decisions, maintain/delete/modify/deactivate/reactivate decisions and witnesses, modified representations, scoped certificates, produced by running these procedures on the Core's own experience.
- `EVALUATOR_ONLY`: the E2 exploration stream arm, rematerialisation classification, prospective evaluation sets, countermodel audits, statistics.
- The Core applies investigator-designed construction and revision principles; it does not construct those principles. Autonomous discovery is claimed only for the concrete knowledge and decisions.

## Foundation and scope

- Pure untyped `{S, K}` combinatory logic is the only foundation. The original finite-algebra and `IPC(->)` systems stay separate. No heterogeneous knowledge fusion.
- External mathematical knowledge, human training problems, desired discoveries, evaluator inventories and future evaluation information stay outside autonomous learning.
- Non-mandatory outcomes: any `NOT_SUPPORTED` verdict, growth instead of contraction, unchanged or lower discovery, no change in generality, re-introductions of removed knowledge, and large unresolved shares are legitimate results.

## Seeds

- Confirmatory: `[44101, 44111, 44119, 44123, 44129, 44131, 44159]` (first seven primes ≥ 44101; not executed before the lock).
- Pilot: `[44017, 44021, 44027]`; E1 fixture: `44029`.
- Exploratory diagnosis (Section 1 of `DESIGN.md`): FKC-043 seeds `43019`, `43049` (post hoc analysis of a closed phase) and pilot seeds `44017`, `44021`.

## Environment

- `CPU_ONLY_ZERO_GRADIENT`; no gradient-based learning is used or authorised in this phase.
- Never use the `terminal` tool. Avoid PowerShell metacharacters; prefer single `python -B -u <script>` calls. On Windows pass `-c core.autocrlf=false` to `git archive`.

## Standing preservation authorisation

At phase completion (confirmatory run, strict verification, historical regressions, independent blind review and documentation complete): commit, push to `origin`, create a verified incremental git bundle `6a45e11..<final_sha>`, mirror to `G:\내 드라이브\ProtoMind-Archive\protomind_fkc_044_<short_sha>`, upload `FKC-044_FINAL_<short_sha>_SHA256SUMS.txt` through the Google Drive API (`qazwdx2929@gmail.com`) and re-read it byte-exactly.
