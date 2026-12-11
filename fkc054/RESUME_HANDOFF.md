# Reproducing FKC-054 and preserving the exact Git roots

Branch: research/protomind-fkc-054-continued-knowledge-development. Required parent: `2d847ee32606813d7c6b4547c54a24e687938d89` (finalized FKC-053). Use Python 3.13.5 with `PYTHONHASHSEED=0` from the project root. Both stable Core versions and FKC-001 through FKC-053 are unchanged.

```sh
export PYTHONHASHSEED=0
python3.13 -B -m fkc054.run pilot ../pilot
python3.13 -B -m fkc054.controls ../pilot ../controls.json
python3.13 -B -m fkc054.verify pilot ../pilot ../pilot-verification.json
python3.13 -B -m fkc054.run confirmatory ../confirm
python3.13 -B -m fkc054.verify confirmatory ../confirm ../confirm-verification.json
```

Use a fresh destination for independent reproduction. If resuming an interrupted run, rerun the acquisition entry point with the **same** destination and seed/canonical registration. All completed blocks are read back with an exact checkpoint identity and verification of the outgoing trace bytes, not interpreted trace content. It restores only a native and side checkpoint. A trace and checkpoint already sealed in the preparation window are published without repeating the block. An incomplete block without its sealed checkpoint is redone from its latest valid predecessor. Checkpoints record the actual seed, start/end, plan digest and source hashes; the learner never reads prior scientific findings or replay judgments. Do not change cohort/criteria on continuation.

To assess without rerunning any acquisition, unpack the registered raw ZIP(s) into one fresh directory and pass that directory to the verifier. Confirmatory records are split by seed, include prefix/pair-of-intervals for all four arms, and preserve exact checkpoints and outgoing traces. Code hash durations and scientific archive/CPU times are registration or measurement information, not mathematical inputs.

If Git authentication is still unavailable, do **not** reconstruct commits through file/commit REST endpoints: that would replace already recorded Git identities. Recover the verified FKC-053 bundle against its exact 052 parent if necessary, then the FKC-054 bundle against its exact 053 parent. Verify both bundle checksums and use an authenticated Git client. Push only the following explicit branch refs (no force, merge or PR), then check `git ls-remote --heads origin` for exact equality:

```sh
git push origin 2d847ee32606813d7c6b4547c54a24e687938d89:refs/heads/research/protomind-fkc-053-periodic-construction-relations
git push origin <verified-FKC-054-final-SHA>:refs/heads/research/protomind-fkc-054-continued-knowledge-development
```

The FKC-053 seed experiments must not be rerun as part of that recovery. The external checksum/Drive preservation receipt supplies exact SHA, folder and account verification and outstanding status without introducing a self-referential commit.
