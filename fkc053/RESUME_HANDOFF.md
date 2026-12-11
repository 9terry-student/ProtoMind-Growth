# Reproduce and preserve FKC-053
Parent `17717c06a83c21cbed0c88939ca57c96e3fb661f`; pre-acquisition lock `fe6ccc3b56abe0e372e8a4a17b87fb924c0038af`.
Branch `research/protomind-fkc-053-periodic-construction-relations`. Use Python 3.13 (tested 3.13.5), PYTHONHASHSEED=0, and fresh output paths. No previous phase file is modified. From repository root:

```sh
export PYTHONHASHSEED=0
python3.13 -B -m fkc053.run pilot scratch/pilot
python3.13 -B -m fkc053.controls scratch/pilot scratch/controls.json
python3.13 -B -m fkc053.run confirmatory scratch/confirm
python3.13 -B -m fkc053.verify confirmatory scratch/confirm scratch/report.json
python3.13 -B -m fkc053.costs scratch/confirm fkc053/registry/CONFIRMATORY.json scratch/costs.json
```

All six prefix and twelve postfork confirmatory gzip records were acquired and sealed. To score without repeating any acquisition, extract `results/confirmatory.zip` under `scratch/confirm`. The scorer creates a fresh report; exclude only the assessor's measured CPU/wall fields when comparing repeated assessments. The reference Native fork is capture-only; bare, uninterrupted parity was additionally verified on the pilot. Each successful run has an atomic gzip file with a validated boundary, arm and registration ID; a failed partial arm restarts from its P8 prefix. The terminal research state is the native checkpoint plus side_checkpoint with live receipts, candidate inputs, queue and unresolved-context signatures. To resume beyond P24 requires a distinct future registration, not rewriting the present one.

After final commit, build the export at a fresh staging location:
```sh
python3.13 -B -m fkc053.preserve ../fkc053-final-export
git bundle verify ../fkc053-final-export/fkc053_<short>.bundle
```
The export contains exact Git blobs in the fkc053 and protomind_core trees, their ZIP, and an incremental Git bundle requiring the FKC-052 parent. The historical base and both stable references are unmodified. Upload to a new private folder under the established ProtoMind-Archive, preserving subdirectories. Upload the SHA-256 manifest as a separate Drive API object; read back Google-reported sha256Checksum and size for each file and the manifest. Do not merge or create a PR. If explicit authorization for public publication is pending, withhold the GitHub push; once authorized, push only this branch and check its exact commit with git ls-remote. External preservation receipts name the final commit without a self-referential Git hash.

