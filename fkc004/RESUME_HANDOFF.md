# FKC-004 handoff

Branch `research/protomind-fkc-004-development` starts at FKC-003 `9260ed1`. Read the [phase results](RESULTS.md), [execution state](EXECUTION_STATE.md), and [prior handoff](../fkc003/RESUME_HANDOFF.md). The phase contains a prospective successor-lineage study and a prospectively registered reconstruction follow-up selected after that study. E1 was locked at `99d0426`, its assessment workload amendment at `1fae999`, and E2 at `116bd4f`. The SQUAG basis test is explicitly post hoc.

The main carry-forward result is the difference between retaining a compact equational theory and recovering its working capabilities after compilation is cleared. SQUAG passes both. Murskiĭ supplies the case for a future R-versus-M intervention. Preserve the stock learner and keep theoretical diagnostics out of learning.

## Reproduction

Run from the Git repository root on Python 3.13.2 and NumPy 2.5.3. The default historical source path below contains the verified raw FKC-002 E1 and R1 records. The learner also reads the committed FKC-003 E2 archive and checks it against its manifest.

```powershell
$fkc2Raw = 'C:/Users/Home1/PROTOMIND_FKC_002/repo/runs_fkc002'
python -X utf8 -m fkc004.lineage $fkc2Raw e1_learner
python -X utf8 -m fkc004.assess e1_learner e1_assessment
python -m fkc004.summary e1_learner e1_assessment e1_summary.json
python -m fkc004.basis e1_learner squag_basis.json
python -X utf8 -m fkc004.reconstitution e1_learner e2_learner
python -X utf8 -m fkc004.reconstitution_readout e2_learner e1_learner e1_assessment e2_summary.json
python -m pytest fkc002/tests -q
```

For review of the recorded runs, extract the [E1 learner](results/e1_learner_raw.zip), [E1 assessment](results/e1_assessment_raw.zip) and [E2 learner](results/e2_learner_raw.zip) ZIPs. Their internal directory names are `learner`, `assessment-final` and `reconstitution`, respectively. Substitute those directory paths for the first, second and third new run directories. Both summaries and the basis audit reproduced by JSON value, excluding new evaluation timings in E2. All ZIP members passed CRC. The preserved FKC-002 suite passed 18 tests. Reruns of the CPU-limited learner can yield different trajectories and evaluation CPU times. [Result checksums](results/SHA256SUMS)
