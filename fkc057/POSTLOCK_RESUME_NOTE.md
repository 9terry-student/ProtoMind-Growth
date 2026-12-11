# Prospective P88 input seam: production startup and compatibility

The locked FKC-057 register specified one exceptional operational start: seed 54121 at its actual, independently verified FKC-056 P88 snapshot. It was emitted during a run already configured through P96. The inherited FKC-055 source adapter accepted only a previously terminal snapshot: it insisted that its configured tick list end at the completed period. FKC-057's ordinary seed-54121 command therefore aborted before creating its output directory or executing an allocation. No seed-54121 FKC-057 outcome existed when addressing this compatibility issue.

This separate post-lock entry point only accepts the exact preregistered compressed source checksum and causal-state digest, verifies P88 completion, and checks the existing horizon P96 with every scheduled tick through P96. It changes the horizon to P104 and appends P100 and P104 to the existing absolute schedule; P92 and P96 are neither removed nor duplicated. All other saved state is retained. It passes this reconstruction into the unchanged acquisition and independent assessor for this exact recipient. The ordinary source authentication, acquisition, seal, replay checks, donor assignment, matching, eligibility, and outcome criteria remain unchanged. The other five recipients use the original command. This is a disclosed post-lock execution adaptation, not an unqualified as-launched run. The five original-entry-point results are separately available as a sensitivity scope and are not described as the entire preregistered cohort.

```bash
PYTHONHASHSEED=0 python3.13 -B -m fkc057.recover_verified_p88_seam acquire ../fkc057-confirm
PYTHONHASHSEED=0 python3.13 -B -m fkc057.recover_verified_p88_seam verify ../fkc057-confirm ../fkc057-confirm-review/54121.json
```
