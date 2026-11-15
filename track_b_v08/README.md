# ProtoMind v0.8: observation feedback and goal planning

Baseline `539e97e5eb13becff67da4893786b784c1e286fc`. Earlier source packages and results are preserved.

D and I execute the original v0.7.1 classes. N_OL / N_CL compare node-only open / closed loop; G_CL retains the original graph; A_CL adds preserved D adaptation; I_CL adds preserved I information probing and early validation. U_CL propagates relation hypothesis uncertainty, U_mean removes distribution propagation but retains posterior means; U_no_probe removes active probes; U_no_validation freezes graph validation/revision after warmup. No new backbone training.

Every goal action is followed by an actual observation. A closed-loop policy searches the remaining original horizon and retains the actual routed predecessor cell. It never extends the goal horizon or interaction budget. It does not validate relations inside a goal horizon. Relation hypotheses update from each observation. U policies may predict with proposed revisions, without labeling them confirmed. Twelve deterministic stratified joint scenarios approximate posterior expected absolute terminal loss; this is not calibrated Bayesian physics or a guarantee of optimal belief-space control.

All six original schedules, 16 warmup episodes (192 actions), 12 actions per online episode, horizons 2/3/4, original numeric goals and tolerances are unchanged. D/I retain their preserved isolated logging oracle; new policies obtain no oracle metric until post-policy evaluation. The evaluator uses exhaustive simulator copies and no equations. It reports reachability, terminal error, oracle regret and a telescoping prefix-action regret decomposition. The benchmark is deterministic and short-horizon; three preserved models are descriptive replication units.

Fresh seed offsets: development 3250000, confirmation 7250000, test 10250000. Old confirmation data are only failure-analysis references. The execution lock rejects runtime/protocol changes on resume. New policies checkpoint after every episode. Confirmation requires the frozen runtime digest in `docs/v08_confirmation_freeze.json`.

```powershell
python -m tools.v08_diagnose
python -m pytest track_b_v08/tests -q
python -m tools.v08_parallel --stage development --out results/v08_development
# After freezing source, protocol, development results, and test evidence:
python -m tools.v08_parallel --stage confirmation --out results/v08_confirmation
python -m track_b_v08.experiment --stage test --out results/v08_cli_resume --seeds 0 --conditions U_CL --scenarios E5 --stop
python -m track_b_v08.experiment --stage test --out results/v08_cli_resume --seeds 0 --conditions U_CL --scenarios E5 --resume
python -m tools.v08_package --stage final
```

Full source and the three original graph checkpoints are included in each stage archive. Atomic checkpoint integrity sidecars carry SHA-256 and experience digests. Workers use disjoint model-seed directories and resume individual completed runs and partial checkpoints.

Warmup clarification: shared means the same warmup count and reset seeds. N_OL/N_CL have no fixed-edge predictor, so their warmup disagreement rule reduces to uniform exploration. Other conditions retain the original graph-disagreement warmup. N/G have no model adaptation, so this difference cannot affect their subsequent goal plans.

Node-only means no explicit relation graph enters goal prediction. It retains the pretrained history-based world model and learned node cells, so it does not remove every implicit temporal dependency learned by the backbone.
