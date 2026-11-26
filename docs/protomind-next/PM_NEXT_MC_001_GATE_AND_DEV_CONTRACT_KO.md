# ProtoMind Next — MC-001 구현 보완, CPU GATE 및 최초 DEV 계약
2026-11-26 KST | MECHANISM_PASS / SMOKE_ONLY COMPLETE / GPU DEV NOT_EXECUTED / CONFIRMATION NOT_EXECUTED
기준: [MC-001 구현 명세](PM_NEXT_MC_001_IMPLEMENTATION_SPEC_KO.md), commit 0fd49a40d214c4c6ebf0b811f7f02960e8b0f866. 아래 구현상의 보완에 한해 이전 명세보다 우선한다. 전체 아키텍처와 헌장, 과거 실험 판정, 다른 연구 브랜치는 변경하지 않는다.

## USER-DIRECTED
1. Empty/singleton memory에서 Q/K/V 미사용 및 0 gradient를 정상 상태로 처리. Momentum/Adam 규약 명시.
2. Observation NLL-only를 최초 DEV에 포함하여 optimization bypass를 조사.
3. MD-no-meta-read는 Core memory를 유지하고 direct eta retrieval만 제거.
4. Imagined Fast Memory를 실제 posterior와 동일하게 만들도록 강제하지 않고 다단계 예측에서 기능을 평가.
5. 실제 episode reset의 누락/중복 없는 체크포인트.
6. 최초 12 outer updates는 짧은 생애 통합 기제 진단. 약한 효과를 근거로 아키텍처를 즉시 폐기하지 않고 경험량 및 신용 할당 기간을 확장 검토.

## IMPLEMENTATION
- Core 9,951, meta 21,872, 합계 31,823 continuous parameters. d=m=16, two meta GRU32. 외부 가중치 없음. 실제 Original Snapshot 우선, stride 4, A/B 각각 16, K=3, horizon 1/2/4. 모든 기존 초기 학습 계수 유지.
- Inner None: 해당 parameter 및 momentum을 freeze; explicit zero: 정상 momentum decay 및 update. Outer Adam None: parameter, moments 및 per-parameter step count freeze; explicit zero: 정상 Adam. Empty 또는 blocked read는 QKV 미실행, None. Singleton Q/K zero, V generally nonzero. Key bias는 attention score의 공통 shift라 구조적으로 비식별. MD-no-meta-read는 compute-then-mask 대신 direct skip(미사용 gradient 규약 일관성); indirect Core reference memory 유지. 추가 계산 비용의 완전 일치는 아님.
- NLL: pure observation NLL, no latent/reg/Slow Memory, 동일 Core 초기화/경험/inner update. F 대비 latent와 reg가 함께 제거되므로 우월성이나 우회 원인을 완전히 식별하려면 NLL+reg, memory-matched NLL, matched step norm 등 후속 대조 필요. 손실별 gradient/방향 및 실제 변화 기록.
- Original: 실제 live m.clone().detach(), source hash/trace ref, pending commit 후 next block에서만 사용. POST: A를 theta_K로 재처리, B는 이미 theta_K로 발생. 원본 보존. Imagined m에 정답 손실 없음. 2/4-step rollout의 첫 transition 이후 zero/anchor-hold ablation, 원시 log-prob 및 label 기록.
- 실제 env episode 종료 시 reset 및 fast zero 완료 후 atomic checkpoint; restore는 reset 자체를 실행하지 않는다. theta/eta/velocity/Adam/u/c, observation, RNG, memory records, environment state/clock 보존. MD-frozen block4 동일 checkpoint 분기 후 eta/Adam 동결, u와 theta 계속 동작.
- 구현은 작은 단일 mc.py(Core/meta/memory/lifetime/evaluation), gate.py, runner.py, DEV_CONTRACT.json으로 구성. 소프트웨어 파일 경계만 간소화. 공식 GPU 코드는 실행되지 않았음. OS-level evaluator 격리는 아직 없음; D를 별도 fresh stream에서 평가하고 training으로 반환하지 않음.

## EVIDENCE — CPU 실제 검증
- PyTorch 2.10.0+cpu. GATE MECHANISM_PASS. Empty QKV gradient None, singleton Q/K exactly zero, V nonzero, multi-memory Q/K/V weight nonzero. None/zero momentum 및 Adam 처리 통과.
- 실제 A/B, recurrent context refresh 및 3-step momentum unroll의 FP64 directional FD: AD 0.03384922325482754, FD 0.033849223197712774, absolute error 5.711476430692031e-11. Free target outside rank-deficient residual span 1.2205657958984375 mean norm (개발 진단).
- Episode reset 완료 checkpoint에서 다음 block을 독립 복원 실행, 시간 측정 필드 제외 전체 상태 정확 일치. Original live bytes assertion, POST 구분, direct eta retrieval block, independent eval no mutation 통과.
- 최초 5-block smoke 후 raw imagined logits 및 원본 trace link 보완. 최종 소스로 hidden root 261801, 6 blocks, 8 arms 및 5 acquisition-only intervention forks, CPU subprocess 2개(실제 job 1개). worker exit 0,0. manifest 49개 파일 SHA-256/bytes 검증. 완료 실행 재호출 시 추가 학습 없음. MD-frozen eta는 block4와 정확히 일치; block6 Core는 지속군과 다름. SMOKE_ONLY이며 성능/지식 발견 확증이 아니다.

## PROPOSAL — frozen DEV
Roots 261801..261804 × direct/hidden/null =12 paired jobs. F,D,M,MD,MD-no-meta-read,MD-frozen,MD-POST,NLL =96 endpoints. 12 blocks each, A16/B16, block4 common MD checkpoint reused by frozen. Main unique block executions 1,104 / 35,328 real interactions; separate 5 early diagnostic forks per job =60 blocks /1,920 interactions. D_eval 2 fresh episodes per arm, 1 per fork, same law, independent stream. Not structural confirmation. T4x2 independent processes. Actual wall time/GPU memory unmeasured; no benchmark profiling required.
Early acquisition-only direct meta-memory fork from MD block4: original, sham, fixed coordinate sign reflection (per-slot norm preserved), blocked, restore. Same forward slots, starting theta/eta/m/u/optimizer, real actions/data, initial inference hash. Final eval memory off; reflection is synthetic content intervention, not validated related/unrelated/non-equivalent discovered law. Not sufficient for K1→K2→K3 or independent child formation claim.
If short lifetime null: first consider predeclared 48/96-block separate development contract, longer K or B, multi-block credit; preserve results and count FIFO saturation after 32 blocks. No such extended run in current DEV. No automatic success/falsification from scores.
OPEN: natural related/incompatible parent, replay/weight carry, meta transfer, matched norm, reasoning/inquiry, multihead/learned writes, two-generation growth, independent confirmation. Initial fixed external actions and synthetic worlds do not demonstrate autonomous discovery.

## Artifact SHA-256 (local downloadable deliverables; source files not uploaded to Git in this action)
- mc.py: 2f19630fe3d6fc87fc953be2b0fa4255d2f1969b2cc3e021732628336d2b5af7
- runner.py: d9b0123fc36d30286bf38eb8d53dbcff9bb6dc422fe6c71bb36d2e068f1b0d03
- gate.py: 28877172dc6ecdf2ee293547b5e53fc3744de72036b575e472cf68654888dabf
- DEV_CONTRACT.json: ebb8167b2b361c9f229537c52a8b1e72df844d891ec5d80e6e4de38f4d462036
- ProtoMind_PM_NEXT_MC_001.zip: fafabb852e79dfe6e540feee252593a580f2503aa044334ce39b13fccefb110a
- PM_NEXT_MC_001_Kaggle.ipynb: 182aa05c88557f0b2b2b794a0959de8ccdc32d8be4292ab266518cc6d2d62d2e
- PM_NEXT_MC_001_CPU_SMOKE_RESULTS.zip: 5bca82801b84bb9d5d77bbdd1d09625a90ef3d825b7037884eac6c15dd8fb5f9
Notebook code syntax and embedded archive verified; GPU execution NOT_EXECUTED. CPU results are separate from DEV. This commit records decisions, actual mechanism evidence, planned DEV and hashes only. Existing code/docs/Drive/other tracks unchanged.
