# Argon 독립 과학 감사(2026-11-22) Track B 코드·데이터 검증 및 보정 보고서

- **감사 대상 문서**: `PROTOMIND_INDEPENDENT_SCIENTIFIC_AUDIT_20261122_KO.md` (`2026-11-22 10:20 KST`)
- **검증 기준 브랜치**: `research/ag-blind-compositional-v107 @ a055b97d334bec55d5192f28cede6090d2d500c1` 및 `v0.10.8` Phase A (`results/v108_phase_a/sgd_head_causal_ablation.json`)
- **원칙**: Argon 감사의 지적을 무비판적으로 수용하지도, 방어적으로 기각하지도 않고, 원천 코드 라인과 원시 실험 데이터로 주장별 판정(`CONFIRMED` / `PARTIALLY_CONFIRMED` / `DISPUTED` / `NOT_VERIFIED`)을 부여한다.

---

## 1. Argon 감사 주장별 코드·데이터 판정표

| 번호 | Argon 감사 핵심 주장 (Track B 관련) | 판정 | 코드·원시 데이터 증거 및 정밀 소명 |
|---|---|---|---|
| **C1** | `Learner.observe()` 내부의 `self.sgd_head`와 매 에피소드 8×32 Adam 업데이트는 `v101_mode` 예측·계획·성장에서 단 한 번도 읽히지 않는 죽은 더미 텐서(Dead Tensor)다. | **`CONFIRMED`** | `track_b_v101/learner.py` L123–126, L317–345, L1107–1108 전수 감사 및 Phase A1 12시드 인과 제거 실험(`S0` vs `S1`)에서 **12/12 시드 전량 `max_pred_diff = 0.0` (IEEE-754 비트 동일)**, 발견 슬롯·승인 이벤트·가중치·`node_lut`·체크포인트 SHA-256·계획 행동 100% 일치 확인. `S0`는 훈련 CPU의 **14.01%**(`11.97s → 10.29s`)와 `1,152`회 업데이트·`1,307.5` 보조 파라미터를 기능 기여 `0`으로 소모했다. |
| **C2** | 기존 `neural` 대조군(`N0`)과의 비교는 `updates` 수만 맞췄을 뿐, `growth`의 해석적 RBF+힌지 연산과 구조적 사전지식 대비 불공정하다. | **`CONFIRMED`** | Phase A1 6시드 동일 경험 스트림 귀속 실험 결과: `N0_neural_standard`(`2.10s`, `ABC@128 = 0.019455`)에 정당한 연산 예산(`N1`, `3.97s`)만 줘도 오차가 **2.5배 감소(`0.007684`)**, 일반 6축 RBF+슬롯 특징(`N2`, `4.01s`, 불변 드라이버/1D 힌지 미주입)을 주면 **4.6배 감소(`0.004250`)**하며 `old@144`에서는 `N2 (0.001086)`가 `S1 (0.001502)`을 하회했다. 단, 모든 관계가 발견된 세계에서 `S1`은 `~0.00004`로 `N2` 대비 약 40배 낮은 오차를 유지해, **구조적 유도 편향의 기여와 표본/연산 예산의 기여가 정량 분리**됐다. |
| **C3** | Track B 성능은 `BlindWorld` 생성기 구조에 맞춘 고정 20개 행동쌍 슬롯(`5+5*prev+curr`), 단일 불변 드라이버 축 RBF LUT, 1D 힌지 회귀(`th ∈ [-0.52, 0.52], c ∈ [0.48, 2.50]`), 선형 중첩 롤아웃, $5^H$ 전수 탐색에 크게 의존한다. | **`CONFIRMED`** | `learner.py` L168–170, L269–294, L804–891, `fitting.py` L65–136, `planner.py` L7–18에서 모두 원천 코드로 확인됨. 축·행동 인덱스 순열에는 블라인드이나, 생성기 물리 계열 내부로의 일반화이며 범용 환경 학습기로 과장해서는 안 된다(→ `docs/v108_structural_generalization_roadmap_ko.md` Stage I로 정식 분리). |
| **C4** | `Ret(128→176/208) = 100%`는 서로 충돌하지 않는 7개 고유 슬롯 딕셔너리와 무제한 `fit/hold` 버퍼 유지 결과이며, 슬롯 충돌·공유 표현 망각을 검증한 것이 아니다. | **`CONFIRMED`** | `worlds.py` L76–82에서 7개 관계(`old, A, B, B_mid, C, B_branch, D_conv`)는 서로 다른 고유 슬롯에 배정되며, `learner.py` L310은 `no_preserve`가 아닌 한 에피소드를 삭제하지 않는다. |
| **C5** | 비계획 문맥 게이트를 계획기에 직접 적용(`apply_nonplan_gate`)하면 제로샷 조합 성공률이 붕괴(`86.4% → 0.0%`)하며, `plan_always_on`과 `v0.10.7 C3_exec_feedback`은 시작 시점($t=0$)에 `ep_gate = 1.0`으로 게이트를 우회한다. | **`CONFIRMED`** | v0.10.7 완료 확증(`N=48`)에서도 `C1_apply_nonplan_gate`는 ZS `ABC@112`가 **`3.1%`**로 붕괴했고, `C3_exec_feedback`은 `exec_feedback_planner.py` L103–104에서 `ep_gate = {s: 1.0}`으로 출발했다. 이 핵심 결함을 해결하는 것이 **v0.10.8 Phase B(`RelationValidityTracker` + `PreActionValidityPlanner` + Ghost-Conflict)**의 최우선 목표다. |
| **C6** | `v0.10.7`은 감사 시점(`2026-11-22 10:20 KST`) 기준 `214/240 runs`, 로컬 미푸시(`IN_PROGRESS`) 상태다. | **`PARTIALLY_CONFIRMED` (감사 이후 완료로 최신화)** | 감사 시점 10:20 KST 기준으로는 정확했으나, 10:33 KST에 `240/240 runs` 완료, `v107_verify --confirmation` **`verified: true`**(20,064 물리 리플레이), 커밋 `a055b97d` GitHub 푸시, Google Drive 1,316파일 SHA-256 `11/11` 리드백 일치가 최종 완료됐다. |
| **C7** | Track B의 `v0.10.6` H2(`ABC@128` 안전성 실패) 및 광범위 프로브 과비용(`92.7` eps) 문제가 미해결 상태다. | **`PARTIALLY_CONFIRMED` (v0.10.6 사실 / v0.10.7에서 해결됨)** | `v0.10.6`에 대한 진단은 정확하다. 단, 완료된 **`v0.10.7` 독립 확인(`N=48`)**에서 `A3_targeted`가 `ABC@128` 상한 비열등성(`+0.000081`, 95% CI `[+0.000007, +0.000214] << +0.0010`, `ni_p = 0.00002`, 심각 실패 `0/48`)을 해결하고 프로브 에피소드를 `60.4%` 절감(`115.9 → 46.0` eps, 조향 행동 `2.86%`)했음을 최신 원시 증거(`results/v107_confirmation/analysis.json`)로 기록한다. 단, v0.10.7의 `H4`(`C3_exec_feedback` 유령 구제)는 표준 `OLD`에서 유령 실패가 `0/41`건이어서 **`INCONCLUSIVE`**로 남았다. |
| **C8** | 연구 A(`P18 Core`)·연구 B(`Track B`)·연구 C(`AI-Edison`) 간 단일 Core 통합 실증은 `NOT YET DEMONSTRATED`다. | **`CONFIRMED`** | 현재 0건이다. 본 연구(`v0.10.8`)는 무리한 조기 결합을 피하고, Stage III 공통 인터페이스 계약(`RelationID`, `ContextValidity`, `SupportingEvidence` 등)을 명세하여 향후 통합 기반을 마련한다. |

---

## 2. v0.10.8 연구 설계로의 직접 반영

1. **보조 SGD 제거(`S1_no_aux_sgd`)**: 기능 기여 `0.0`이 12/12 비트 동일성으로 입증된 죽은 `sgd_head`를 v0.10.8 신규 경로에서 제거하고(`NoAuxSGDLearner`), 훈련 연산 회계를 정직하게 보고한다(동결 `learner.py`는 무수정 보존).
2. **행동 이전 문맥 유효성 분리 및 Ghost-Conflict 정면 검증**: `always_on` 우회 대신 `knowledge_exists`와 `context_validity`(`CONFIRMED_ACTIVE`, `UNTESTED_IN_CONTEXT`, `CONTRADICTED_IN_CONTEXT`)를 분리하고, 실제 유령 관계 충돌(`G1`)·부분 중첩(`G2`)·급속 전환(`G3`)·식별 가능성 쌍둥이(`G4`) 벤치마크에서 행동 이전 검증(`P4`)을 동일 예산 대조군(`P5`) 및 `P0~P3`와 공정 대조한다.
3. **환경 가정 제거 로드맵 분리**: 9대 생성기 가정의 단일 요인 제거 계획(Stage I)과 자율 표현 성장(Stage II)을 별도 설계 문서로 공식화한다.
