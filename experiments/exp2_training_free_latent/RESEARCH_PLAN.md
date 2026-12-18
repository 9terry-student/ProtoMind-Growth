# EXP2 — Frozen CoT 모델에서 연속 상태 재사용을 통한 훈련 없는 latent reasoning

이 문서는 EXP2의 연구 계획·가설·사전등록 기준의 단일 출처다. 실행 상태, 비용, seed, 모델 manifest는 `REGISTRY.json`, 설계 변경은 `DESIGN_LOG.md`, 실패·비용 사건은 `FAILURE_AND_COST_LOG.md`에 둔다.

## 1. 연구 질문
Frozen Qwen3-1.7B(thinking 모드 지원)가 중간 추론을 discrete token 생성 대신 연속 latent feedback(K step)으로 수행할 수 있는가. 압축(step 수 감소)은 성공 조건이 아니다.

## 2. 고정 사항 (EXP1과 공유)
- 모델: `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` (tokenizer 동일 revision), 모든 파라미터 freeze, gradient 계산 없음(`torch.set_grad_enabled(False)`), fp32, SDPA, greedy(결정적).
- 데이터: `exp2/data.py` 규칙(`exp2-data-v1`), seed 42(주) / 17 / 123(반복). split 정의는 `data/MANIFEST.json`.
- 실행: Kaggle T4×2(클라우드). 로컬은 코드 작성, tiny 무작위 모델 단위 테스트, 결과 분석에만 사용.

## 3. 추론 프로토콜
1. Problem encoding: chat template(user = `USER_TEMPLATES["base"]`) + `<think>\n` prefill.
2. Continuous reasoning: K step, 각 step에서 정책이 만든 벡터 e_t를 `inputs_embeds`로 입력. vocab-free 정책은 trajectory에 LM head를 쓰지 않는다(진단 logits는 별도 함수, trajectory 비영향, 테스트로 검증).
3. Finalization(주, 2026-12-18 08:30 UTC 개정): `\n</think>\n\nAnswer:` 고정 텍스트 뒤 **숫자 제약 greedy decoding**(첫 숫자 전에는 ` `, ` -`, `-`, 한 자리 숫자만 허용하고, 숫자 시작 후 첫 비숫자 token에서 종료, 최대 6 token). 제약 없는 greedy readout도 모든 행에 `pred_free`로 함께 기록. 같은 finalization의 K=0 조건이 zero-latent 대조군(=A1 direct answer).
   개정 사유: Stage 2b dev에서 제약 없는 readout으로 K=0이 300/300 파싱 실패했다. 빈 think 뒤 `Answer:`에서 모델이 숫자 대신 설명을 시작했기 때문이며, 이는 계산 능력이 아닌 형식 혼입이고 K>0의 이득을 부풀린다. 선택 규칙과 판정 기준은 바꾸지 않았고, 선택은 개정된 readout으로 다시 돌린 Stage 2R dev 결과로만 한다. Stage 2/2b/2c의 latent 조건 결과는 제약 없는 readout의 탐색 자료로만 남긴다.
   보조 finalization: readout(텍스트 없이 바로 decode), answer_prefix(`</think>` 없이 `Answer:`), instruction(짧은 지시 + `</think>`).

## 4. 조건 분류
| 범주 | 조건 |
|---|---|
| Explicit baseline | A1 direct(K=0), A2 thinking CoT(상한 1024~1536), A3 concise CoT(non-thinking), A4 explicit rewriting(non-thinking), A5 hidden explicit CoT = greedy thinking K-token 예산 |
| 정보 없는 추가 계산 대조군 | A6 pause token(`.`, `\n`, ` `), A7 norm 맞춘 random 벡터, A8 첫 latent 벡터 반복, A9 다른 예제의 같은 방법 trajectory(derangement) |
| Strict zero-calibration, vocab-free | B1 raw(post/pre), B2 norm 맞춤(mean/median/rms/example/고정), B4 layer별, B5 multi-layer, B9 residual |
| Statistical calibration(dev, 라벨 없음) | B8-cal: dev prompt token의 차원별 평균·표준편차로 표준화 후 embedding 행렬의 차원별 분포로 사상 |
| Vocab projection 사용(샘플링 없음) | B6 soft embedding(full vocab, T), B7 top-k 가중 |
| KV/context ablation | D1 full, D2/D4 latent window W, D3 W=0(reset), D5 expression 또는 prompt 전체 가리기, D6 = D3 |
| 구조 보존 | struct_quads(A,B,C,D) + trajectory transplant |
| Partial/hybrid | greedy thinking 중 일부 transition을 연속 벡터로 대체(even 비율, digit/non-digit 규칙; 모두 causal) |
| Oracle(진단, 명시) | 해당 시 별도 표기 |

## 5. 가설과 운영 기준
- H1 연속 feedback 실현성: vocab-free 방법 M이 K>0에서 같은 finalization의 K=0보다 정확도가 높다.
- H2 vocab 독립성: H1을 만족하는 M이 vocab-free 범주에 존재한다.
- H3 표현 정렬: raw(B1) 대비 norm/분포 맞춤(B2/B8)이 정확도를 개선하고 붕괴를 줄인다.
- H4 분산 재사용: 중간층/multi-layer가 최종층(post)보다 낫다.
- H5 context/state 보존: latent 효과가 KV 접근(W)과 원래 prompt 접근에 의존한다.
- H6 정보 의존성: M이 같은 K의 A6/A7/A8/A9 중 최고보다 낫다(추가 forward pass만으로 설명되지 않음).
- H7 반복 안정성: K 증가에 따라 problem-specific 정보(교차 예제 구분성, 정확도)가 붕괴하지 않는다.
- H8 전역 구조 보존: transplant/struct_quads에서 latent가 남은 구조에 맞는 답에 기여한다.

## 6. 단계
- Stage 1 smoke(dev 64): 구현 검증, 핵심 조건, 형식 파싱.
- Stage 2 screening(dev 300): K∈{0,1,2,4,8,16,32,64} 전 방법, layer/정규화 sweep, finalization, cache ablation, 대조군.
- Stage 3 confirmatory(test seed 42, n=1000; 반복 seed 17/123; generalization split): Stage 2 dev 결과로만 선택한 구성. 기준은 Stage 3 실행 전 아래 §7에 고정하고 commit한다.
- Stage 4: struct_quads/transplant, hybrid 대체, 효율(timing) 측정, 가능 시 Qwen3-4B 반복.

## 7. 사전등록(Stage 3) — Stage 2 결과를 보기 전(2026-12-18 07:50 UTC)에 작성
선택은 `scripts/select_stage3.py`가 Stage 2R dev(n=300, 숫자 제약 readout) 결과에 아래 규칙을 기계적으로 적용해서 한다.

**선택 규칙(dev만 사용)**
- VF*(strict zero-calibration, vocab-free): `B1_`, `B2_`, `B3_`, `B4_`, `B4i_`, `B5_`, `B9_` 조건(thinking 모드, mask 없음)의 (조건, K>0) 쌍 중 dev 정확도 최대. 동률이면 작은 K, 다음은 id 사전순. (`B4i_` = depth-matched injection, Stage 2b; Stage 2 결과를 보기 전인 2026-12-18 08:05 UTC에 추가. `B8lin_` = soft embedding의 1차 고온 전개 E^T softmax(Wh/T) = ē + C_EW h / T + O(T⁻²)에서 얻은 frozen-weight 선형 정렬, Stage 2c; 08:25 UTC에 Stage 2 결과를 보기 전에 추가)
- CAL*: `B8cal_` 중 같은 규칙. VOC*: `B6_`, `B7_` 중 같은 규칙.
- A6*: K*에서 dev 정확도가 가장 높은 pause token 조건(가장 강한 정보 없는 대조군).
- A8/A9: VF*의 정책으로 static(첫 벡터 반복)과 shuffle(derangement donor)을 test에서 새로 생성.

**확증 비교(test seed 42, n=1000; paired 양측 exact McNemar, family {P1, P2a–d, P3, P4, P5}에 Holm 보정, α=0.05)**
- P1(H1): VF*@K* vs 같은 finalization의 K=0.
- P2a–d(H6): VF*@K* vs A6*@K*, A7@K*, A8@K*, A9@K*. 네 비교 모두 보정 p<0.05이고 차이가 양수일 때만 H6 지지.
- P3(H2 대비): VF*@K* vs VOC*@K_voc*.
- P4(H3): VF*가 정규화 방법이면 같은 source의 raw(B1)@K*와 비교. VF*가 B4i면 같은 주입의 scale `raw`(norm 맞춤 없음), B8lin이면 `B1_post_raw`와 비교. 해당 없으면 생략하고 family에서 제외. (P5에서 B8lin은 최종층 방법으로 분류)
- P5(H4): 항상 "중간층/분산 − 최종층" 방향으로 계산한다. VF*가 최종층 방법(source `post`/`pre`, B9 포함)이면 dev 최고 중간층 조건(`B4_`, `B4i_`, `B5_`)@그 K − VF*@K*, 그렇지 않으면 VF*@K* − `B2_post_mean`@K*. 양수이고 유의하면 H4 지지.
- 절차: K*에서 dev 결과가 없는 pause 대조군이 있으면 선택 전에 그 대조군을 dev에서 K*까지 보충 실행한다(규칙 자체는 바꾸지 않음).
- 판정: 보정 p<0.05이고 방향이 맞으면 "지지". 95% CI가 0을 포함하면 "증거 불충분"(동등성 주장 아님). 동등성은 주장하지 않는다.

**반복·일반화(탐색적, 보정 없음)**: test_s17, test_s123(n=500)에서 P1·P2 방향과 p를 보고. 같은 부호이고 p<0.05면 "반복됨". generalization split 6종은 P1·P2를 기술 통계로 보고.

**변경 금지**: 위 규칙과 기준은 Stage 2 결과를 본 뒤 바꾸지 않는다. 바꿔야 할 사유가 생기면 탐색적 분석으로 별도 표기한다.

## 8. 정보 경계
- 추론 입력은 `original_expression` 문자열뿐이다. 정답·중간값·reduction step은 채점에만 쓰인다(라벨 변경 시 예측 불변 테스트).
- Test split은 Stage 3 전까지 어떤 실행에도 쓰지 않는다. 선택은 dev에서만 한다.
- B8-cal의 통계는 dev prompt의 hidden state(라벨 없음)에서만 계산한다.

## 9. 자원 예산
EXP2 전체 Kaggle T4 GPU 사용 상한 20 GPU-hour(T4×2 동시 사용 시 2배 계상). 실측은 `REGISTRY.json` ledger.
