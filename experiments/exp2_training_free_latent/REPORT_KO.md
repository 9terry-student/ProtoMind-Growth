# EXP2 연구 보고서 — Frozen CoT 모델의 연속 상태 재사용을 통한 훈련 없는 latent reasoning

(결과 절은 실행이 끝난 뒤 실측값으로 채운다. 이 파일의 모든 수치는 `results/` 원시 결과에서 계산한 값이다.)

## 0. 요약
(작성 예정)

## 1. 방법

### 1.1 모델과 실행 환경
- 모델: `Qwen/Qwen3-1.7B` revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`(tokenizer 동일). 28층, hidden 2048, tied embedding(입력 embedding과 LM head 공유), 평균 embedding norm 1.539.
- 모든 파라미터 `requires_grad=False`, gradient 계산 비활성. 학습·fine-tuning·LoRA·학습된 projection/halting 없음.
- fp32, SDPA attention, greedy decoding(결정적). Kaggle T4×2(torch 2.11.0+cu130, transformers 5.20.2). 각 GPU job은 실제 모델 엔진 테스트를 먼저 통과해야 실험을 시작한다.

### 1.2 데이터(`exp2-data-v1`)
- 정수 사칙연산 식, 연산자 수 2~6, 모양 4종(balanced / left_chain / right_chain / random)을 균형 배치, 최소 괄호 렌더링(문자열↔트리 일대일). 정확한 정수 나눗셈만(나누는 수 ≥ 2). 정답은 `Fraction` 기반 트리 평가와 독립 parser 재평가로 이중 검증.
- split: dev 300, test 1000(seed 42), test_s17·test_s123(각 500), 일반화 6종(unseen values, unseen structure, unseen operator composition, deeper 7~8 연산, negative, single-token) 각 300, struct_quads 150세트(600행). split 간 중복 식 없음.
- EXP1과의 비교 가능성: EXP1(`LatentCoT-EXP1/experiments/exp1_latent_availability`)은 이 생성기의 바이트 동일 복사본(SHA-256 `25a53db0…39d8af`, 양쪽 파일 해시 일치)을 쓰고, 11개 split 해시를 담은 manifest가 EXP2 `data/MANIFEST.json`과 완전히 같다. 모델·tokenizer revision(`70d244cc…`)과 seed(42/17/123)도 같다(2026-12-18 확인).
- 추론 입력은 식 문자열뿐이다. 중간값·reduction step·정답은 채점에만 쓴다(정답 필드를 바꿔도 예측이 같음을 테스트로 확인).

### 1.3 추론 프로토콜
1. Problem encoding: chat template + `<think>\n` prefill.
2. Continuous reasoning: K step 동안 정책이 만든 벡터를 `inputs_embeds`로 넣는다(B4i는 특정 층 입력 residual을 교체). vocab-free 정책은 trajectory에 LM head를 전혀 쓰지 않으며, 테스트로 projection 0회를 확인했다.
3. Finalization(주): `\n</think>\n\nAnswer:`를 붙인 뒤 **숫자 제약 greedy decoding**을 한다. 첫 숫자 전에는 ` `, ` -`, `-`, 한 자리 숫자만 허용하고, 숫자가 시작된 뒤에는 자유롭게 decode하다 첫 비숫자 token에서 끝낸다(최대 6 token). 제약 없는 greedy readout(`pred_free`)도 함께 기록한다. K=0의 같은 finalization이 zero-latent 대조군(A1 direct answer)이다. 이 형식으로는 명시적 재계산 CoT를 쓸 수 없다.

**측정 타당성 사건(사전 공개)**: 처음에는 제약 없는 readout을 주 지표로 정했다. 그런데 Stage 2b dev에서 K=0이 300/300 파싱 실패했다. 빈 think 뒤 `Answer:`에서 모델이 숫자 대신 `"  \nLet's evaluate…"`처럼 설명을 시작했기 때문이다. K>0에서는 같은 readout으로 파싱 실패가 거의 없었다(1/300). 이 차이는 계산 능력이 아니라 형식 혼입이고, 그대로 두면 latent step의 효과를 크게 부풀린다. 그래서 주 readout을 숫자 제약 decoding으로 개정하고, 선택용 dev screening을 다시 돌렸다(Stage 2R). 선택 규칙과 판정 기준은 바꾸지 않았다.
- 하나의 궤적에서 여러 K를 평가할 때는 snapshot → finalize → KV crop → 복원을 쓰며, 결과가 fresh run과 같음을 테스트로 확인했다.

### 1.4 조건
| 범주 | 조건 | 학습 | 통계 보정 | 중간 discrete token | 중간 vocab projection |
|---|---|---|---|---|---|
| Explicit | A1 direct(K=0), A2 thinking CoT, A3 concise CoT, A4 rewriting CoT, A5 greedy thinking K-token 예산 | 없음 | 없음 | 있음(A1 제외) | 있음 |
| 정보 없는 계산 | A6 pause token, A7 random, A8 static(첫 벡터 반복), A9 shuffle(다른 예제의 같은 방법 trajectory) | 없음 | 없음 | 없음 | 없음 |
| Zero-calibration vocab-free | B1 raw, B2 norm 맞춤, B3 RMS/pre-post, B4 층별 입력 주입, B4i 깊이 맞춤 주입, B5 multi-layer, B9 residual 혼합 | 없음 | 없음 | 없음 | 없음 |
| Calibrated vocab-free | B8cal: dev prompt hidden state(라벨 없음)의 차원별 평균·표준편차로 표준화 → embedding 행렬 차원별 분포로 사상 | 없음 | 있음(dev, 비지도) | 없음 | 없음 |
| Vocab 사용, 샘플링 없음 | B6 soft embedding(T), B7 top-k | 없음 | 없음 | 없음 | 있음 |
| Partial/hybrid(Phase G) | concise CoT 안의 일부 transition을 연속 벡터로 대체(균등 비율, digit/non-digit 규칙; 모두 causal) | 없음 | 없음 | 일부 | 있음 |

### 1.5 비용 계상
예제마다 production decoder 기준으로 계상한다: forward pass 수(prefill 1 + step + finalization 1 + 답 token−1, `</think>`는 final text와 묶어 1회), vocab projection 수, argmax 수, 중간 discrete token 수, latent step 수, KV entry 수. 진단용 projection은 계상하지 않는다. 지연시간은 진단을 끈 별도 timing 실행에서 warm-up 후 CUDA 동기화로 측정한다.

### 1.6 통계
paired 비교(동일 예제), Wilson 95% CI, paired bootstrap 차이 CI(10,000회), 양측 exact McNemar, Cohen's h, 확증 family에는 Holm 보정. 선택은 dev에서만 하고, 확증 기준은 Stage 2 결과를 보기 전에 commit했다(`cc40db3`, B4i 후보 추가 `b3a80f6`).

### 1.7 검증과 독립 리뷰
독립 reviewer가 엔진을 세 차례 검토해 결함 14건을 찾았고 모두 수정했다(DESIGN_LOG, FAILURE_AND_COST_LOG). 주요 결함은 끝난 row의 상태 덮어쓰기, CoT 비용 과다 계상, hybrid 이중 계상, B4i의 open-loop 설계, 진단 대상 오류였다. Stage 1 smoke 결과는 수정 전 엔진으로 생성됐으므로 결정 근거로 쓰지 않았다.

## 2. 결과

### 2.1 Stage 2R dev screening(n=300, 숫자 제약 readout) — 탐색·선택용
선택에만 쓴 dev 결과다. 아래 p값과 CI는 탐색적이며(다중 비교 보정 없음), 확증 판정은 §2.2의 test 결과로만 한다. 원시 결과는 `results_raw/stage2r/`, 표는 `analysis/stage2r_dev/table.csv`에 있다.

정확도(%) — 같은 finalization, 같은 300문항:

| 조건 | K=0 | 1 | 4 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|
| A5 greedy thinking(K token 예산) | 22.3 | 18.0 | 24.7 | 19.7 | 23.7 | **64.7** |
| B6 soft embedding T=1 | 22.3 | 18.0 | 24.7 | 19.3 | 24.0 | **63.0** |
| A6 pause `.` | 22.3 | 25.7 | 26.0 | 28.0 | 24.3 | 23.0 |
| A7 random | 22.3 | 22.0 | 21.0 | 22.0 | 14.3 | – |
| A8 static(B2 첫 벡터 반복) | 22.3 | 26.0 | 27.0 | 28.3 | 23.7 | – |
| **B4i_L8_same(VF\*)** | 22.3 | 25.3 | 28.0 | **29.0** | 21.3 | – |
| B8lin T=32 | 22.3 | 25.0 | 25.7 | 29.0 | 21.3 | – |
| B2 post norm-mean | 22.3 | 26.0 | 25.3 | 26.3 | 23.7 | 3.3 |
| B1 post raw | 22.3 | 21.0 | 16.7 | 6.7 | 5.7 | – |
| B4 layer 14 → 입력 embedding | 22.3 | 19.3 | 13.7 | 4.7 | 3.0 | – |
| B8cal pre(CAL\*) | 22.3 | 21.0 | 20.7 | 22.3 | 25.7 | – |
| F instruction finalization + B2 | **28.7** | – | 30.3 | 29.3 | 24.3 | – |
| F readout(빈 finalization) + B2 | 6.3 | – | 6.3 | 1.0 | 3.3 | – |

관찰(탐색적):
1. **정보 의존성 없음의 징후.** VF\*@16은 K=0보다 +6.7%p(paired bootstrap 95% CI [3.3, 10.3], McNemar p=0.0003) 높지만, 같은 K의 pause `.`보다는 +1.0%p([−1.3, 3.3], p=0.58), 첫 벡터를 반복하는 static보다는 +0.7%p([−2.0, 3.3], p=0.82) 높을 뿐이다. pause `.` 자체가 K=0보다 +5.7%p([2.3, 9.0], p=0.0015) 높다. K step 이득의 대부분은 "정보 없는 추가 위치"로 설명된다.
2. **finalization 문구만으로 같은 크기의 이득.** latent step 없이(K=0) finalization 문구만 `instruction`으로 바꿔도 28.7%로, 기본 finalization의 K=0보다 +6.3%p([2.3, 10.3], p=0.0026) 높다. VF\*@16(29.0%)과 같은 수준이다.
3. **연속 상태의 세 가지 퇴화 양상**(trajectory 진단, `stability.csv`):
   - 고온 soft(T=8, 32, 128)와 B8lin(T=32, 128)은 혼합 분포의 유효 token 수가 13만~15만(거의 균등)이다. 입력 벡터의 norm은 0.34로 평균 embedding이고, 예제 간 cosine과 step 간 cosine이 모두 1.000이다. 즉 **예제와 무관한 상수 벡터**이며 사실상 pause token이다. 그런데도 dev 최고 수준(29.0%)이라는 점은, 이 수준이 정보 전달이 아님을 보여 준다.
   - VF\*(`B4i_L8_same`, layer 8 출력 → 다음 위치 layer 8 입력)는 주입 residual norm이 step 0의 58에서 step 15에 2,372, step 63에 16,694로 **지수적으로 발산**한다. 방향은 step 간 cosine 1.000으로 고정점에 수렴하고, 유효 rank는 31→6으로 붕괴한다.
   - 중간층 표현을 입력 embedding 자리에 넣는 B4와 정규화 없는 B1은 K가 늘수록 정확도가 3~7%로 **붕괴**한다. 입력 분포 밖 벡터가 누적되기 때문이다.
4. **vocabulary를 거치는 soft T=1은 사실상 discrete CoT다.** 혼합 분포 최대 확률 0.93~1.00, 유효 token 수 1.0~1.3, 최근접 embedding과의 cosine 0.99다. greedy와 예측이 K=16에서 290/300, K=256에서 244/300 일치하고, 정확도 차이는 −1.7%p([−5.7, 2.3], p=0.52)다. VOC\*의 K=256 이득은 연속 표현이 아니라 명시적 CoT가 256 token 안에 끝나는 데서 나온다(A5와 같은 곡선).
5. 비용(평균, per example): K=16에서 VF\*는 forward 20.7회, vocab projection 3.7회(답 token만)다. A5 greedy와 soft T=1은 forward 20.4회, projection 19.4회다. K=256의 soft T=1은 projection 259.4회로, greedy(259.1회)와 같은 비용이다.

선택(§7 규칙의 기계적 적용, commit `97b0c62`): VF\*=`B4i_L8_same`@16(동률 `B8lin_post_T32`@16은 tie-break로 제외), A6\*=`A6_pause_dot`, VOC\*=`B6_soft_T1`@256, CAL\*=`B8cal_pre`@64. P4는 VF\*가 raw-scale 주입이라 규칙상 생략, P5는 VF\*@16 − `B2_post_mean`@16.

## 3. 최종 연구 질문에 대한 답
(작성 예정)

## 4. 한계와 다음 단계
(작성 예정)
