# EXP4 — Pre-token computation and latent information transfer (공개 요약)

탐색적(exploratory) 연구 요약입니다. 확인적(confirmatory) 실험이 아니며 test split은 사용하지 않았습니다.
원자료, 코드 스냅샷, 로그, checkpoint는 비공개 연구 저장소에 보존되어 있고 이 문서에는 집계 수치만 담았습니다.

## 설정

- 모델: `Qwen/Qwen3-1.7B` (revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`), 파라미터 고정, greedy, non-thinking chat template.
- 금지 조건 준수: latent/Coconut 학습, 새 모듈·adapter 학습, gradient 없음. 정답이나 생략 대상 CoT는 제안 방법에 주지 않았고, 정답을 쓰는 조건은 oracle 진단으로만 분리했습니다.
- 실행: 클라우드 CPU fp32, 2 threads. 탐색 예산 8 CPU core-hours 중 3.89 core-hours를 사용했습니다(실패 실행 포함).
- 데이터: 자동 생성 산술식, cal/dev 분할을 서로 겹치지 않게 사용. 2단계(`(a+b)*c`, `(a-b)*c`, `(a*b)+c` 등)와 3단계(`((a+b)*c)-a`) 문제.
- 통계: 문항 단위 paired 비교, exact McNemar, bootstrap CI, Wilson CI. 다중비교 보정은 하지 않았습니다(탐색적).

## 실험별 결과

| ID | 질문 | 핵심 결과 |
|---|---|---|
| EXP4-001 | CoT baseline과 token 경계 | 12/12 최종 정답, 첫 결과 숫자 rank 1 |
| EXP4-002 | 결과 토큰 하나의 재입력 생략 (8문항) | oracle 복원 8/8, donor KV 반사실 8/8. norm hidden feedback 8/8이나 pass 절감 없음 |
| EXP4-003 | CoT 시작 전 span을 k개 연속 스텝으로 압축 (16문항) | 비어휘 연속 feedback 최고 8/16, 무작위·pause 대조군(9–10/16)을 넘지 못함 |
| EXP4-004 | 정확도–순차 연산 frontier (dev 64) | full 64/64(행당 24.9 pass). 답 강제 40/64, direct prompt 49/64, pause 효과 없음, 기존 블록 band 재실행(E4-P) 개선 없음. CoT를 12토큰에서 자르면 58/64(retention 0.906, pass −39%) |
| EXP4-005 | 메커니즘 재검증 (32문항) | 중간값 logit-lens rank 1: 블록 20까지 0/32, 21에서 21/32, 23부터 32/32. native KV slot은 실제로 읽힘(donor 값 복사 8/26 대 0/26, p=0.008). hidden feedback의 값 전달은 숫자 embedding span을 통함(shuffle 17/26, span 제거 시 1/26) |
| EXP4-006 | prefill 중 부분식 결과 readout 후 재주입 (dev 44) | 질문의 `)` 주변 digit lens readout이 우연 수준(4/44). 단독 숫자 줄을 넣으면 모델이 그 숫자를 답으로 씀(oracle 숫자로도 6/44) |
| EXP4-007 | prefill 인과 추적: donor 질문의 residual을 위치·블록별 이식 (32문항, eligible 26) | 두 번째 피연산자 위치가 블록 16에서 donor 답 13/26(블록 0–12에서는 그 피연산자 하나만 바뀐 답이 우세). `)`와 곱하는 수 위치는 모든 블록에서 0/26. 답 위치들은 블록 20–24에서 15–16/26 |

## 단계별 판정

| 단계 | 판정 | 근거 |
|---|---|---|
| 1. token 선택 전 중간 결과 관찰 | 지지 | CoT의 `a + b = ` 위치에서 블록 21–23부터 lens rank 1. 질문을 읽는 prefill에서는 lens로 읽히지 않지만, 인과 이식으로 보면 두 번째 피연산자 위치에 블록 16 무렵 두 피연산자 정보가 모임(비어휘적 표현; 합인지 피연산자 쌍인지는 미분리) |
| 2. 후속 연산에 인과적 기여 | 지지 | donor KV/hidden 교체 시 답이 donor 값 방향으로 이동 |
| 3. oracle 상태 복원 시 기능 회복 | 지지 | 결과 토큰 KV 복원 32/32. 블록 14–27의 V만 남겨도 32/32, 0–13만 남기면 17/32 |
| 4. 정답 CoT 없이 내부 상태로 전달 | 부분적 | native slot은 값을 운반하며 pass 1회 절감, 엄격 기준 28/32. 그러나 모델은 slot 없이도 문맥에서 값을 다시 계산함(복사 29/32). hidden feedback은 사실상 어휘적 재부호화 |
| 5. span을 더 적은 비용으로 대체 | 잠재 방법은 미달 | 연속 feedback, pause, 블록 재사용, prefill readout 모두 retention 0.90 미만. explicit CoT 절단만 기준 충족(점추정; Wilson 하한 0.81) |
| 6. 연쇄 대체와 일반화 | 미달 | 3단계 문제는 full CoT 외 거의 전부 실패 |

## 정정 사항

- 첫 EXP4-002 보고의 "layer 21–24 전체에서 rank 1"은 부정확했습니다(21층 4/8, 22층 7/8, 23층부터 8/8).
- norm/shuffle 결과를 "어휘 없는(vocab-free) 전달"로 해석한 것은 과장이었습니다. tied embedding 때문에 final hidden은 예측 토큰 embedding과 같은 방향이며, EXP4-005에서 숫자 embedding span을 제거하자 값 전달이 사라졌습니다.
- EXP4-003의 "pause(dot)가 direct보다 낫다"는 결과는 대부분 답 형식 차이로 설명됩니다(EXP4-004).

## 한계

- 단일 모델, 소규모 표본, 탐색적 분석, 다중비교 보정 없음.
- logit lens로 읽히지 않는다는 결과는 "lens로 읽을 수 있는 부호가 없음"을 뜻할 뿐, 표현이 전혀 없다는 증명이 아닙니다.
- FLOPs는 dense matmul 기준 추정치이며, 지연 시간은 CPU batch 실측입니다.
