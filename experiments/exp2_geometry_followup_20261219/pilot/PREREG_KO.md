# EXP2-GP1 | 탐색 사전등록 · 2026-12-19

판정 대상은 frozen CoT 모델의 기존 계산을 학습 없이 재사용할 수 있는가이다. `../FOLLOWUP_ANALYSIS_KO.md`는 사후 관찰, `../FOLLOWUP_DESIGN_KO.md`는 모설계다. **기존 EXP2 판정과 별개**이며 아래 규모·자원·대조 규칙이 이 파일럿에 한해 우선한다. 확증, 4B, 별도 latency, EXP1 변경, 학습·gradient·유료 자원은 제외한다.

## 고정 조건과 자원

- Qwen/Qwen3-1.7B 및 tokenizer `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, transformers 5.20.2, fp32 SDPA greedy, eval·완전 동결. 개입·난수는 EXTERNAL_RESEARCH_AGENT, 기존 prompt·산술 규칙은 HUMAN_SPECIFIED_PRIOR, 정답·후처리는 EVALUATOR_ONLY. 모델에는 식만 전달한다.
- T4 무료 합계 14,400 device-s. timing 1,800, F1 6,300, F2 6,300; 두 장이면 각각 wall 900/3150/3150초 이내, 시작·검증·종료·실패 포함. 유휴분도 전액이다. 모설계 §중복 방지 1–8 유지. 원격 단일 원장 CAS, 할당 회수 상한, 실시간 영구 저장·재독, 독립 감시 및 전 버전 정산이 검증되기 전 **GPU 제출 금지**. 로컬 SQLite는 단일 호스트 CPU 전용, 원격용으로 승격하지 않는다. 미확인 예약은 유지한다.
- 공급자 게이트가 막힌 동안에는 추가 비용 없는 로컬 CPU에서 **별개 축소 탐색**을 한다. CPU 모델 작업은 1프로세스, 최대 6 스레드, 누적 wall 3,600초 상한(실패 포함), 외부 프로세스 감시로 중단, 재개는 잔액 내 미완료 단위만. CPU 관찰을 T4 실측으로 환산하지 않는다. 자료 생성·분석·테스트는 별도. 모델 로드 후 먼저 실제 입력/출력 weight 객체·storage·pointer·shape·bias와 RMSNorm 전후를 확인한다. dev 앞 4개 F1, 앞 2개 F2로 gate·비용 확인 후에만 신규 비교. 확대의 64행 게이트와 장치별 검증을 대체하지 않는다.
- CPU 신규 `gp1_cpu` 16문항을 양 실험이 공유한다. GPU 가능 시 별도 `gp1_f1`, `gp1_f2` 순으로 각 최대 64문항, 16개 단위. 동일한 모델·개입·문항을 다른 장치에서 반복하지 않는다. `exp2.data.examples`의 dev 제약, seed 42와 SHA256(`42:split`) 앞 8바이트 big endian. 기존 11분할의 원식 및 `scripts.check_results.canonical` 교환 정규형, 앞서 수락한 새 문항과 중복 제외. 데이터 고정 후 순서 변경 금지. 기존 test는 배제 목록과 F1-C만. 문항 정확도나 정답으로 donor·분할·구간·반복·계수를 고르지 않는다.
- T4 timing은 dev 첫 64개 중 앞 1배치부터 두 방법의 게이트 및 핵심 경로를 우선, 측정 가능한 단위만. 저장 포함 최장 관찰 배치시간·로드·종료 및 공급자 여유를 뺀 각 할당 한도에서 공통으로 가능한 가장 큰 16의 배수(최대 64)를 결과 열람 전 고정. 미측정 긴 구간에 평균값을 대입하지 않는다. 핵심군도 맞지 않으면 확대하지 않는다. timing과 본 실행은 중복 금지. CPU는 16개 고정, 결과에 따른 추가 표집 없음.

## F1-A/B | 동일한 첫 숫자 한 자리만 개입

`nonthinking/concise`, 256단계, 원래 marker/EOS 및 숫자 finalizer. h는 해당 토큰을 고른 **직전 위치**의 최종 RMSNorm 후, e는 예측 토큰의 행. logits는 공유 시 `‖h‖‖e_i‖cos(h,e_i)`(bias 없음 조건), 최근접은 cosine이므로 ID 일치와 각도는 다르다. RMSNorm의 학습된 좌표별 배율은 방향도 바꿀 수 있다. pre/post norm·cosine·예측 토큰 cosine을 기록한다. 첫 숫자가 중간 답이라는 전제는 없다.

- A는 공통 원경로, B는 N(1), C는 길이를 바꾸지 않은 `(h·e/e·e)e`(정규화하면 양의 계수에서 A), D는 `r=‖e‖unit(h−C)`. E/F/G/H는 e에 각각 `α` 곱한 r, 무작위, 타 문항, −r을 더한다. 핵심은 **동일 최종 길이 ‖e‖**로 복원한 E/F/G, H는 부호 대조. α 후보 .05/.1/.25/.5/1 중 .25만 사전 고정(약 14°); raw E/F/G는 같은 방향의 길이 대조만. 다른 α는 이번에 선택하지 않는다. F는 recipient 직교 Gaussian, G는 같은 배치의 다른 문제 중 같은 첫 숫자 위치·종류, 동일 ID 우선, 없으면 다른 숫자로 구별 기록, 같은 위치가 없으면 결측. donor 직교분을 recipient에 다시 투영·정규화한다. 동률은 seed·ID 기반. 같은 donor와 배치 공유로 G의 표본은 독립이 아니다.
- A/B/C/D/E/F/G/H는 한 번 바꾼 뒤 자유 greedy 종료, E/F/G 순위는 문항별 공통 적격 집합과 정확 ID 일치 부분집합을 분리. `정답 margin`은 생성 후 답 시작점에서 공백 1개를 고정한 별도 판독의 정답 **첫 숫자** logit−나머지 9개 최대치로 한정한다. 모든 숫자를 합친 답 점수가 아니다. 실제 최종 정확도, A 대비 margin 변화, 최근접 ID 변경, 다음 top1 보존·KL·Δlogp를 기록. 정답은 판독 뒤에만 쓴다. E가 F와 G 둘 다보다 더 높은 최종 정확도인지, 보존·margin도 같은 방향인지 따로 기술. 단일 토큰 직교는 어휘 전체 직교나 비언어 추론의 증거가 아니다. 모두 mechanism diagnostic이다.
- 기존 F1-A는 동일 사건의 국소 측정. N·R은 λ=.25/.5/.75/1, R은 4방향 평균(λ 공유), S는 별도 dev 0:16 은행의 같은 토큰·같은 단계만 .5에서 사용한다. 양 끝 방향에 s=.5/2/실제 hidden 길이, Soft T=1·Dot 추가. A와 B를 재사용한다. `R¼−R¾`, `N½−R½`, `A−TokenRawNorm`의 kept 차이 및 N−S·S−R 보고. 0 norm·직교분 퇴화(상대 1e−6)·후속 단계 없음은 짝에서 제외하고 기록한다. 원경로 불일치, KV 변경, 각도·상대 norm 오차 1e−6 초과 시 중단한다. 다중 위치·N/R 후속 자유 생성은 확대 대상이다.

## F2 | prompt 전체와 이후 모든 유효 위치

첫 구간 입력 X, 정상 출력 Y=R(X), 초기 h=Y, `R=[12,20)` 순방향. A=PL은 R(h), B=Scale은 h+.5(R(h)−h), C=Reinject는 .5R(h)+.5Y, D=Preserve는 ‖Y‖unit(R(h)). B/C/D는 추가 2회로 고정한다. 기존 NR은 **입력도** ‖X‖로 복원하고 출력도 ‖Y‖로 복원하므로 D와 별도. 행별 계산, 0·비유한 값·오차 초과는 실패다. 같은 position/RoPE와 causal mask, pass×layer별 독립 KV. 새 latent slot 없음.

정상, NR₂, Rotate₂(같은 각도·길이), Pause16, Reverse₂, PL₂, NR₁, B/C/D가 우선. PL₁·PL₄·NR₄는 후순위. CoT는 같은 문항의 A 재사용. dev에서만 Reset=NR₁, Sham=정상, 원본 대조, cache 유무·미래 불변·혼합 배치·KV 독립 검사. fp32 atol/rtol=.002, 기하 1e−5, 예측 동률 예외 없음. NR₂−정상·Rotate·Pause가 모두 양인지와 NR₂−NR₁·Reverse·PL₂를 분리. B/C/D는 PL₂와 NR₂ 각각 대비. 반복층별 activation norm, 마지막 prompt 위치 norm·이전 반복 cosine·상대 변화, 수치 이상, 실제 층 호출·처리 위치·KV를 기록한다. 64개 벡터 저장·자유형 판독은 확대 대상이다.

## 해석 한계

최소 탐색은 두 실험의 핵심군을 먼저 번갈아 수행한다. 비용 초과 시 완료한 짝만 보고한다. 16개에서는 한 문제=6.25%p, 관심 차이 3%p보다 크므로 확증·동등성·최적 조건 선언 금지. paired 승/패·차이, 분모와 누락을 우선하며 모설계의 다중검정은 확증에만 적용. discrete 수, 순차 forward, 어휘 투영(진단 별도), 실제 층 연산, 메모리, wall은 독립 지표다. EXP1 L18 복원, EXP3 19–21 donor 및 19–27 oracle(구분자 교란), EXP4 L16 위치 효과는 동기만 제공한다. 답 위치 단일 재실행·새 slot·cross-layer feedback은 제외한다.

F1-C는 기존 VF 64단계의 사후 재분석으로 신규 가설 검정에서 제외한다. 연속 주입 벡터의 norm과 cosine으로 거리만 재구성하며 원벡터가 필요한 값은 미측정으로 둔다.

## 부록 A | GPU 실행 고정 (2026-12-20 02:55 KST, CPU 결과 열람 전)

- CPU 실행(run `d12cd82e…`, 56 arm, attempt 2 COMPLETE)은 위 본문과 `../gp1_cpu/code/` 사본으로 동결한다. 이 부록은 CPU 결과를 열람하기 전에 작성했으며 CPU 결과로 GPU 조건을 바꾸지 않는다.
- 공급자 게이트: Kaggle CPU·T4×2 각 1회 probe에서 `-t 120` 세션이 시작 후 130–140초 안에 `CANCEL_ACKNOWLEDGED`로 끝났고 출력이 남았다(`../gp1_provider_probe/`). 표본 1회씩이므로 보장 아닌 관찰이다. GPU probe 332 device-s는 timing lane에 계상한다. 제출은 이 호스트 하나만 하며 로컬 장부가 단일 원장이다.
- arm 목록은 CPU `ORDER`와 같다. F1 lane은 `gp1_f1` 64문항, F2 lane은 `gp1_f2` 64문항과 CoT 기준용 F1 `A`를 같은 문항에 실행한다. 생성 규칙은 본문과 같고 `gp1_cpu`와 서로를 배제한다. 실행 단위는 16문항, G donor는 단위 내부. gate는 장치별로 dev 앞 4/2개, S 은행은 dev 0:16.
- timing은 dev 0:16 한 단위에서 gate와 F1 A·E·F·G fixed, F2 normal·NR₂·Rotate·Pause16을 먼저, 남는 시간에 나머지 arm을 잰다. N은 각 lane에서 (시작·로드·종료 관찰값 + arm별 최장 관찰 단위시간 × 단위 수 + 저장) ≤ lane wall 한도를 만족하는 16의 최대 배수(≤64) 중 두 lane 공통 최소값이며, timing 출력의 시간 필드만 보고 정한다.
- 세션별 공급자 `-t`는 예약 wall − 75초(종료 지연·감시 간격·기동 여유), 내부 종료는 `-t` − 10초. 과금은 관측 RUNNING→종료 + 감시 간격 2회 × 장수. 예약 초과가 관측되면 그 예약을 정산하지 않고 이후 GPU 제출을 막는다.
- F2 `normal` 등은 `thinking/base` 템플릿과 `think_answer`, F1은 `nonthinking/concise`이므로 F2의 CoT 대비는 템플릿 차이를 포함한다.

## 부록 B | RUNNING 미관측 시 정산 (2026-12-20 07:20 KST, F1·F2 결과 없음, timing 결과 행 미열람)

- 사건: timing attempt 3에서 `kernels status`가 QUEUED 관측 후 약 30분간 `Permission 'kernels.get' was denied`(rc=1)를 반환해 RUNNING이 관측되지 않았다. 부록 A의 규칙은 이 경우를 정하지 않았고, 구현은 마지막 QUEUED→종료 1,818초를 상한으로 써서 OVERRUN 보류(제출 차단)했다. 같은 세션의 Kaggle 자체 로그 시계 마지막 값은 142.6초, 커널 내부 종료 137.3초(`done`), 계정 GPU 쿼터 증가는 17:13 UTC 이후 0.19h(GPU probe·다른 프로젝트 커널 포함)였다. 실제 초과 증거는 없다.
- 규칙: RUNNING이 관측되고 관측 구간이 예약 안이면 부록 A 규칙과 Kaggle 로그 마지막 시각 중 큰 값으로 과금한다. RUNNING 미관측, RUNNING 이후 감시 공백으로 관측 구간이 예약을 넘은 경우, 보류 해제 시에는 **예약 전액**을 과금한다. 초과는 Kaggle 로그가 없거나 로그 마지막 시각이 예약 wall을 넘을 때로 정하고 OVERRUN으로 보류하며, 근거가 갖춰지면 예약 전액 정산으로 해제한다. 컨테이너 기동 시간은 로그 시계에 없을 수 있다. 원장은 T4×2를 장당 계상하므로(세션 시간의 2배) Kaggle 쿼터 계산(세션 시간 1배)보다 보수적이다.
- attempt 3은 이 규칙으로 1,468 device-s(734초×2)를 과금한다. timing lane 누계는 332+1,468=1,800으로 한도와 같다.
- 세션 예약: F1·F2 세션의 예약 wall은 lane 전체가 아니라 동결된 `N.json`의 해당 lane·N 소요(wall 소요, 최소 in-kernel 소요+75+10초)와 lane 잔액 중 작은 값이다. 미관측 시 전액 과금되더라도 재시도 여지를 남기기 위함이다.
- HALTED(검증 실패) 세션과, push 명령이 0이 아닌 종료 코드로 거절 응답을 남긴 UNKNOWN push는 받아들인 결과 없이 예약 전액으로 종결(`abandon`)할 수 있다. 응답 유실(종료 코드 없음·0)은 접수됐을 수 있으므로 계속 보류한다. 종결 후 다른 lane은 진행할 수 있고, 같은 lane의 재시도는 실패 원인이 일시적일 때만 한다. 이 부록의 규칙은 회계·실행 관리에만 쓰며 arm·문항·N 산식·판정 기준은 바꾸지 않는다.

## 부록 C | F1 payload 거절과 재동결 (2026-12-20 07:50 KST, F1·F2 실행 없음)

- 사건: `n`으로 동결한 F1 protocol(v1)의 첫 push(attempt 4)가 `400 Bad Request (SaveKernel)`로 거절됐다. 스크립트 1,254,114 bytes 중 대부분이 timing donor bank의 2048차원 post 벡터를 JSON 숫자로 실은 것이었다. 무료 CPU 대조 커널에서 1,254,076 bytes는 같은 400으로 거절되고 상태 조회 404, 899,970 bytes는 접수됐다. attempt 4도 상태 404이고 계정 커널 목록에 없어 미접수로 판단한다. GPU 사용은 0이지만 attempt 4는 UNKNOWN 규칙대로 예약 전액 1,716 device-s를 과금한 채 종결한다.
- 수정: post 벡터를 float32 바이트(base64)로 손실 없이 싣고, push 전에 왕복 일치를 확인하며, 스크립트가 899,970 bytes를 넘으면 예약을 풀고 중단한다. 이 코드 변경으로 v1 F1·F2 protocol은 실행 없이 `protocol_v1_unexecuted.json`으로 보존하고, 같은 N.json·문항·arm으로 다시 동결한다. 판정 기준과 분석은 바뀌지 않는다.
