# EXP3 — 동결 모델에서 계산을 마친 단계의 KV 접근성

2026-12-18 UTC. 독립 파일럿 및 탐색 연구. 모델과 tokenizer는 EXP2와 같은
`Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, SDPA, greedy, non-thinking,
CUDA fp16(EXP1 기준), CPU 대체 시 fp32. 학습·gradient·checkpoint 변경 없음.
별도 클라우드 작업만 허용. 최초 상한: 파일럿 900초, 후속 합산 4500초, T4×2이면 최대
3 GPU-h, CPU 별도 실행 1시간 이내(최대 4 thread), 같은 계정의 다른 커널 중지/재사용 금지.
실패도 포함. 비용은 할당된 장치 수 × 초와 측정 구간을 구분한다.

데이터는 클라우드에서 생성한다. train은 사용하지 않는다. 파일럿은 dev 순서상 L1–4 각 첫 4건.
추론용 입력은 문제와 별개의 4개 고정 예시. 모델 생성 텍스트를 정답으로 대체하지 않는다.
최초 baseline은 EOS까지(최장 160 token) 자유 생성, 마지막 줄 `Answer: 정수` 정확 일치,
정답만 지시한 직접 응답도 별도 대조한다. 형식·단계 실패는 분모에서 빼지 않는다.
모델 자체 성능이 낮으면 중간 단계까지만 정답 접두사로 준 진단을 병기한다.
검증: 같은 위치에서 전체 재계산 대 순차 cache, 모든 열을 보존한 마스크 및 복원 후
경계 logits의 top-1과 최대 오차. 오차나 불일치가 있으면 숨기지 않는다.

주 비교: 최종 연산 전까지, 완결된 중간 단계마다 C(문제+결과) 대 A(전체);
동일 문제의 최종 정확도 차이 pp, 문제 단위 paired bootstrap 95% 구간, A 정답 중 유지율.
F는 seed 42/17/123, G는 같은 길이의 최근 열. D 결과 제거, E 수식만, K 결과와 구분자,
I/J는 완료/미완료 원문 위치만 차단한 대비도 기록한다. H는 별도 동일 길이 family에서
직접 후속 피연산자와 최종 답이 donor 방향으로 바뀌는지 same-value sham과 비교한다.
단계 위치를 맞추는 oracle 실험은 자율 생성과 분리한다. 의미·위치가 완전히 분리된다는 가정 없음.
수치가 같아도 동등성·잠재 추론 성공을 주장하지 않는다. 추가 설계와 검증은 후속 실행 전에 고정한다.

## 후속 분석 고정 (screen 제출 전)

- dev 각 수준의 파일 순서, 정답과 무관한 선택. free: L2–4 각 1건 × 13조건. cf_dev L2
  관계별 1쌍 × 16조건. oracle: L2–4 각 3건 × A/B/C/D/K. 순차적인 online free만
  정답 접두사가 없는 추론이다. cf/physical/oracle은 정답 prefix + 첫 ordinal 한 토큰을
  공통 query로 넣은 후 실제 나머지 모든 토큰을 greedy로 생성한다. 완전한 자연어를 실행해
  생성한 KV의 정보가 다른 토큰에 남을 수 있다. 중간값 재입력은 추론 대체 성공이 아니다.
- free는 최초 문제 트리의 연산 수−1까지만 개입한다. 형식에 맞는 한 줄의 마지막 구분자를
  모델이 선택해 cache에 기록한 직후, 다음 단계의 첫 토큰을 처리하기 전에 그 단계의 이전 열
  접근을 제한한다(1-token `.\n`과 2-token `.  \n` 대칭성 및 `K`/`G`와 oracle 정합성 확보).
  pilot-v1에서 Qwen3-1.7B가 전 16건에서 마크다운 줄바꿈(`.  \n`) 및 최종 단계 2건의
  구어 변형(`we add ... to ...`, `Now, we subtract:`)을 출력함을 확인하여 단계 파서를
  허용 공백과 해당 변형까지 확장하고, 미파싱 줄 수를 원자료에 기록한다.
  F는 각 단계에서 비복원 추출한 열을 유지하며 G는 그 단계의 끝부분(구분자 포함)을 유지한다.
  E는 ORD와 EXPL만 제외. I/J는 CoT 전체를 유지한 채 원문만 억제. J는 최초 억제 집합을
  복구하지 않는다. CI는 C+I. 원문은 출제 트리 후위 순서의 위치를 사용하므로 모델이 계산
  순서를 바꾸면 의미 정렬을 보장하지 않는다. 혼합 소유 token(예: 경계 `).`)은 제거하지 않는다.
- 데이터 생성기 `exp3-data-v2`: `same_value`에서 단순 피연산자 교환 `{p,q}=={x,y}` 배제,
  `diff_op`에서 `answer_if_donor_value != recipient.answer` 강제 및 donor의 실제 override된
  `template` 기록(일반 7개 분할은 v1과 동일). `seed_sd_pp`는 표본표준편차(`ddof=1`),
  비유한 `answer_logp`는 별도 카운트로 노출한다.
- 정확도는 EOS까지 마지막 Answer 줄로 채점. 중간식은 피연산자·연산자·결과까지 비교.
  다음 단계 정확도는 free는 두 번째 식, oracle은 첫 미제공 식. 정답 logp는 `Answer:`가
  출력된 사례에서 실제 생성 이력의 해당 colon을 다시 query로 두고, 뒤의 표본을 가린 채
  공백·부호·정답 숫자·EOS를 teacher force한 logp 합이다. 별도 진단 forward로 비용 분리.
  시간과 peak는 공유 배치 단위이고 KV bytes는 가시 열과 물리적 데이터 길이를 구분한다.
- H는 정렬된 원래 결과 위치의 모든 K/V를 donor에서 교체하고 restore는 원래 K/V로 되돌린다.
  HCI는 CI에서 같은 교체. 후속 구성요소는 key/value, 3개 layer군, even/odd 및 GQA 각 KV head.
  crop은 context를 문제까지 되감고, delete는 위치 고정, rephase는 K에 RoPE 위상차 적용,
  recompute는 선택한 token만 연속 위치에서 재계산, gold는 정답 숫자 사이 공백을 넣어 재입력.
  이들 진단에서 바뀌는 것은 추출 방식이지 정답을 모르는 모델의 자체 계산 능력이 아니다.
- 자원 허용 시 확대: test 수준별 8건, cf_test 수준·관계별 2쌍, gen_negative·gen_long·
  gen_unseen_template·test_s17 수준별 2건. train/dev/test는 의도적으로 템플릿을 공유하며,
  unseen은 문자열 템플릿 외삽이지 모든 부분 트리가 새로운 조건은 아니다.

## 확대 규모 수정 (2026-12-18 12:31 UTC, expand 제출 전, test·cf_test 결과 미관측)

screen(dev n=3)·physical(dev n=9) 결과를 본 뒤, 결과와 무관하게 검정력만을 이유로 규모를
늘린다. 선택은 여전히 각 분할·수준의 파일 순서 앞부분이며 조건 목록과 판정 기준은 그대로다.
- free: test L1–L4 각 50건 × 13조건(L1은 개입 지점이 없어 기준선 전용).
- cf: cf_test L2–L4 × 관계별 10쌍(90 family) × 16조건.
- oracle: test L2–L4 각 20건 × A/B/C/D/E/F42/G/I/K/CI.
- physical: 같은 60건 × A/C/delete/rephase/recompute/gold/question (crop은 dev에서
  question과 출력이 동일했으므로 제외).
- 일반화: gen_negative·gen_unseen_template·gen_long·test_s17 수준별 10건 × A/B/C/D/G/K/CI.
- components: cf_dev L2–L4 × 관계별 6쌍(54 family).
주 판정(사전 고정): free test L2–L4에서 C−A, C−G, C−mean(F), CI−A의 paired 95% 구간.
구간이 0을 포함하면 "차이 미검출"이며 동등성 주장 아님. dev(screen·physical)는 탐색 결과로만 보고.

## 후속 실험 followup 고정 (2026-12-18 15:10 UTC, 실행 전)

질문 1(RQ6 세분화): 결과 위치 교체를 후반 층 Value/Key 단독, 층 범위 L0–18, L19–21, L22–24, L25–27로 나눈다.
cf_dev 관계별 6쌍(components와 같은 54 family), A/restore/H 동반. 지표는 cf_hit와 소비 피연산자.
질문 2(RQ7·Exp4 연계): CoT 없이 결과 token만 연속 위치로 재계산한 상태(recompute, test L2–L4 각 20 =
physical과 같은 60건)에 전체-CoT 캐시의 결과 열 K/V를 위상 보정 후 이식한다. 조건: recompute, rephase(전체
이식 상한), graft KV 전 층(=rephase 재현 검증), K 전 층, V 전 층, V 초·중·후반, KV 후반. token 열과 위치는
recompute와 같고 이식한 성분만 다르다. 판정은 graft−recompute와 graft−rephase의 paired 구간. 이 조건 역시
정답 CoT로 만든 KV를 쓰는 oracle 진단이며 잠재 대체 성공이 아니다.
GPU 슬롯이 없으면 같은 코드로 CPU 실행하고 장치를 기록한다.

## 자원 상한 초과 기록 (2026-12-18 14:05 UTC, components 결과 미관측)

GPU 세션 한도(`Maximum batch GPU session count of 2 reached.`)로 components를 Kaggle CPU(fp32, 4 thread)로
옮겼다. 배치당 250–570 s로 추정(약 70 s)보다 느려 CPU 1시간 상한을 넘었다. CPU 세션은 GPU 할당량과 다른
실험에 영향이 없어, 완료까지(약 2시간) 계속하고 초과분을 실행 기록에 남긴다. 판정 기준과 표본은 바꾸지 않는다.
components 비교는 같은 run 안의 A/H/restore 기준이며, fp16 GPU인 expand cf 결과와 수치를 직접 합치지 않는다.

## EXP3-009 — 2026-12-19 UTC, 추가 CPU 창, pilot 전 등록

사용자 추가 승인: 무료 Kaggle CPU만, 전 단계 합 14,400 CPU초, GPU·유료·학습 0. 기존 초과분과 별도.
wall이 아니라 프로세스의 모든 스레드 user+system 및 종료된 자식 CPU를 계상한다. 부팅·검사·실패·분석도 포함.
단일 작업만 제출하고 각 제출 전 한도를 예약, 완료 확인 전 재제출하지 않는다. 계측 누락 시 예약 전액 차감.
각 실행은 Linux RLIMIT_CPU, forward 전 잔액 검사, wall timeout 및 종료 여유를 둔다. pilot 1,800초 예약
(CPU 강제 한도 1,680, 정상 중지 1,560, 경과 한도 1,800초). 이후 누적·할당은 RESULTS.md에 기록한다.

기존 frozen fp32·SDPA·4-shot·greedy·EOS 144·채점 유지. dev L2/3/4 첫 1건씩만 timing/정렬 pilot,
먼저 008 L2 첫 1건 실제 graft 전체 KV의 prefill 호출을 hook으로 세고 기존 출력과 대조한다.
test 표본은 008과 동일한 L2/3/4 각 첫 20건 안에서 파일 순서. 시간에 따라 본 실행 전 크기 고정.
사전에 본 test 재사용이므로 탐색이다. L2는 구분자가 없는 음성 대조, 주 분석은 L3+L4, 전체와 수준별도 보고.
008 CPU recompute/rephase 원자료를 ID·문제·정답·cue·위치·슬롯 대조 후 재사용, 신규 gold는 같은 CPU로 생성한다.
gold는 결과 사이 ASCII 공백 하나. gap은 동일한 공백 슬롯과 position ID를 두고 그 열만 prefill부터 계속 차단한다.
gold−recompute는 공백 삽입 전체, gold−gap은 동일 위치에서 공백 가시성, gap−recompute는 간격·마스크 효과다.
이식은 gold 위 결과 숫자 열만: KV 0–18, 19–21, 19–27, K 또는 V 19–27, KV 0–27.
원본 결과 열의 K에는 R(p_gold−p_CoT), V는 그대로. 공백 KV 및 나머지 열은 항상 gold 상태.
각 문제의 token ID, 원본/대상 인덱스, phase 차, 유효 마스크, 물리 폭, 다음 위치와 공통 cue를 기록한다.
주 대비는 gold−recompute와 KV 19–27−gold 최종 정확도(pp). 다른 조건−gold, 다음 식 일치,
정답 유지율, 실패 분류는 보조. 문제 단위 paired bootstrap 2,000회 seed 304, 95%, 미보정.
조건별 checkpoint, 완전한 paired block만 집계. 전체 정답 prefix는 oracle이며 생성 생략 근거가 아니다.

### 009 본 실행 고정 (2026-12-19 06:35 UTC, timing-v1 후)

pilot CPU 830.03 s, wall 266.47 s, 7/8/8개 새 조건이 각각 255.77/159.14/252.21 CPU초
(공유비 단순 배분 36.54/19.89/31.53초/조건). 종료 여유 포함 960초 차감. 009는 7,200초 예약,
단일 항목 외삽 5,704초 + 설정/검사 + 여유. L2 첫 3건, L3/L4 첫 12건씩(주 분석 24건), 각 세 문제씩
L2 일치 검사 후 L3/L4 교대. 한 배치 내 조건별 비용은 직접 측정이 아닌 실측 합/새 슬롯 수로 표시.
기존 008의 gold 대신 이번 gold를 보존율 기준으로 한다. L2 gold=recompute, KV:all=rephase 출력 대조,
dev 가변 길이 독립 prefill top-1, 차단 토큰 교란 불변/가시 교란 변화 확인 후 진행. L4 난이도와 실제 결과
개수가 항상 같지는 않으므로 공백 수를 직접 기록한다. 조건별 논리 prefill 수(이식 2, 기타 1)와 공유된
실제 모델 호출 수는 별개다. 정상 중단은 CPU 잔여 420초 또는 최근 블록 비용의 1.5배+180초 중 큰 값,
wall 3,600초 상한(종료 여유 180초). SIGXCPU 후 재진입 방지, hard CPU 한도는 예약−120.

009 v1은 dev 대조에서 중단(0 block, 254.59 CPU초, 종료 포함 390초 차감). 서로 다른 배치 행끼리의
차단 토큰 교란 차이가 1.5258789e-5, 가시 차이가 9.19344였다. v2는 같은 shape에서 행별로 원본과
변경 토큰을 교차 배치한 두 forward를 비교한다. 동일 행 차단 오차 0, 가시 오차 양수 기준을 유지하며
동일 입력의 행 간 오차도 기록한다. 표본·주 대비 불변. 이전 차감 합 1,350초, v2 예약 7,200초.

009 v2는 CPU 가드로 7/9 block에서 정지했다(L3·L4 마지막 block 각 3문항 미실행). 측정 5,554.17초에
종료 여유를 더해 5,700초 차감, 누적 7,050초. 표본 확장 재실행은 하지 않는다(결과 관측 후 연장 금지).

## EXP3-010 — 필요성 사전등록 (2026-12-19 12:22 UTC, 실행 전, 009 결과 관측 후)

008 cf_dev 변화 family 36개에서 donor H 전 층 35/36, L19–21만 32/36, L22–24만 0/36, 후반 V만 30/36,
후반 K만 0/36이 반사실 값을 맞췄다. 충분성만 측정됐으므로 전 층 donor H에서 한 층대 또는 성분만 recipient
상태로 남길 때 소비가 사라지는지 본다. 008과 같은 cf_dev family, 관계 3×수준 3 각 첫 2개(n=2, 18 family:
변화 12, sham 6). 라틴 방진 순서로 3 family씩 한 block이며 각 block이 모든 수준·관계를 포함한다.
신규 6: H(008 재현 측정), minus_H:L19-21, minus_H:L22-24, minus_key:L19-21, minus_value:L19-21, value:L19-21.
재사용 4: A, restore, H:L19-21, H:L22-24(008 원자료, 해시 고정). L22–24 성분과 key 단독은 008의 0/36 때문에
정보가 적어 비용상 제외하고 미실행으로 기록한다. 주 대비: 변화 family cf_hit의 minus_H:L19-21 − minus_H:L22-24.
보조: 각 minus−H, minus_value − minus_key, value:L19-21 − A 및 − H:L19-21, 같은 대비의 consumed, sham 정확도.
문제 단위 paired bootstrap 2,000회 seed 304, 95%, 미보정. dev 재사용·소표본이므로 탐색이다.
A=restore 동일성은 실행 전 검사(불일치 시 중단). 신규 H와 008 H의 출력·소비·정오 불일치는 family별로 기록하고,
한 block에서 2개 이상이면 패치 경로 이상으로 중단한다(batch 형태 차이의 greedy 뒤집힘은 드물다).
별도 timing pilot은 두지 않는다. 같은 mask_batch 경로와 cf_dev family의 008 실측(27 슬롯 block 151–365 wall초)과
009 실측(CPU/wall 3.9, 슬롯·스텝당 0.58–0.73 CPU초)으로 block당 약 600–900, 전체 약 4,200 CPU초로 추정하며,
첫 block이 종단 smoke(H 재현)와 비용 측정을 겸한다. 예약 4,800초, 이전 차감 7,050초, 정지 규칙은 009와 같다.
완료 block 수는 CPU 가드로만 정해지고 결과로 정하지 않는다.

## EXP3-011 — 문맥 이식 pilot 사전등록 (2026-12-19 12:27 UTC, 실행 전, 010 결과 미관측)

질문: 결과 숫자 token의 KV를 그것이 계산된 문맥에서 떼어 다른 문맥에서 값으로 쓸 수 있는가. 새 L2 recipient
`(a+b)+c`의 첫 결과 열에 donor 결과 열 K/V(전 층)를 RoPE 위상 보정 후 덮어쓴다. `context.design(n)`:
`rng_for(42,"context_pilot")`로 섞은 2,100 tuple(a=18..67, b·c=2..8, b≠c) 앞 n개, d=+1/−1 교대.
donor 8관계: same_value_diff_operands(sham, (a−1)+(b+1)), same_value_diff_operator((a+2b)−b), same_value_diff_
continuation((a+b)−c), same_value_diff_tree(c+(a+b)), diff_value_same_continuation((a+d)+b), diff_value_same_answer
((a+d)+b)+(c−d), non_arithmetic(zero-shot 폴더 라벨 문장의 값 a+b), label_cf(라벨 a+b+d). 산술 donor는 4-shot
CoT 접두사로, 라벨은 산술 예시 없는 별도 prefill로 만든다.
조건: A, B(문제만), CI(결과만+완료 원문 차단), Native(A 가시성+donor KV), NativeCI(CI 가시성+donor KV).
항등 대조: recipient 자기 결과 KV를 그대로 덮어쓴 Native 출력이 A와 cue·출력·답·길이 모두 같아야 하며 아니면 중단.
recipient당 20 decode(분석 행 40). A·B·CI decode는 관계 간에 공유되므로 관계별 층만 요약하고 전체 합산은 하지 않는다.
지표: correct(엄격 EOS), cf_hit(donor 값으로 계산한 답), consumed(다음 식 첫 피연산자 = donor 값), cf_step(다음 식 전체).
주 대비: label_cf의 consumed Native−A(비산술 문맥 KV가 값으로 소비되는가). 양성 대조: diff_value_same_continuation의
consumed Native−A. 교차: consumed·cf_hit의 Native·NativeCI에서 diff_value_same_continuation−label_cf,
same_value_diff_operands−non_arithmetic. 보조: 모든 관계의 Native−A, NativeCI−CI, NativeCI−Native(4지표).
recipient 단위 paired bootstrap 2,000회 seed 304, 미보정. 새로 생성한 문항이지만 소표본 pilot이라 탐색이다.
한계: oracle(정답 첫 단계 접두사). 라벨 문장은 길이·문맥이 다르고 RoPE 보정은 K 위치만 맞춘다.
operator donor는 피연산자 하나도 다르다. CI 차단은 직접 접근만 막는다.
범위: recipient 1명 = 1 block. n은 010 종료 후 남은 예산으로만 정하고(최대 8, design 순서 앞부분),
예약 = 14,400 − 010까지 누적 차감, 정지 규칙은 009와 같다. 첫 block이 smoke(항등 대조)·비용 측정을 겸한다.

011 범위 확정(010 완료 후, 010 결과는 011 설계와 무관): 010 측정 2,687.86 CPU초, 종료 여유 포함 2,820초 차감,
누적 9,870초. 010 block 18 슬롯 368–548초로 보아 011 block(20 슬롯, L2)은 300–600초 추정이므로 n=8(상한)로 하고
예약 4,530초. 완료 수는 CPU 가드로만 정한다.

011 v1은 CPU 가드로 7/8 block에서 정지했다(마지막 recipient 미실행). 측정 3,959.18초, 종료 여유 포함 4,100초 차감,
누적 13,970초. 잔여 약 430초는 모델 로드와 최소 1 block에 못 미쳐 EXP3-012(비-oracle)는 등록·실행하지 않는다(미실행).
