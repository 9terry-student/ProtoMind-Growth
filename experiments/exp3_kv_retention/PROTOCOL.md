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
