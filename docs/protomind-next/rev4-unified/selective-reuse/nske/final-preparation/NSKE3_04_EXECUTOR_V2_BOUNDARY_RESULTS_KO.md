# Research 006 — NSKE Phase D: 시간순 실행기 v2 추가 경계 검사

2026-11-29 KST · **합성 세계 전용** (world = SYNTHETIC, R4 world connection = NOT_EXECUTED) · 신규 환경 시드 0 · optimizer.step 0

## 0. 요약

- **v2 결과:** `online2/sr_online2.py` + `nske3/nske3.py`로 **23/23 통과**했다(`online2/ONLINE2_TEST_RESULTS.json`, 최종 코드 수정 03:17:46 이후 03:18:13 생성, exit 0).
- **v1 보존:** v1 실행기와 결과(31/31)는 수정하지 않았다.
  - v1 시험을 임시 사본에서 다시 실행해 **31/31**을 재확인했다(`online2/V1_RERUN_RESULTS.json`).
  - 원본 `ONLINE_TEST_RESULTS.json`은 SHA-256 a2837aca…로 바이트 단위 보존했다. v1이 절대경로에 결과를 쓰기 때문에, 재실행 전후로 원본 바이트를 백업하고 복원하도록 시험을 짰다.
- **주장의 한계:** 이 결과는 합성 세계와 실행기 사이의 정보 경계 검증이다. **실제 R4 세계 연결의 시간순 정보 경계는 검증되지 않았다.** 31/31이나 23/23을 그 증거로 쓰지 않는다.

## 1. v2 구조 (v1 대비 추가)

| 구성 | 추가된 경계 |
|---|---|
| world 프로세스 | 영속 저널(PCG64 bit-generator 상태, 발급 토큰, 공개된 서명 사실, 단계)을 응답 **전에** 원자적으로 기록. Ed25519 사실 서명(개인키는 세계 밖으로 나가지 않음) |
| | ledger 인증된 단계 통지만 수용 |
| | truth seal은 ledger 인증 + 단계 TEST + TEST 사건 수 충족 + **발급 후 미커밋 토큰 0**일 때만 |
| selector 프로세스 | 모든 사실의 서명, 토큰, 단계, **자기가 커밋한 예측의 해시** 검증 |
| | 뷰 allow-list(model, T, levels, nodes, F, w_bar). 사건 단위 bin z_e |
| | 뷰 우선 pooled credit, ĝ_PL, 사건 1행 |
| | DECISION에서 bin별 결정과 후보 순위(UCB 순) 동결. TEST 중 상태 해시 불변 |
| ledger | 적재 시 모든 레코드의 저장 해시를 재계산해 비교(마지막 레코드 포함). 별도 head anchor(seq, head)로 꼬리 절단 탐지 |
| | 사실 서명 검증. commit만 있고 fact가 없는 레코드는 pending 트랜잭션이며, 같은 영수증으로 완료 |
| evaluator 프로세스 | seal 이후에만 시작. 봉인된 참값으로 동결 결정의 TEST pooled θ를 bin별로 채점(유해·유용) |

## 2. 시험 목록 (23/23)

| ID | 경계 | 결과 |
|---|---|---|
| D01 | 정상 실행. TEST 중 selector 상태 해시 불변, TEST 중 갱신 시도 거부 | PASS |
| D02 | DECISION 순위 동결과 봉인 참값으로 TEST 채점(bin1 K1 ACCEPT 유용, 유해 0, 순위 3개 기록) | PASS |
| D03 | 증거는 사건당 1행(UPDATE 120 사건 → 120행, 뷰 40배 아님) | PASS |
| D04 | 라벨 world = SYNTHETIC, R4 연결 = NOT_EXECUTED가 genesis에 기록 | PASS |
| D05 | truth seal 거부: UPDATE 중, TEST 일부만 진행, ledger 인증 없음. 위조 단계 통지 거부 | PASS |
| D06 | 서명 위조 사실(Y 변경)과 이전 토큰의 사실을 selector가 거부. ledger도 서명 위조 거부 | PASS |
| D07 | 오케스트레이터가 원장에 다른 예측을 커밋하면 selector가 결합 불일치로 거부 | PASS |
| D08 | ledger 적재: 마지막 레코드 내용 변경(저장 해시 불일치), 해시 재계산 꼬리 변조(anchor 불일치), 꼬리 절단, anchor 삭제는 모두 거부. 무결 원장은 적재 | PASS |
| D09 | commit 직후 충돌 → 복구 후 사실 1개/사건. 최종 ledger head가 무중단 기준과 **동일** | PASS |
| D10 | 세계 공개 직후 충돌 + 세계 프로세스 강제 종료 → 저널로 RNG·토큰·사실 복원. 같은 사실, 중복 0, head 동일 | PASS |
| D11 | TEST 중 충돌 → 단계 잠금과 TEST 라운드를 재생 검증. 평가 결과 동일 | PASS |
| D12 | 세계 재시작 후 같은 영수증에는 같은 서명 사실을 반환하고, 다른 영수증은 거부 | PASS |
| D13 | 뷰 우선 credit = 수동 합. θ_view = θ_ens + Var_w(b_j) − Var_w(b_c) (1e−15) | PASS |
| D14 | ĝ_PL: 적응 적분으로 \|E_ν ĝ_PL\| < 1e−12(IN, OOD, 비대칭 함수 40개). naive interp + GL 중심화는 > 1e−5로 편향 | PASS |
| D15 | 선언된 ν 지지 밖의 행동 거부 | PASS |
| D16 | Y2: (n,1) shape, 동일 객체·동일 값 별칭, 영수증 공유, 토큰 중복, 일부 사건만 반복 결과 → 거부. 정상 입력은 식별 | PASS |
| D17 | 중복 후보명, 대조를 후보로 지정, 비트 동일 credit(별칭 후보), overflow 비유한 통계, 잘못된 가중 → 거부 | PASS |
| D18 | [결함 기록] 동결된 NSKE-2 `evaluate_bin`은 중복 후보명을 거부하지 않음. 파일은 수정하지 않았고 NSKE-3에서 막음 | PASS(기록) |
| D19 | NSKE-3 통계 규칙이 같은 credit에서 NSKE-2 결정과 경계를 정확히 재현(기준 변경 없음) | PASS |
| D20 | 반복 결과 Y2가 서명된 사실 안에 실려 오고 실행 완료 | PASS |
| D21 | v1 시험을 임시 사본에서 재실행해 31/31. 원본 증거는 바이트 보존 | PASS |
| D22 | pooled 사전 행동 가중: 평균 credit = 비율 추정량(1e−14). 균등 가중이면 정규화 규칙과 같음. 혼합 행 거부 | PASS |
| D23 | prefix를 발급받고 커밋하지 않은 사건(선택적 커밋 시도)이 있으면 세계가 truth seal 거부 | PASS |

## 3. 중단 이후 수정 이력 (D02, D14, D17)

| 시험 | 1차 실패 원인 | 수정 | 판정 기준 변경 |
|---|---|---|---|
| D02 | 합성 fixture의 사건 단위 z_e는 x=0에서 .139, x=1에서 .109인데 fixture 임계값 .105가 두 군을 가르지 못함 | fixture 상수 τ_z = .124 (시험 전용) | 없음. 실제 τ_z는 관측 DEV에서 동결(NSKE3_02 §3) |
| D14 | 시험 함수가 홀함수 + 상수여서 대칭 노드에서 naive 편향이 우연히 0 | 무작위 위상과 비대칭 항을 넣은 함수로 교체 | 없음 |
| D17 | (1) 대조를 후보로 넣는 검사가 `episode_rows`에 없음 (2) 1e200² 계산이 Python OverflowError로 끝나 거부로 변환되지 않음 | (1) 입력 검사 추가 (2) OverflowError를 비유한 통계 거부로 변환 | 없음 |

- **추가 결함 발견과 처리:**
  - v1 재실행 시험이 사본의 원본 결과를 읽어 31/31을 보고하던 문제를 확인했다. 실제 재실행 출력을 읽고 원본을 복원하도록 고쳤다.
  - 사본에 nske 디렉터리가 없어 v1 재실행이 멈춘 문제를 고치고, 300초 timeout을 추가했다.
- 이후 D22(pooled 가중)와 D23(미커밋 토큰)을 추가했다. 최종 전체 실행은 23/23이다.

## 4. 아직 검증하지 않은 경계

1. **실제 R4 세계 adapter:**
   - prefix 생성, 행동 분포 공개, 사실 생성을 frozen `worlds.py`로 연결하는 코드는 미작성이다.
   - 동결 전에 관측 DEV prefix만 사용하는 R4_CONNECTION_QUALIFICATION으로 D01–D23을 다시 실행해야 한다.
2. **키 관리:**
   - 합성 시험은 고정 seed로 Ed25519 키를 만든다(기준 run과 비교하기 위해).
   - 실제 실행은 세계 프로세스 내부에서 무작위로 생성한다. 공개키는 genesis에 기록한다.
   - HMAC 키는 ledger와 세계만 가진다. 다만 같은 오케스트레이터 프로세스가 ledger를 들고 있으므로, 오케스트레이터 위조에 대한 방어는 세계 서명과 selector 결합 검증에 의존한다.
3. **다중 호스트와 병렬 shard:** 시험은 단일 호스트 순차 실행이다. shard 간 토큰 namespace와 저널 분리는 R4 연결 단계에서 정의한다.
4. **NSKE-2 원본 결함:**
   - 중복 후보명 미거부(D18)
   - Y2 shape 미검사 → (n,1)이 (n,n)으로 broadcast됨(코드 검토로 확인)
   - 원본 파일과 합성 결과는 보존하고, 전향 실행은 NSKE-3만 사용한다.

## 5. 재현

```
cd online2 && python3 -u test_online2.py   # 약 5분, ONLINE2_TEST_RESULTS.json / V1_RERUN_RESULTS.json / run_log.txt 생성
```
